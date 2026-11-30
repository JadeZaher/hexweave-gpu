"""Own one core training run (`hexweave train`): Job-capped child, elastic floor, graceful STOP, receipts."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path, PurePath

from scripts.owner_resources import CHILD_LIMIT, Job, memory_status, process_memory, resume_suspended

ROOT = Path(__file__).resolve().parents[1]
FLOOR = 256 * 1024**2
START_FLOOR = FLOOR + CHILD_LIMIT
MIB = 1024**2
COMMIT_MIB_RANGE = (CHILD_LIMIT // MIB, 4096)
FLOOR_SAMPLES = 10
GRACE_SECONDS = 180
BACKSTOP_SECONDS = 1800
CREATE_SUSPENDED = 0x00000004
CREATE_NEW_PROCESS_GROUP = 0x00000200


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state() -> dict:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(dirty.stdout.strip())}


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=1), encoding="utf-8")


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def archive(path: Path, label: str) -> Path:
    """Rename `path` to a unique `<name>.<label>-<stamp>[-n]` sibling."""
    base = f"{path.name}.{label}-{stamp()}"
    target, index = path.with_name(base), 1
    while target.exists():
        target, index = path.with_name(f"{base}-{index}"), index + 1
    path.rename(target)
    return target


def run_directory(config: dict) -> Path:
    """The run directory; only work/core-runs/<name> is accepted, matching the trainer."""
    parts = PurePath(config["out"]).parts
    if len(parts) != 3 or parts[:2] != ("work", "core-runs") or parts[2] in (".", ".."):
        raise SystemExit("out must be work/core-runs/<name>")
    return ROOT.joinpath(*parts)


def lock(out: Path) -> Path:
    """Exclusive single-owner lock; one left by a crashed owner must be inspected and removed by hand."""
    path = out / "OWNER.lock"
    try:
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{path} exists: another owner holds this run, or a crashed one left it") from None
    with os.fdopen(handle, "w", encoding="utf-8") as file:
        file.write(f"pid {os.getpid()} {stamp()}\n")
    return path


def source_binary() -> Path:
    """The executable a fresh run pins: HEXWEAVE_BINARY (a worktree build) or the main release build."""
    chosen = os.environ.get("HEXWEAVE_BINARY")
    path = Path(chosen) if chosen else ROOT / "work/target/release/hexweave.exe"
    if not path.is_file():
        raise SystemExit(f"binary {path} does not exist")
    return path


def prepare(config: dict, out: Path, clear_stop: bool, preserve_stop: bool = False) -> Path:
    """Refuse unsafe launches, then pin the binary and set aside a stale STOP and report."""
    checkpoints, binary, stop = out / "checkpoints", out / "bin" / "hexweave.exe", out / "STOP"
    if preserve_stop and stop.exists():
        raise SystemExit("recovery mode will not clear an existing STOP")
    if not config["resume"]:
        for held in (checkpoints, out / "best"):
            if held.exists() and any(held.iterdir()):
                raise SystemExit(f"{held} is not empty; set resume or choose a new out")
        if binary.exists():
            raise SystemExit(f"{binary} is pinned by an earlier launch; set resume or choose a new out")
    if stop.exists() and not clear_stop:
        if not stop.read_text(encoding="utf-8", errors="replace").startswith("owner:"):
            raise SystemExit(f"{stop} was not written by an owner; pass --clear-stop to archive it")
    if not binary.exists():
        binary.parent.mkdir(parents=True, exist_ok=True)
        partial = binary.with_name(f"{binary.name}.partial-{os.getpid()}")
        try:
            shutil.copy2(source_binary(), partial)
            os.replace(partial, binary)
        finally:
            partial.unlink(missing_ok=True)
    if stop.exists() and not preserve_stop:
        archive(stop, "archived")
    if (out / "report.json").exists():
        archive(out / "report.json", "previous")
    return binary


def request_stop(out: Path, reason: str, token: str | None = None) -> float:
    text = f"owner: {reason}\n" + (f"attempt: {token}\n" if token else "")
    try:
        with (out / "STOP").open("x", encoding="utf-8") as file:
            file.write(text)
    except FileExistsError:
        pass
    return time.monotonic()


def followed_by(earlier: str | None, later: str) -> str:
    """Record an overriding reason without losing the stop that preceded it."""
    return later if earlier is None else f"{earlier} then {later}"


def supervise(process, out: Path, wall_seconds: int, token: str | None = None) -> tuple[str | None, int]:
    """Sample each second; a sustained floor breach, overrun or Ctrl+C requests STOP, then kills after grace."""
    started, requested, reason, peak, breaches = time.monotonic(), None, None, 0, 0
    try:
        while process.poll() is None:
            peak = max(peak, process_memory(process)["peak_working_set_bytes"])
            breaches = breaches + 1 if memory_status()["available_physical_bytes"] < FLOOR else 0
            overrun = time.monotonic() - started > wall_seconds + BACKSTOP_SECONDS
            if requested is None and (breaches >= FLOOR_SAMPLES or overrun):
                reason = "owner_overrun_stop" if overrun else "owner_memory_stop"
                requested = request_stop(out, reason, token)
            if requested is not None and time.monotonic() - requested > GRACE_SECONDS:
                process.kill()
                return followed_by(reason, "owner_killed_after_grace"), peak
            time.sleep(1)
    except KeyboardInterrupt:
        reason = followed_by(reason, "owner_interrupted")
        request_stop(out, "owner_interrupted", token)
        try:
            process.wait(timeout=GRACE_SECONDS)
            return reason, peak
        except subprocess.TimeoutExpired:
            process.kill()
            return followed_by(reason, "owner_killed_after_grace"), peak
    return reason, peak


def stop_reason(out: Path) -> str | None:
    """Reason in an owner-written STOP (this launch's; prepare archived older ones), if present."""
    try:
        text = (out / "STOP").read_text(encoding="utf-8").splitlines()[0]
    except (OSError, IndexError):
        return None
    return text.removeprefix("owner: ") if text.startswith("owner:") else None


def settle(process, out: Path, reason: str) -> bool:
    """After an owner error, give a live child STOP and the grace period; False if it outlived the grace."""
    if process.poll() is not None:
        return True
    if not (out / "STOP").exists():
        request_stop(out, reason)
    try:
        process.wait(timeout=GRACE_SECONDS)
        return True
    except subprocess.TimeoutExpired:
        return False


def final_peak(process, peak: int) -> int:
    """Peak working set after exit (the Popen handle stays open); the polled peak if unavailable."""
    try:
        return max(peak, process_memory(process)["peak_working_set_bytes"]) if process else peak
    except OSError:
        return peak


def read_report(path: Path) -> dict | None:
    """This launch's report.json; an unreadable or malformed one is recorded, never fatal to the receipt."""
    if not path.exists():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"unparseable": True}
    return report if isinstance(report, dict) else {"unparseable": True}


def finish(out: Path, run_stamp: str, process, reason: str | None, peak: int, started: float) -> None:
    """End receipt, embedding this launch's report (a stale one was archived before launch)."""
    report = read_report(out / "report.json")
    returncode = process.returncode if process is not None else None
    fallback = (report or {}).get("terminal") or ("exited" if returncode == 0 else "failed")
    write(out / f"owner-end-{run_stamp}.json", {
        "schema": 1, "returncode": returncode, "reason": reason or fallback,
        "peak_working_set_bytes": peak, "wall_seconds": time.monotonic() - started,
        "ended_utc": stamp(), "report": report})


def own(config_path: Path, config: dict, out: Path, binary: Path, host: dict,
        attempt: str | None = None, limit: int = CHILD_LIMIT) -> int:
    run_stamp = attempt or stamp()
    write(out / f"owner-start-{run_stamp}.json", {
        "schema": 1, "config": str(config_path), "config_sha256": digest(config_path),
        "binary_sha256": digest(binary), "git": git_state(), "host": host,
        "child_commit_limit_bytes": limit, "floor_bytes": FLOOR, "started_utc": stamp(),
        **({"memory_stop_token": attempt} if attempt else {})})
    environment = os.environ.copy()
    environment.update({name: "1" for name in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    environment["CUDA_VISIBLE_DEVICES"] = ""
    job, process, started, reason, peak = None, None, time.monotonic(), None, 0
    try:
        job = Job(limit)
        with (out / "stdout.log").open("ab") as stdout, (out / "stderr.log").open("ab") as stderr:
            process = subprocess.Popen(
                [str(binary), "train", "--config", str(config_path)], cwd=ROOT, env=environment,
                stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, shell=False,
                creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS | CREATE_SUSPENDED
                | CREATE_NEW_PROCESS_GROUP)
            job.assign(process)
            resume_suspended(process)
            try:
                reason, peak = supervise(process, out, int(config["wall_seconds"]), attempt)
            except Exception as error:
                reason = followed_by(stop_reason(out), f"owner_error: {type(error).__name__}")
                if not settle(process, out, reason):
                    reason = followed_by(reason, "owner_killed_after_grace")
                raise
            process.wait(timeout=60)
    except BaseException as error:
        reason = reason or followed_by(stop_reason(out), f"owner_error: {type(error).__name__}")
        raise
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        if job is not None:
            job.close()
        finish(out, run_stamp, process, reason, final_peak(process, peak), started)
    return 0 if process is not None and process.returncode == 0 else 1


def commit_limit_bytes(mebibytes: int) -> int:
    """Validates `--child-commit-limit-mib` and returns the cap in bytes."""
    low, high = COMMIT_MIB_RANGE
    if not low <= mebibytes <= high:
        raise SystemExit(f"--child-commit-limit-mib must be {low}..{high}, got {mebibytes}")
    return mebibytes * MIB


def launch(config_path: Path, clear_stop: bool, recovery=None, limit: int = CHILD_LIMIT) -> int:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    out = run_directory(config)
    host = memory_status()
    floor = FLOOR + limit
    if recovery is not None:
        recovery = replace(recovery, commit_limit=limit)
        recovery.validate(config)
    if recovery is None and host["available_physical_bytes"] < floor:
        raise SystemExit(f"available {host['available_physical_bytes']} below start floor {floor}")
    out.mkdir(parents=True, exist_ok=True)
    held = lock(out)
    try:
        if recovery is not None:
            from scripts.core_owner_recovery import run
            return run(config_path, config, out, clear_stop, recovery)
        return own(config_path, config, out, prepare(config, out, clear_stop), host, limit=limit)
    finally:
        held.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--clear-stop", action="store_true", help="archive a STOP no owner wrote")
    parser.add_argument("--resume-on-memory", action="store_true", help="retry clean connected memory stops")
    parser.add_argument("--max-memory-restarts", type=int, default=3)
    parser.add_argument("--memory-recovery-wait-seconds", type=int, default=21600)
    parser.add_argument("--child-commit-limit-mib", type=int, default=CHILD_LIMIT // MIB,
                        help="trainer commit cap, 512..4096 MiB (default 512)")
    arguments = parser.parse_args()
    limit = commit_limit_bytes(arguments.child_commit_limit_mib)
    from scripts.core_owner_recovery import Policy
    recovery = (Policy(arguments.max_memory_restarts, arguments.memory_recovery_wait_seconds)
                if arguments.resume_on_memory else None)
    return launch(arguments.config.resolve(strict=True), arguments.clear_stop, recovery, limit)


if __name__ == "__main__":
    raise SystemExit(main())
