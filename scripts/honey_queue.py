"""Runs queued core-run configs through scripts.core_owner, a bounded number at a time."""
import ctypes, json, os, pathlib, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent


class MemoryStatus(ctypes.Structure):
    """Win32 MEMORYSTATUSEX."""
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (name, ctypes.c_ulonglong) for name in
        ("total", "available", "total_page", "available_page", "total_virtual",
         "available_virtual", "extended")]


def available_gb():
    """Physical memory the system can hand out now, in GiB."""
    status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.available / 2**30


def note(text):
    """Appends one timestamped line to the queue log."""
    with open(HERE / "queue.log", "a", encoding="utf-8") as log:
        log.write(time.strftime("%Y-%m-%dT%H:%M:%S ") + text + "\n")


def settings():
    """Re-reads queue.json so the operator can change it while the queue runs."""
    config = json.loads((HERE / "queue.json").read_text(encoding="utf-8"))
    commit_mibs(config)
    return config


def launch(arm, binary=None, commit_mib=None):
    """Starts one owner for `arm`, pinning `binary` (a worktree build) when given."""
    environment = dict(os.environ)
    if binary:
        environment["HEXWEAVE_BINARY"] = str((ROOT / binary).resolve())
    return subprocess.Popen(
        [sys.executable, "-B", "-m", "scripts.core_owner", "--config", f"work/core-runs/{arm}.json",
         *(["--child-commit-limit-mib", str(commit_mib)] if commit_mib else [])],
        cwd=ROOT, env=environment,
        stdout=open(HERE / f"{arm}.out", "w"), stderr=open(HERE / f"{arm}.err", "w"))


def entries(config):
    """Arms as {name: binary or None}; an arm is a name or {"name": ..., "binary": ...}."""
    return {(arm["name"] if isinstance(arm, dict) else arm):
            (arm.get("binary") if isinstance(arm, dict) else None) for arm in config["arms"]}


def commit_mibs(config):
    """Per-arm owner commit cap in MiB from an optional `"commit_mib"` key."""
    caps = {}
    for arm in config["arms"]:
        if isinstance(arm, dict) and "commit_mib" in arm:
            value = arm["commit_mib"]
            if type(value) is not int or not 512 <= value <= 4096:
                raise ValueError(f"arm {arm.get('name')!r}: commit_mib must be an int in 512..4096, got {value!r}")
            caps[arm["name"]] = value
    return caps


def memory_reason(config, candidate_mib, running_mibs, available):
    """Why free memory blocks a launch, or None; raised-cap arms reserve their full cap (default-cap queues unchanged)."""
    floor = config["min_available_gb"]
    reserve = sum(mib for mib in running_mibs if mib > 512) / 1024
    if candidate_mib == 512 and not reserve:
        return f"available memory below {floor} GiB" if available < floor else None
    need = max(floor, 0.25 + candidate_mib / 1024 + reserve)
    if available < need:
        return f"raised-cap arms need {need:.2f} GiB, available {available:.2f}"
    return None


RETRIES, QUICK_SECONDS, RETRY_WAIT = 3, 120, 120


def failed(text):
    """Records a failure in the log and in FAILED, which the monitor and operator read."""
    note(text)
    with open(HERE / "FAILED", "a", encoding="utf-8") as flag:
        flag.write(time.strftime("%Y-%m-%dT%H:%M:%S ") + text + "\n")


def main():
    """Fills free slots while memory allows; retries launch failures, halts if they persist."""
    note("queue started")
    done, running, blocked, attempts, not_before = set(), {}, None, {}, 0.0
    while True:
        config = settings()
        for arm, (process, started) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            running.pop(arm)
            ran = (ROOT / "work" / "core-runs" / arm / "log.jsonl").exists()
            if code == 0:
                note(f"done {arm} rc=0"), done.add(arm)
            elif ran or time.time() - started > QUICK_SECONDS:
                failed(f"FAILED {arm} rc={code} after it started training; moving on"), done.add(arm)
            else:
                attempts[arm] = attempts.get(arm, 0) + 1
                if attempts[arm] >= RETRIES:
                    return failed(f"HALT: {arm} failed to launch {RETRIES} times (rc={code}); "
                                  "remaining arms not started")
                not_before = time.time() + RETRY_WAIT
                note(f"launch failed {arm} rc={code}; retry {attempts[arm]} of {RETRIES - 1} "
                     f"in {RETRY_WAIT} s")
        arms, caps = entries(config), commit_mibs(config)
        waiting = [arm for arm in arms if arm not in done and arm not in running]
        if not waiting and not running:
            return note("queue finished")
        stop = (HERE / "STOP").exists()
        if stop and not running:
            return note("STOP seen; exiting")
        lock = config.get("wait_for_lock")
        reason = ("STOP" if stop else "earlier run holds the GPU" if lock and (ROOT / lock).exists()
                  else "slots full" if len(running) >= config["parallel"]
                  else "backing off after a launch failure" if time.time() < not_before
                  else memory_reason(config, caps.get(waiting[0], 512) if waiting else 512,
                                     [caps.get(arm, 512) for arm in running], available_gb()))
        if waiting and reason is None:
            running[waiting[0]] = (launch(waiting[0], arms[waiting[0]], caps.get(waiting[0])), time.time())
            note(f"launch {waiting[0]} (available {available_gb():.1f} GiB, binary {arms[waiting[0]] or 'main'})")
        elif reason != blocked:
            note(f"waiting: {reason}")
        blocked = reason
        time.sleep(config["poll_seconds"])


if __name__ == "__main__":
    main()
