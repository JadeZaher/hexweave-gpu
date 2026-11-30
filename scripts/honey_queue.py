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
    return json.loads((HERE / "queue.json").read_text(encoding="utf-8"))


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
    return {arm["name"]: arm["commit_mib"] for arm in config["arms"]
            if isinstance(arm, dict) and arm.get("commit_mib")}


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
        arms = entries(config)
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
                  else f"available memory below {config['min_available_gb']} GiB"
                  if available_gb() < config["min_available_gb"] else None)
        if waiting and reason is None:
            running[waiting[0]] = (launch(waiting[0], arms[waiting[0]], commit_mibs(config).get(waiting[0])), time.time())
            note(f"launch {waiting[0]} (available {available_gb():.1f} GiB, binary {arms[waiting[0]] or 'main'})")
        elif reason != blocked:
            note(f"waiting: {reason}")
        blocked = reason
        time.sleep(config["poll_seconds"])


main()
