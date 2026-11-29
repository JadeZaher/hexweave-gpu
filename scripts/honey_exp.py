"""Worktree experiments for HONEY: create a worktree, build its binary under a lock, tabulate runs.

Usage (from the repository root):
  python -B scripts/honey_exp.py new <name> [--base <ref>]   worktree ../hexweave-gpu-wt/<name>, branch exp/<name>
  python -B scripts/honey_exp.py build <name> [--test]       release build; copy to work/bins/<name>-<sha>.exe
  python -B scripts/honey_exp.py board [--anchors 16384,32768,49152]
  python -B scripts/honey_exp.py remove <name>               remove the worktree (the branch is kept)
See docs/HONEY-GROUPS.md section 17.5.
"""
import argparse, ctypes, hashlib, json, os, pathlib, shutil, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
TREES = ROOT.parent / "hexweave-gpu-wt"
BINS = ROOT / "work" / "bins"
LOCK = ROOT / "work" / "build.lock"
MIN_FREE_GB = 6.0


TEMPLATE = """# Experiment: {name}

Fill every heading before code is written (docs/HONEY-GROUPS.md 18.4).

## Question
## Reference arm (same bench line: 98,304 anchors)
## Ledger rows this responds to (F-ids from 16.5), or "new idea"
## What this changes that those rows said could change the outcome
## Arms
## Signals to read first
## Pre-registered failure hypothesis
## Tuning arms if it fails
## Result (written when the experiment ends, before merge or parking)
"""


class MemoryStatus(ctypes.Structure):
    """Win32 MEMORYSTATUSEX."""
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (name, ctypes.c_ulonglong) for name in
        ("total", "available", "total_page", "available_page", "total_virtual",
         "available_virtual", "extended")]


def free_gb():
    """Physical memory the system can hand out now, in GiB."""
    status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.available / 2**30


def run(command, cwd):
    """Runs a command, echoing it; raises on failure."""
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def new(name, base):
    """Creates the worktree and its branch from `base`."""
    tree = TREES / name
    if tree.exists():
        raise SystemExit(f"{tree} already exists")
    TREES.mkdir(exist_ok=True)
    run(["git", "worktree", "add", "-b", f"exp/{name}", str(tree), base], ROOT)
    (tree / "EXPERIMENT.md").write_text(TEMPLATE.format(name=name), encoding="utf-8")
    print(f"worktree {tree} on branch exp/{name}; build with: honey_exp.py build {name}")


def hold_lock(name):
    """One build at a time across worktrees; waits for the lock and for free memory."""
    while True:
        try:
            handle = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(handle, f"{name} pid {os.getpid()} {time.strftime('%H:%M:%S')}".encode())
            os.close(handle)
            break
        except FileExistsError:
            print(f"waiting for build lock ({LOCK.read_text(errors='replace')})", flush=True)
            time.sleep(30)
    while free_gb() < MIN_FREE_GB:
        print(f"waiting for memory: {free_gb():.1f} GiB free, need {MIN_FREE_GB}", flush=True)
        time.sleep(60)


def build(name, test):
    """Builds (and optionally tests) the worktree, then copies its binary under a content hash."""
    tree = ROOT if name == "main" else TREES / name
    if not tree.is_dir():
        raise SystemExit(f"no worktree {tree}")
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    hold_lock(name)
    try:
        if test:
            run(["cargo", "test", "--release", "--features", "tiles19"], tree)
            run(["cargo", "test", "--release"], tree)
        run(["cargo", "build", "--release", "--features", "tiles19"], tree)
    finally:
        LOCK.unlink(missing_ok=True)
    built = tree / "work" / "target" / "release" / "hexweave.exe"
    digest = hashlib.sha256(built.read_bytes()).hexdigest()[:12]
    BINS.mkdir(parents=True, exist_ok=True)
    target = BINS / f"{name}-{digest}.exe"
    shutil.copy2(built, target)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=tree,
                            capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=tree,
                                capture_output=True, text=True).stdout.strip())
    receipt = {"name": name, "binary": str(target.relative_to(ROOT)).replace("\\", "/"),
               "sha256_prefix": digest, "commit": commit, "dirty": dirty, "tested": test,
               "built": time.strftime("%Y-%m-%dT%H:%M:%S")}
    target.with_suffix(".json").write_text(json.dumps(receipt, indent=1), encoding="utf-8")
    print(json.dumps(receipt, indent=1))
    print(f'queue arm entry: {{"name": "<run>", "binary": "{receipt["binary"]}"}}')


def find(value, key):
    """First value stored under `key` anywhere in a nested JSON value."""
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for inner in value.values():
            found = find(inner, key)
            if found is not None:
                return found
    return None


def board(anchors, since):
    """One row per run: held-out bits per byte at the chosen anchors, speed, and what binary ran."""
    rows = []
    for log in sorted((ROOT / "work" / "core-runs").glob("*/log.jsonl")):
        if since and since not in log.parent.name:
            continue
        scores, last = {}, None
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            evaluation = entry.get("eval")
            if evaluation and evaluation.get("dev_bits_per_byte") is not None:
                full = not evaluation.get("partial")
                scores[entry.get("anchors")] = (evaluation["dev_bits_per_byte"], full)
            if entry.get("phase_seconds"):
                last = entry
        start = next(iter(sorted(log.parent.glob("owner-start-*.json"))), None)
        binary = (json.loads(start.read_text())["binary_sha256"][:8] if start else "?")
        cells = []
        for anchor in anchors:
            score = scores.get(anchor)
            cells.append("-" if score is None else f"{score[0]:.3f}{'' if score[1] else '*'}")
        state = "done" if (log.parent / "report.json").exists() else (
            "live" if (log.parent / "OWNER.lock").exists() else "dead")
        rows.append((log.parent.name, state, last["anchors"] if last else 0,
                     f"{find(last, 'anchors_per_training_second') or 0:.1f}" if last else "-",
                     binary, cells))
    width = max((len(row[0]) for row in rows), default=10)
    print(f"{'run':<{width}}  state  anchors  anc/s  binary    " + "  ".join(f"{a:>7}" for a in anchors))
    for name, state, reached, speed, binary, cells in rows:
        print(f"{name:<{width}}  {state:<5}  {reached:>7}  {speed:>5}  {binary}  "
              + "  ".join(f"{cell:>7}" for cell in cells))
    print("* evaluation was cut short (partial); not comparable")


def main():
    """Parses the sub-command and runs it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("new")
    create.add_argument("name")
    create.add_argument("--base", default="HEAD")
    make = commands.add_parser("build")
    make.add_argument("name")
    make.add_argument("--test", action="store_true")
    table = commands.add_parser("board")
    table.add_argument("--anchors", default="16384,32768,49152")
    table.add_argument("--since", default="")
    drop = commands.add_parser("remove")
    drop.add_argument("name")
    arguments = parser.parse_args()
    if arguments.command == "new":
        new(arguments.name, arguments.base)
    elif arguments.command == "build":
        build(arguments.name, arguments.test)
    elif arguments.command == "board":
        board([int(anchor) for anchor in arguments.anchors.split(",")], arguments.since)
    else:
        run(["git", "worktree", "remove", str(TREES / arguments.name)], ROOT)


if __name__ == "__main__":
    sys.exit(main())
