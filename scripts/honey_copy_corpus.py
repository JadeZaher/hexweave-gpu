"""Seeded synthetic copy corpus: records `<n random a-z letters>|<the same letters><END byte 3>`, in the byte-corpus layout of prepare_corpus.py."""

import argparse
import hashlib
import json
import random
from pathlib import Path

END = bytes([3])  # the story terminator the trainer scans for (core_corpus.rs END)
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def records(seed: int, target_bytes: int, low: int, high: int) -> bytes:
    """Whole records until `target_bytes` is reached; string length is uniform in low..high (fixed when equal)."""
    rng = random.Random(seed)
    out, size = [], 0
    while size < target_bytes:
        text = "".join(rng.choices(LETTERS, k=rng.randint(low, high)))
        line = f"{text}|{text}".encode("ascii") + END
        out.append(line)
        size += len(line)
    return b"".join(out)


def build(out: Path, low: int, high: int, train_bytes: int, heldout_bytes: int) -> dict:
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already holds a corpus; runs pin its manifest, so use a new directory")
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, seed, size in (("train.txt", 1, train_bytes), ("heldout.txt", 2, heldout_bytes)):
        data = records(seed * 1000003 + low * 101 + high, size, low, high)
        (out / name).write_bytes(data)
        files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    manifest = {
        "schema": 1, "kind": "byte-corpus", "end_byte": END[0], "heldout_every": 0,
        "source": {"generator": "scripts/honey_copy_corpus.py", "length_low": low, "length_high": high,
                   "train_seed": 1, "heldout_seed": 2},
        "files": files,
    }
    (out / "manifest.json").write_bytes(json.dumps(manifest, indent=1).encode("utf-8"))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--low", type=int, default=24)
    parser.add_argument("--high", type=int, default=24)
    parser.add_argument("--train-bytes", type=int, default=20_000_000)
    parser.add_argument("--heldout-bytes", type=int, default=1_000_000)
    arguments = parser.parse_args()
    manifest = build(arguments.out, arguments.low, arguments.high, arguments.train_bytes, arguments.heldout_bytes)
    print(json.dumps(manifest["files"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
