"""Mined anchors: train-text target offsets whose next byte a 16-byte context alone cannot decide; see src/causal/AGENTS.md §Mined anchors."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "4"

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

try:
    from honey_far_headroom import ambiguity, peak_mb
    from honey_far_pairs import PairJudge, mined_pairs
    from honey_far_text import EOS, TOKEN, story_index
except ImportError:
    from scripts.honey_far_headroom import ambiguity, peak_mb
    from scripts.honey_far_pairs import PairJudge, mined_pairs
    from scripts.honey_far_text import EOS, TOKEN, story_index

ROOT = Path(__file__).resolve().parent.parent
CONTEXT_BYTES = 16
CONVENTION = (
    "offset = index in train.txt of the predicted byte (the trainer's completion_offset); its context is the "
    "preceding context_bytes bytes, none of which is the 0x03 story terminator"
)


def decidable_flags(text, starts, positions, stories, common_count, min_far):
    """Per position: (true word ended at least min_far bytes earlier in its story, same and a content word); case-insensitive."""
    data = text.tobytes()
    common = {w for w, _ in Counter(m.group().lower() for m in TOKEN.finditer(data)).most_common(common_count)}
    judge = PairJudge(data, starts, common)
    loose, strict = np.zeros(len(positions), bool), np.zeros(len(positions), bool)
    for index, (position, story) in enumerate(zip(positions.tolist(), stories.tolist())):
        token, earlier = judge.side(position, story, min_far)
        loose[index] = token is not None and token in earlier
        strict[index] = loose[index] and judge.strict(token)
    return loose, strict


def capped_per_context(group, passing, cap, seed):
    """Indices (into the group-sorted arrays) of at most `cap` passing positions per group, seeded-random."""
    priority = np.random.default_rng(seed).random(len(group))
    order = np.lexsort((priority, group))
    order = order[passing[order]]
    first = np.flatnonzero(np.r_[True, group[order][1:] != group[order][:-1]])
    rank = np.arange(len(order)) - np.repeat(first, np.diff(np.r_[first, len(order)]))
    return order[rank < cap]


def mine_anchors(text, context_bytes=CONTEXT_BYTES, min_depth=64, cap=4, seed=1, common_count=100, any_word=False, min_far=33):
    """Sorted target offsets plus the counts at each filter stage; see the module docstring for the rules."""
    cs, starts = story_index(text)
    stats = ambiguity(text, cs, context_bytes, np.random.default_rng(seed), keep_extra=True)
    counts = {"covered_positions": stats["covered"], "hash_collisions_in_sample": stats.get("hash_collisions_in_sample", 0)}
    extra = stats.pop("_extra", None)
    if extra is None:
        return np.zeros(0, np.int64), {**counts, "emitted": 0}
    pos, gid, nx = extra
    mined = mined_pairs(cs, pos, gid, nx)
    partner = mined["_partners"] > 0
    counts["with_cross_story_partner"] = int(partner.sum())
    stories = cs[pos]
    deep = partner & (pos - starts[stories] >= min_depth)
    counts["past_min_depth"] = int(deep.sum())
    keep = np.flatnonzero(deep)
    flags = decidable_flags(text, starts, pos[keep], stories[keep], common_count, min_far)
    loose = np.zeros(len(pos), bool)
    strict = np.zeros(len(pos), bool)
    loose[keep], strict[keep] = flags
    counts["decidable_any_word"], counts["decidable_content_word"] = int(loose.sum()), int(strict.sum())
    passing = loose if any_word else strict
    chosen = capped_per_context(gid, passing, cap, seed)
    counts["emitted"] = len(chosen)
    counts["contexts_emitted"] = int(len(np.unique(gid[chosen])))
    return np.sort(pos[chosen]), counts


def write_index(corpus, args):
    """Mine `corpus`/train.txt and write the index and its sidecar next to it; returns the sidecar dict."""
    raw = (corpus / "train.txt").read_bytes()
    text = np.frombuffer(raw, np.uint8)
    started = time.time()
    offsets, counts = mine_anchors(text, args.context_bytes, args.min_depth, args.cap, args.seed, args.common_count, args.any_word, args.min_far)
    name = f"mined-anchors-n{args.context_bytes}"
    offsets.astype("<u8").tofile(corpus / f"{name}.bin")
    sidecar = {
        "schema": 1, "kind": "mined-anchors", "file": f"{name}.bin", "count": len(offsets), "dtype": "u64-le-sorted",
        "context_bytes": args.context_bytes, "min_depth": args.min_depth, "min_far": args.min_far, "per_context_cap": args.cap, "seed": args.seed,
        "variant": "any_word" if args.any_word else "content_word", "common_tokens_excluded": args.common_count,
        "train_sha256": hashlib.sha256(raw).hexdigest(), "train_bytes": len(raw), "stories": int((text == EOS).sum()),
        "convention": CONVENTION, "counts": counts, "seconds": round(time.time() - started), "peak_mb": peak_mb(),
    }
    (corpus / f"{name}.json").write_text(json.dumps(sidecar, indent=1))
    return sidecar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="corpus directory; only train.txt is read")
    parser.add_argument("--context-bytes", type=int, default=CONTEXT_BYTES)
    parser.add_argument("--min-depth", type=int, default=64)
    parser.add_argument("--min-far", type=int, default=33, help="the continuation word must end this many bytes before the target")
    parser.add_argument("--cap", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--common-count", type=int, default=100)
    parser.add_argument("--any-word", action="store_true", help="emit the looser any-word variant")
    args = parser.parse_args()
    print(json.dumps(write_index(args.corpus, args), indent=1))


if __name__ == "__main__":
    main()
