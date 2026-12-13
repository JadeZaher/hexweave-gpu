"""Planted far-lookup corpus: `#K<filler>=V`, V = sigma(K) a fixed permutation, at gaps d in a pinned set; see scripts/AGENTS.md section honey_planted_corpus.

The cue byte K is the only byte that informs V: filler is i.i.d. uniform over a disjoint alphabet, so the
optimum is exact: -log2 P(record) = log2|gaps| + 4 (K) + 4 (d - 1) (filler); `#`, `=`, V and END cost 0.
Gap d = bytes after K up to V's start (filler plus `=`), the convention of honey_cue_gap `gap_bytes`.
`--unpaired` draws V uniformly instead, keeping every byte count (V then costs 4 bits): the matched control.
Writes train.txt, heldout.txt (a synthetic dev split from its own seed), manifest.json, planted.json,
probe.jsonl (mirrored twins from seed 3) and preamble.txt (seed 4 records, fills the probe window).
"""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

END = bytes([3])  # the story terminator the trainer scans for (core_corpus.rs END)
CUES = "ABCDEFGHIJKLMNOP"
FILLER = "abcdefghijklmnop"
SIGMA_SEED = 20261213
DEFAULT_GAPS = (8, 32, 48, 128, 512)
SIZE_CAP = 30_000_000
LOG_CUE, LOG_FILLER = math.log2(len(CUES)), math.log2(len(FILLER))


def sigma() -> dict[str, str]:
    """The pinned cue -> answer permutation (seeded shuffle of CUES, the same for every corpus)."""
    answers = list(CUES)
    random.Random(SIGMA_SEED).shuffle(answers)
    return dict(zip(CUES, answers))


def record(rng: random.Random, gap: int, unpaired: bool, cue: str | None = None, filler: str | None = None) -> str:
    """One record without END: `#`, cue, gap - 1 filler letters, `=`, answer."""
    cue = cue or rng.choice(CUES)
    filler = filler if filler is not None else "".join(rng.choices(FILLER, k=gap - 1))
    answer = rng.choice(CUES) if unpaired else sigma()[cue]
    return f"#{cue}{filler}={answer}"


def record_bits(gap: int, gaps: int, unpaired: bool) -> float:
    """-log2 P(record) under the generator: gap choice, cue, filler, and (unpaired only) the answer."""
    return math.log2(gaps) + LOG_CUE + (gap - 1) * LOG_FILLER + (LOG_CUE if unpaired else 0.0)


def generate(seed: int, target_bytes: int, gaps: tuple[int, ...], unpaired: bool) -> tuple[bytes, dict]:
    """Whole END-terminated records up to `target_bytes`, gap uniform over `gaps`; bytes plus exact statistics."""
    rng, chunks, size, bits, counts = random.Random(seed), [], 0, 0.0, {gap: 0 for gap in gaps}
    while size < target_bytes:
        gap = rng.choice(gaps)
        line = record(rng, gap, unpaired).encode("ascii") + END
        chunks.append(line)
        size, counts[gap] = size + len(line), counts[gap] + 1
        bits += record_bits(gap, len(gaps), unpaired)
    records = sum(counts.values())
    blind = bits + (0.0 if unpaired else records * LOG_CUE)  # a cue-blind model pays 4 bits for each V
    return b"".join(chunks), {"records": records, "bytes": size, "records_per_gap": {str(g): c for g, c in counts.items()},
                              "decision_fraction": records / size, "optimum_bits_per_byte": bits / size,
                              "context_blind_bits_per_byte": blind / size}


def twin_items(gaps: tuple[int, ...], pairs: int, seed: int = 3) -> list[dict]:
    """Mirrored twins per gap: one context except the cue byte, continuations swapped (honey_cue_gap item schema)."""
    rng, table, items = random.Random(seed), sigma(), []
    for gap in gaps:
        for index in range(pairs):
            first, second = rng.sample(CUES, 2)
            filler = "".join(rng.choices(FILLER, k=gap - 1))
            stem = f"planted_{gap:03d}_{index:03d}"
            for side, (cue, other) in enumerate(((first, second), (second, first))):
                context = record(rng, gap, False, cue, filler)[:-1]
                items.append({"id": f"{stem}{'ab'[side]}", "family": f"planted_{gap:03d}", "register": "planted",
                              "context": context, "good": table[cue], "bad": table[other],
                              "mirror": f"{stem}{'ab'[1 - side]}", "cue": cue, "gap_bytes": len(context) - 2})
    return items


def write_file(out: Path, name: str, data: bytes) -> dict:
    """Write one file; its size and sha256."""
    (out / name).write_bytes(data)
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def build(out: Path, gaps: tuple[int, ...], train_bytes: int, dev_bytes: int, unpaired: bool,
          pairs: int = 60, seed: int = 1) -> dict:
    """Write the corpus under `out` (a new planted-* directory); returns the pinned manifest hash and statistics."""
    if not out.name.startswith("planted-"):
        raise SystemExit("planted corpora live in work/corpora/planted-*")
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already holds a corpus; runs pin its manifest, so use a new directory")
    if train_bytes + dev_bytes > SIZE_CAP or min(gaps) < 2:
        raise SystemExit(f"refused: corpus above {SIZE_CAP:,} bytes or a gap below 2")
    out.mkdir(parents=True, exist_ok=True)
    files, stats = {}, {}
    for name, split_seed, size in (("train.txt", seed, train_bytes), ("heldout.txt", seed + 1000, dev_bytes)):
        data, stats[name] = generate(split_seed, size, gaps, unpaired)
        files[name] = write_file(out, name, data)
    preamble, _ = generate(4, 4096, gaps, False)
    write_file(out, "preamble.txt", preamble[-4000:][preamble[-4000:].index(END) + 1:])
    lines = "".join(json.dumps(item) + "\n" for item in twin_items(gaps, pairs))
    write_file(out, "probe.jsonl", lines.encode("utf-8"))
    manifest = {"schema": 1, "kind": "byte-corpus", "end_byte": END[0], "heldout_every": 0,
                "source": {"generator": "scripts/honey_planted_corpus.py", "gaps": list(gaps), "unpaired": unpaired,
                           "train_seed": seed, "dev_seed": seed + 1000, "probe_seed": 3, "sigma_seed": SIGMA_SEED},
                "files": files}
    (out / "manifest.json").write_bytes(json.dumps(manifest, indent=1).encode("utf-8"))
    sidecar = {"gaps": list(gaps), "unpaired": unpaired, "sigma": sigma(), "files": stats,
               "probe": {"pairs_per_gap": pairs, "chance_margin_bits": 0.0,
                         "optimum_margin_bits": None if unpaired else "unbounded (V is deterministic given K)"}}
    (out / "planted.json").write_text(json.dumps(sidecar, indent=1), encoding="utf-8")
    return {"manifest_sha256": hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest(), "stats": stats}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gaps", default=",".join(map(str, DEFAULT_GAPS)), help="comma-separated gap set")
    parser.add_argument("--train-bytes", type=int, default=4_000_000)
    parser.add_argument("--dev-bytes", type=int, default=200_000)
    parser.add_argument("--pairs", type=int, default=60, help="mirrored twin pairs per gap in probe.jsonl")
    parser.add_argument("--unpaired", action="store_true", help="answer independent of the cue (matched control)")
    parser.add_argument("--seed", type=int, default=1)
    arguments = parser.parse_args()
    gaps = tuple(sorted({int(gap) for gap in arguments.gaps.split(",")}))
    result = build(arguments.out, gaps, arguments.train_bytes, arguments.dev_bytes, arguments.unpaired,
                   arguments.pairs, arguments.seed)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
