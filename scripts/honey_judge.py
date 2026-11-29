"""Blind judge plumbing for the rubric: export shuffled samples with opaque ids, import 0-3 ratings.

The judge instruction is docs/rubric-judge.md. Sources never appear in the exported file; they are
kept in a key file beside it (`<out>.key.json`). See docs/HONEY-GROUPS.md section 18.5.
"""
import json, pathlib, random

SCALES = ("grammar", "meaning", "follows")
SEED = 20261129


def key_path(path):
    """The key file written beside an export."""
    return path.with_suffix(".key.json")


def export(groups, path, seed=SEED):
    """Writes `{id, register, prompt, continuation}` lines, shuffled, and the id-to-source key.

    `groups` maps a source name to samples `{register, prompt, text}`; returns the counts per source.
    """
    generator = random.Random(seed)
    records = [(source, sample) for source, samples in groups.items() for sample in samples]
    generator.shuffle(records)
    used, lines, key = set(), [], {}
    for source, sample in records:
        opaque = f"{generator.getrandbits(40):010x}"
        while opaque in used:
            opaque = f"{generator.getrandbits(40):010x}"
        used.add(opaque)
        key[opaque] = source
        lines.append(json.dumps({"id": opaque, "register": sample["register"], "prompt": sample["prompt"],
                                 "continuation": sample["text"]}))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    key_path(path).write_text(json.dumps(key, indent=1), encoding="utf-8")
    return {source: len(samples) for source, samples in groups.items()}


def import_ratings(ratings, key):
    """Per-source means of the three scales (and n) from rating lines `{id, grammar, meaning, follows}`."""
    sources = json.loads(key.read_text(encoding="utf-8"))
    sums, seen = {}, set()
    for number, line in enumerate(ratings.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rating = json.loads(line)
        if rating["id"] not in sources or rating["id"] in seen:
            raise ValueError(f"line {number}: unknown or repeated id {rating['id']!r}")
        if any(rating.get(scale) not in (0, 1, 2, 3) for scale in SCALES):
            raise ValueError(f"line {number}: every scale must be an integer 0-3")
        seen.add(rating["id"])
        total = sums.setdefault(sources[rating["id"]], {"n": 0, **{scale: 0 for scale in SCALES}})
        total["n"] += 1
        for scale in SCALES:
            total[scale] += rating[scale]
    return {source: {"n": total["n"], **{scale: total[scale] / total["n"] for scale in SCALES}}
            for source, total in sums.items()}
