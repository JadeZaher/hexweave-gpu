"""Seeded far-lookup proxy corpora `copyfar` and `bind`, byte-corpus layout of honey_copy_corpus.py; see scripts/AGENTS.md section honey_proxy_corpus."""

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

from scripts.honey_copy_corpus import END, LETTERS

NAMES = ("anna ben carl dina eli fay gus hana ivan jade kai lena milo nora omar pia quin rosa sam tara "
         "uma vic wade xena yuri zoe abel bella cyrus dora emil flora gabe hugo iris jonas kira leo maya noel").split()
OBJECTS = ("apple book cup drum egg flute glove hat ink jar kite lamp map net oar pen quilt rope shoe tent "
           "urn vase wheel yarn zipper anchor basket candle dagger engine feather guitar hammer island jacket "
           "kettle ladder mirror needle orange pillow quiver ribbon saddle teapot umbrella violin wallet anvil "
           "bucket compass doll easel fiddle goblet harp lantern mallet nugget pebble").split()
FILLERS = ("the day was long. rain fell all night. a bird sang on the roof. nobody said a word. the road was quiet. "
           "wind moved the trees. it was getting late. the river ran cold. a dog barked once. the light flickered. "
           "snow covered the hill. the bell rang twice.").replace(". ", ".|").rstrip("|").split("|")
COPYFAR_DISTANCE = (48, 200)
BIND_DISTANCE = (40, 250)
LOG_LETTER = math.log2(len(LETTERS))


class Draws:
    """Seeded RNG that charges log2(options) bits for every uniform draw, so a record's bits are -log2 P(record | accepted proposal)."""

    def __init__(self, seed: int):
        self.rng, self.bits = random.Random(seed), 0.0

    def below(self, low: int, high: int) -> int:
        self.bits += math.log2(high - low + 1)
        return self.rng.randint(low, high)

    def letters(self, count: int) -> str:
        self.bits += count * LOG_LETTER
        return "".join(self.rng.choices(LETTERS, k=count))

    def sample(self, pool, count: int) -> list:
        self.bits += sum(math.log2(len(pool) - index) for index in range(count))
        return self.rng.sample(pool, count)

    def pick(self, pool):
        self.bits += math.log2(len(pool))
        return self.rng.choice(pool)


def split_gap(draws: Draws, total: int, slots: int) -> list[int]:
    """Sequential uniform split of `total` filler bytes over `slots`; the last slot takes the rest."""
    parts = []
    for _ in range(slots - 1):
        parts.append(draws.below(0, total - sum(parts)))
    return parts + [total - sum(parts)]


def copyfar_record(draws: Draws) -> dict | None:
    """One `copyfar` record `lead [k:p] ... [k:p]`; the last cell repeats the target key and its payload is the far-determined span. None = rejected proposal."""
    pairs = draws.below(2, 4)
    target = draws.below(0, pairs - 1)
    keys, payloads = [], []
    for _ in range(pairs):
        keys.append(draws.letters(draws.below(4, 6)))
        payloads.append(draws.letters(draws.below(6, 10)))
    if len(set(keys)) < pairs:
        return None
    cells = [f"[{key}:{payload}]" for key, payload in zip(keys, payloads)]
    after = cells[target + 1:]
    distance = draws.below(*COPYFAR_DISTANCE)  # first payload end to query key start, brackets included
    spare = distance - 2 - sum(len(cell) for cell in after)
    if spare < 0:
        return None
    out = draws.letters(draws.below(16, 48))
    for cell in cells[:target]:
        out += cell + draws.letters(draws.below(8, 40))
    out += cells[target]
    for cell, gap in zip(after + [""], split_gap(draws, spare, len(after) + 1)):
        out += draws.letters(gap) + cell
    out += f"[{keys[target]}:"
    start = len(out)
    out += payloads[target] + "]"
    extra = (len(keys[target]) + len(payloads[target])) * LOG_LETTER - math.log2(pairs)
    return {"text": out, "start": start, "end": start + len(payloads[target]), "distance": distance, "extra_bits": extra}


def bind_record(draws: Draws) -> dict | None:
    """One `bind` record: `name has object. ` statements, filler sentences, then `name has ` + the bound object."""
    count = draws.below(3, 5)
    names, objects = draws.sample(NAMES, count), draws.sample(OBJECTS, count)
    target = draws.below(0, count - 1)
    out, object_start = "", 0
    for index, (name, thing) in enumerate(zip(names, objects)):
        out += f"{name} has "
        if index == target:
            object_start = len(out)
        out += f"{thing}. "
    for _ in range(draws.below(0, 12)):
        out += draws.pick(FILLERS) + " "
    out += f"{names[target]} has "
    start = len(out)
    distance = start - object_start
    if not BIND_DISTANCE[0] <= distance <= BIND_DISTANCE[1]:
        return None
    out += objects[target] + "."
    extra = math.log2(len(OBJECTS)) + math.log2(len(NAMES)) - math.log2(count)
    return {"text": out, "start": start, "end": start + len(objects[target]), "distance": distance, "extra_bits": extra}


KINDS = {"copyfar": copyfar_record, "bind": bind_record}


def generate(kind: str, seed: int, target_bytes: int) -> tuple[bytes, list[dict], dict]:
    """Whole END-terminated records up to `target_bytes`; returns bytes, per-record spans (absolute offsets) and statistics."""
    draws, make = Draws(seed), KINDS[kind]
    chunks, infos, size, bits, extra, proposals = [], [], 0, 0.0, 0.0, 0
    while size < target_bytes:
        draws.bits, proposals = 0.0, proposals + 1
        record = make(draws)
        if record is None:
            continue
        line = record["text"].encode("ascii") + END
        infos.append({"record_start": size, "record_end": size + len(line), "start": size + record["start"],
                      "end": size + record["end"], "distance": record["distance"]})
        chunks.append(line)
        size += len(line)
        bits, extra = bits + draws.bits, extra + record["extra_bits"]
    bits += len(infos) * math.log2(len(infos) / proposals)  # -log2 P(record | accepted) = draw bits + log2(acceptance rate)
    far = sum(info["end"] - info["start"] for info in infos)
    width = 16
    histogram = Counter(info["distance"] // width * width for info in infos)
    stats = {"records": len(infos), "bytes": size, "far_determined_bytes": far, "far_determined_fraction": far / size,
             "optimum_bits_per_byte": bits / size, "context_blind_bits_per_byte": (bits + extra) / size,
             "acceptance_rate": len(infos) / proposals, "distance_min": min(i["distance"] for i in infos),
             "distance_max": max(i["distance"] for i in infos), "distance_histogram_width": width,
             "distance_histogram": {str(key): histogram[key] for key in sorted(histogram)}}
    return b"".join(chunks), infos, stats


def build(out: Path, kind: str, train_bytes: int, heldout_bytes: int, probe_records: int = 200) -> dict:
    """Write train.txt, heldout.txt, manifest.json (pinned), proxy.json (statistics) and probe.jsonl (held-out far spans)."""
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already holds a corpus; runs pin its manifest, so use a new directory")
    out.mkdir(parents=True, exist_ok=True)
    files, stats, probe = {}, {}, []
    for name, seed, size in (("train.txt", 1, train_bytes), ("heldout.txt", 2, heldout_bytes)):
        data, infos, stats[name] = generate(kind, seed * 1000003 + len(kind), size)
        (out / name).write_bytes(data)
        files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        if name == "heldout.txt":
            probe = infos[:probe_records]
    manifest = {"schema": 1, "kind": "byte-corpus", "end_byte": END[0], "heldout_every": 0,
                "source": {"generator": "scripts/honey_proxy_corpus.py", "proxy": kind, "train_seed": 1, "heldout_seed": 2},
                "files": files}
    (out / "manifest.json").write_bytes(json.dumps(manifest, indent=1).encode("utf-8"))
    sidecar = {"kind": kind, "letters": len(LETTERS), "files": stats,
               "notes": "optimum = -log2 P(record) of the generator (uniform draws plus rejection correction), over all bytes; "
                        "context-blind adds log2(alphabet) per determined payload/key letter (bind: log2 vocabulary) minus the selection bits"}
    (out / "proxy.json").write_bytes(json.dumps(sidecar, indent=1).encode("utf-8"))
    lines = [json.dumps({"record": index, **info}) for index, info in enumerate(probe)]
    (out / "probe.jsonl").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return {"manifest_sha256": hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest(), "stats": stats}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kind", choices=sorted(KINDS), required=True)
    parser.add_argument("--train-bytes", type=int, default=8_000_000)
    parser.add_argument("--heldout-bytes", type=int, default=400_000)
    arguments = parser.parse_args()
    print(json.dumps(build(arguments.out, arguments.kind, arguments.train_bytes, arguments.heldout_bytes), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


