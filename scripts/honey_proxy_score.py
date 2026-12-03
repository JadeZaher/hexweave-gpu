"""Far-lookup probe: accuracy of a checkpoint on the answer span of fresh `copyfar` / `bind` proxy records.

Usage (from the repository root):
  python -B scripts/honey_proxy_score.py <run-name-or-config.json> --kind copyfar|bind --checkpoint aNNNNNNNNNNNN
      --score-binary <exe> [--items 200] [--out work/probes/<name>.json]
      (a run whose config has `connected.farsignal.pointer_n` also gets the match-pointer split, from its config)
Design notes: scripts/AGENTS.md section honey_proxy_score.
"""
import argparse, collections, json, pathlib, random, re, shutil, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import honey_rubric  # noqa: E402
from scripts import honey_proxy_corpus as proxy  # noqa: E402

PROBE_SEED = 3                   # train is seed 1, held-out seed 2; never reuse either
BUCKET = 32
PREAMBLE_BYTES = 20_000          # enough in-register text to fill any window up to the 16383-byte ceiling
DISTRACTOR_SALT = 0x5EED
FAR_FROM = 33                    # nearest pointer distance (connected_deep_far.rs FAR_FROM)
MAX_CHAIN = 256                  # candidates one lookup walks (connected_farsignal_match.rs MAX_CHAIN)
POINTER_CLASSES = ("pointer-correct", "pointer-wrong", "uncovered")


def stream_records(kind, seed, count, preamble_bytes):
    """(first `count` record dicts {text, start, end, distance}, preamble bytes of the records after them)."""
    if seed in (1, 2):
        raise ValueError("seeds 1 and 2 are the train and held-out streams")
    data, infos, _ = proxy.generate(kind, seed * 1000003 + len(kind), count * 700 + preamble_bytes)
    size = len(proxy.END)
    records = [{"text": data[i["record_start"]:i["record_end"] - size].decode("ascii"), "distance": i["distance"],
                "start": i["start"] - i["record_start"], "end": i["end"] - i["record_start"]} for i in infos]
    if len(records) <= count:
        raise ValueError("stream too short for the requested items")
    tail = data[infos[count]["record_start"]:][:preamble_bytes]
    return records[:count], tail[:tail.rindex(proxy.END) + len(proxy.END)]


def bound_objects(text):
    """The `name has object.` statements of a bind record before its query, as {name: object}."""
    return {name: thing for name, thing in (part.split(" has ") for part in text.split(". ")[:-1] if " has " in part)
            if name in proxy.NAMES and thing in proxy.OBJECTS}


def copyfar_distractor(context, truth, rng):
    """Another cell's payload of the true length, each occurring once in context (`copyfar-in-record`), else a fresh
    random payload absent from the context (`copyfar-fresh`)."""
    cells = re.findall(r"\[([a-z]+):([a-z]+)\]", context)
    others = [payload for _, payload in cells if len(payload) == len(truth) and payload != truth and context.count(payload) == 1]
    if others:
        return rng.choice(others), "copyfar-in-record"
    while True:
        bad = "".join(rng.choices(proxy.LETTERS, k=len(truth)))
        if bad != truth and bad not in context:
            return bad, "copyfar-fresh"


def bind_distractor(context, truth, rng):
    """The object bound to another name when one has the true length and occurs once in context (`bind-in-record`),
    else an unused vocabulary object of that length (`bind-vocab`); None when neither exists."""
    bound = bound_objects(context).values()
    others = [thing for thing in bound if len(thing) == len(truth) and thing != truth and context.count(thing) == 1]
    if others:
        return rng.choice(others), "bind-in-record"
    unused = [thing for thing in proxy.OBJECTS if len(thing) == len(truth) and thing not in bound and thing not in context]
    return (rng.choice(unused), "bind-vocab") if unused else None


DISTRACTORS = {"copyfar": copyfar_distractor, "bind": bind_distractor}
HEADLINE = {"copyfar": "copyfar-in-record", "bind": "bind-in-record"}


def build_items(kind, count, seed=PROBE_SEED):
    """(scorer items, preamble bytes, skipped records) for `count` fresh probe records of `kind`. A record is skipped
    when its answer does not occur exactly once in the context or no distractor exists. `distance` is the gap from
    the answer's source in the context to the query; `nearer` is True when the answer is the later occurrence."""
    rng, items, skipped = random.Random(seed * 1000003 + DISTRACTOR_SALT), [], 0
    records, preamble = stream_records(kind, seed, count, PREAMBLE_BYTES)
    for index, record in enumerate(records):
        context, truth = record["text"][:record["start"]], record["text"][record["start"]:record["end"]]
        made = DISTRACTORS[kind](context, truth, rng) if context.count(truth) == 1 else None
        if not made:
            skipped += 1
            continue
        bad, family = made
        items.append({"id": f"{kind}-{seed}-{index}", "family": family, "register": kind, "context": context,
                      "good": truth, "bad": bad, "distance": len(context) - context.index(truth),
                      "nearer": context.index(truth) > context.index(bad) if bad in context else None})
    return items, preamble, skipped


def pointer_settings(run):
    """(n, reach, shift, window) of the run's config, or None when it has no match pointers: `connected.farsignal`
    (`pointer_n`, `pointer_reach`) plus `connected.deep_source` (final/previous rows hold the byte after the match:
    shift 1; oracle/final_next: 0), as farsignal::shift in the trainer."""
    config = json.loads((honey_rubric.DATA / "work/core-runs" / f"{run}.json").read_text(encoding="utf-8"))
    connected = config.get("connected") or {}
    farsignal = connected.get("farsignal") or {}
    if not farsignal.get("pointer_n"):
        return None
    shift = 0 if connected.get("deep_source") in ("oracle", "final_next") else 1
    return farsignal["pointer_n"], farsignal.get("pointer_reach", 512), shift, config["data"]["window"]


def match_pointer(stream, n, reach, shift):
    """(reason, distance, source end s) of the trainer's matcher (connected_farsignal_match.rs `lookup`) for the
    reader at the last byte of `stream`: walk the earlier occurrences of the n bytes ending there, newest first, at
    most MAX_CHAIN; each pointed position p = s + shift has distance t - p; beyond `reach` stops with
    `beyond_reach`, under FAR_FROM is skipped (`near`), else `covered`. `none` when nothing was seen."""
    reader = len(stream) - 1
    if n <= 0 or reader + 1 < n:
        return "none", None, None
    gram, end, near = stream[reader + 1 - n:], reader, False
    for _ in range(MAX_CHAIN):
        last = stream.rfind(gram, 0, end)
        if last < 0:
            break
        last += n - 1
        distance = reader - (last + shift)
        if distance > reach:
            return "beyond_reach", distance, last
        if distance >= FAR_FROM:
            return "covered", distance, last
        near, end = True, last
    return ("near" if near else "none"), None, None


def pointer_class(stream, good, pointer):
    """`pointer-correct`, `pointer-wrong` or `uncovered` for the answer's first byte: `stream` is everything the
    binary's window ends with (preamble + context, cut to the config window), `pointer` = (n, reach, shift)."""
    n, reach, shift = pointer[:3]
    reason, _, last = match_pointer(stream.encode("ascii"), n, reach, shift)
    if reason != "covered":
        return "uncovered"
    return "pointer-correct" if stream.encode("ascii")[last + 1:last + 1 + len(good)] == good.encode("ascii") else "pointer-wrong"


def binary_stream(preamble, context, window):
    """The text the score binary's window ends with: the newest `window` bytes of preamble + context
    (connected_completion_score.rs `opening`)."""
    return (preamble.decode("ascii") + context)[-window:]


def pointer_rows(rows, items):
    """Per pointer class (when items carry one) the `family_row` of the scored `rows`."""
    by_id = {item["id"]: item for item in items}
    if not items or "pointer" not in items[0]:
        return None
    return {name: family_row([r for r in rows if by_id[r["id"]]["pointer"] == name],
                             [i for i in items if i["pointer"] == name]) for name in POINTER_CLASSES}


def family_row(rows, items):
    """{n, correct, accuracy, mean bits, truth_nearer_rate} of scored `rows` whose source `items` share a family."""
    n, nearer = len(rows), [item["nearer"] for item in items if item["nearer"] is not None]
    correct = sum(row["correct"] for row in rows)
    return {"n": n, "correct": correct, "accuracy": correct / n if n else None,
            "mean_bits_good": sum(r["bits_good"] for r in rows) / n if n else None,
            "mean_bits_bad": sum(r["bits_bad"] for r in rows) / n if n else None,
            "truth_nearer_rate": sum(nearer) / len(nearer) if nearer else None}


def summarize(report, items, kind, skipped):
    """Headline (in-record family) accuracy and distance buckets, per-family rows and `accuracy_all` from a `score-v1` report."""
    by_id = {item["id"]: item for item in items}
    families = {name: ([r for r in report["items"] if r["family"] == name], [i for i in items if i["family"] == name])
                for name in sorted({i["family"] for i in items})}
    table = {name: family_row(*pair) for name, pair in families.items()}
    split = {name: pointer_rows(*pair) for name, pair in families.items()}
    headline = HEADLINE[kind]
    buckets = collections.defaultdict(lambda: [0, 0])
    for row in families.get(headline, ([], []))[0]:
        cell = buckets[by_id[row["id"]]["distance"] // BUCKET * BUCKET]
        cell[0], cell[1] = cell[0] + 1, cell[1] + int(row["correct"])
    overall = report["overall"]
    return {"headline_family": headline, "items": overall["n"], "skipped": skipped,
            "accuracy": table.get(headline, {}).get("accuracy"), "accuracy_all": overall["correct"] / overall["n"],
            "by_family": table,
            "headline_by_pointer": split.get(headline), "by_family_pointer": split if any(split.values()) else None,
            "by_distance": {f"{low}-{low + BUCKET - 1}": {"n": n, "accuracy": hit / n} for low, (n, hit) in sorted(buckets.items())}}


def run_probe(run, kind, checkpoint, binary, count, out):
    """Writes the preamble, scores the items through `honey_rubric.run_score`, and returns the summary dict; when the
    run's config has match pointers every score is also split by pointer class."""
    items, preamble, skipped = build_items(kind, count)
    settings = pointer_settings(run)
    pointer = settings[:3] if settings else None
    for item in items if settings else ():
        stream = binary_stream(preamble, item["context"], settings[3])
        item["pointer"] = pointer_class(stream, item["good"], pointer)
    work = pathlib.Path(tempfile.mkdtemp(prefix=f"proxy-{kind}-", dir=_probes()))
    try:
        path = work / "preamble.txt"
        path.write_bytes(preamble)
        hidden = ("distance", "nearer", "pointer")
        scorer_items = [{key: value for key, value in item.items() if key not in hidden} for item in items]
        report = honey_rubric.run_score(run, checkpoint, pathlib.Path(binary).resolve(), scorer_items, path)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    result = {"run": run, "kind": kind, "checkpoint": checkpoint, "seed": PROBE_SEED, "binary": pathlib.Path(binary).name,
              "preamble_bytes": len(preamble), "pointer": list(pointer) if pointer else None,
              **summarize(report, items, kind, skipped)}
    if out:
        pathlib.Path(out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def _probes():
    """work/probes under the data root, created on demand."""
    path = honey_rubric.DATA / "work/probes"
    path.mkdir(parents=True, exist_ok=True)
    return path


def main():
    """Parses the command line and prints the probe summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="run name under work/core-runs, or a path to its config .json")
    parser.add_argument("--kind", choices=sorted(DISTRACTORS), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--score-binary", required=True)
    parser.add_argument("--items", type=int, default=200)
    parser.add_argument("--out")
    arguments = parser.parse_args()
    run = pathlib.Path(arguments.run).stem
    result = run_probe(run, arguments.kind, arguments.checkpoint, arguments.score_binary, arguments.items, arguments.out)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
