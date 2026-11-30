"""Context ablation curve: how many true bytes before a target does a checkpoint's prediction use?

Usage (from the repository root):
  python -B scripts/honey_reach.py <run> [--checkpoint aNNNNNNNNNNNN] [--positions 200] [--seed 1]
                                   [--score-binary exe] [--target-bytes 24]
Each sampled position (a word boundary after byte 11,000,000 of the run's train.txt) has a target of the
next 24 true bytes, scored teacher-forced. Its window is a fixed filler block from another place of the same
region whose last k bytes are replaced by the true last k bytes before the target (k = 0 is all filler);
`full` is the true window. Filler is the same for every k, so differences come from true context only.
Reuses honey_rubric.run_score (`hexweave score`: the 1-byte preamble 0x03 plus a 4,094-byte context fill the
4,095-byte window). A byte n-gram (interpolated, fit on the first 10 MB) sees the same contexts. Reads train.txt only.
"""
import argparse, json, math, os, pathlib, random, statistics, sys, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import honey_rubric  # noqa: E402

REGION_FROM = honey_rubric.CEILING_FROM
FIT_BYTES = honey_rubric.FIT_BYTES
WINDOW = 4094                    # context bytes: with the 1-byte preamble they fill the 4,095-byte window
KS = [0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
HEAD = 8
ORDERS = (1, 4)                  # byte n-gram context orders reported: bigram and 4 bytes
LAMBDA = 1.0


def decodes(block):
    """True when `block` is valid UTF-8 (a score item is a JSON string)."""
    try:
        block.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def sample_positions(data, count, seed, target_bytes=24, window=WINDOW, start=REGION_FROM):
    """[(position, filler_start)]: positions after a space whose target has no document separator and whose
    every ablated context is valid UTF-8, each with a filler block of `window` bytes (ending in a space) from
    a different place of the same region."""
    generator, found = random.Random(seed), []
    while len(found) < count:
        position = generator.randrange(start + window, len(data) - target_bytes - 1)
        if data[position - 1] != 32 or 3 in data[position:position + target_bytes] or not decodes(data[position:position + target_bytes]):
            continue
        filler = generator.randrange(start, len(data) - window - 300)
        shift = data[filler + window - 1:filler + window + 200].find(b" ")
        if shift < 0:
            continue
        filler += shift
        if abs(filler - position) < 2 * window or not all(decodes(c) for c in contexts(data, position, filler, window=window).values()):
            continue
        found.append((position, filler))
    return found


def contexts(data, position, filler_start, ks=KS, window=WINDOW):
    """{k or 'full': context bytes}: the filler block whose last k bytes are the true last k bytes before `position`."""
    filler, truth = data[filler_start:filler_start + window], data[position - window:position]
    result = {k: filler[:window - k] + truth[window - k:] for k in ks}
    result["full"] = truth
    return result


def ngram_keys(context, target, order):
    """Every (context + byte) key the interpolated model of `order` needs to score `target` after `context`."""
    keys, text = set(), context[-order:] + target
    for index in range(order, len(text)):
        for size in range(1, order + 1):
            keys.add(text[index - size:index + 1])
    return keys


def fit_ngrams(data, needed):
    """{order: {key or context: count}} of the needed keys (length order + 1) in data[:FIT_BYTES], one scan per order."""
    head, counts = data[:FIT_BYTES], {}
    for order in sorted({len(key) - 1 for key in needed}):
        keys = {key for key in needed if len(key) == order + 1}
        prefixes = {key[:-1] for key in keys}
        table = counts[order] = dict.fromkeys(keys | prefixes, 0)
        for index in range(len(head) - order):
            key = head[index:index + order + 1]
            if key in keys:
                table[key] += 1
            if order and key[:-1] in prefixes:
                table[key[:-1]] += 1
    return counts


def ngram_bits(context, target, order, counts):
    """Per-byte bits of `target` under the Dirichlet-interpolated byte n-gram (counts from `fit_ngrams`)."""
    bits, text, unigram = [], context[-order:] + target, counts[0]
    total_bytes = sum(unigram.values())
    for index in range(order, len(text)):
        probability = (unigram.get(text[index:index + 1], 0) + 1) / (total_bytes + 256)
        for size in range(1, order + 1):
            key = text[index - size:index + 1]
            probability = (counts[size].get(key, 0) + LAMBDA * probability) / (counts[size].get(key[:-1], 0) + LAMBDA)
        bits.append(-math.log2(probability))
    return bits


def paired(first, second):
    """(mean of first - second, standard error) over paired lists."""
    differences = [a - b for a, b in zip(first, second)]
    return statistics.fmean(differences), statistics.stdev(differences) / math.sqrt(len(differences))


def curve_report(values, names):
    """Mean, standard error and paired gain over the previous condition (positive = more true context helps)."""
    rows = {}
    for index, name in enumerate(names):
        series = values[name]
        row = {"mean": statistics.fmean(series), "se": statistics.stdev(series) / math.sqrt(len(series))}
        if index:
            row["gain_vs_previous"], row["gain_se"] = paired(values[names[index - 1]], series)
        rows[str(name)] = row
    rows["full"]["gain_vs_1024"], rows["full"]["gain_vs_1024_se"] = paired(values[1024], values["full"])
    return rows


def score_condition(run, checkpoint, binary, preamble, label, built, target):
    """(bits of the target, bits of its first HEAD bytes) per position, each after its context `label`."""
    items = [{"id": str(index), "family": "reach", "register": "story", "context": context[label].decode("utf-8"),
              "good": target[index].decode("utf-8"), "bad": target[index][:HEAD].decode("utf-8")}
             for index, context in enumerate(built)]
    rows = {row["id"]: row for row in honey_rubric.run_score(run, checkpoint, binary, items, preamble)["items"]}
    return [(rows[str(index)]["bits_good"], rows[str(index)]["bits_bad"]) for index in range(len(built))]


def score_with_retries(*arguments, attempts=8):
    """`score_condition`, retried after a wait when the scorer fails to start on a loaded machine."""
    for attempt in range(attempts):
        try:
            return score_condition(*arguments)
        except SystemExit as failure:
            print(f"  scoring failed ({str(failure)[:80]}); waiting", flush=True)
            time.sleep(60 * (attempt + 1))
    raise SystemExit("scoring kept failing")


def slices(per_byte, names):
    """total / first8 / last8 bits-per-byte series of {name: [per-position list of per-byte bits]}."""
    return {"total": {n: [sum(b) / len(b) for b in per_byte[n]] for n in names},
            "first8": {n: [sum(b[:HEAD]) / HEAD for b in per_byte[n]] for n in names},
            "last8": {n: [sum(b[-HEAD:]) / HEAD for b in per_byte[n]] for n in names}}


def last_significant(rows, names, z=2.0):
    """The largest condition whose paired gain over the previous one is positive and beyond z standard errors."""
    found = None
    for name in names[1:-1]:
        row = rows[str(name)]
        if row["gain_vs_previous"] > z * row["gain_se"]:
            found = name
    return found


def print_table(result, names):
    """Compact tables: bits per byte mean(se) and paired gain(se) per k for the model and the n-grams."""
    for slice_name in ("total", "first8", "last8"):
        sources = [("model", result["model"][slice_name])] + [(o, result["ngram"][o][slice_name]) for o in result["ngram"]]
        print(f"\n{result['run']} {result['checkpoint']} [{slice_name}] n={result['positions']}  bpb mean(se) gain-vs-previous(se)")
        for name in names:
            cells = []
            for label, rows in sources:
                row = rows[str(name)]
                gain = f"{row['gain_vs_previous']:+.3f}({row['gain_se']:.3f})" if "gain_vs_previous" in row else "-"
                cells.append(f"{label}: {row['mean']:.3f}({row['se']:.3f}) {gain}")
            print(f"  k={name:<5} " + " | ".join(cells))
        print("  last significant gain up to 1024 (z>2):", {label: last_significant(rows, names) for label, rows in sources})
        print("  full vs 1024:", {label: tuple(round(rows["full"][key], 4) for key in ("gain_vs_1024", "gain_vs_1024_se"))
                                  for label, rows in sources})


def main():
    """Runs the ablation for one run and checkpoint; writes work/probes/reach-<run>-<checkpoint>.json."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--checkpoint", default="a000000098304")
    parser.add_argument("--positions", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--target-bytes", type=int, default=24)
    parser.add_argument("--score-binary")
    arguments = parser.parse_args()
    data = honey_rubric.corpus_of(arguments.run).train.read_bytes()
    binary = honey_rubric.score_binary(arguments.score_binary)
    sampled = sample_positions(data, arguments.positions, arguments.seed, arguments.target_bytes)
    built = [contexts(data, position, filler) for position, filler in sampled]
    target = [data[position:position + arguments.target_bytes] for position, _ in sampled]
    names = KS + ["full"]
    out = honey_rubric.DATA / "work/probes"
    out.mkdir(parents=True, exist_ok=True)
    preamble = out / f"reach-preamble-{os.getpid()}.bin"
    preamble.write_bytes(b"\x03")
    started = time.time()
    partial = out / f"reach-partial-{arguments.run}-{arguments.checkpoint}-{arguments.seed}-{len(sampled)}.json"
    scored_all = {k: v for k, v in json.loads(partial.read_text()).items()} if partial.exists() else {}
    try:
        for name in names:
            if str(name) in scored_all:
                continue
            scored_all[str(name)] = score_with_retries(arguments.run, arguments.checkpoint, binary, preamble, name, built, target)
            partial.write_text(json.dumps(scored_all))
            print(f"  k={name}: {statistics.fmean(a for a, _ in scored_all[str(name)]) / arguments.target_bytes:.4f} bpb"
                  f" ({time.time() - started:.0f}s)", flush=True)
    finally:
        preamble.unlink(missing_ok=True)
    partial.unlink(missing_ok=True)
    scored_all = {(int(k) if k.isdigit() else k): v for k, v in scored_all.items()}
    n = arguments.target_bytes
    model = {"total": {k: [a / n for a, _ in v] for k, v in scored_all.items()},
             "first8": {k: [b / HEAD for _, b in v] for k, v in scored_all.items()},
             "last8": {k: [(a - b) / (n - HEAD) for a, b in v] for k, v in scored_all.items()}}
    ngram = {}
    for order in ORDERS:
        needed = {bytes([b]) for b in range(256)}
        for context, text in zip(built, target):
            for value in context.values():
                needed |= ngram_keys(value, text, order)
        counts = fit_ngrams(data, needed)
        per_byte = {k: [ngram_bits(context[k], text, order, counts) for context, text in zip(built, target)] for k in names}
        ngram[f"order{order}"] = {s: curve_report(v, names) for s, v in slices(per_byte, names).items()}
    result = {"run": arguments.run, "checkpoint": arguments.checkpoint, "positions": len(sampled), "seed": arguments.seed,
              "target_bytes": n, "binary": binary.name, "ks": KS, "score_seconds": round(time.time() - started),
              "model": {s: curve_report(v, names) for s, v in model.items()}, "ngram": ngram}
    path = out / f"reach-{arguments.run}-{arguments.checkpoint}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print_table(result, names)
    print(path)


if __name__ == "__main__":
    main()
