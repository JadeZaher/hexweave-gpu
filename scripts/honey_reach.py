"""Context ablation curve: how many true bytes before a target does a checkpoint's prediction use?

Usage (from the repository root):
  python -B scripts/honey_reach.py <run> [--checkpoint aNNNNNNNNNNNN] [--positions 400] [--seed 1]
                                   [--score-binary exe] [--target-bytes 48]
Each sampled position (a word boundary after byte 11,000,000 of the run's train.txt, with at least 256 bytes
since the last 0x03 story separator) has a target of the next 48 true bytes, scored teacher-forced. Its window
is a fixed filler block from another place of the same region whose last k bytes are replaced by the true last
k bytes before the target (k = 0 is all filler); `story` keeps only the current story's bytes, `full` is the true
window (it may cross into the previous story). Filler is the same for every condition, so differences come from
true context only. The per-k curve uses positions with at least k same-story bytes (n reported per k); the one
long-range test is `story` against k = 16 over all positions (paired).
Reuses honey_rubric.run_score (`hexweave score`: the 1-byte preamble 0x03 plus a 4,094-byte context fill the
4,095-byte window). A byte n-gram (interpolated, fit on the first 10 MB) sees the same contexts as a yardstick.
Reads train.txt only.
"""
import argparse, atexit, hashlib, json, math, pathlib, random, statistics, sys, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import honey_rubric  # noqa: E402

REGION_FROM = honey_rubric.CEILING_FROM
FIT_BYTES = honey_rubric.FIT_BYTES
WINDOW = 4094                    # context bytes: with the 1-byte preamble they fill the 4,095-byte window
KS = [0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
HEAD = 8
MIN_STORY = 256                  # every sampled position has at least this many same-story bytes before it
VERSION = 2                      # bumped whenever sampling, conditions or slices change (part of the resume key)
BASE_K = 16                      # the short-context reference of the one long-range comparison
PREAMBLE_NAME = "reach-preamble-fixed.bin"
ORDERS = (1, 4)                  # byte n-gram context orders reported: bigram and 4 bytes
LAMBDA = 1.0


def decodes(block):
    """True when `block` is valid UTF-8 (a score item is a JSON string)."""
    try:
        block.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def story_distance(data, position):
    """Bytes since the last 0x03 story separator before `position` (the whole prefix when there is none)."""
    return position - (data.rfind(b"\x03", 0, position) + 1)


def sample_positions(data, count, seed, target_bytes=48, window=WINDOW, start=REGION_FROM, min_story=MIN_STORY,
                     max_tries=None):
    """[(position, filler_start, story_bytes)]: distinct positions after a space with at least `min_story` same-story
    bytes before them, a target free of the separator and every ablated context valid UTF-8, each with a filler block
    of `window` bytes from another place of the region. Raises SystemExit when `max_tries` draws do not suffice."""
    generator, found, seen = random.Random(seed), [], set()
    max_tries = max_tries or 400 * count + 10_000
    for _ in range(max_tries):
        if len(found) >= count:
            return found
        position = generator.randrange(start + window, len(data) - target_bytes - 1)
        if position in seen or data[position - 1] != 32 or 3 in data[position:position + target_bytes]:
            continue
        distance = story_distance(data, position)
        if distance < min_story or not decodes(data[position:position + target_bytes]):
            continue
        filler = generator.randrange(start, len(data) - window - 300)
        shift = data[filler + window - 1:filler + window + 200].find(b" ")
        if shift < 0:
            continue
        filler += shift
        built = contexts(data, position, filler, window=window, story=distance)
        if abs(filler - position) < 2 * window or not all(decodes(c) for c in built.values()):
            continue
        seen.add(position)
        found.append((position, filler, distance))
    if len(found) >= count:
        return found
    raise SystemExit(f"sampling found {len(found)} of {count} positions in {max_tries} draws "
                     f"(min_story={min_story}); lower --positions or the story requirement")


def contexts(data, position, filler_start, ks=KS, window=WINDOW, story=None):
    """{k, 'story', 'full': context bytes}: the filler block whose last k bytes are the true last k bytes before
    `position`; `story` keeps only the current story's bytes (all of them, up to the window)."""
    filler, truth = data[filler_start:filler_start + window], data[position - window:position]
    result = {k: filler[:window - k] + truth[window - k:] for k in ks}
    if story is not None:
        kept = min(story, window)
        result["story"] = filler[:window - kept] + truth[window - kept:]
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
    """(mean of first - second, standard error) over paired lists; (None, None) below two pairs."""
    differences = [a - b for a, b in zip(first, second)]
    if len(differences) < 2:
        return None, None
    return statistics.fmean(differences), statistics.stdev(differences) / math.sqrt(len(differences))


def curve_report(values, names, distances):
    """Per condition: n, mean, se over its valid positions (>= k same-story bytes for an integer k), the paired gain
    over the previous k (valid for the larger k only) and over k = BASE_K (positive = more true context helps)."""
    rows = {}
    for index, name in enumerate(names):
        valid = [i for i, d in enumerate(distances) if not isinstance(name, int) or d >= name]
        series = [values[name][i] for i in valid]
        mean, se = (statistics.fmean(series), statistics.stdev(series) / math.sqrt(len(series))) if len(series) > 1 else (None, None)
        row = {"n": len(valid), "mean": mean, "se": se}
        if isinstance(name, int) and index:
            row["gain_vs_previous"], row["gain_se"] = paired([values[names[index - 1]][i] for i in valid], series)
        if name != BASE_K:
            row["gain_vs_16"], row["gain_vs_16_se"] = paired([values[BASE_K][i] for i in valid], series)
        rows[str(name)] = row
    return rows


def long_range_test(rows, z=2.0):
    """The single pre-declared comparison: `story` against k = 16 over all positions."""
    gain, se = rows["story"]["gain_vs_16"], rows["story"]["gain_vs_16_se"]
    return {"gain": gain, "se": se, "z": gain / se if se else None, "significant": bool(se and gain > z * se)}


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


def slice_names(target_bytes):
    """(head, rest) slice names: the first HEAD target bytes and bytes HEAD..target_bytes-1."""
    return f"bytes_0_{HEAD - 1}", f"bytes_{HEAD}_{target_bytes - 1}"


def slices(per_byte, names, target_bytes):
    """total / head / rest bits-per-byte series of {name: [per-position list of per-byte bits]}."""
    head, rest = slice_names(target_bytes)
    return {"total": {n: [sum(b) / len(b) for b in per_byte[n]] for n in names},
            head: {n: [sum(b[:HEAD]) / HEAD for b in per_byte[n]] for n in names},
            rest: {n: [sum(b[HEAD:]) / (len(b) - HEAD) for b in per_byte[n]] for n in names}}


def resume_key(run, checkpoint, targets, positions, seed, binary_name, window):
    """Short hash of everything that changes the scored items; names the partial-result file."""
    digest = hashlib.sha256(repr((run, checkpoint, VERSION, seed, binary_name, window, positions)).encode())
    for text in targets:
        digest.update(len(text).to_bytes(4, "big") + text)
    return digest.hexdigest()[:16]


def fmt(value, spec=".3f"):
    """`value` formatted, or n/a for None."""
    return "n/a" if value is None else format(value, spec)


def print_table(result, names):
    """Compact tables per slice: n, bits per byte mean(se) and paired gain over k=16 (se) per condition."""
    head, rest = slice_names(result["target_bytes"])
    for slice_name in ("total", head, rest):
        sources = [("model", result["model"][slice_name])] + [(o, result["ngram"][o]["slices"][slice_name]) for o in result["ngram"]]
        print(f"\n{result['run']} {result['checkpoint']} [{slice_name}] positions={result['positions']} "
              f"same-story {result['story_counts']}  bpb mean(se) gain-vs-16(se)")
        for name in names:
            cells = []
            for label, rows in sources:
                row = rows[str(name)]
                gain = f"{fmt(row.get('gain_vs_16'), '+.3f')}({fmt(row.get('gain_vs_16_se'))})" if "gain_vs_16" in row else "-"
                cells.append(f"{label}: n={row['n']} {fmt(row['mean'])}({fmt(row['se'])}) {gain}")
            print(f"  k={name:<5} " + " | ".join(cells))
    print("  story vs k=16 (all positions, the one test):", result["long_range"])


def main():
    """Runs the ablation for one run and checkpoint; writes work/probes/reach2-<run>-<checkpoint>.json."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--checkpoint", default="a000000098304")
    parser.add_argument("--positions", type=int, default=400)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--target-bytes", type=int, default=48)
    parser.add_argument("--score-binary")
    arguments = parser.parse_args()
    data = honey_rubric.corpus_of(arguments.run).train.read_bytes()
    binary = honey_rubric.score_binary(arguments.score_binary)
    n = arguments.target_bytes
    sampled = sample_positions(data, arguments.positions, arguments.seed, n)
    built = [contexts(data, position, filler, story=distance) for position, filler, distance in sampled]
    distances = [distance for _, _, distance in sampled]
    target = [data[position:position + n] for position, _, _ in sampled]
    names = KS + ["story", "full"]
    story_counts = {f">={k}": sum(d >= k for d in distances) for k in (256, 512, 1024)}
    print(f"positions {len(sampled)} same-story counts {story_counts}", flush=True)
    out = honey_rubric.DATA / "work/probes"
    out.mkdir(parents=True, exist_ok=True)
    preamble = out / PREAMBLE_NAME      # one fixed name: a killed run leaves one file the next run overwrites
    preamble.write_bytes(b"\x03")
    atexit.register(lambda: preamble.unlink(missing_ok=True))
    started = time.time()
    key = resume_key(arguments.run, arguments.checkpoint, target, [p for p, _, _ in sampled], arguments.seed, binary.name, WINDOW)
    partial = out / f"reach2-partial-{arguments.run}-{arguments.checkpoint}-{key}.json"
    scored_all = json.loads(partial.read_text()) if partial.exists() else {}
    try:
        for name in names:
            if str(name) in scored_all:
                continue
            scored_all[str(name)] = score_with_retries(arguments.run, arguments.checkpoint, binary, preamble, name, built, target)
            partial.write_text(json.dumps(scored_all))
            print(f"  k={name}: {statistics.fmean(a for a, _ in scored_all[str(name)]) / n:.4f} bpb"
                  f" ({time.time() - started:.0f}s)", flush=True)
    finally:
        preamble.unlink(missing_ok=True)
    partial.unlink(missing_ok=True)
    scored_all = {(int(k) if k.isdigit() else k): v for k, v in scored_all.items()}
    head, rest = slice_names(n)
    model = {"total": {k: [a / n for a, _ in v] for k, v in scored_all.items()},
             head: {k: [b / HEAD for _, b in v] for k, v in scored_all.items()},
             rest: {k: [(a - b) / (n - HEAD) for a, b in v] for k, v in scored_all.items()}}
    ngram = {}
    for order in ORDERS:
        needed = {bytes([b]) for b in range(256)}
        for context, text in zip(built, target):
            for value in context.values():
                needed |= ngram_keys(value, text, order)
        counts = fit_ngrams(data, needed)
        per_byte = {k: [ngram_bits(context[k], text, order, counts) for context, text in zip(built, target)] for k in names}
        ngram[f"order{order}"] = {
            "context_bytes": order, "fit_bytes": FIT_BYTES,
            "note": "yardstick only: sees the last context_bytes bytes, fit on the first fit_bytes; not a like-for-like comparison with the model",
            "slices": {s: curve_report(v, names, distances) for s, v in slices(per_byte, names, n).items()}}
    model_rows = {s: curve_report(v, names, distances) for s, v in model.items()}
    result = {"run": arguments.run, "checkpoint": arguments.checkpoint, "positions": len(sampled), "seed": arguments.seed,
              "target_bytes": n, "binary": binary.name, "ks": KS, "version": VERSION, "story_counts": story_counts,
              "score_seconds": round(time.time() - started), "model": model_rows,
              "long_range": long_range_test(model_rows["total"]), "ngram": ngram}
    path = out / f"reach2-{arguments.run}-{arguments.checkpoint}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print_table(result, names)
    print(path)


if __name__ == "__main__":
    main()
