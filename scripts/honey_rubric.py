"""Language rubric for HONEY runs: sampled-text measures placed between a bigram floor and real text.

Usage (from the repository root):
  python -B scripts/honey_rubric.py reference                 build floor and ceiling (cached)
  python -B scripts/honey_rubric.py score <run> [--checkpoint aNNNNNNNNNNNN]
  python -B scripts/honey_rubric.py table                     every scored run, one row each
Reads only the public training text. See docs/HONEY-GROUPS.md section 18.
"""
import argparse, collections, json, pathlib, random, re, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
TRAIN = ROOT / "work/corpora/mixed-tiny-wiki/train.txt"
OUT = ROOT / "work/rubric"
FIT_BYTES = 10_000_000          # vocabulary, word pairs and the bigram floor are fitted on this prefix
CEILING_FROM = 11_000_000       # real-text samples are drawn after this offset, unseen by the fit
BENCH_ANCHORS = 98_304
SAMPLE_BYTES, SEEDS = 200, (1, 2, 3, 4, 5)
PROMPTS = {
    "story": "Once upon a time, there was a little girl named Lily. She loved to play outside in the "
             "garden with her dog. One day, Lily and her dog went to the park. They saw a big tree and "
             "a small bird. The bird was sad because it could not find its mother. Lily wanted to help "
             "the bird, so she ",
    "wiki": "The city is located on the northern bank of the river and was founded in the early 12th "
            "century . During the war the town was heavily damaged , and most of the old buildings "
            "were rebuilt in the following years . The population of the city in 2010 was ",
}
REPEAT_ZERO = 0.10              # share of bytes inside runs of 3+ identical characters that scores 0
MEASURES = ("real_words", "long_real_words", "word_pairs", "no_repeats", "register")


def fit():
    """Vocabulary, adjacent word pairs and byte-bigram counts from the training prefix (cached)."""
    cache = OUT / "fit.json"
    if cache.exists():
        stored = json.loads(cache.read_text(encoding="utf-8"))
        return {"vocabulary": set(stored["vocabulary"]),
                "pairs": {tuple(pair.split(" ")) for pair in stored["pairs"]},
                "bigram": {int(left): row for left, row in stored["bigram"].items()}}
    raw = TRAIN.open("rb").read(FIT_BYTES)
    words = re.findall(r"[a-z]+", raw.decode("utf-8", errors="replace").lower())
    counts = collections.Counter(words)
    vocabulary = {word for word, count in counts.items() if count >= 3}
    pairs = collections.Counter(zip(words, words[1:]))
    seen_pairs = {pair for pair, count in pairs.items() if count >= 2}
    bigram = collections.defaultdict(collections.Counter)
    for left, right in zip(raw, raw[1:]):
        bigram[left][right] += 1
    fitted = {"vocabulary": vocabulary, "pairs": seen_pairs,
              "bigram": {left: (list(row), list(row.values())) for left, row in bigram.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"vocabulary": sorted(vocabulary),
                                 "pairs": sorted(" ".join(pair) for pair in seen_pairs),
                                 "bigram": fitted["bigram"]}), encoding="utf-8")
    return fitted


def measure(samples, fitted):
    """Raw rubric measures over (register, text) samples; each in [0, 1], higher is better."""
    words_total = real = long_total = long_real = pair_total = pair_seen = 0
    repeats = size = story = story_clean = 0
    for register, text in samples:
        words = re.findall(r"[a-z]+", text.lower())[1:-1]
        words_total += len(words)
        real += sum(word in fitted["vocabulary"] for word in words)
        long = [word for word in words if len(word) >= 4]
        long_total += len(long)
        long_real += sum(word in fitted["vocabulary"] for word in long)
        pair_total += max(len(words) - 1, 0)
        pair_seen += sum(pair in fitted["pairs"] for pair in zip(words, words[1:]))
        repeats += sum(len(found.group(0)) for found in re.finditer(r"(.)\1{2,}", text))
        size += len(text)
        if register == "story":
            story += 1
            story_clean += not re.search(r"[=@0-9]|<unk>", text)
    return {
        "real_words": real / max(words_total, 1),
        "long_real_words": long_real / max(long_total, 1),
        "word_pairs": pair_seen / max(pair_total, 1),
        "no_repeats": 1.0 - repeats / max(size, 1),
        "register": story_clean / max(story, 1),
        "words": words_total, "bytes": size, "samples": len(samples),
    }


def reference(fitted):
    """Floor: byte-bigram samples after each prompt. Ceiling: real training text after the fit prefix."""
    cache = OUT / "reference.json"
    if cache.exists():
        return json.loads(cache.read_text())
    generator = random.Random(7)
    floor = []
    for register, prompt in PROMPTS.items():
        for _ in range(len(SEEDS) * 4):
            byte, produced = prompt.encode()[-1], bytearray()
            for _ in range(SAMPLE_BYTES):
                choices, weights = fitted["bigram"].get(byte, ([32], [1]))
                byte = generator.choices(choices, weights)[0]
                produced.append(byte)
            floor.append((register, produced.decode("utf-8", errors="replace")))
    ceiling = []
    with TRAIN.open("rb") as handle:
        handle.seek(0, 2)
        end = handle.tell()
        for _ in range(len(SEEDS) * 8):
            handle.seek(generator.randrange(CEILING_FROM, end - SAMPLE_BYTES))
            text = handle.read(SAMPLE_BYTES).decode("utf-8", errors="replace")
            # Real text carries its own register; half are counted as "story" only if marker-free text is expected.
            ceiling.append(("story" if not re.search(r"[=@]|<unk>", text) else "wiki", text))
    result = {"floor": measure(floor, fitted), "ceiling": measure(ceiling, fitted)}
    # A story continuation in real text carries no wiki markers by definition.
    result["ceiling"]["register"] = 1.0
    cache.write_text(json.dumps(result, indent=1))
    return result


def language(raw, bounds):
    """Each measure placed between floor (0) and ceiling (100), clipped; and their mean."""
    placed = {}
    for name in MEASURES:
        if name == "no_repeats":
            # Absolute scale: bigram and real text both sit near 1, so they cannot anchor it.
            placed[name] = 100.0 * max(0.0, 1.0 - (1.0 - raw[name]) / REPEAT_ZERO)
            continue
        low, high = bounds["floor"][name], bounds["ceiling"][name]
        placed[name] = 100.0 * min(1.0, max(0.0, (raw[name] - low) / (high - low))) if high > low else 0.0
    placed["language"] = sum(placed[name] for name in MEASURES) / len(MEASURES)
    return placed


def log_facts(run, anchors):
    """Held-out bits per byte at `anchors`, training seconds to reach it, and speed, from the run log."""
    facts: dict = {"bits_per_byte": None, "full_eval": None, "training_seconds": None,
                   "anchors_per_second": None}
    for line in (ROOT / "work/core-runs" / run / "log.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if entry.get("anchors") != anchors:
            continue
        evaluation = entry.get("eval")
        if evaluation and evaluation.get("dev_bits_per_byte") is not None:
            facts["bits_per_byte"] = evaluation["dev_bits_per_byte"]
            facts["full_eval"] = not evaluation.get("partial")
        if entry.get("training_seconds"):
            facts["training_seconds"] = entry["training_seconds"]
            facts["anchors_per_second"] = entry.get("anchors_per_training_second")
    return facts


def score(run, checkpoint):
    """Samples the run's checkpoint with its own pinned binary and writes the rubric row."""
    fitted = fit()
    bounds = reference(fitted)
    directory = ROOT / "work/core-runs" / run
    anchors = int(checkpoint[1:])
    samples, started = [], time.time()
    for register, prompt in PROMPTS.items():
        for seed in SEEDS:
            done = subprocess.run(
                [str(directory / "bin/hexweave.exe"), "complete", "--config", f"work/core-runs/{run}.json",
                 "--checkpoint", checkpoint, "--prompt", prompt, "--max-new-bytes", str(SAMPLE_BYTES),
                 "--top-p", "0.9", "--temperature", "0.8", "--seed", str(seed)],
                cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if done.returncode != 0:
                raise SystemExit(f"complete failed: {done.stderr[-400:]}")
            reply = json.loads(done.stdout)
            samples.append((register, reply.get("completion") or reply.get("text") or reply.get("generated") or ""))
    raw = measure(samples, fitted)
    row = {"run": run, "checkpoint": checkpoint, "anchors": anchors, "raw": raw,
           "placed": language(raw, bounds), **log_facts(run, anchors),
           "sampling_seconds": round(time.time() - started),
           "examples": {register: text for register, text in samples[::len(SEEDS)]},
           "samples": samples}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{run}-{checkpoint}.json").write_text(json.dumps(row, indent=1), encoding="utf-8")
    return row


def table():
    """One row per scored run."""
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(OUT.glob("*-a0*.json"))]
    width = max((len(row["run"]) for row in rows), default=10)
    print(f"{'run':<{width}}  anchors  bits/byte  language  real  long  pairs  norep  regis  train-min  anc/s")
    for row in rows:
        placed, bits = row["placed"], row.get("bits_per_byte")
        minutes = (row.get("training_seconds") or 0) / 60
        print(f"{row['run']:<{width}}  {row['anchors']:>7}  "
              f"{(f'{bits:.3f}' if bits else '-'):>9}  {placed['language']:>8.1f}  "
              f"{placed['real_words']:>4.0f}  {placed['long_real_words']:>4.0f}  {placed['word_pairs']:>5.0f}  "
              f"{placed['no_repeats']:>5.0f}  {placed['register']:>5.0f}  {minutes:>9.0f}  "
              f"{row.get('anchors_per_second') or 0:>5.1f}")
    print("language and its parts: 0 = byte-bigram samples, 100 = real training text")


def main():
    """Parses the sub-command and runs it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("reference")
    scoring = commands.add_parser("score")
    scoring.add_argument("run")
    scoring.add_argument("--checkpoint", default=f"a{BENCH_ANCHORS:012d}")
    commands.add_parser("table")
    arguments = parser.parse_args()
    if arguments.command == "reference":
        print(json.dumps(reference(fit()), indent=1))
    elif arguments.command == "score":
        row = score(arguments.run, arguments.checkpoint)
        print(json.dumps({key: row[key] for key in ("run", "anchors", "bits_per_byte", "placed")}, indent=1))
    else:
        table()


if __name__ == "__main__":
    sys.exit(main())
