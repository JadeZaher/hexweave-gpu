"""Language rubric for HONEY runs: sampled-text measures placed between a bigram floor and real text.

Usage (from the repository root):
  python -B scripts/honey_rubric.py reference                 build floor and ceiling (cached)
  python -B scripts/honey_rubric.py score <run> [--checkpoint aNNNNNNNNNNNN] [--score-binary exe]
  python -B scripts/honey_rubric.py table                     every scored run, one row each
  python -B scripts/honey_rubric.py judge-export <out.jsonl> <run> [<run> ...]
  python -B scripts/honey_rubric.py judge-import <ratings.jsonl> <key.json>
Sampling and scoring put a preamble of real documents of the prompt's register before the prompt
(--padding in-register, the default); --padding fixed-passage keeps the binary's fixed encyclopedia
passage, and rows say which was used. --cross-register also runs each register after the other's preamble.
Reads only the public training text. See docs/HONEY-GROUPS.md section 18 and docs/rubric-judge.md.
Runs, corpora and binaries are found in the main checkout when this is a worktree (HEXWEAVE_DATA_ROOT
overrides); rubric rows go to work/rubric there (HEXWEAVE_RUBRIC_OUT overrides);
Pair sets (docs/pairs-v5-20261129.md): a stories-only corpus scores `story-360-v5` by default, any other
corpus `mixed-240-v1`; --pair-set picks one (`story-360-v2` to `story-360-v4` stay loadable), and each row
records its `pair_set` (never compare across). Per family a row carries the item accuracy with its 95% Wilson interval, the tie count
(ties count as wrong) and, for mirrored sets, the both-correct / one-correct / both-wrong rates of the pairs.
v3-v5 family `pronoun_agreement` (shown as "reflexive binding") is the one the gate's "agreement" threshold
applies to. v5 rows add sub-scores by `subset` (reference, contrast) and `sentiment` (cause_effect) and a
per-family `shortcut_suspect` flag (scripts/honey_pairs_report.py); `table --families` prints them.
HEXWEAVE_PAIRS names another pair file (a subset for a quick check); the row's pair_set then says so.
The vocabulary, floor, ceiling and preambles of a run come from its own training corpus (data.root of
its config), cached under work/rubric/<corpus-name>-<path hash>/ with the corpus path, train.txt size and
sha256 and the fit constants stored in each file (a cache whose stamp differs is rebuilt); a row names that
corpus, and rows with different reference corpora are not comparable. A corpus with no encyclopedia text (stories only) scores only the
`story` items unless --all-registers adds the rest, reported apart.
"""
import argparse, collections, hashlib, json, math, os, pathlib, random, re, subprocess, sys, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import honey_judge, honey_pairs_report, honey_preamble  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def data_root():
    """The checkout that holds work/: this one, else the main checkout of the worktree's repository."""
    if os.environ.get("HEXWEAVE_DATA_ROOT"):
        return pathlib.Path(os.environ["HEXWEAVE_DATA_ROOT"])
    if (ROOT / "work/corpora").exists():
        return ROOT
    common = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True)
    return (ROOT / common.stdout.strip()).resolve().parent if common.returncode == 0 else ROOT


DATA = data_root()
OUT = pathlib.Path(os.environ.get("HEXWEAVE_RUBRIC_OUT") or DATA / "work/rubric")
PAIR_SETS = {"mixed-240-v1": ROOT / "datasets/rubric/minimal_pairs.jsonl",
             "story-360-v2": ROOT / "datasets/rubric/story_pairs_v2.jsonl",
             "story-360-v3": ROOT / "datasets/rubric/story_pairs_v3.jsonl",
             "story-360-v4": ROOT / "datasets/rubric/story_pairs_v4.jsonl",
             "story-360-v5": ROOT / "datasets/rubric/story_pairs_v5.jsonl"}
GATE_FAMILY = {"pronoun_agreement": "agreement"}   # gate thresholds named "agreement" apply to pronoun_agreement
PAIRS = pathlib.Path(os.environ.get("HEXWEAVE_PAIRS") or PAIR_SETS["mixed-240-v1"])
DEFAULT_CORPUS_NAME = "mixed-tiny-wiki"
FIT_BYTES = 10_000_000          # vocabulary, word pairs and the bigram floor are fitted on this prefix
CEILING_FROM = 11_000_000       # real-text samples are drawn after this offset, unseen by the fit
BENCH_ANCHORS = 98_304
SAMPLE_BYTES, SEEDS = 200, (1, 2, 3, 4, 5)
PROMPT_BYTES = 330                # preceding real text given as the prompt of a ceiling sample
PROMPTS = {
    "story": "Once upon a time, there was a little girl named Lily. She loved to play outside in the "
             "garden with her dog. One day, Lily and her dog went to the park. They saw a big tree and "
             "a small bird. The bird was sad because it could not find its mother. Lily wanted to help "
             "the bird, so she ",
    "wiki": "The city is located on the northern bank of the river and was founded in the early 12th "
            "century . During the war the town was heavily damaged , and most of the old buildings "
            "were rebuilt in the following years . The population of the city in 2010 was ",
}
Corpus = collections.namedtuple("Corpus", "name train out")
REPEAT_ZERO = 0.10              # share of bytes inside runs of 3+ identical characters that scores 0
MEASURES = ("real_words", "long_real_words", "word_pairs", "no_repeats", "register")


def cache_directory(train):
    """work/rubric/<folder>-<8 hex of the resolved train.txt path>: two corpora never share a cache."""
    resolved = str(pathlib.Path(train).resolve())
    return OUT / f"{pathlib.Path(train).parent.name}-{hashlib.sha256(resolved.encode()).hexdigest()[:8]}"


def corpus_named(name):
    """A corpus under work/corpora; its references and preambles are cached in its cache directory."""
    train = DATA / "work/corpora" / name / "train.txt"
    return Corpus(name, train, cache_directory(train))


def stamp(corpus):
    """What every cache of `corpus` records: its identity (path, size, sha256) and the fit constants."""
    return {**honey_preamble.train_stamp(corpus.train), "fit_bytes": FIT_BYTES, "ceiling_from": CEILING_FROM}


def stored(path, corpus):
    """The JSON a cache file holds when its recorded stamp matches `corpus` now, else None (rebuild)."""
    if not path.exists():
        return None
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None
    return found if isinstance(found, dict) and found.get("stamp") == stamp(corpus) else None


def corpus_of(run):
    """The corpus a run trains on (data.root of its config): its train.txt is the reference text."""
    config = json.loads((DATA / "work/core-runs" / f"{run}.json").read_text(encoding="utf-8"))
    root = pathlib.Path(config["data"]["root"])
    train = DATA / root / "train.txt"
    return Corpus(root.name, train, cache_directory(train))


def fit(corpus=None):
    """Vocabulary, adjacent word pairs and byte-bigram counts from the training prefix (cached)."""
    corpus = corpus or corpus_named(DEFAULT_CORPUS_NAME)
    cache = corpus.out / "fit.json"
    found = stored(cache, corpus)
    if found:
        return {"vocabulary": set(found["vocabulary"]),
                "pairs": {tuple(pair.split(" ")) for pair in found["pairs"]},
                "bigram": {int(left): row for left, row in found["bigram"].items()}}
    raw = corpus.train.open("rb").read(FIT_BYTES)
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
    corpus.out.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"stamp": stamp(corpus), "vocabulary": sorted(vocabulary),
                                 "pairs": sorted(" ".join(pair) for pair in seen_pairs),
                                 "bigram": fitted["bigram"]}), encoding="utf-8")
    return fitted


def word_counts(corpus=None):
    """Training-prefix word counts (cached), the frequencies the minimal pairs are matched on."""
    corpus = corpus or corpus_named(DEFAULT_CORPUS_NAME)
    cache = corpus.out / "word-counts.json"
    found = stored(cache, corpus)
    if found:
        return collections.Counter(found["counts"])
    raw = corpus.train.open("rb").read(FIT_BYTES)
    counts = collections.Counter(re.findall(r"[a-z]+", raw.decode("utf-8", errors="replace").lower()))
    corpus.out.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"stamp": stamp(corpus), "counts": counts}), encoding="utf-8")
    return counts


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


def build_reference(fitted, corpus, registers):
    """Floor: byte-bigram samples after each prompt of `registers`. Ceiling: real training text of
    `corpus` after the fit prefix."""
    generator = random.Random(7)
    floor = []
    for register, prompt in ((register, PROMPTS[register]) for register in registers):
        for _ in range(len(SEEDS) * 4):
            byte, produced = prompt.encode()[-1], bytearray()
            for _ in range(SAMPLE_BYTES):
                choices, weights = fitted["bigram"].get(byte, ([32], [1]))
                byte = generator.choices(choices, weights)[0]
                produced.append(byte)
            floor.append((register, produced.decode("utf-8", errors="replace")))
    ceiling, ceiling_prompts = [], []
    with corpus.train.open("rb") as handle:
        handle.seek(0, 2)
        end = handle.tell()
        if end - SAMPLE_BYTES <= CEILING_FROM:
            raise ValueError(f"{corpus.train} is {end:,} bytes: the ceiling draws {SAMPLE_BYTES}-byte samples "
                             f"after offset {CEILING_FROM:,}, so the corpus needs more than "
                             f"{CEILING_FROM + SAMPLE_BYTES:,} bytes")
        for _ in range(len(SEEDS) * 8):
            at = generator.randrange(CEILING_FROM, end - SAMPLE_BYTES)
            handle.seek(at)
            text = handle.read(SAMPLE_BYTES).decode("utf-8", errors="replace")
            # Real text carries its own register; half are counted as "story" only if marker-free text is expected.
            ceiling.append(("story" if not re.search(r"[=@]|<unk>", text) else "wiki", text))
            # The real passage before it is the judge's prompt, trimmed to whole words.
            handle.seek(at - PROMPT_BYTES)
            ceiling_prompts.append(handle.read(PROMPT_BYTES).decode("utf-8", errors="replace").split(" ", 1)[-1])
    result = {"floor": measure(floor, fitted), "ceiling": measure(ceiling, fitted),
              "floor_samples": floor,
              "ceiling_samples": [[*pair, prompt] for pair, prompt in zip(ceiling, ceiling_prompts)]}
    # A story continuation in real text carries no wiki markers by definition.
    result["ceiling"]["register"] = 1.0
    return result


def reference(fitted, corpus=None, registers=honey_preamble.REGISTERS):
    """Cached floor and ceiling of `corpus` over `registers`, and their sample texts."""
    corpus = corpus or corpus_named(DEFAULT_CORPUS_NAME)
    cache = corpus.out / "reference.json"
    found = stored(cache, corpus)
    if not found or "floor_samples" not in found or found.get("registers") != list(registers):
        found = {**build_reference(fitted, corpus, registers), "registers": list(registers), "stamp": stamp(corpus)}
        corpus.out.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(found, indent=1))
    return found


def pair_set_for(registers, chosen=None):
    """The pair-set version: `chosen`, else story-360-v5 for a stories-only corpus, else mixed-240-v1."""
    return chosen or ("story-360-v5" if list(registers) == ["story"] else "mixed-240-v1")


def pair_set_label(name):
    """The version string a row records; an HEXWEAVE_PAIRS override is named so it is never mistaken for the set."""
    override = os.environ.get("HEXWEAVE_PAIRS")
    return f"{name}+override:{pathlib.Path(override).name}" if override else name


def load_pairs(name="mixed-240-v1"):
    """The minimal-pair items of pair set `name` (or the HEXWEAVE_PAIRS file), one JSON object per line."""
    path = pathlib.Path(os.environ["HEXWEAVE_PAIRS"]) if os.environ.get("HEXWEAVE_PAIRS") else PAIR_SETS[name]
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def bigram_bits(context, continuation, bigram):
    """Bits the add-one-smoothed byte-bigram model assigns `continuation` bytes after `context`."""
    previous, bits = context[-1], 0.0
    for byte in continuation:
        keys, counts = bigram.get(previous, ([], []))
        hits = dict(zip(keys, counts)).get(byte, 0)
        bits -= math.log2((hits + 1) / (sum(counts) + 256))
        previous = byte
    return bits


def tally(rows):
    """Per-family and overall {n, correct} from rows carrying `family` and `correct`."""
    families = collections.defaultdict(lambda: {"n": 0, "correct": 0})
    for row in rows:
        families[row["family"]]["n"] += 1
        families[row["family"]]["correct"] += bool(row["correct"])
    total = {"n": sum(f["n"] for f in families.values()), "correct": sum(f["correct"] for f in families.values())}
    return {"families": dict(families), "overall": total}


def bigram_tally(pairs, bigram):
    """The byte-bigram model's tally on the minimal pairs (right when the good side has fewer bits), with
    its per-item `items` (bits and byte lengths of both sides, as a `score` report carries them)."""
    rows = []
    for pair in pairs:
        context = pair["context"].encode()
        good, bad = (bigram_bits(context, pair[side].encode(), bigram) for side in ("good", "bad"))
        rows.append({"family": pair["family"], "correct": good < bad, "bits_good": good, "bits_bad": bad,
                     "bytes_good": len(pair["good"].encode()), "bytes_bad": len(pair["bad"].encode())})
    return {**tally(rows), "items": rows}


def length_tallies(items):
    """Two readings of scored items beside the total-bits headline: `per_byte` (the side with fewer bits per
    byte wins) and `equal_length` (only items whose sides have the same byte length, where the headline and
    per-byte readings agree); each a per-family and overall {n, correct}."""
    return {"per_byte": tally([{"family": row["family"],
                                "correct": row["bits_good"] / row["bytes_good"] < row["bits_bad"] / row["bytes_bad"]}
                               for row in items]),
            "equal_length": tally([{"family": row["family"], "correct": row["correct"]}
                                   for row in items if row["bytes_good"] == row["bytes_bad"]])}


def accuracy(counts):
    """Share correct of a {n, correct} tally."""
    return counts["correct"] / counts["n"] if counts["n"] else 0.0


def wilson(correct, n, z=1.959964):
    """95% Wilson score interval of a proportion (Wilson 1927, doi:10.1080/01621459.1927.10502953)."""
    if not n:
        return [0.0, 1.0]
    share, spread = correct / n, z * z / n
    centre = (share + spread / 2) / (1 + spread)
    half = z * math.sqrt(share * (1 - share) / n + spread / (4 * n)) / (1 + spread)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def pair_rates(items, mirrors, family=None):
    """Ties and, over mirrored pairs whose items were both scored, both-correct / one-correct / both-wrong
    counts and rates (a context-blind model scores all one-correct)."""
    rows = {row["id"]: row for row in items if "id" in row and (family is None or row["family"] == family)}
    pairs = {tuple(sorted((name, mirrors[name]))) for name in rows if mirrors.get(name) in rows}
    counts = collections.Counter(sum(bool(rows[name]["correct"]) for name in pair) for pair in pairs)
    result = {"ties": sum(row["bits_good"] == row["bits_bad"] for row in rows.values()), "pairs": len(pairs)}
    for label, hits in (("both_correct", 2), ("one_correct", 1), ("both_wrong", 0)):
        result[label] = counts[hits]
        result[label + "_rate"] = counts[hits] / len(pairs) if pairs else None
    return result


def placed_reasoning(value, floor):
    """Accuracy placed from the floor (0) to all correct (100), clipped; a floor below chance counts as chance."""
    floor = max(floor, 0.5)
    return 100.0 * min(1.0, max(0.0, (value - floor) / (1.0 - floor))) if floor < 1.0 else 0.0


def split_entry(rows, mirrors):
    """{n, correct, accuracy, wilson, ties, pair rates} of scored item rows."""
    counts = {"n": len(rows), "correct": sum(bool(row["correct"]) for row in rows)}
    return {**counts, "accuracy": accuracy(counts), "wilson": wilson(counts["correct"], counts["n"]),
            **pair_rates(rows, mirrors)}


def sentence_row(report, floor_tally, mirrors=None, labels=None):
    """Per-family and overall accuracy (with Wilson interval, ties and mirrored-pair rates), bigram floor and
    placed reasoning score from a `hexweave score` report; `mirrors` maps item id to partner id, `labels` item
    id to its subset or sentiment label (families split by it carry `split`); each family gets its display
    name and `shortcut_suspect` (honey_pairs_report)."""
    empty = {"n": 0, "correct": 0}
    model, floor_reading = length_tallies(report.get("items", [])), length_tallies(floor_tally.get("items", []))

    def pick(readings, name, family):
        return readings[name]["overall"] if family is None else readings[name]["families"].get(family, empty)

    def entry(counts, floor, family=None):
        value = {**counts, "accuracy": accuracy(counts), "floor": accuracy(floor)}
        for name in ("per_byte", "equal_length"):
            there, base = pick(model, name, family), pick(floor_reading, name, family)
            value[name] = {"n": there["n"], "correct": there["correct"], "accuracy": accuracy(there),
                           "floor_correct": base["correct"], "floor": accuracy(base)}
        value.update(wilson=wilson(counts["correct"], counts["n"]),
                     **pair_rates(report.get("items", []), mirrors or {}, family))
        if family is not None:
            value.update(display=honey_pairs_report.DISPLAY_NAMES.get(family, family),
                         shortcut_suspect=honey_pairs_report.shortcut_suspect(value))
            split = honey_pairs_report.split_scores(report.get("items", []), labels or {}, family,
                                                    lambda rows: split_entry(rows, mirrors or {}))
            if split:
                value["split"] = split
        return {**value, "reason": placed_reasoning(value["accuracy"], value["floor"])}
    return {"overall": entry(report["overall"], floor_tally["overall"]),
            "families": {name: entry(report["families"][name], floor_tally["families"].get(name, empty), name)
                         for name in sorted(report["families"])}}


def score_binary(option):
    """The binary for `hexweave score`: the option, else the newest sentence-score build, else the release build."""
    if option:
        return pathlib.Path(option)
    built = sorted((DATA / "work/bins").glob("sentence-score-*.exe"), key=lambda path: path.stat().st_mtime)
    return built[-1] if built else DATA / "work/target/release/hexweave.exe"


def run_score(run, checkpoint, binary, items, preamble=None):
    """One `hexweave score` call on `items` (cwd the data root so config paths resolve); its report."""
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = OUT / f"pairs-{os.getpid()}.jsonl"
    pairs.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    command = [str(binary), "score", "--config", f"work/core-runs/{run}.json", "--checkpoint", checkpoint,
               "--input", str(pairs)] + (["--preamble-file", str(preamble)] if preamble else [])
    try:
        for attempt in range(4):    # retries: process start can fail (0xC0000142) while trainers load the machine
            done = subprocess.run(command, cwd=DATA, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace")
            if done.returncode == 0:
                break
            time.sleep(30 * (attempt + 1))
    finally:
        pairs.unlink(missing_ok=True)
    if done.returncode != 0:
        raise SystemExit(f"score failed (exit {done.returncode}): {done.stderr[-400:]} {done.stdout[-200:]}")
    return json.loads(done.stdout)


def merge_tallies(reports):
    """Sums the per-family and overall {n, correct} of several `score` reports."""
    rows = [{"family": name, "correct": index < counts["correct"]}
            for report in reports for name, counts in report["families"].items() for index in range(counts["n"])]
    return {**tally(rows), "items": [item for report in reports for item in report.get("items", [])]}


def timed_scores(run, checkpoint, binary, jobs):
    """Runs each (items, preamble) job; (reports, facts): seconds, continuations and the batching of each call."""
    started, reports = time.time(), []
    for items, preamble in jobs:
        reports.append(run_score(run, checkpoint, binary, items, preamble))
    facts = {"score_seconds": round(time.time() - started, 1),
             "continuations": 2 * sum(len(items) for items, _ in jobs),
             "batching": [report.get("batching") for report in reports]}
    return reports, facts


def sentence_scores(run, checkpoint, binary, fitted, padding, preambles, cross=False, all_registers=False,
                    pair_set=None):
    """Runs `hexweave score` on the pair items of the corpus's registers and places them against the
    bigram floor of the same items; in-register uses each register's own preamble, `cross` repeats it with
    the other register's, and `all_registers` adds the other items apart (the binary's fixed passage).
    `pair_set` defaults by register (pair_set_for) and is recorded in the row."""
    registers = list(preambles)
    pair_set = pair_set_for(registers, pair_set)
    items = load_pairs(pair_set)
    mirrors = {item["id"]: item["mirror"] for item in items if item.get("mirror")}
    labels = honey_pairs_report.labels_of(items)
    scored = [item for item in items if item["register"] in registers]
    floor = bigram_tally(scored, fitted["bigram"])
    by_register = {register: [item for item in scored if item["register"] == register] for register in registers}
    if padding == "fixed-passage":
        reports, facts = timed_scores(run, checkpoint, binary, [(scored, None)])
        row = sentence_row(reports[0], floor, mirrors, labels)
    else:
        jobs = [(by_register[register], preambles[register]["path"]) for register in registers]
        reports, facts = timed_scores(run, checkpoint, binary, jobs)
        row = sentence_row(merge_tallies(reports), floor, mirrors, labels)
        if cross and len(registers) == 2:
            others = [(by_register[register], preambles[honey_preamble.opposite(register)]["path"])
                      for register in registers]
            across, _ = timed_scores(run, checkpoint, binary, others)
            crossed = merge_tallies(across)
            row["cross"] = {"overall": {**crossed["overall"], "accuracy": accuracy(crossed["overall"])},
                            "accuracy_difference": row["overall"]["accuracy"] - accuracy(crossed["overall"]),
                            "by_register": {register: {"in": accuracy(tally_of(inside)),
                                                       "cross": accuracy(tally_of(outside))}
                                            for register, inside, outside in zip(registers, reports, across)}}
    row.update(binary=binary.name, registers=registers, items=len(scored), pair_set=pair_set_label(pair_set), **facts)
    rest = [item for item in items if item["register"] not in registers]
    if all_registers and rest:
        report = run_score(run, checkpoint, binary, rest)
        row["other_registers"] = {**sentence_row(report, bigram_tally(rest, fitted["bigram"])),
                                  "registers": sorted({item["register"] for item in rest}),
                                  "padding": "fixed-passage", "items": len(rest)}
    return row


def tally_of(report):
    """The overall {n, correct} of a `score` report."""
    return report["overall"]


def supports_prompt_file(binary):
    """Whether `binary complete` accepts --prompt-file (a pinned binary may predate it)."""
    done = subprocess.run([str(binary), "help"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return "--prompt-file" in done.stdout


def sample_text(binary, run, checkpoint, prompt, seed, prompt_file=None):
    """One nucleus sample (top-p 0.9, temperature 0.8) of 200 bytes after `prompt` or a prompt file."""
    source = ["--prompt-file", str(prompt_file)] if prompt_file else ["--prompt", prompt]
    command = [str(binary), "complete", "--config", f"work/core-runs/{run}.json", "--checkpoint", checkpoint,
               *source, "--max-new-bytes", str(SAMPLE_BYTES), "--top-p", "0.9", "--temperature", "0.8",
               "--seed", str(seed)]
    for attempt in range(4):    # retries: process start can fail while trainers load the machine
        done = subprocess.run(command, cwd=DATA, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if done.returncode == 0:
            break
        time.sleep(30 * (attempt + 1))
    if done.returncode != 0:
        raise SystemExit(f"complete failed (exit {done.returncode}): {done.stderr[-400:]} {done.stdout[-200:]}")
    reply = json.loads(done.stdout)
    return reply.get("completion") or reply.get("text") or reply.get("generated") or ""


def prompt_file(register, preamble):
    """Preamble bytes of `preamble` followed by the register's prompt text, written for --prompt-file."""
    path = preamble["path"].with_name(f"prompt-{register}-{preamble['sha256']}.bin")
    path.write_bytes(preamble["bytes"] + PROMPTS[register].encode())
    return path


def row_path(run, checkpoint, padding):
    """Rubric row file; in-register rows carry a -reg suffix so they never overwrite fixed-passage rows."""
    return OUT / f"{run}-{checkpoint}{'' if padding == 'fixed-passage' else '-reg'}.json"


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
    for line in (DATA / "work/core-runs" / run / "log.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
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


def score(run, checkpoint, binary=None, padding="in-register", cross=False, all_registers=False, pair_set=None):
    """Samples the checkpoint (the run's pinned binary when it accepts --prompt-file) and writes the row."""
    corpus = corpus_of(run)
    preambles = honey_preamble.load(corpus.train, CEILING_FROM, corpus.out)
    registers = tuple(preambles)
    fitted = fit(corpus)
    bounds = reference(fitted, corpus, registers)
    pinned = DATA / "work/core-runs" / run / "bin/hexweave.exe"
    tool = score_binary(binary)
    in_register = padding == "in-register"
    sampler = pinned if not in_register or supports_prompt_file(pinned) else tool
    anchors = int(checkpoint[1:])
    samples, started = [], time.time()
    for register in registers:
        file = prompt_file(register, preambles[register]) if in_register else None
        samples += [(register, sample_text(sampler, run, checkpoint, PROMPTS[register], seed, file))
                    for seed in SEEDS]
    raw = measure(samples, fitted)
    sentence = sentence_scores(run, checkpoint, tool, fitted, padding, preambles, cross, all_registers, pair_set)
    row = {"run": run, "checkpoint": checkpoint, "anchors": anchors, "padding": padding, "raw": raw,
           "reference_corpus": {"name": corpus.name, "train": str(corpus.train.relative_to(DATA)),
                                "fit_bytes": FIT_BYTES, "ceiling_from": CEILING_FROM,
                                "registers": list(registers),
                                "registers_dropped": honey_preamble.dropped(corpus.out)},
           "placed": language(raw, bounds), **log_facts(run, anchors),
           "sampling_seconds": round(time.time() - started), "sampling_binary": sampler.name,
           "examples": {register: text for register, text in samples[::len(SEEDS)]},
           "samples": [{"register": register, "seed": SEEDS[index % len(SEEDS)], "text": text}
                       for index, (register, text) in enumerate(samples)],
           "sentence": sentence}
    if in_register:
        row["preamble_sha256"] = {register: preambles[register]["sha256"] for register in preambles}
    if cross and in_register and len(registers) == 2:
        # A story prompt after an encyclopedia preamble: how much of the preceding document leaks in.
        file = prompt_file("story", preambles["wiki"])
        crossed = [("story", sample_text(sampler, run, checkpoint, PROMPTS["story"], seed, file)) for seed in SEEDS]
        row["register_cross"] = {"in": raw["register"], "cross": measure(crossed, fitted)["register"],
                                 "samples": [text for _, text in crossed]}
    OUT.mkdir(parents=True, exist_ok=True)
    row_path(run, checkpoint, padding).write_text(json.dumps(row, indent=1), encoding="utf-8")
    return row


def table(families=False):
    """One row per scored run; `families` adds its per-family lines (display names, sub-scores, shortcut flag)."""
    rows = [row for row in (json.loads(path.read_text(encoding="utf-8")) for path in sorted(OUT.glob("*-a0*.json")))
            if "run" in row]
    width = max((len(row["run"]) for row in rows), default=10)
    print(f"{'run':<{width}}  anchors  bits/byte  language  real  long  pairs  norep  regis  reason  sent-acc"
          "  train-min  anc/s  pad  n    ref  pairs")
    for row in rows:
        placed, bits = row["placed"], row.get("bits_per_byte")
        overall = (row.get("sentence") or {}).get("overall")
        reason = f"{overall['reason']:>6.0f}" if overall else f"{'-':>6}"
        sentence = f"{100 * overall['accuracy']:>8.1f}" if overall else f"{'-':>8}"
        minutes = (row.get("training_seconds") or 0) / 60
        print(f"{row['run']:<{width}}  {row['anchors']:>7}  "
              f"{(f'{bits:.3f}' if bits else '-'):>9}  {placed['language']:>8.1f}  "
              f"{placed['real_words']:>4.0f}  {placed['long_real_words']:>4.0f}  {placed['word_pairs']:>5.0f}  "
              f"{placed['no_repeats']:>5.0f}  {placed['register']:>5.0f}  {reason}  {sentence}  {minutes:>9.0f}  "
              f"{row.get('anchors_per_second') or 0:>5.1f}  "
              f"{'reg' if row.get('padding') == 'in-register' else 'fixed':<5} "
              f"{(row.get('sentence') or {}).get('items', '-'):<4} "
              f"{(row.get('reference_corpus') or {}).get('name', DEFAULT_CORPUS_NAME + '?')}  "
              f"{(row.get('sentence') or {}).get('pair_set', 'mixed-240-v1?')}")
        for line in honey_pairs_report.family_lines(row.get("sentence") or {}) if families else ():
            print(line)
    print("language and its parts: 0 = byte-bigram samples, 100 = real training text")
    print("reason: 0 = byte-bigram accuracy on the minimal pairs (chance if lower), 100 = all correct; "
          "sent-acc: raw % correct; pad: reg = in-register preambles, fixed = fixed passage "
          "(never compare across); n: pair items scored (story items only for a stories-only corpus); "
          "ref: reference corpus of the floor and ceiling (rows with different ref are not comparable; "
          "? = row predates the field, assumed the mixed corpus); pairs: pair set of sent-acc and reason "
          "(rows with different pair sets are not comparable)")


def judge_export(path, runs, checkpoint, padding="in-register"):
    """Blind, shuffled judge file of the runs' stored samples plus the floor and ceiling samples."""
    corpus = corpus_of(runs[0])
    assert all(corpus_of(run).name == corpus.name for run in runs), "judge-export runs differ in reference corpus"
    bounds = reference(fit(corpus), corpus, tuple(honey_preamble.load(corpus.train, CEILING_FROM, corpus.out)))
    groups = {}
    for run in runs:
        row = json.loads(row_path(run, checkpoint, padding).read_text(encoding="utf-8"))
        groups[f"{run}@{checkpoint}:{padding}"] = [
            {"register": sample["register"], "prompt": PROMPTS[sample["register"]], "text": sample["text"]}
            for sample in row["samples"]]
    groups["floor"] = [{"register": register, "prompt": PROMPTS[register], "text": text}
                       for register, text in bounds["floor_samples"]]
    groups["ceiling"] = [{"register": register, "prompt": prompt, "text": text}
                         for register, text, prompt in bounds["ceiling_samples"]]
    return honey_judge.export(groups, pathlib.Path(path))


def judge_import(ratings, key):
    """Writes per-source judged means into each run's row; returns them (floor and ceiling included)."""
    means = honey_judge.import_ratings(pathlib.Path(ratings), pathlib.Path(key))
    for source, value in means.items():
        if "@" in source:
            run, rest = source.split("@")
            checkpoint, padding = rest.split(":")
            path = row_path(run, checkpoint, padding)
            row = json.loads(path.read_text(encoding="utf-8"))
            row["judged"] = value
            path.write_text(json.dumps(row, indent=1), encoding="utf-8")
    return means


def main():
    """Parses the sub-command and runs it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    showing = commands.add_parser("reference")
    showing.add_argument("--corpus", default=DEFAULT_CORPUS_NAME, help="corpus name under work/corpora")
    scoring = commands.add_parser("score")
    scoring.add_argument("run")
    scoring.add_argument("--checkpoint", default=f"a{BENCH_ANCHORS:012d}")
    scoring.add_argument("--padding", choices=("in-register", "fixed-passage"), default="in-register")
    scoring.add_argument("--cross-register", action="store_true",
                         help="also run each register after the other's preamble (in-register only)")
    scoring.add_argument("--all-registers", action="store_true",
                         help="also score the items of registers the corpus lacks, apart (fixed passage)")
    scoring.add_argument("--pair-set", choices=sorted(PAIR_SETS),
                         help="pair set (default: story-360-v5 for a stories-only corpus, else mixed-240-v1)")
    scoring.add_argument("--score-binary", help="binary with `score` (default: newest work/bins/sentence-score-*.exe)")
    tabling = commands.add_parser("table")
    tabling.add_argument("--families", action="store_true", help="per-family lines under each run")
    exporting = commands.add_parser("judge-export")
    exporting.add_argument("out")
    exporting.add_argument("runs", nargs="+")
    exporting.add_argument("--checkpoint", default=f"a{BENCH_ANCHORS:012d}")
    exporting.add_argument("--padding", choices=("in-register", "fixed-passage"), default="in-register")
    importing = commands.add_parser("judge-import")
    importing.add_argument("ratings")
    importing.add_argument("key")
    arguments = parser.parse_args()
    if arguments.command == "reference":
        corpus = corpus_named(arguments.corpus)
        registers = tuple(honey_preamble.load(corpus.train, CEILING_FROM, corpus.out))
        print(json.dumps(reference(fit(corpus), corpus, registers), indent=1))
    elif arguments.command == "score":
        row = score(arguments.run, arguments.checkpoint, arguments.score_binary, arguments.padding,
                    arguments.cross_register and arguments.padding == "in-register", arguments.all_registers,
                    arguments.pair_set)
        print(json.dumps({key: row[key] for key in ("run", "anchors", "padding", "reference_corpus", "bits_per_byte", "placed", "sentence",
                                   "register_cross")
                          if key in row},
                         indent=1))
    elif arguments.command == "judge-export":
        print(json.dumps(judge_export(arguments.out, arguments.runs, arguments.checkpoint, arguments.padding), indent=1))
    elif arguments.command == "judge-import":
        print(json.dumps(judge_import(arguments.ratings, arguments.key), indent=1))
    else:
        table(arguments.families)


if __name__ == "__main__":
    sys.exit(main())
