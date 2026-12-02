"""Forecast probe: do greedy 32-byte forecasts from the full story differ from forecasts from the last 16 bytes?

Usage (from the repository root):
  python -B scripts/honey_forecast.py [run] [--checkpoint aNNNNNNNNNNNN] [--mined 60] [--ordinary 60]
                                      [--seed 1] [--binary exe] [--horizon 32] [--max-hours 5] [--jobs 2]
Positions come from the run corpus's train.txt only: a word start (the byte after a space) at least 512 bytes
into its story and at least 40 before the story's end. `mined` positions are drawn from mined-anchors-n16.bin
(little-endian u64 offsets of the predicted byte); `ordinary` positions are other word starts, not in the index.
Each position gets two forecasts of `--horizon` bytes, each from a full 4,095-byte prompt (so the binary adds no
held-out filler): `full` is the whole story up to the position, `short` the true last 16 bytes; both put the
same train filler (honey_reach.contexts) in front. Greedy decoding is `hexweave complete` with no --top-p
(src/main.rs: Decoder::Greedy; ties go to the lowest byte), --max-new-bytes N giving exactly N bytes.
Each call is cached under work/probes/forecast-cache-<run>-<checkpoint>-<key>/ so an interrupted run resumes.
Writes work/probes/forecast-<tag>-<checkpoint>.json. Design notes: scripts/AGENTS.md section honey_forecast.
"""
import argparse, array, concurrent.futures, hashlib, json, math, os, pathlib, random, re, statistics, subprocess
import sys, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import honey_reach, honey_rubric  # noqa: E402

VERSION = 1
WINDOW = 4095                    # the run's window: a prompt of this length leaves no room for held-out filler
SHORT_K = 16
MIN_STORY, MIN_AFTER = 512, 40
HORIZONS = (1, 2, 4, 8, 16, 32)
ARMS = ("full", "short")
CATEGORIES = ("word_first_cap", "word_first", "inside_word", "punctuation", "space", "none")


def exact_match_length(truth, forecast):
    """Bytes until the first mismatch (the shorter length when one is a prefix of the other)."""
    for index, (a, b) in enumerate(zip(truth, forecast)):
        if a != b:
            return index
    return min(len(truth), len(forecast))


def first_word(data):
    """First whitespace-delimited word of `data` (bytes), as text; '' when none."""
    words = data.decode("utf-8", errors="replace").split()
    return words[0] if words else ""


def normalized(word):
    """A word lower-cased with edge punctuation removed (for the same-story occurrence test)."""
    return re.sub(r"^\W+|\W+$", "", word.lower())


def recoverable(story_before, truth, full, short):
    """Truth-recoverable divergence: short's first word is wrong, the true word occurred earlier in the story,
    and full's first word is right."""
    true_word = first_word(truth)
    if not true_word or first_word(short) == true_word or first_word(full) != true_word:
        return False
    earlier = {normalized(w) for w in story_before.decode("utf-8", errors="replace").split()}
    return normalized(true_word) in earlier


def mismatch_category(truth, forecast):
    """Where the first mismatch falls, by the truth byte there: capitalised word start, word start, inside a word,
    punctuation or space; 'none' when the forecast matches the whole truth."""
    index = exact_match_length(truth, forecast)
    if index >= len(truth):
        return "none"
    char, previous = chr(truth[index]), (chr(truth[index - 1]) if index else " ")
    if char.isspace():
        return "space"
    if not (char.isalnum() or ord(char) > 127):
        return "punctuation"
    if previous.isalnum() or ord(previous) > 127:
        return "inside_word"
    return "word_first_cap" if char.isupper() else "word_first"


def mean_se(values):
    """(mean, standard error of the mean); se None below two values."""
    if not values:
        return None, None
    return statistics.fmean(values), (statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None)


def paired_z(first, second):
    """(mean difference, se, z) of first - second over pairs."""
    mean, se = mean_se([a - b for a, b in zip(first, second)])
    return mean, se, (mean / se if se else None)


def decodes(block):
    """True when `block` is valid UTF-8 (a prompt file must be)."""
    try:
        block.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def load_index(corpus_root, train_bytes):
    """Sorted mined offsets, after checking the sidecar describes this train.txt."""
    side = json.loads((corpus_root / "mined-anchors-n16.json").read_text())
    if side["train_bytes"] != train_bytes:
        raise SystemExit("mined index sidecar does not match train.txt")
    offsets = array.array("Q")
    offsets.frombytes((corpus_root / side["file"]).read_bytes())
    return offsets


def eligible(data, position, horizon):
    """A word start with at least MIN_STORY story bytes before and MIN_AFTER before the next separator."""
    if position < 1 or data[position - 1] != 32 or honey_reach.story_distance(data, position) < MIN_STORY:
        return False
    end = data.find(b"\x03", position)
    return end < 0 or end - position >= max(MIN_AFTER, horizon)


def build_prompts(data, position, generator):
    """({arm: prompt bytes}, filler_start, story_bytes) with one shared filler, or None when no valid filler is found."""
    story = honey_reach.story_distance(data, position)
    for _ in range(40):
        filler = generator.randrange(0, len(data) - WINDOW - 300)
        if abs(filler - position) < 2 * WINDOW:
            continue
        built = honey_reach.contexts(data, position, filler, ks=[SHORT_K], window=WINDOW, story=story)
        prompts = {"full": built["story"], "short": built[SHORT_K]}
        if all(decodes(p) for p in prompts.values()):
            return prompts, filler, story
    return None


def draw(data, candidates, count, seed, horizon, taken=()):
    """`count` seeded distinct eligible positions from `candidates` with their prompts (a cut keeps a prefix)."""
    generator, found, seen = random.Random(seed), [], set(taken)
    pool = list(candidates)
    generator.shuffle(pool)
    for position in pool:
        if position in seen or not eligible(data, position, horizon):
            continue
        built = build_prompts(data, position, generator)
        if built:
            seen.add(position)
            found.append({"position": position, "prompts": built[0], "story_bytes": built[2],
                          "truth": data[position:position + horizon]})
            if len(found) == count:
                return found
    raise SystemExit(f"only {len(found)} of {count} eligible positions found")


def ordinary_candidates(data, index, count, seed):
    """A seeded pool of word-start positions that are not in the mined index (over-drawn; `draw` filters)."""
    mined, generator = set(index), random.Random(seed + 1000)
    pool = []
    while len(pool) < 40 * count:
        position = generator.randrange(MIN_STORY, len(data) - 100)
        if data[position - 1] == 32 and position not in mined:
            pool.append(position)
    return pool


def cache_key(run, checkpoint, config_bytes, binary, horizon, seed):
    """Short hash of everything that changes a forecast call except the position and arm."""
    text = repr((VERSION, run, checkpoint, hashlib.sha256(config_bytes).hexdigest(), binary.name, horizon, WINDOW,
                 SHORT_K, seed))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def forecast(binary, run, checkpoint, prompt, horizon, scratch, name):
    """Greedy `horizon` bytes after `prompt` (bytes) from `hexweave complete`; retried when the process fails."""
    path = scratch / f"prompt-{name}.bin"
    path.write_bytes(prompt)
    command = [str(binary), "complete", "--config", f"work/core-runs/{run}.json", "--checkpoint", checkpoint,
               "--prompt-file", str(path), "--max-new-bytes", str(horizon)]
    try:
        for attempt in range(4):
            done = subprocess.run(command, cwd=honey_rubric.DATA, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace")
            if done.returncode == 0:
                return bytes(json.loads(done.stdout)["raw_bytes"])
            time.sleep(30 * (attempt + 1))
        raise SystemExit(f"complete failed (exit {done.returncode}): {done.stderr[-300:]}")
    finally:
        path.unlink(missing_ok=True)


def run_call(job, state):
    """Forecast for one (position, arm) job, read from the cache or computed and cached; (job, bytes, seconds)."""
    cache = state["cache"] / f"{job['position']}-{job['arm']}.json"
    if cache.exists():
        return job, bytes(json.loads(cache.read_text())["bytes"]), None
    started = time.time()
    out = forecast(state["binary"], state["run"], state["checkpoint"], job["prompt"], state["horizon"], state["cache"],
                   f"{job['position']}-{job['arm']}")
    cache.write_text(json.dumps({"bytes": list(out), "seconds": time.time() - started}))
    return job, out, time.time() - started


def run_all(jobs, state, workers, max_hours):
    """{(position, arm): bytes}; times the first uncached call, prints the estimate and cuts when over budget."""
    results, pending = {}, []
    for job in jobs:
        file = state["cache"] / f"{job['position']}-{job['arm']}.json"
        if file.exists():
            results[(job["position"], job["arm"])] = bytes(json.loads(file.read_text())["bytes"])
        else:
            pending.append(job)
    if pending:
        job, out, seconds = run_call(pending[0], state)
        results[(job["position"], job["arm"])] = out
        pending = pending[1:]
        estimate = seconds * (len(pending) + 1) / workers / 3600
        print(f"one call: {seconds:.1f}s; {len(pending) + 1} calls left, estimate {estimate:.2f} h "
              f"with {workers} concurrent", flush=True)
        if estimate > max_hours:
            raise SystemExit(f"estimate {estimate:.1f} h exceeds {max_hours} h: rerun with smaller --mined/--ordinary")
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for count, (job, out, _) in enumerate(pool.map(lambda j: run_call(j, state), pending), 1):
            results[(job["position"], job["arm"])] = out
            if count % 20 == 0:
                print(f"  {count}/{len(pending)} calls", flush=True)
    return results


def summarize(rows):
    """Metrics of one position set: rows are dicts with truth, full, short, story_before."""
    n = len(rows)
    exact = {arm: [exact_match_length(r["truth"], r[arm]) for r in rows] for arm in ARMS}
    word = {arm: [float(first_word(r[arm]) == first_word(r["truth"])) for r in rows] for arm in ARMS}
    summary = {"n": n, "exact_match_length": {}, "first_word_accuracy": {}, "byte_accuracy": {}, "agreement": {},
               "mismatch_category": {}}
    for arm in ARMS:
        summary["exact_match_length"][arm] = dict(zip(("mean", "se"), mean_se(exact[arm])))
        summary["first_word_accuracy"][arm] = dict(zip(("mean", "se"), mean_se(word[arm])))
        summary["byte_accuracy"][arm] = {h: mean_se([float(len(r[arm]) >= h and r[arm][h - 1] == r["truth"][h - 1])
                                                      for r in rows])[0] for h in HORIZONS}
        counts = [mismatch_category(r["truth"], r[arm]) for r in rows]
        summary["mismatch_category"][arm] = {c: counts.count(c) for c in CATEGORIES}
    summary["agreement"] = {h: statistics.fmean(len(r["full"]) >= h and len(r["short"]) >= h
                                                and r["full"][h - 1] == r["short"][h - 1] for r in rows)
                            for h in HORIZONS}
    summary["identical_all_bytes"] = statistics.fmean(r["full"] == r["short"] for r in rows)
    mean, se, z = paired_z(exact["full"], exact["short"])
    summary["paired_exact_match_full_minus_short"] = {"mean": mean, "se": se, "z": z}
    mean, se, z = paired_z(word["full"], word["short"])
    only_full = sum(a > b for a, b in zip(word["full"], word["short"]))
    only_short = sum(b > a for a, b in zip(word["full"], word["short"]))
    summary["paired_first_word_full_minus_short"] = {"mean": mean, "se": se, "z": z, "only_full_right": only_full,
                                                     "only_short_right": only_short}
    summary["recoverable_divergences"] = sum(recoverable(r["story_before"], r["truth"], r["full"], r["short"])
                                             for r in rows)
    return summary


def show(name, s):
    """Prints one set's table."""
    def f(cell):
        return f"{cell['mean']:.3f}({'n/a' if cell['se'] is None else format(cell['se'], '.3f')})"
    print(f"\n== {name} (n={s['n']}) ==  mean(se)")
    for arm in ARMS:
        print(f"{arm:5} exact-match length {f(s['exact_match_length'][arm])}  first-word acc "
              f"{f(s['first_word_accuracy'][arm])}")
    print("byte accuracy by horizon      " + " ".join(f"{h:>6}" for h in HORIZONS))
    for arm in ARMS:
        print(f"  {arm:5}                      " + " ".join(f"{s['byte_accuracy'][arm][h]:6.3f}" for h in HORIZONS))
    print("  full/short agreement        " + " ".join(f"{s['agreement'][h]:6.3f}" for h in HORIZONS))
    print(f"byte-identical over the whole forecast: {s['identical_all_bytes']:.3f}")
    for key in ("paired_exact_match_full_minus_short", "paired_first_word_full_minus_short"):
        p = s[key]
        extra = f" only-full-right {p['only_full_right']} only-short-right {p['only_short_right']}" if "only_full_right" in p else ""
        print(f"{key}: {p['mean']:+.3f} se {p['se'] if p['se'] is None else round(p['se'], 3)} z "
              f"{p['z'] if p['z'] is None else round(p['z'], 2)}{extra}")
    print(f"truth-recoverable divergences: {s['recoverable_divergences']} of {s['n']}")
    for arm in ARMS:
        print(f"first mismatch {arm:5}: {s['mismatch_category'][arm]}")


def main():
    """Runs the probe and writes the result."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", nargs="?", default="honey-st-s6-noscale-rate2x-full-20261129")
    parser.add_argument("--checkpoint", default="a000000098304")
    parser.add_argument("--mined", type=int, default=60)
    parser.add_argument("--ordinary", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--max-hours", type=float, default=5.0)
    parser.add_argument("--binary", default="work/bins/farkeys-0ce8f8e8b7d9.exe")
    arguments = parser.parse_args()
    if arguments.jobs > 2:
        raise SystemExit("at most 2 concurrent calls while training runs are live")
    root = honey_rubric.DATA
    binary = (root / arguments.binary).resolve()
    corpus = honey_rubric.corpus_of(arguments.run)
    data = corpus.train.read_bytes()
    index = load_index(corpus.train.parent, len(data))
    mined = draw(data, index, arguments.mined, arguments.seed, arguments.horizon)
    taken = {p["position"] for p in mined}
    ordinary = draw(data, ordinary_candidates(data, index, arguments.ordinary, arguments.seed), arguments.ordinary,
                    arguments.seed, arguments.horizon, taken)
    config_bytes = (root / "work/core-runs" / f"{arguments.run}.json").read_bytes()
    key = cache_key(arguments.run, arguments.checkpoint, config_bytes, binary, arguments.horizon, arguments.seed)
    out = root / "work/probes"
    cache = out / f"forecast-cache-{arguments.run}-{arguments.checkpoint}-{key}"
    cache.mkdir(parents=True, exist_ok=True)
    state = {"cache": cache, "binary": binary, "run": arguments.run, "checkpoint": arguments.checkpoint,
             "horizon": arguments.horizon}
    sets = {"mined": mined, "ordinary": ordinary}
    jobs = [{"position": p["position"], "arm": arm, "prompt": p["prompts"][arm]}
            for items in sets.values() for p in items for arm in ARMS]
    results = run_all(jobs, state, arguments.jobs, arguments.max_hours)
    report = {"run": arguments.run, "checkpoint": arguments.checkpoint, "binary": binary.name, "seed": arguments.seed,
              "horizon": arguments.horizon, "decoding": "greedy: complete without --top-p, --max-new-bytes N",
              "cache": cache.name, "sets": {}, "examples": []}
    for name, items in sets.items():
        rows = [{**p, "full": results[(p["position"], "full")], "short": results[(p["position"], "short")],
                 "story_before": data[p["position"] - p["story_bytes"]:p["position"]]} for p in items]
        report["sets"][name] = summarize(rows)
        show(name, report["sets"][name])
        if name == "mined":
            def text(b):
                return b.decode("utf-8", errors="replace")
            report["examples"] = [{"position": r["position"], "context_tail": text(r["story_before"][-60:]),
                                   "truth": text(r["truth"]), "full": text(r["full"]), "short": text(r["short"])}
                                  for r in rows[:8]]
    print("\nmined examples (context tail | truth | full | short)")
    for e in report["examples"]:
        print(f"  ...{e['context_tail']!r}\n    truth {e['truth']!r}\n    full  {e['full']!r}\n    short {e['short']!r}")
    path = out / f"forecast-s6-{arguments.checkpoint[-5:]}.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
