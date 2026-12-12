"""Cue effect against the gap between the cue word and the decided word, on synthetic mirrored twins.

Twins A and B share one context except for the cue word (equal byte length) and swap their continuations.
`gap_bytes` is len(context) - end of the cue, i.e. the bytes between the cue's last byte and the
continuation's leading space. Constructions: `pronoun` (name -> herself/himself, her/his) and `animal`
(equal-length animal noun -> the sound or motion it makes). Scoring reuses `honey_rubric.run_score` behind the
run's in-register story preamble (`--preamble-file`). Effect = (margin_A + margin_B) / 2 with
margin = bits_bad - bits_good (as `honey_cue_effect.py`); blind preference = |margin_A - margin_B| / 2.
Usage: honey_cue_gap.py <run> --checkpoint aNNNNNNNNNNNN --score-binary <exe> [--out path]
"""
import argparse, collections, json, pathlib, random, re, statistics, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import honey_preamble, honey_rubric  # noqa: E402

TARGET_GAPS = (2, 6, 12, 20, 32, 48, 80, 128)
PAIRS_PER_GAP = 20
CHUNK = 40
GIRLS_BOYS = [("Lily", "Tony"), ("Anna", "Jack"), ("Emma", "Luke"), ("Mia", "Ben"), ("Sara", "Paul"),
              ("Rose", "Adam"), ("Kate", "Mark"), ("Lucy", "John")]
ANIMALS = [("cat", "dog", " meowed.", " barked."), ("duck", "frog", " quacked.", " croaked."),
           ("bird", "fish", " flew away.", " swam away."), ("cow", "pig", " mooed.", " oinked."),
           ("lamb", "bear", " bleated.", " growled."), ("bee", "ant", " buzzed.", " crawled.")]
REFLEXIVE_CORES = ["hurt", "cut", "hit", "saw", "knew", "was proud of", "looked at", "laughed at", "walked home by"]
POSSESSIVE_CORES = [("picked up", "bag"), ("lost", "hat"), ("got", "bat"), ("put on", "coat"), ("found", "ball"),
                    ("took", "toy"), ("got", "cup"), ("held", "book"), ("dropped", "key")]
ANIMAL_CORES = ["too", "also", "just", "then", "later", "again", "soon", "once more"]
FILLER_PIECES = ["after a long walk in the park", "on a warm and sunny day", "with a big smile",
                 "while the wind blew softly", "in the green garden near the river", "before the sun went down",
                 "with a bag full of apples", "on the way to the little shop", "under the tall old tree",
                 "at the end of the rainy week", "in the small blue room", "after the loud bell rang",
                 "near the quiet pond", "on the first day of spring", "as the clouds moved above",
                 "with a red kite in the sky", "beside the old wooden gate", "after a cup of warm milk"]
OPENING_PIECE = "who lived near the old red barn"
GENDERED = set("she her hers herself he him his himself mother father mom mum dad mommy daddy grandma grandpa "
               "grandmother grandfather boy girl man woman men women lady gentleman king queen prince princess "
               "sister brother son daughter aunt uncle wife husband mr mrs miss".split())
ANIMAL_WORDS = {word for pair in ANIMALS for word in pair[:2]} | {"bird", "birds", "fish", "dog", "cat"}


def words_of(text):
    """Lowercase word tokens of `text`."""
    return re.findall(r"[a-z]+", text.lower())


def build_filler(rng, pieces):
    """Comma-wrapped neutral clauses (empty for no pieces); the opening clause, if chosen, goes first."""
    if not pieces:
        return ""
    ordered = sorted(pieces, key=lambda piece: (piece != OPENING_PIECE, rng.random()))
    return ", " + ", ".join(ordered) + ","


def choose_context(rng, cores, target, taken, salt):
    """The (core, filler) whose gap is nearest `target` among random compositions, not already `taken`."""
    best = None
    for _ in range(400):
        core = rng.choice(cores)
        count = rng.randint(0, 6)
        pieces = rng.sample(FILLER_PIECES + [OPENING_PIECE], count) if count else []
        filler = build_filler(rng, pieces)
        text = core[0] if isinstance(core, tuple) else core
        gap = len(filler) + 1 + len(text)
        key = (salt, core, filler)
        if key in taken:
            continue
        if best is None or abs(gap - target) < best[0]:
            best = (abs(gap - target), core, filler, key)
            if best[0] == 0:
                break
    taken.add(best[3])
    return best[1], best[2]


def twin_items(construction, target, index, rng, taken):
    """Two mirrored items (A, B) of one twin pair, aligned byte for byte except the cue."""
    stem = f"gap_{construction}_{target:03d}_{index:02d}"
    if construction == "pronoun":
        girl, boy = (name.strip() for name in GIRLS_BOYS[(index // 2) % len(GIRLS_BOYS)])
        reflexive = index % 2 == 0
        cores = REFLEXIVE_CORES if reflexive else POSSESSIVE_CORES
        core, filler = choose_context(rng, cores, target, taken, index // 2)
        verb, noun = (core, None) if reflexive else core
        template = "{cue}" + filler + " " + verb
        endings = (" herself.", " himself.") if reflexive else (f" her {noun}.", f" his {noun}.")
        cues = (girl, boy)
    else:
        first, second, first_sound, second_sound = ANIMALS[index % len(ANIMALS)]
        core, filler = choose_context(rng, ANIMAL_CORES, target, taken, index)
        template = "The {cue}" + filler + " " + core
        endings, cues = (first_sound, second_sound), (first, second)
    items = []
    for side, other in ((0, 1), (1, 0)):
        context = template.replace("{cue}", cues[side])
        items.append({"id": f"{stem}{'ab'[side]}", "family": f"gap_{construction}_{target:03d}",
                      "register": "story", "context": context, "good": endings[side], "bad": endings[other],
                      "mirror": f"{stem}{'ab'[other]}", "cue": cues[side],
                      "gap_bytes": len(context) - context.index(cues[side]) - len(cues[side])})
    return items


def validate(items, construction, target):
    """Asserts twin alignment, swapped continuations, a single cue and a gender-free filler."""
    by_id = {item["id"]: item for item in items}
    names = {name.strip().lower() for pair in GIRLS_BOYS for name in pair}
    for item in items:
        twin = by_id[item["mirror"]]
        assert twin["mirror"] == item["id"] and (twin["good"], twin["bad"]) == (item["bad"], item["good"])
        assert item["context"].replace(item["cue"], "#") == twin["context"].replace(twin["cue"], "#")
        assert len(item["cue"]) == len(twin["cue"]) and item["cue"] != twin["cue"]
        assert len(item["context"]) == len(twin["context"])
        assert words_of(item["context"]).count(item["cue"].lower()) == 1
        after = item["context"][item["context"].index(item["cue"]) + len(item["cue"]):]
        tokens = set(words_of(after))
        assert not tokens & GENDERED and not tokens & names, (item["id"], after)
        if construction == "animal":
            assert not tokens & ANIMAL_WORDS, (item["id"], after)
        assert item["gap_bytes"] == len(after) and abs(item["gap_bytes"] - target) <= max(9, 0.2 * target), item


def generate(gaps=TARGET_GAPS, pairs=PAIRS_PER_GAP):
    """All twin items, per construction and target gap, with validation; the first 20 pairs never change."""
    items = []
    for construction in ("pronoun", "animal"):
        for target in gaps:
            rng, taken, batch = random.Random(f"{construction}-{target}"), set(), []
            for index in range(pairs):
                batch += twin_items(construction, target, index, rng, taken)
            validate(batch, construction, target)
            items += batch
    return items


def story_preamble(run):
    """Path of the run's cached in-register story preamble; refuses held-out paths."""
    corpus = honey_rubric.corpus_of(run)
    preambles = honey_preamble.load(corpus.train, honey_rubric.CEILING_FROM, corpus.out)
    if "story" not in preambles:
        raise SystemExit(f"no story preamble for {run}; registers: {sorted(preambles)}")
    path = preambles["story"]["path"]
    if "heldout" in str(path).lower() or "heldout" in str(corpus.train).lower():
        raise SystemExit("refused: held-out text is never read")
    return path, preambles["story"]["sha256"]


def score_items(run, checkpoint, binary, items, preamble):
    """Scores `items` in sequential chunks of at most CHUNK; maps id -> scored item."""
    scored = {}
    for start in range(0, len(items), CHUNK):
        report = honey_rubric.run_score(run, checkpoint, binary, items[start:start + CHUNK], preamble)
        scored.update({entry["id"]: entry for entry in report["items"]})
        print(f"scored {min(start + CHUNK, len(items))}/{len(items)}", file=sys.stderr, flush=True)
    return scored


def summarize(items, scored):
    """Per family: twin-pair effect, blind preference and counts, plus the mean exact gap."""
    rows = collections.defaultdict(list)
    for item in items:
        if item["id"] < item["mirror"] and item["id"] in scored and item["mirror"] in scored:
            margins = [scored[key]["bits_bad"] - scored[key]["bits_good"] for key in (item["id"], item["mirror"])]
            rows[item["family"]].append((margins, item["gap_bytes"]))
    summary = {}
    for family, pairs in sorted(rows.items()):
        effects = [sum(m) / 2 for m, _ in pairs]
        error = statistics.stdev(effects) / len(effects) ** 0.5 if len(effects) > 1 else 0.0
        summary[family] = {"pairs": len(pairs), "effect": statistics.mean(effects), "effect_se": error,
                           "positive": sum(1 for e in effects if e > 0),
                           "both_right": sum(1 for m, _ in pairs if m[0] > 0 and m[1] > 0),
                           "blind": statistics.mean(abs(m[0] - m[1]) / 2 for m, _ in pairs),
                           "gap_mean": statistics.mean(g for _, g in pairs),
                           "gap_min": min(g for _, g in pairs), "gap_max": max(g for _, g in pairs)}
    return summary


def print_table(summary):
    """Compact table: one row per construction and target gap."""
    print(f"{'family':18}{'gap(min-max)':>14}{'effect bits':>18}{'pos':>7}{'both':>6}{'|blind|':>9}")
    for family, row in summary.items():
        gap = f"{row['gap_mean']:.0f}({row['gap_min']}-{row['gap_max']})"
        print(f"{family:18}{gap:>14}{row['effect']:+9.3f}±{row['effect_se']:.3f}"
              f"{row['positive']:4d}/{row['pairs']:<2d}{row['both_right']:5d}{row['blind']:9.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--score-binary", required=True)
    parser.add_argument("--out")
    parser.add_argument("--max-gap", type=int, help="skip target gaps above this (short-window runs)")
    parser.add_argument("--pairs", type=int, default=PAIRS_PER_GAP, help="twin pairs per gap cell")
    args = parser.parse_args()
    out = pathlib.Path(args.out) if args.out else (
        honey_rubric.DATA / "work/probes" / f"cue-gap-{args.run}-{args.checkpoint}.json")
    if any("heldout" in str(path).lower() for path in (out, args.score_binary)):
        raise SystemExit("refused: held-out text is never read")
    items = generate(tuple(gap for gap in TARGET_GAPS if args.max_gap is None or gap <= args.max_gap), args.pairs)
    preamble, digest = story_preamble(args.run)
    scored = score_items(args.run, args.checkpoint, pathlib.Path(args.score_binary), items, preamble)
    summary = summarize(items, scored)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run": args.run, "checkpoint": args.checkpoint, "binary": args.score_binary,
                               "preamble_sha256": digest, "summary": summary,
                               "items": [{**item, "bits_good": scored[item["id"]]["bits_good"],
                                          "bits_bad": scored[item["id"]]["bits_bad"]} for item in items]},
                              indent=1), encoding="utf-8")
    print_table(summary)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
