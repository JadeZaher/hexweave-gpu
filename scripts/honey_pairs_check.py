"""Checks a minimal-pair set against the rules of its version (docs/pairs-v5-20261129.md, HONEY-GROUPS.md 18.5).

Usage (from the repository root):
  python -B scripts/honey_pairs_check.py [--set story-360-v5|story-360-v4|story-360-v3|story-360-v2|mixed-240-v1] [pairs.jsonl]
story-360-v5 (default): the v4 rules plus a `subset` per reference and contrast item, with minimum
same-gender reference and control contrast counts (docs/pairs-v5-20261129.md).
story-360-v4: the v3 rules plus first-gender and last-clause bands, an authored cause_effect sentiment
balance, a completion near-cue limit, candidates present and mirrored contexts distinct (docs/pairs-v4-20261129.md).
story-360-v3: the v2 rules plus mirroring, context repetition balance, shortcut-heuristic bands and
cue distance (scripts/honey_pairs_rules.py); family `pronoun_agreement` replaces `agreement`.
story-360-v2: 360 story items, 60 per family, good and bad of equal byte length, every word of the
context and both sides in the training vocabulary of the stories corpus, differing-word frequency ratio within
4.7, the byte-bigram floor of each family within 45-55%, the good side's differing words more frequent in
40-60% of a family's items, word_order pairs reordering the same words, and no context frame shared by more
than 3 items. mixed-240-v1: the earlier 240-item story/wiki set (length within 2 bytes, ratio within 5).
Prints per family the bigram floor, mean bigram bit difference and unigram share. Reads only train.txt.
"""
import argparse, collections, itertools, json, math, pathlib, re, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import honey_pairs_rules  # noqa: E402

FAMILIES = ("word_order", "agreement", "reference", "cause_effect", "contrast", "completion")
FAMILIES_V3 = ("word_order", "pronoun_agreement", "reference", "cause_effect", "contrast", "completion")
GATE_FAMILY = {"pronoun_agreement": "agreement"}   # the gate's "agreement" threshold applies to pronoun_agreement
FIELDS = {"id", "family", "register", "context", "good", "bad"}
CONTEXT_BYTES = (40, 160)
TEMPLATE_OVERLAP = 0.5      # contexts with word-set Jaccard overlap at or above this share a frame
RULES = {
    "mixed-240-v1": dict(per_family=40, registers=("story", "wiki"), length_slack=2, ratio_limit=5.0,
                         context_vocabulary=False, floor_band=None, unigram_band=None, template_limit=None,
                         corpus="mixed-tiny-wiki"),
    "story-360-v2": dict(per_family=60, registers=("story",), length_slack=0, ratio_limit=4.7,
                         context_vocabulary=True, floor_band=(0.45, 0.55), unigram_band=(0.40, 0.60),
                         template_limit=3, corpus="tinystories"),
}
RULES["story-360-v3"] = dict(
    RULES["story-360-v2"], families=FAMILIES_V3, fields=FIELDS | {"mirror", "cue"}, optional={"candidates"},
    strict_sides=True, mirrored=True, repetition_limit=4, function_limit=15,
    gender_band={"pronoun_agreement": (0.35, 0.65), "reference": (0.35, 0.65)}, recent_band={"reference": (0.40, 0.60)},
    cue_median={family: 25 for family in ("pronoun_agreement", "reference", "cause_effect")},
    far_words=4, far_items={"completion": 40})
RULES["story-360-v4"] = dict(
    RULES["story-360-v3"], optional={"candidates", "sentiment"},
    first_band={"pronoun_agreement": (0.35, 0.65), "reference": (0.35, 0.65)},
    last_clause_band={"pronoun_agreement": (0.0, 0.30)}, sentiment_limit={"cause_effect": 6},
    near_items={"completion": 20})
RULES["story-360-v5"] = dict(
    RULES["story-360-v4"], optional={"candidates", "sentiment", "subset"},
    subsets={"reference": ("name-repeat", "pronoun-link", "pronoun-gender", "same-gender"),
             "contrast": ("plain", "negated-cue", "control")},
    subset_minimum={"reference": {"same-gender": 20}, "contrast": {"control": 12}})


def words(text):
    """Lower-case letter runs, the unit the vocabulary and frequencies are counted in."""
    return re.findall(r"[a-z]+", text.lower())


def differing_words(good, bad):
    """The words only the good side has and the words only the bad side has."""
    only_good = list((collections.Counter(words(good)) - collections.Counter(words(bad))).elements())
    only_bad = list((collections.Counter(words(bad)) - collections.Counter(words(good))).elements())
    return only_good, only_bad


def log_count(word, counts):
    """Natural log of a word's training count, an unseen word counting as half."""
    return math.log(max(counts.get(word, 0), 0.5))


def frequency_ratio(good, bad, counts):
    """Max/min of the geometric-mean training counts of the words only one side has; 1.0 when none differ
    (a reordering), infinite when only one side has differing words (an added word matches nothing)."""
    sides = differing_words(good, bad)
    if not any(sides):
        return 1.0
    if not all(sides):
        return math.inf
    means = [math.exp(sum(log_count(word, counts) for word in side) / len(side)) for side in sides]
    return max(means) / max(min(means), 1e-9)


def unigram_favours_good(good, bad, counts):
    """True when the good side's differing words have the larger summed log-frequency; None when none differ."""
    sides = differing_words(good, bad)
    if not any(sides):
        return None
    return sum(log_count(word, counts) for word in sides[0]) > sum(log_count(word, counts) for word in sides[1])


def shared_frames(items, limit):
    """Problems for items whose context shares a frame (word-set Jaccard >= TEMPLATE_OVERLAP) with `limit` or
    more other items of the same family, i.e. a frame used by more than `limit` items."""
    neighbours = collections.defaultdict(set)
    for first, second in itertools.combinations(items, 2):
        if first.get("family") != second.get("family"):
            continue
        one, two = set(words(first["context"])), set(words(second["context"]))
        if len(one & two) / max(len(one | two), 1) >= TEMPLATE_OVERLAP:
            neighbours[first["id"]].add(second["id"])
            neighbours[second["id"]].add(first["id"])
    return [f"{name}: context frame shared with {sorted(others)} (more than {limit} items)"
            for name, others in sorted(neighbours.items()) if len(others) >= limit]


def item_problems(item, vocabulary, counts, rules):
    """Rule violations of one item that has exactly the required fields."""
    name, problems = item["id"], []
    if item["register"] not in rules["registers"]:
        problems.append(f"{name}: register must be one of {rules['registers']}")
    context, good, bad = (item[field].encode() for field in ("context", "good", "bad"))
    if not CONTEXT_BYTES[0] <= len(context) <= CONTEXT_BYTES[1]:
        problems.append(f"{name}: context is {len(context)} bytes, not {CONTEXT_BYTES[0]}-{CONTEXT_BYTES[1]}")
    if abs(len(good) - len(bad)) > rules["length_slack"]:
        problems.append(f"{name}: good {len(good)} and bad {len(bad)} bytes differ by more than {rules['length_slack']}")
    if good == bad:
        problems.append(f"{name}: good and bad are identical")
    fields = ("context", "good", "bad") if rules["context_vocabulary"] else ("good", "bad")
    unknown = sorted({word for field in fields for word in words(item[field])} - vocabulary)
    if unknown:
        problems.append(f"{name}: words outside the training vocabulary: {', '.join(unknown)}")
    if rules.get("strict_sides") and item["family"] != "word_order" and not all(differing_words(item["good"], item["bad"])):
        problems.append(f"{name}: both sides need differing words (the unigram and ratio rules would be vacuous)")
    if item["family"] == "word_order" and sorted(words(item["good"])) != sorted(words(item["bad"])):
        problems.append(f"{name}: word_order pairs must reorder the same words")
    ratio = frequency_ratio(item["good"], item["bad"], counts)
    if ratio > rules["ratio_limit"]:
        seen = [{word: counts.get(word, 0) for word in side} for side in differing_words(item["good"], item["bad"])]
        problems.append(f"{name}: differing-word frequency ratio {ratio:.1f} exceeds {rules['ratio_limit']}: "
                        f"good {seen[0]} bad {seen[1]}")
    return problems


def family_stats(items, counts, bits):
    """Per family: n, bigram floor (good side fewer bits), mean bad-minus-good bits, unigram share."""
    stats = {}
    for family in sorted({item["family"] for item in items}):
        rows = [item for item in items if item["family"] == family]
        differences = [bits(item["context"], item["bad"]) - bits(item["context"], item["good"]) for item in rows]
        favoured = [unigram_favours_good(item["good"], item["bad"], counts) for item in rows]
        decided = [value for value in favoured if value is not None]
        stats[family] = {"n": len(rows), "floor_correct": sum(value > 0 for value in differences),
                         "mean_difference": sum(differences) / len(rows),
                         "unigram_share": sum(decided) / len(decided) if decided else None,
                         "undecided": len(rows) - len(decided)}
    return stats


def band_problems(stats, rules):
    """Problems for families whose bigram floor or unigram share leaves the version's band."""
    problems = []
    for family, value in stats.items():
        if rules["floor_band"]:
            low, high = (math.ceil(rules["floor_band"][0] * value["n"]), math.floor(rules["floor_band"][1] * value["n"]))
            if not low <= value["floor_correct"] <= high:
                problems.append(f"family {family}: bigram floor {value['floor_correct']}/{value['n']} outside {low}-{high}")
        share = value["unigram_share"]
        if rules["unigram_band"] and family != "word_order" and (share is None or value["undecided"]):
            problems.append(f"family {family}: unigram share skips {value['undecided']} items without differing words")
        if rules["unigram_band"] and share is not None and not rules["unigram_band"][0] <= share <= rules["unigram_band"][1]:
            problems.append(f"family {family}: unigram share {share:.2f} outside {rules['unigram_band']}")
    return problems


def check(items, vocabulary, counts, rules, bits=None, families=None):
    """Returns (problems, stats): rule violations of the set and the per-family statistics (None without `bits`,
    a callable giving the bigram bits of a continuation after a context); v3 stats add the heuristic readings."""
    families = families or rules.get("families", FAMILIES)
    problems, total = [], rules["per_family"] * len(families)
    if len(items) != total:
        problems.append(f"expected {total} items, found {len(items)}")
    seen = collections.Counter(item.get("family") for item in items)
    problems += [f"family {family}: expected {rules['per_family']} items, found {seen[family]}"
                 for family in families if seen[family] != rules["per_family"]]
    problems += [f"unknown family {family!r}" for family in seen if family not in families]
    ids = collections.Counter(item.get("id") for item in items)
    problems += [f"duplicate id {name!r}" for name, count in ids.items() if count > 1]
    complete = [item for item in items if fields_ok(item, rules)]
    problems += [f"{item.get('id')}: fields must be {sorted(rules.get('fields', FIELDS))} (optional "
                 f"{sorted(rules.get('optional', ()))}; word_order without mirror and cue)"
                 for item in items if not fields_ok(item, rules)]
    for item in complete:
        problems += item_problems(item, vocabulary, counts, rules)
    if rules["template_limit"]:
        problems += shared_frames(complete, rules["template_limit"])
    stats = family_stats(complete, counts, bits) if bits else None
    if stats:
        problems += band_problems(stats, rules)
    elif rules["floor_band"] or rules["unigram_band"]:
        problems.append("bigram floor and unigram bands not checked: no bigram `bits` supplied")
    if rules.get("mirrored"):
        problems += honey_pairs_rules.mirror_problems(complete)
        problems += honey_pairs_rules.word_order_problems(complete, rules["function_limit"])
        readings, found = honey_pairs_rules.heuristic_stats(complete, rules)
        problems += found
        for family, value in (stats or {}).items():
            value.update(readings.get(family, {}))
    if rules.get("subsets"):
        problems += subset_problems(complete, rules)
    return problems, stats


def subset_problems(items, rules):
    """v5: every item of a family in `subsets` names one of its subsets, no other item has one, and each
    subset in `subset_minimum` holds at least that many items."""
    problems, counts = [], collections.Counter()
    for item in items:
        allowed = rules["subsets"].get(item["family"])
        if allowed is None and "subset" in item:
            problems.append(f"{item['id']}: family {item['family']} has no subsets")
        elif allowed is not None and item.get("subset") not in allowed:
            problems.append(f"{item['id']}: subset {item.get('subset')!r} must be one of {allowed}")
        counts[item["family"], item.get("subset")] += 1
    problems += [f"family {family}: subset {name} has {counts[family, name]} items, below {least}"
                 for family, minimum in rules.get("subset_minimum", {}).items()
                 for name, least in minimum.items() if counts[family, name] < least]
    return problems


def fields_ok(item, rules):
    """Required fields present and nothing beyond the optional ones; word_order items carry no mirror or cue."""
    required, optional = rules.get("fields", FIELDS), rules.get("optional", set())
    if item.get("family") == "word_order":
        required = required - {"mirror", "cue"}
    return required <= set(item) <= required | optional


def print_stats(name, corpus, items, stats, counts):
    """One line per family: floor, mean bits, unigram share, ratio max, and the v3 readings where present."""
    def percent(pair):
        return "-" if not pair else f"{pair[0]:.0%}/{pair[1]}"
    print(f"{name} on {corpus}: family  n  bigram-floor  mean-bits(bad-good)  unigram  ratio-max  repeat(good/bad)  "
          "nearest-gender  first-gender  last-clause  most-recent  cue-bytes(median/max)  cue-4+words  cue-final-4  "
          "sentiment(lexicon; authored good/bad/neutral)")
    for family, value in stats.items():
        ratios = [frequency_ratio(item["good"], item["bad"], counts) for item in items if item["family"] == family]
        share, repeat, cue = value["unigram_share"], value.get("repetition"), value.get("cue_bytes")
        print(f"{family:<17} {value['n']:>3}  {value['floor_correct']:>3} ({value['floor_correct'] / value['n']:.0%})  "
              f"{value['mean_difference']:>+8.3f}  {('-' if share is None else f'{share:.0%}'):>6}  {max(ratios):5.2f}  "
              f"{('-' if not repeat else f'{repeat[0]}/{repeat[1]}'):>7}  {percent(value.get('nearest_gender')):>8}  "
              f"{percent(value.get('first_gender')):>8}  {percent(value.get('last_clause')):>8}  "
              f"{percent(value.get('most_recent')):>8}  {('-' if not cue else f'{cue[0]:g}/{cue[1]}'):>8}  "
              f"{value.get('cue_far', '-'):>3}  {value.get('cue_near', '-'):>3}  "
              f"{percent((value['sentiment'], value['n']) if 'sentiment' in value else None)} "
              f"{'/'.join(map(str, value.get('sentiment_counts', ())))}")
    if "word_order" in stats:
        rows = [item for item in items if item["family"] == "word_order"]
        print(f"word_order bad sides ending in a function word: {honey_pairs_rules.function_endings(rows)}")


def main():
    """Loads the pairs and the training statistics, prints the verdict, exits 1 on any problem."""
    import honey_rubric
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs", nargs="?", help="pair file (default: the set's own file)")
    parser.add_argument("--set", choices=sorted(RULES), default="story-360-v5")
    parser.add_argument("--verbose", action="store_true", help="print every item's ratio and bigram difference")
    arguments = parser.parse_args()
    rules = RULES[arguments.set]
    path = pathlib.Path(arguments.pairs or honey_rubric.PAIR_SETS[arguments.set])
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    corpus = honey_rubric.corpus_named(rules["corpus"])
    fitted, counts = honey_rubric.fit(corpus), honey_rubric.word_counts(corpus)

    def bits(context, continuation):
        return honey_rubric.bigram_bits(context.encode(), continuation.encode(), fitted["bigram"])
    problems, stats = check(items, fitted["vocabulary"], counts, rules, bits)
    for problem in problems:
        print("FAIL", problem)
    print_stats(arguments.set, corpus.name, items, stats, counts)
    if arguments.verbose:
        for item in items:
            print(f"{item['id']:<8} {frequency_ratio(item['good'], item['bad'], counts):5.2f} "
                  f"{bits(item['context'], item['bad']) - bits(item['context'], item['good']):+6.2f}  "
                  f"{item['good']!r} / {item['bad']!r}")
    print("PASS" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
