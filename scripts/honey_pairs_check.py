"""Checks a minimal-pair set against the rules of its version (docs/pairs-v2-20261129.md, HONEY-GROUPS.md 18.5).

Usage (from the repository root):
  python -B scripts/honey_pairs_check.py [--set story-360-v2|mixed-240-v1] [pairs.jsonl] [--verbose]
story-360-v2 (default): 360 story items, 60 per family, good and bad of equal byte length, every word of the
context and both sides in the training vocabulary of the stories corpus, differing-word frequency ratio within
4.7, the byte-bigram floor of each family within 45-55%, the good side's differing words more frequent in
40-60% of a family's items, word_order pairs reordering the same words, and no context frame shared by more
than 3 items. mixed-240-v1: the earlier 240-item story/wiki set (length within 2 bytes, ratio within 5).
Prints per family the bigram floor, mean bigram bit difference and unigram share. Reads only train.txt.
"""
import argparse, collections, itertools, json, math, pathlib, re, sys

FAMILIES = ("word_order", "agreement", "reference", "cause_effect", "contrast", "completion")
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
    """Max/min of the geometric-mean training counts of the words only one side has; 1.0 when none differ."""
    sides = differing_words(good, bad)
    if not all(sides):
        return 1.0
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
                         "unigram_share": sum(decided) / len(decided) if decided else None}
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
        if rules["unigram_band"] and share is not None and not rules["unigram_band"][0] <= share <= rules["unigram_band"][1]:
            problems.append(f"family {family}: unigram share {share:.2f} outside {rules['unigram_band']}")
    return problems


def check(items, vocabulary, counts, rules, bits=None, families=FAMILIES):
    """Returns (problems, stats): rule violations of the set and the per-family statistics (None without `bits`,
    a callable giving the bigram bits of a continuation after a context)."""
    problems, total = [], rules["per_family"] * len(families)
    if len(items) != total:
        problems.append(f"expected {total} items, found {len(items)}")
    seen = collections.Counter(item.get("family") for item in items)
    problems += [f"family {family}: expected {rules['per_family']} items, found {seen[family]}"
                 for family in families if seen[family] != rules["per_family"]]
    problems += [f"unknown family {family!r}" for family in seen if family not in families]
    ids = collections.Counter(item.get("id") for item in items)
    problems += [f"duplicate id {name!r}" for name, count in ids.items() if count > 1]
    complete = [item for item in items if set(item) == FIELDS]
    problems += [f"{item.get('id')}: fields must be exactly {sorted(FIELDS)}" for item in items if set(item) != FIELDS]
    for item in complete:
        problems += item_problems(item, vocabulary, counts, rules)
    if rules["template_limit"]:
        problems += shared_frames(complete, rules["template_limit"])
    stats = family_stats(complete, counts, bits) if bits else None
    if stats:
        problems += band_problems(stats, rules)
    return problems, stats


def main():
    """Loads the pairs and the training statistics, prints the verdict, exits 1 on any problem."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import honey_rubric
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs", nargs="?", help="pair file (default: the set's own file)")
    parser.add_argument("--set", choices=sorted(RULES), default="story-360-v2")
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
    print(f"{arguments.set} on {corpus.name}: family  n  bigram-floor  mean-bits(bad-good)  unigram-share  ratio-max")
    for family, value in stats.items():
        ratios = [frequency_ratio(item["good"], item["bad"], counts) for item in items if item["family"] == family]
        share = value["unigram_share"]
        print(f"{family:<13} {value['n']:>3}  {value['floor_correct']:>3} ({value['floor_correct'] / value['n']:.0%})  "
              f"{value['mean_difference']:>+8.3f}  {('-' if share is None else f'{share:.0%}'):>6}  {max(ratios):.2f}")
    if arguments.verbose:
        for item in items:
            print(f"{item['id']:<8} {frequency_ratio(item['good'], item['bad'], counts):5.2f} "
                  f"{bits(item['context'], item['bad']) - bits(item['context'], item['good']):+6.2f}  "
                  f"{item['good']!r} / {item['bad']!r}")
    print("PASS" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
