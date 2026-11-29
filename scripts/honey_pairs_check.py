"""Checks datasets/rubric/minimal_pairs.jsonl against the rules of docs/HONEY-GROUPS.md 18.5.

Usage (from the repository root):
  python -B scripts/honey_pairs_check.py [pairs.jsonl] [--ratio-limit 5] [--verbose]
Rules: 240 items, a story or wiki register on each, 40 in each of six families, unique ids, context 40-160 bytes, good and bad within
2 bytes of each other, every continuation word in the training vocabulary, word_order pairs
reorder the same words, and the words that differ between good and bad have mean training
frequencies within `--ratio-limit` of each other. Reads only the public training text.
"""
import argparse, collections, json, math, pathlib, re, sys

FAMILIES = ("word_order", "agreement", "reference", "cause_effect", "contrast", "completion")
PER_FAMILY = 40
FIELDS = {"id", "family", "register", "context", "good", "bad"}
REGISTERS = ("story", "wiki")
CONTEXT_BYTES = (40, 160)
LENGTH_SLACK = 2


def words(text):
    """Lower-case letter runs, the unit the vocabulary and frequencies are counted in."""
    return re.findall(r"[a-z]+", text.lower())


def differing_words(good, bad):
    """The words only the good side has and the words only the bad side has."""
    only_good = list((collections.Counter(words(good)) - collections.Counter(words(bad))).elements())
    only_bad = list((collections.Counter(words(bad)) - collections.Counter(words(good))).elements())
    return only_good, only_bad


def frequency_ratio(good, bad, counts):
    """Max/min of the geometric-mean training counts of the words only one side has; 1.0 when none differ."""
    sides = differing_words(good, bad)
    if not all(sides):
        return 1.0
    means = [math.exp(sum(math.log(max(counts.get(word, 0), 0.5)) for word in side) / len(side)) for side in sides]
    return max(means) / max(min(means), 1e-9)


def check(items, vocabulary, counts, ratio_limit=5.0, per_family=PER_FAMILY, families=FAMILIES):
    """Returns (problems, ratios): a list of rule violations and the frequency ratio of each item."""
    problems, ratios = [], {}
    total = per_family * len(families)
    if len(items) != total:
        problems.append(f"expected {total} items, found {len(items)}")
    seen = collections.Counter(item.get("family") for item in items)
    for family in families:
        if seen[family] != per_family:
            problems.append(f"family {family}: expected {per_family} items, found {seen[family]}")
    for family in seen:
        if family not in families:
            problems.append(f"unknown family {family!r}")
    ids = collections.Counter(item.get("id") for item in items)
    problems += [f"duplicate id {name!r}" for name, count in ids.items() if count > 1]
    for item in items:
        name = item.get("id")
        if set(item) != FIELDS:
            problems.append(f"{name}: fields must be exactly {sorted(FIELDS)}")
            continue
        if item["register"] not in REGISTERS:
            problems.append(f"{name}: register must be one of {REGISTERS}")
        context, good, bad = (item[field].encode() for field in ("context", "good", "bad"))
        if not CONTEXT_BYTES[0] <= len(context) <= CONTEXT_BYTES[1]:
            problems.append(f"{name}: context is {len(context)} bytes, not {CONTEXT_BYTES[0]}-{CONTEXT_BYTES[1]}")
        if abs(len(good) - len(bad)) > LENGTH_SLACK:
            problems.append(f"{name}: good {len(good)} and bad {len(bad)} bytes differ by more than {LENGTH_SLACK}")
        if good == bad:
            problems.append(f"{name}: good and bad are identical")
        unknown = sorted({word for text in (item["good"], item["bad"]) for word in words(text)} - vocabulary)
        if unknown:
            problems.append(f"{name}: words outside the training vocabulary: {', '.join(unknown)}")
        if item["family"] == "word_order" and sorted(words(item["good"])) != sorted(words(item["bad"])):
            problems.append(f"{name}: word_order pairs must reorder the same words")
        ratios[name] = frequency_ratio(item["good"], item["bad"], counts)
        if ratios[name] > ratio_limit:
            seen_counts = [{word: counts.get(word, 0) for word in side} for side in differing_words(item["good"], item["bad"])]
            problems.append(f"{name}: differing-word frequency ratio {ratios[name]:.1f} exceeds {ratio_limit}: "
                            f"good {seen_counts[0]} bad {seen_counts[1]}")
    return problems, ratios


def main():
    """Loads the pairs and the training statistics, prints the verdict, exits 1 on any problem."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import honey_rubric
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs", nargs="?", default=str(honey_rubric.PAIRS))
    parser.add_argument("--ratio-limit", type=float, default=5.0)
    parser.add_argument("--verbose", action="store_true", help="print every item's ratio")
    arguments = parser.parse_args()
    lines = pathlib.Path(arguments.pairs).read_text(encoding="utf-8").splitlines()
    items = [json.loads(line) for line in lines if line.strip()]
    problems, ratios = check(items, honey_rubric.fit()["vocabulary"], honey_rubric.word_counts(),
                             arguments.ratio_limit)
    for problem in problems:
        print("FAIL", problem)
    by_family = collections.defaultdict(list)
    for item in items:
        by_family[item["family"]].append(ratios.get(item["id"], 0.0))
    for family, values in by_family.items():
        values.sort()
        print(f"{family:<13} n={len(values):>3}  ratio median {values[len(values) // 2]:.2f}  max {values[-1]:.2f}")
    if arguments.verbose:
        for item in items:
            print(f"{item['id']:<16} {ratios.get(item['id'], 0.0):6.2f}  {item['good']!r} / {item['bad']!r}")
    print("PASS" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
