"""Set-level rules of story-360-v3 pairs: mirroring, context repetition, shortcut heuristics, cue distance.

Used by scripts/honey_pairs_check.py; rationale and bands in docs/pairs-v3-20261129.md.
"""
import collections, re, statistics

MALE = {"he", "him", "his", "himself", "boy", "man", "dad", "father", "brother", "grandpa", "king", "prince",
        "son", "uncle", "tom", "ben", "sam", "max", "tim", "jack", "bob", "joe", "leo", "dan"}
FEMALE = {"she", "her", "hers", "herself", "girl", "woman", "mom", "mother", "sister", "grandma", "queen",
          "princess", "daughter", "aunt", "lady", "lily", "mia", "anna", "kate", "sara", "amy", "lucy", "sue",
          "jane", "emma", "zoe", "ann"}
FUNCTION_WORDS = {"the", "a", "an", "with", "on", "in", "to", "of", "at", "by", "for", "and", "or", "but", "his",
                  "her", "its", "their", "my", "some", "all", "into", "under", "over", "from", "it", "him", "them",
                  "he", "she", "they", "was", "were", "is", "very", "each", "many", "up", "down", "off", "after",
                  "until", "inside", "there", "that", "this", "then", "out", "around", "near", "back"}
POSITIVE = {"happy", "fun", "good", "great", "kind", "love", "loved", "liked", "nice", "sunny", "warm", "safe",
            "proud", "smiled", "laughed", "glad", "best", "new", "helped", "shared", "found", "won", "gift", "party",
            "cake", "candy", "hug", "play", "played", "better", "well", "strong", "fine", "tasty", "ready",
            "wonderful", "early", "energy", "sweet", "brave", "fresh", "funny", "soft", "slept", "friend", "cocoa"}
NEGATIVE = {"sad", "bad", "sick", "hurt", "cold", "broke", "broken", "lost", "forgot", "angry", "mad", "scared",
            "afraid", "cried", "crying", "rain", "rained", "storm", "dark", "tired", "hungry", "late", "mess",
            "dirty", "wet", "dead", "sorry", "alone", "lonely", "fell", "mud", "hole", "black", "nothing", "sighed",
            "slow", "missed", "thirsty", "sticky", "stuck", "poor", "noise", "loud", "cough", "sleepy", "awful",
            "dried", "too", "rude", "breath", "ache", "chewed", "not", "no", "cry"}


def words(text):
    """Lower-case letter runs."""
    return re.findall(r"[a-z]+", text.lower())


def differing(good, bad):
    """The words only the good side has and the words only the bad side has."""
    one, two = collections.Counter(words(good)), collections.Counter(words(bad))
    return list((one - two).elements()), list((two - one).elements())


def shared_ending(first, second):
    """The longest common byte suffix of two contexts."""
    first, second = first.encode(), second.encode()
    size = 0
    while size < min(len(first), len(second)) and first[-1 - size] == second[-1 - size]:
        size += 1
    return first[len(first) - size:].decode(errors="replace")


def mirror_problems(items):
    """Every non-word_order item needs a partner (`mirror`) of its family with the continuations swapped and a
    shared context ending of at least 4 bytes holding one whole word; word_order items have no partner."""
    by_id, problems = {item["id"]: item for item in items}, []
    for item in items:
        name, partner = item["id"], by_id.get(item.get("mirror"))
        if item["family"] == "word_order":
            if "mirror" in item:
                problems.append(f"{name}: word_order items are not mirrored")
            continue
        if partner is None or partner.get("mirror") != name or partner["family"] != item["family"]:
            problems.append(f"{name}: unpaired (mirror {item.get('mirror')!r} must name a same-family partner naming it back)")
            continue
        if (partner["good"], partner["bad"]) != (item["bad"], item["good"]):
            problems.append(f"{name}: mirror {partner['id']} must have the continuations swapped")
        ending = shared_ending(item["context"], partner["context"])
        if len(ending.encode()) < 4 or not re.search(r"[^A-Za-z'][A-Za-z]+", ending):
            problems.append(f"{name}: shared context ending with {partner['id']} is {ending!r}, not a whole word of 4+ bytes")
    return problems


def word_order_problems(items, function_limit):
    """word_order: the first word (with its case) stays first, both sides end in the same punctuation, and at
    most `function_limit` bad sides end in a function word."""
    rows = [item for item in items if item["family"] == "word_order"]
    problems = []
    for item in rows:
        good, bad = item["good"].split(), item["bad"].split()
        if not good or not bad or good[0] != bad[0]:
            problems.append(f"{item['id']}: word_order must keep the first word first")
        if item["good"][-1:] != item["bad"][-1:] or item["good"][-1:].isalnum():
            problems.append(f"{item['id']}: word_order sides must end in the same punctuation")
    ending = function_endings(rows)
    if function_limit is not None and ending > function_limit:
        problems.append(f"family word_order: {ending} bad sides end in a function word (limit {function_limit})")
    return problems


def function_endings(rows):
    """Number of word_order bad sides whose last word is a function word."""
    return sum(bool(words(item["bad"])) and words(item["bad"])[-1] in FUNCTION_WORDS for item in rows)


def repetition(rows):
    """(good, bad): items whose good-side (bad-side) differing words appear in the context."""
    good = bad = 0
    for item in rows:
        context, (only_good, only_bad) = set(words(item["context"])), differing(item["good"], item["bad"])
        good += bool(context & set(only_good))
        bad += bool(context & set(only_bad))
    return good, bad


def gender(word):
    """'m', 'f' or None."""
    return "m" if word in MALE else "f" if word in FEMALE else None


def nearest_gender(item):
    """True/False: whether matching the nearest preceding gendered word picks the good side; None when the sides
    do not differ by gender or the context has no gendered word."""
    only_good, only_bad = differing(item["good"], item["bad"])
    sides = ({gender(word) for word in only_good} - {None}, {gender(word) for word in only_bad} - {None})
    if len(sides[0]) != 1 or len(sides[1]) != 1 or sides[0] == sides[1]:
        return None
    for word in reversed(words(item["context"])):
        if gender(word):
            return gender(word) in sides[0]
    return None


def most_recent(item):
    """True/False: whether picking the candidate mentioned last in the context picks the good side; None without
    two `candidates` of which good and bad each name one."""
    candidates = item.get("candidates") or []
    only_good, only_bad = differing(item["good"], item["bad"])
    if len(candidates) != 2 or not set(only_good) & set(candidates) or not set(only_bad) & set(candidates):
        return None
    context = words(item["context"])
    last = {name: max((index for index, word in enumerate(context) if word == name), default=-1) for name in candidates}
    return max(candidates, key=last.get) in only_good


def valence(text):
    """Summed lexicon sentiment of a text's words (POSITIVE +1, NEGATIVE -1)."""
    return sum((word in POSITIVE) - (word in NEGATIVE) for word in words(text))


def sentiment_share(rows):
    """Score of the heuristic "the outcome's sentiment matches the event's": per item 1 when it picks the good
    side, 0 the bad side, 0.5 on a tie or a neutral context; the mean over `rows`."""
    total = 0.0
    for item in rows:
        mood = valence(item["context"])
        only_good, only_bad = differing(item["good"], item["bad"])
        lean = (valence(" ".join(only_good)) - valence(" ".join(only_bad))) * mood
        total += 1.0 if lean > 0 else 0.0 if lean < 0 else 0.5
    return total / len(rows) if rows else None


def cue_distance(item):
    """(bytes, words) from the end of the cue's last whole-word occurrence to the end of the context; None if absent."""
    context, cue = item["context"], item.get("cue")
    if not cue:
        return None
    found = [match.end() for match in re.finditer(r"(?<![A-Za-z])" + re.escape(cue) + r"(?![A-Za-z])", context)]
    if not found:
        return None
    rest = context[found[-1]:]
    return len(rest.encode()), len(words(rest)) + 1


def share(values):
    """Share of True among the decided values, None when none are decided."""
    decided = [value for value in values if value is not None]
    return sum(decided) / len(decided) if decided else None


def heuristic_stats(items, rules):
    """Per family: context repetition (good, bad), nearest-gender share, most-recent share, cue distances, and
    with them the rule problems of the version."""
    stats, problems = {}, []
    for family in sorted({item["family"] for item in items}):
        rows = [item for item in items if item["family"] == family]
        value = stats[family] = {}
        if family != "word_order":
            value["repetition"] = repetition(rows)
            if abs(value["repetition"][0] - value["repetition"][1]) > rules["repetition_limit"]:
                problems.append(f"family {family}: context repetition good {value['repetition'][0]} against bad "
                                f"{value['repetition'][1]} differs by more than {rules['repetition_limit']}")
        gendered = [nearest_gender(item) for item in rows]
        if any(flag is not None for flag in gendered):
            value["nearest_gender"] = (share(gendered), sum(flag is not None for flag in gendered))
        band = rules["gender_band"].get(family)
        if band and not (value.get("nearest_gender") and band[0] <= value["nearest_gender"][0] <= band[1]):
            problems.append(f"family {family}: nearest-gender heuristic {value.get('nearest_gender')} outside {band}")
        recent = [most_recent(item) for item in rows]
        if any(flag is not None for flag in recent):
            value["most_recent"] = (share(recent), sum(flag is not None for flag in recent))
        band = rules["recent_band"].get(family)
        if band and not (value.get("most_recent") and band[0] <= value["most_recent"][0] <= band[1]):
            problems.append(f"family {family}: most-recent heuristic {value.get('most_recent')} outside {band}")
        if family == "cause_effect":
            value["sentiment"] = sentiment_share(rows)
        problems += cue_problems(family, rows, value, rules)
    return stats, problems


def cue_problems(family, rows, value, rules):
    """Records cue distance (median and max bytes) and checks the median and completion word-distance rules."""
    problems, distances = [], []
    for item in rows:
        distance = cue_distance(item)
        if distance is None and family != "word_order":
            problems.append(f"{item['id']}: cue {item.get('cue')!r} missing or not a whole word of the context")
        elif distance is not None:
            distances.append(distance)
    if not distances:
        return problems
    value["cue_bytes"] = (statistics.median(bytes_ for bytes_, _ in distances), max(bytes_ for bytes_, _ in distances))
    value["cue_far"] = sum(count >= rules["far_words"] for _, count in distances)
    least = rules["cue_median"].get(family)
    if least is not None and value["cue_bytes"][0] < least:
        problems.append(f"family {family}: median cue distance {value['cue_bytes'][0]} bytes below {least}")
    least = rules["far_items"].get(family)
    if least is not None and value["cue_far"] < least:
        problems.append(f"family {family}: {value['cue_far']} items with the cue {rules['far_words']}+ words "
                        f"before the answer, below {least}")
    return problems
