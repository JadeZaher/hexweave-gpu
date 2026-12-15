"""Cue families, answer permutation and gap sampler for honey_flower_corpus.py (pure, unit-tested)."""
import json
import math, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
MALE = ["Liam", "Finn", "Noah", "David", "Milo", "Evan", "Owen", "Theo", "Sam", "Leo", "Hugo", "Jonah", "Caleb", "Felix"]
FEMALE = ["Clara", "Nora", "Maya", "Ruby", "Grace", "Ella", "Chloe", "Iris", "Hannah", "Zoe", "Ivy", "Nina", "Tessa", "Dana"]
FAMILIES = {
    "animal_sound": {
        "cues": {"horse": "neighed", "owl": "hooted", "rooster": "crowed", "wolf": "howled", "lion": "roared",
                 "mouse": "squeaked", "kitten": "purred", "donkey": "brayed", "crow": "cawed", "snake": "hissed"},
        "cue_templates": ["The {cue} stood nearby.", "Here was the {cue}.", "Then the {cue} came."],
        "decision_templates": ["Then it {answer}.", "Soon it {answer}."]},
    "name_pronoun": {
        "cues": {**{name: "he" for name in MALE}, **{name: "she" for name in FEMALE}},
        "cue_templates": ["{cue} came along.", "Here was {cue}.", "This was {cue}."],
        "decision_templates": ["Then {answer} smiled.", "Soon {answer} waved."]},
    "colour_object": {
        "cues": {"red": "cherries", "yellow": "lemons", "green": "grass", "blue": "blueberries",
                 "orange": "pumpkins", "white": "snow", "purple": "grapes", "brown": "chocolate"},
        "cue_templates": ["The ribbon was {cue}.", "The paint looked {cue}."],
        "decision_templates": ["It reminded everyone of {answer}.", "It looked just like {answer}."]},
    "object_owner": {
        "cues": {"kite": "Hugo", "drum": "Nina", "lantern": "Felix", "compass": "Ivy", "harp": "Caleb",
                 "telescope": "Tessa", "sled": "Jonah", "violin": "Dana"},
        "cue_templates": ["The {cue} sat on the shelf.", "Nobody touched the {cue}."],
        "decision_templates": ["It was a gift for {answer}.", "It belonged to {answer}."]},
}
GENDERED = set("she her hers herself he him his himself mother father mom mum dad mommy daddy boy girl man woman "
               "men women lady king queen prince princess sister brother son daughter aunt uncle wife husband".split())


def sample_gap(rng, low, high):
    """Log-uniform integer in [low, high]: floor(exp(U(log low, log(high+1))))."""
    return min(high, int(math.exp(rng.uniform(math.log(low), math.log(high + 1)))))


def unpair(slots, rng):
    """Permute answers inside each family so cue and answer are independent; per-family multisets are unchanged."""
    result = list(slots)
    for family in FAMILIES:
        positions = [index for index, (name, _) in enumerate(slots) if name == family]
        answers = [slots[index][1] for index in positions]
        rng.shuffle(answers)
        for index, answer in zip(positions, answers):
            result[index] = (family, answer)
    return result


def forbidden_pattern(family):
    """Whole-word pattern of every cue and answer word of the family (plus gendered words for pronouns)."""
    cues = FAMILIES[family]["cues"]
    words = {word.lower() for word in [*cues, *cues.values()]}
    if words & GENDERED:  # the built-in pronoun family and any declared family with a gendered answer
        words |= GENDERED
    return re.compile(rb"\b(" + b"|".join(word.encode() for word in sorted(words)) + rb")\b", re.I)


def validate_family(name, spec):
    """Raises ValueError unless `spec` is a usable family: single-word cue-answer pairs and both templates."""
    word = re.compile(r"[A-Za-z]+$")
    problems = []
    if not isinstance(name, str) or not name:
        problems.append("family name")
    cues = spec.get("cues") if isinstance(spec, dict) else None
    if not isinstance(cues, dict) or len(cues) < 2 or not all(isinstance(k, str) and isinstance(v, str) for k, v in cues.items()):
        problems.append("cues must map at least two cue words to answer words")
    else:
        problems += [f"multi-word or empty cue/answer {k!r}/{v!r}" for k, v in cues.items() if not word.match(k) or not word.match(v)]
    for key, marker in (("cue_templates", "{cue}"), ("decision_templates", "{answer}")):
        templates = spec.get(key)
        if not isinstance(templates, list) or not templates or not all(isinstance(s, str) and marker in s for s in templates):
            problems.append(f"{key} needs at least one template containing {marker}")
    if problems:
        raise ValueError(f"family {name!r}: " + "; ".join(problems))


def load_families(path):
    """Validates every family in a JSON file and adds them to FAMILIES; returns the added names. A family replaces nothing."""
    declared = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(declared, dict) or not declared:
        raise ValueError("a families file is a JSON object with at least one family")
    for name, spec in declared.items():
        validate_family(name, spec)
        if name in FAMILIES:
            raise ValueError(f"family {name!r} is already defined")
    for name, spec in declared.items():
        FAMILIES[name] = {"cues": dict(spec["cues"]), "cue_templates": list(spec["cue_templates"]),
                          "decision_templates": list(spec["decision_templates"])}
    return list(declared)


def probe_overlap():
    """Cue words shared with the probe's names and animals (must be empty so probe items stay unseen)."""
    import honey_cue_gap
    probe = {name.lower() for pair in honey_cue_gap.GIRLS_BOYS for name in pair}
    probe |= {word for pair in honey_cue_gap.ANIMALS for word in pair[:2]}
    ours = {word.lower() for spec in FAMILIES.values() for word in [*spec["cues"], *spec["cues"].values()]}
    return sorted(probe & ours)
