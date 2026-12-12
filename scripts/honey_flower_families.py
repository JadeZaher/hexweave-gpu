"""Cue families, answer permutation and gap sampler for honey_flower_corpus.py (pure, unit-tested)."""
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
    if family == "name_pronoun":
        words |= GENDERED
    return re.compile(rb"\b(" + b"|".join(word.encode() for word in sorted(words)) + rb")\b", re.I)


def probe_overlap():
    """Cue words shared with the probe's names and animals (must be empty so probe items stay unseen)."""
    import honey_cue_gap
    probe = {name.lower() for pair in honey_cue_gap.GIRLS_BOYS for name in pair}
    probe |= {word for pair in honey_cue_gap.ANIMALS for word in pair[:2]}
    ours = {word.lower() for spec in FAMILIES.values() for word in [*spec["cues"], *spec["cues"].values()]}
    return sorted(probe & ours)
