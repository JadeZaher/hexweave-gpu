"""Build a TinyStories + synthetic-cue mixture corpus, optionally with the cue-continuation pairing destroyed."""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

END = b"\x03"
SYNTHETIC_PER_PLAIN = 3
ANIMAL_SHARE = 0.2
NAMES = {
    "m": ["Liam", "Finn", "Noah", "David", "Milo", "Evan", "Owen", "Theo", "Sam", "Leo"],
    "f": ["Clara", "Nora", "Maya", "Ruby", "Grace", "Ella", "Chloe", "Iris", "Hannah", "Zoe"],
}
VERBS = ["folded", "carried", "opened", "fixed", "helped", "brushed", "painted", "dressed", "cheered",
         "guided", "reminded", "washed", "trusted", "taught"]
REFLEXIVE_VERBS = {"helped", "dressed", "cheered", "guided", "reminded", "washed", "trusted", "taught"}
OBJECTS = ["blanket", "lunchbox", "backpack", "bicycle", "scarf", "wagon"]
FILLERS = ["", "during the quiet afternoon when the soft breeze rustled the leaves",
           "on a cool autumn morning near the bridge", "while the bright sun shone over the meadow and the hills",
           "after walking down the lane", "before going back inside the cozy cottage beside the tall pines"]
ANIMALS = {"horse": "neighed twice.", "puppy": "wagged happily.", "mouse": "squeaked quietly.",
           "owl": "hooted loudly.", "kitten": "purred softly.", "rooster": "crowed early.",
           "wolf": "howled at the moon.", "lion": "roared across the hill."}
HUMAN = re.compile(r"^One day (\w+) (.*?)\s?(\w+) (himself|herself|his \w+|her \w+)\.$")
ANIMAL = re.compile(r"^The little (\w+) (.*?)\s?(" + "|".join(re.escape(p) for p in ANIMALS.values()) + ")$")


def human_sentence(rng: random.Random) -> str:
    """One name-gender cue sentence: the name predicts himself/herself or his/her."""
    gender = rng.choice("mf")
    name, filler, verb = rng.choice(NAMES[gender]), rng.choice(FILLERS), rng.choice(VERBS)
    own = {"m": "his", "f": "her"}[gender]
    tail = {"m": "himself", "f": "herself"}[gender] if verb in REFLEXIVE_VERBS else f"{own} {rng.choice(OBJECTS)}"
    return " ".join(part for part in ("One day", name, filler, verb, tail) if part) + "."


def animal_sentence(rng: random.Random) -> str:
    """One animal cue sentence: the animal predicts its sound or motion."""
    animal = rng.choice(list(ANIMALS))
    return " ".join(part for part in ("The little", animal, rng.choice(FILLERS), ANIMALS[animal]) if part)


def synthetic_stories(rng: random.Random, count: int) -> list[str]:
    """Fresh synthetic sentences from the grammar, about ANIMAL_SHARE animals."""
    return [animal_sentence(rng) if rng.random() < ANIMAL_SHARE else human_sentence(rng) for _ in range(count)]


def read_stories(path: Path) -> list[bytes]:
    return path.read_bytes().split(END)[:-1]


def mix_synthetics(mix_dir: Path) -> list[str]:
    """Recover the synthetic sentences of an existing mix (3 follow each plain story)."""
    stories = read_stories(mix_dir / "train.txt")
    return [story.decode() for index, story in enumerate(stories) if index % (SYNTHETIC_PER_PLAIN + 1)]


def unpair(sentences: list[str], rng: random.Random) -> list[str]:
    """Permute the dependent continuation across sentences so cue and continuation are independent."""
    humans = [index for index, text in enumerate(sentences) if HUMAN.match(text)]
    animals = [index for index, text in enumerate(sentences) if ANIMAL.match(text)]
    if len(humans) + len(animals) != len(sentences):
        raise SystemExit("synthetic sentence outside the human/animal grammar")
    result = list(sentences)
    genders = [("f" if re.search(r"\b(herself|her \w+)\.$", sentences[index]) else "m") for index in humans]
    rng.shuffle(genders)  # himself/herself and his/her have equal byte length, so lengths are unchanged
    for index, gender in zip(humans, genders):
        name, filler, verb, tail = HUMAN.match(sentences[index]).groups()
        tail = re.sub(r"^(himself|herself|his|her)", {"m": "himself", "f": "herself"}[gender] if tail.endswith("self")
                      else {"m": "his", "f": "her"}[gender], tail)
        result[index] = " ".join(part for part in ("One day", name, filler, verb, tail) if part) + "."
    predicates = [ANIMAL.match(sentences[index]).group(3) for index in animals]
    rng.shuffle(predicates)  # a permutation of the multiset keeps the total animal bytes
    for index, predicate in zip(animals, predicates):
        animal, filler, _ = ANIMAL.match(sentences[index]).groups()
        result[index] = " ".join(part for part in ("The little", animal, filler, predicate) if part)
    return result


def interleave(plain: list[bytes], synthetic: list[str]) -> bytes:
    """Each plain story is followed by SYNTHETIC_PER_PLAIN synthetic stories, each ending in END."""
    parts = []
    for index, story in enumerate(plain):
        parts.append(story + END)
        for text in synthetic[index * SYNTHETIC_PER_PLAIN:(index + 1) * SYNTHETIC_PER_PLAIN]:
            parts.append(text.encode() + END)
    return b"".join(parts)


def write_corpus(out: Path, plain_dir: Path, train: bytes, every: int) -> dict:
    heldout = (plain_dir / "heldout.txt").read_bytes()
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, data in (("train.txt", train), ("heldout.txt", heldout)):
        (out / name).write_bytes(data)
        files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    both = train + heldout
    manifest = {"schema": 1, "kind": "byte-corpus", "end_byte": END[0], "heldout_every": every,
                "source": {"path": out.name, "bytes": len(both), "sha256": hashlib.sha256(both).hexdigest()},
                "files": files}
    (out / "manifest.json").write_bytes(json.dumps(manifest, indent=1).encode("utf-8"))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plain", type=Path, default=Path("work/corpora/tinystories"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--from-mix", type=Path, help="reuse the synthetic sentences of an existing mix corpus")
    parser.add_argument("--unpaired", action="store_true", help="shuffle continuations independently of cues")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--heldout-every", type=int, default=20)
    arguments = parser.parse_args()
    if (arguments.out / "manifest.json").exists():
        raise SystemExit(f"{arguments.out} already holds a corpus; runs pin its manifest")
    rng = random.Random(arguments.seed)
    plain = read_stories(arguments.plain / "train.txt")
    if arguments.from_mix:
        synthetic = mix_synthetics(arguments.from_mix)
        if len(synthetic) != len(plain) * SYNTHETIC_PER_PLAIN:
            raise SystemExit("mix does not hold three synthetic stories per plain story")
    else:
        synthetic = synthetic_stories(rng, len(plain) * SYNTHETIC_PER_PLAIN)
    if arguments.unpaired:
        synthetic = unpair(synthetic, rng)
    train = interleave(plain, synthetic)
    manifest = write_corpus(arguments.out, arguments.plain, train, arguments.heldout_every)
    plain_bytes = sum(len(story) + 1 for story in plain)
    print(f"synthetic byte share of train: {1 - plain_bytes / len(train):.4%}")
    for text in synthetic[:4]:
        print("sample:", text)
    print(json.dumps(manifest["files"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
