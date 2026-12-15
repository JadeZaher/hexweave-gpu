"""Flower corpus pure logic: log-uniform gap sampler, per-family answer permutation, probe-disjoint vocabulary."""

import json
import random
import tempfile
from pathlib import Path
import unittest
from collections import Counter

from scripts import honey_flower_families as families


class FlowerFamiliesTest(unittest.TestCase):
    def test_gap_sampler_covers_every_octave_within_bounds(self):
        rng = random.Random(1)
        gaps = [families.sample_gap(rng, 8, 512) for _ in range(30000)]
        self.assertEqual((min(gaps), max(gaps)), (8, 512))
        octaves = Counter(gap.bit_length() for gap in gaps)  # 8-15 -> 4 ... 256-511 -> 9
        for octave in range(4, 10):
            self.assertAlmostEqual(octaves[octave] / len(gaps), 1 / 6, delta=0.03)

    def test_unpair_keeps_family_multisets_and_breaks_pairing(self):
        rng = random.Random(2)
        slots = [(family, spec["cues"][cue]) for family, spec in families.FAMILIES.items()
                 for cue in rng.choices(list(spec["cues"]), k=400)]
        shuffled = families.unpair(slots, random.Random(3))
        for family in families.FAMILIES:
            before = Counter(a for f, a in slots if f == family)
            after = Counter(a for f, a in shuffled if f == family)
            self.assertEqual(before, after)
        moved = sum(old != new for old, new in zip(slots, shuffled))
        self.assertGreater(moved, len(slots) * 0.5)

    def test_declared_family_is_added_and_bad_declarations_are_refused(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "f.json"
        added = None
        path.write_text(json.dumps({"place_country": {"cues": {"Paris": "France", "Rome": "Italy", "Oslo": "Norway"},
            "cue_templates": ["They planned a trip to {cue}."], "decision_templates": ["The passport was stamped for {answer}."]}}), encoding="utf-8")
        try:
            added = families.load_families(path)
            self.assertEqual(added, ["place_country"])
            self.assertIsNotNone(families.forbidden_pattern("place_country").search(b"paris or FRANCE"))
            for bad in ({"x": {"cues": {"a": "b"}}},                         # one pair is not a family
                        {"x": {"cues": {"a b": "c", "d": "e"}, "cue_templates": ["{cue}"], "decision_templates": ["{answer}"]}},
                        {"x": {"cues": {"a": "b", "c": "d"}, "cue_templates": ["no marker"], "decision_templates": ["{answer}"]}},
                        {"name_pronoun": {}}):                              # built-in names cannot be replaced
                path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    families.load_families(path)
        finally:
            families.FAMILIES.pop("place_country")

    def test_cue_vocabulary_is_disjoint_from_probe(self):
        self.assertEqual(families.probe_overlap(), [])
