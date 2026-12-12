"""Flower corpus pure logic: log-uniform gap sampler, per-family answer permutation, probe-disjoint vocabulary."""

import random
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

    def test_cue_vocabulary_is_disjoint_from_probe(self):
        self.assertEqual(families.probe_overlap(), [])
