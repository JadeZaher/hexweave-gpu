"""Planted far-lookup corpus and probe positive control: exact optimum, aligned twins, and a far effect the probe can see."""

import math
import tempfile
import unittest
from pathlib import Path

from scripts import honey_planted_control as control
from scripts import honey_planted_corpus as planted


class PlantedCorpusTest(unittest.TestCase):
    def test_records_and_optimum_match_a_recount(self):
        for unpaired in (False, True):
            data, stats = planted.generate(5, 60_000, (8, 48, 512), unpaired)
            records = data.split(planted.END)[:-1]
            bits = 0.0
            for text in (record.decode("ascii") for record in records):
                gap = text.index("=") - 1
                self.assertIn(gap, (8, 48, 512))
                self.assertTrue(set(text[2:gap + 1]) <= set(planted.FILLER))
                if not unpaired:
                    self.assertEqual(text[-1], planted.sigma()[text[1]])
                bits += math.log2(3) + 4 + 4 * (gap - 1) + (4 if unpaired else 0)
            self.assertEqual(stats["records"], len(records))
            self.assertAlmostEqual(stats["optimum_bits_per_byte"], bits / len(data))

    def test_twins_differ_only_in_the_cue_and_swap_answers(self):
        items = {item["id"]: item for item in planted.twin_items((32, 512), 5)}
        for item in items.values():
            twin = items[item["mirror"]]
            self.assertEqual((twin["good"], twin["bad"]), (item["bad"], item["good"]))
            self.assertEqual(item["context"][2:], twin["context"][2:])
            self.assertEqual(item["gap_bytes"], int(item["family"][-3:]))


class PositiveControlTest(unittest.TestCase):
    def test_trained_skipgram_shows_far_effect_only_when_paired(self):
        with tempfile.TemporaryDirectory() as root:
            effects = {}
            for name, unpaired in (("planted-p", False), ("planted-u", True)):
                out = Path(root) / name
                planted.build(out, (48, 512), 600_000, 2_000, unpaired, pairs=20)
                summary = control.run(out, 520)
                effects[name] = {family: row["effect"] for family, row in summary["skipgram"].items()}
                self.assertEqual({row["effect"] for row in summary["blind"].values()}, {0.0})
                self.assertLess(summary["oracle-64"]["planted_512"]["effect"], 1e-9)
            for family in ("planted_048", "planted_512"):
                self.assertGreater(effects["planted-p"][family], 0.3, family)
                self.assertLess(abs(effects["planted-u"][family]), 0.1, family)


if __name__ == "__main__":
    unittest.main()
