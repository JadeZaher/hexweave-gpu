"""Context ablation: construction, story-bounded sampling, paired statistics and the n-gram yardstick."""

import math
import random
import unittest

from scripts import honey_reach


class ContextConstructionTest(unittest.TestCase):
    def test_context_has_true_tail_and_identical_filler_across_k(self):
        """Window stays full; the last k bytes are the true text; the head is the same filler for every k."""
        text = bytes((index * 7 + index // 13) % 26 + 97 for index in range(3000))
        window, position, filler_start, ks = 100, 2000, 300, [0, 2, 8, 50]
        built = honey_reach.contexts(text, position, filler_start, ks, window, story=30)
        filler, truth = text[filler_start:filler_start + window], text[position - window:position]
        self.assertEqual(built["full"], truth)
        for k in ks:
            self.assertEqual(len(built[k]), window)
            self.assertEqual(built[k][window - k:], truth[window - k:])
            self.assertEqual(built[k][:window - k], filler[:window - k])
        self.assertEqual(built[0], filler)
        self.assertEqual(built["story"], filler[:window - 30] + truth[window - 30:])


class SamplingTest(unittest.TestCase):
    def test_positions_need_same_story_bytes_and_are_distinct(self):
        """Short stories cannot supply the required same-story bytes (clear error); long ones give distinct positions."""
        words = b"ab cd ef gh "
        short = (words * 4 + b"\x03") * 200
        with self.assertRaises(SystemExit):
            honey_reach.sample_positions(short, 5, 1, 8, window=100, start=0, min_story=60, max_tries=3000)
        long_story = (words * 40 + b"\x03") * 40
        found = honey_reach.sample_positions(long_story, 30, 1, 8, window=100, start=0, min_story=60)
        self.assertEqual(len({position for position, _, _ in found}), 30)
        for position, _, distance in found:
            self.assertGreaterEqual(distance, 60)
            self.assertEqual(distance, honey_reach.story_distance(long_story, position))


class StatisticsTest(unittest.TestCase):
    def test_paired_matches_hand_computation(self):
        """Differences 2, 3, 4: mean 3, sample sd 1, standard error 1 / sqrt(3)."""
        mean, error = honey_reach.paired([3, 5, 7], [1, 2, 3])
        self.assertAlmostEqual(mean, 3.0)
        self.assertAlmostEqual(error, 1 / math.sqrt(3))

    def test_gain_over_short_context_uses_only_positions_valid_for_k(self):
        """k = 32 is valid for the two positions with >= 32 same-story bytes; its gain pairs against k = 16 there."""
        names = [16, 32]
        values = {16: [4.0, 3.0, 9.0], 32: [3.0, 2.0, 0.0]}
        rows = honey_reach.curve_report(values, names, distances=[40, 50, 10])
        self.assertEqual(rows["32"]["n"], 2)
        self.assertAlmostEqual(rows["32"]["gain_vs_16"], 1.0)
        self.assertAlmostEqual(rows["32"]["gain_vs_previous"], 1.0)


class NgramYardstickTest(unittest.TestCase):
    def test_interpolated_probabilities_sum_to_one(self):
        """Over all 256 next bytes the interpolated model is a distribution, for a seen and an unseen context."""
        generator = random.Random(3)
        data = bytes(generator.choice(b"abcde ") for _ in range(5000))
        for context in (b"abcd", b"\xfe\xfd\xfc\xfb"):
            for order in (1, 4):
                needed = {bytes([b]) for b in range(256)}
                for byte in range(256):
                    needed |= honey_reach.ngram_keys(context, bytes([byte]), order)
                counts = honey_reach.fit_ngrams(data, needed)
                total = sum(2 ** -honey_reach.ngram_bits(context, bytes([byte]), order, counts)[0] for byte in range(256))
                self.assertAlmostEqual(total, 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
