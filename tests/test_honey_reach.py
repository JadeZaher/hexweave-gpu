"""Context ablation: each k keeps the true last k bytes and the same filler before them."""

import unittest

from scripts import honey_reach


class ContextConstructionTest(unittest.TestCase):
    def test_context_has_true_tail_and_identical_filler_across_k(self):
        """Window stays full; the last k bytes are the true text; the head is the same filler for every k."""
        text = bytes((index * 7 + index // 13) % 26 + 97 for index in range(3000))
        window, position, filler_start, ks = 100, 2000, 300, [0, 2, 8, 50]
        built = honey_reach.contexts(text, position, filler_start, ks, window)
        filler, truth = text[filler_start:filler_start + window], text[position - window:position]
        self.assertEqual(built["full"], truth)
        for k in ks:
            self.assertEqual(len(built[k]), window)
            self.assertEqual(built[k][window - k:], truth[window - k:])
            self.assertEqual(built[k][:window - k], filler[:window - k])
        self.assertEqual(built[0], filler)


if __name__ == "__main__":
    unittest.main()
