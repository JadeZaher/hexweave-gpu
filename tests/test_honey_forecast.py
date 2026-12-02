"""Forecast probe scoring: exact-match length, first-word accuracy, recoverable divergence, mismatch placement."""

import unittest

from scripts import honey_forecast as hf


class ScoringTest(unittest.TestCase):
    def test_exact_match_length(self):
        for truth, forecast, expected in [(b"the dog ran", b"the dog ran", 11), (b"the dog ran", b"the cat ran", 4),
                                          (b"the dog", b"the dog sat", 7), (b"abc", b"xbc", 0)]:
            self.assertEqual(hf.exact_match_length(truth, forecast), expected, (truth, forecast))

    def test_first_word_match_and_mismatch_category(self):
        truth = b"home. Then he"
        self.assertEqual(hf.first_word(truth), "home.")
        self.assertEqual(hf.first_word(b"home Then"), "home")
        cases = [(b"home. Then he", b"hone. Then he", "inside_word"), (b"home. Then he", b"home! Then he", "punctuation"),
                 (b"home. Then he", b"home.Then he", "space"), (b"home. Then he", b"home. then he", "word_first_cap"),
                 (b"a big dog", b"a bad dog", "inside_word"), (b"a big dog", b"a pig dog", "word_first"),
                 (b"a big", b"a big", "none")]
        for truth, forecast, expected in cases:
            self.assertEqual(hf.mismatch_category(truth, forecast), expected, (truth, forecast))

    def test_recoverable_divergence(self):
        story = b"Tom found a red ball. Tom loved the ball. Then "
        cases = [(b"Tom ran", b"Tom ran", b"She ran", True), (b"Tom ran", b"Tom ran", b"Tom ran", False),
                 (b"Tom ran", b"Max ran", b"She ran", False), (b"Zed ran", b"Zed ran", b"She ran", False),
                 (b"ball. Then", b"ball. Then", b"the Then", True)]
        for truth, full, short, expected in cases:
            self.assertEqual(hf.recoverable(story, truth, full, short), expected, (truth, full, short))


if __name__ == "__main__":
    unittest.main()
