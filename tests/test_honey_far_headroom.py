"""Far-headroom probe: context matching must respect story boundaries and count only cross-story mined pairs."""

import unittest

import numpy as np

from scripts import honey_far_headroom as probe

SHARED = b"abcdefghijklmnop"
EOS = b"\x03"


class FarHeadroomTest(unittest.TestCase):
    def test_hand_counted_contexts(self):
        """(text, n, covered positions, mined contexts, mined pairs, mode differs) worked out by hand."""
        cases = [
            ("two stories share a 16-byte suffix, different next",
             b"zz" + SHARED + b"X" + EOS + b"ww" + SHARED + b"Y" + EOS, 16, 2, 1, 1, 1.0),
            ("same suffix inside one story is not cross-story",
             b"zz" + SHARED + b"X" + b"ww" + SHARED + b"Y" + EOS, 16, 2, 0, 0, 1.0),
            ("windows spanning the boundary never match across copies",
             (b"abcdefgh" + EOS + b"ijklmnop" + EOS) * 2, 8, 4, 0, 0, 0.0),
        ]
        for name, text, n, covered, contexts, pairs, differs in cases:
            with self.subTest(name):
                t = np.frombuffer(text, np.uint8)
                cs, _ = probe.story_index(t)
                stats = probe.ambiguity(t, cs, n, np.random.default_rng(0), keep_extra=True)
                self.assertEqual(stats["covered"], covered)
                self.assertEqual(stats["hash_collisions_in_sample"], 0)
                self.assertAlmostEqual(stats["mode_differs"], differs)
                mined = probe.mined_pairs(cs, *stats["_extra"])
                self.assertEqual((mined["contexts_mined"], mined["pairs"]), (contexts, pairs))


if __name__ == "__main__":
    unittest.main()
