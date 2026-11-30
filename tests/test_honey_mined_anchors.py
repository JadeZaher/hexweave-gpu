"""Mined anchors: hand-known offsets on a tiny two-story-family text; the cap and story boundaries are honoured."""

import unittest

import numpy as np

from scripts import honey_mined_anchors as mined

EOS = b"\x03"


def offsets_of(text, **options):
    return mined.mine_anchors(np.frombuffer(text, np.uint8), context_bytes=4, common_count=0, **{"min_far": 0, **options})[0].tolist()


class MinedAnchorsTest(unittest.TestCase):
    def test_hand_known_offsets(self):
        """Shared context 'the ' continues differently across stories; only a repeated own-story word is decidable."""
        stories = [b"mira saw the mira", b"dora saw the dora", b"eden saw the eden", b"anna saw the lamp"]
        text = EOS.join(stories) + EOS
        starts = np.cumsum([0] + [len(s) + 1 for s in stories])
        target = [int(start) + story.index(b"the ") + 4 for start, story in zip(starts, stories)]
        cases = [
            ("every decidable position, lamp is not", dict(min_depth=0, cap=4), target[:3]),
            ("cap keeps two of the three", dict(min_depth=0, cap=2), None),
            ("too shallow for the depth floor", dict(min_depth=14, cap=4), []),
            ("earlier word ends exactly 9 bytes before", dict(min_depth=0, cap=4, min_far=9), target[:3]),
            ("earlier word too close for a far case", dict(min_depth=0, cap=4, min_far=10), []),
        ]
        for name, options, expected in cases:
            with self.subTest(name):
                got = offsets_of(text, **options)
                if expected is None:
                    self.assertEqual(len(got), 2)
                    self.assertTrue(set(got) <= set(target[:3]))
                    self.assertEqual(got, offsets_of(text, **options))
                else:
                    self.assertEqual(got, expected)

    def test_context_never_crosses_a_story_boundary(self):
        """The only shared window spans the terminator, so nothing may be emitted."""
        text = b"xx mira saw the" + EOS + b"mira" + EOS + b"yy anna saw the" + EOS + b"lamp" + EOS
        self.assertEqual(offsets_of(text, min_depth=0, cap=4, any_word=True), [])


if __name__ == "__main__":
    unittest.main()
