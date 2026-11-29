"""Rubric sentence scores: placed arithmetic, blind judge round trip, minimal-pair set rules."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts import honey_judge, honey_pairs_check, honey_rubric


def pair(name, family, context="x" * 40, good=" the cat sat", bad=" sat the cat"):
    return {"id": name, "family": family, "context": context, "good": good, "bad": bad}


class PlacedReasoningTest(unittest.TestCase):
    def test_placed_score_runs_from_the_floor_to_all_correct_and_never_below_chance(self):
        """A floor under 50% counts as chance; a floor above it is used; below the floor places at 0."""
        for value, floor, placed in [(0.75, 0.25, 50.0), (0.75, 0.5, 50.0), (1.0, 0.8, 100.0),
                                     (0.7, 0.8, 0.0), (0.5, 0.5, 0.0), (0.9, 1.0, 0.0)]:
            self.assertAlmostEqual(honey_rubric.placed_reasoning(value, floor), placed, msg=(value, floor))

    def test_bigram_floor_prefers_the_continuation_its_counts_favor(self):
        """Add-one bigram bits: a seen byte pair costs less than an unseen one."""
        bigram = {ord("a"): ([ord("b")], [9])}
        seen = honey_rubric.bigram_bits(b"xa", b"b", bigram)
        unseen = honey_rubric.bigram_bits(b"xa", b"c", bigram)
        self.assertLess(seen, unseen)
        rows = [{"family": "one", "correct": True}, {"family": "one", "correct": False},
                {"family": "two", "correct": True}]
        counts = honey_rubric.tally(rows)
        self.assertEqual(counts["overall"], {"n": 3, "correct": 2})
        self.assertEqual(counts["families"]["one"], {"n": 2, "correct": 1})


class JudgeRoundTripTest(unittest.TestCase):
    def test_export_is_blind_and_import_returns_means_per_source(self):
        """Ids hide the source; the key maps them back; ratings average per source."""
        sample = lambda text: {"register": "story", "prompt": "Once", "text": text}
        groups = {"runA@a1": [sample("one"), sample("two")], "floor": [sample("zz")], "ceiling": [sample("real")]}
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "batch.jsonl"
            honey_judge.export(groups, out)
            lines = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual(sorted(line["continuation"] for line in lines), ["one", "real", "two", "zz"])
            self.assertTrue(all(set(line) == {"id", "register", "prompt", "continuation"} for line in lines))
            self.assertNotIn("runA", out.read_text())
            key = json.loads(honey_judge.key_path(out).read_text())
            self.assertEqual(len(set(key)), 4)
            second = Path(directory) / "again.jsonl"
            honey_judge.export(groups, second)
            self.assertEqual(out.read_text(), second.read_text(), "fixed seed gives a fixed order")
            scores = {"one": 3, "two": 1, "zz": 0, "real": 3}
            ratings = Path(directory) / "ratings.jsonl"
            ratings.write_text("\n".join(json.dumps({"id": line["id"], "grammar": scores[line["continuation"]],
                                                     "meaning": 2, "follows": 1}) for line in lines))
            means = honey_judge.import_ratings(ratings, honey_judge.key_path(out))
            self.assertEqual(means["runA@a1"], {"n": 2, "grammar": 2.0, "meaning": 2.0, "follows": 1.0})
            self.assertEqual(means["floor"]["grammar"], 0.0)
            ratings.write_text(json.dumps({"id": lines[0]["id"], "grammar": 4, "meaning": 0, "follows": 0}))
            with self.assertRaises(ValueError):
                honey_judge.import_ratings(ratings, honey_judge.key_path(out))


class PairsCheckTest(unittest.TestCase):
    families = ("a", "b", "word_order")
    vocabulary = {"the", "cat", "sat", "dog", "ran"}
    counts = {"the": 100, "cat": 50, "sat": 40, "dog": 60, "ran": 45}

    def run_check(self, items):
        return honey_pairs_check.check(items, self.vocabulary, self.counts, 5.0, per_family=1,
                                       families=self.families)[0]

    def test_a_three_item_set_passes_and_each_rule_is_enforced(self):
        """Count, length, vocabulary, word_order permutation and frequency ratio each reject a bad item."""
        ok = [pair("a1", "a", good=" the cat ran", bad=" the dog ran"),
              pair("b1", "b", good=" the cat sat", bad=" the dog sat"),
              pair("w1", "word_order", good=" the cat sat", bad=" sat the cat")]
        self.assertEqual(self.run_check(ok), [])
        cases = [("short context", dict(context="x" * 39)), ("length gap", dict(bad=" the dog ran far")),
                 ("outside vocabulary", dict(bad=" the owl ran"))]
        for label, change in cases:
            broken = [dict(ok[0], **change)] + ok[1:]
            self.assertTrue(self.run_check(broken), label)
        skewed = honey_pairs_check.check([dict(ok[0], good=" the cat ran", bad=" the dog ran")], self.vocabulary,
                                         {**self.counts, "dog": 400}, 5.0, per_family=1, families=("a",))[0]
        self.assertTrue(any("ratio" in problem for problem in skewed))
        reordered = [ok[0], ok[1], pair("w1", "word_order", good=" the cat sat", bad=" the dog sat")]
        self.assertTrue(any("reorder" in problem for problem in self.run_check(reordered)))
        self.assertTrue(any("duplicate id" in problem for problem in self.run_check([ok[0], ok[1], dict(ok[2], id="a1")])))
        self.assertTrue(any("expected 3 items" in problem for problem in self.run_check(ok[:2])))

    def test_the_shipped_pair_set_has_the_required_shape(self):
        """240 items, 40 per family, one JSON object per line."""
        lines = honey_rubric.PAIRS.read_text(encoding="utf-8").splitlines()
        items = [json.loads(line) for line in lines]
        self.assertEqual(len(items), 240)
        for family in honey_pairs_check.FAMILIES:
            self.assertEqual(sum(item["family"] == family for item in items), 40, family)


if __name__ == "__main__":
    unittest.main()
