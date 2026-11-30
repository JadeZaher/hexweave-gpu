"""Rubric sentence scores: placed arithmetic, blind judge round trip, minimal-pair set rules."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import honey_judge, honey_pairs_check, honey_pairs_report, honey_preamble, honey_rubric


def pair(name, family, context="x" * 40, good=" the cat sat", bad=" sat the cat"):
    return {"id": name, "family": family, "register": "story", "context": context, "good": good, "bad": bad}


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


class PreambleTest(unittest.TestCase):
    def test_preambles_are_whole_documents_of_one_register_ending_in_the_separator(self):
        """Cut end pieces, oversized and mixed-register documents are left out; each side reaches the minimum."""
        story = b"Once upon a time there was a cat. " * 3
        wiki = b" = Title = \n The city is on the river . "
        corpus = (b"cut-start" + b"\x03" + (story + b"\x03" + wiki + b"\x03") * 12
                  + b"x" * 500 + b"\x03" + b"cut-end")
        built = honey_preamble.build(corpus, minimum=300, largest=400)
        self.assertEqual(set(built), {"story", "wiki"})
        self.assertTrue(built["story"].startswith(story + b"\x03"))
        self.assertTrue(built["wiki"].startswith(wiki + b"\x03"))
        for register, text in built.items():
            self.assertGreaterEqual(len(text), 300)
            self.assertTrue(text.endswith(b"\x03"))
            pieces = text.split(b"\x03")[:-1]
            self.assertTrue(all(honey_preamble.classify(piece) == register for piece in pieces), register)
            self.assertNotIn(b"cut-", text)
            self.assertNotIn(b"x" * 500, text)
        with self.assertRaises(ValueError):
            honey_preamble.build(b"a\x03" + story + b"\x03b", minimum=300)

    def test_a_stories_only_corpus_yields_only_a_story_preamble(self):
        """Registers the text lacks are left out rather than failing the build."""
        story = b"Once upon a time there was a cat. " * 3
        built = honey_preamble.build((story + b"") * 12, minimum=300, largest=400)
        self.assertEqual(set(built), {"story"})

    def test_cross_register_tally_sums_reports_across_registers(self):
        """Merged accuracy counts every item of both registers once."""
        reports = [{"families": {"a": {"n": 3, "correct": 2}}},
                   {"families": {"a": {"n": 2, "correct": 1}, "b": {"n": 1, "correct": 1}}}]
        merged = honey_rubric.merge_tallies(reports)
        self.assertEqual(merged["overall"], {"n": 6, "correct": 4})
        self.assertEqual(merged["families"]["a"], {"n": 5, "correct": 3})


class CorpusScopeTest(unittest.TestCase):
    def test_references_and_scope_follow_the_runs_own_corpus(self):
        """data.root names the corpus and its cache dir; a stories-only corpus scores story items only,
        against the bigram floor of those same items, with wiki items apart on request."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "work/core-runs").mkdir(parents=True)
            (root / "work/core-runs/r.json").write_text(json.dumps({"data": {"root": "work/corpora/tales"}}))
            (root / "work/corpora/tales").mkdir(parents=True)
            with mock.patch.object(honey_rubric, "DATA", root), mock.patch.object(honey_rubric, "OUT", root / "out"):
                corpus = honey_rubric.corpus_of("r")
                self.assertEqual((corpus.name, corpus.train), ("tales", root / "work/corpora/tales/train.txt"))
                self.assertRegex(corpus.out.name, r"^tales-[0-9a-f]{8}$")
                self.assertNotEqual(corpus.out, honey_rubric.cache_directory(root / "other/tales/train.txt"),
                                    "same folder name, different path: different cache")
            items = [dict(pair("s1", "a"), register="story"), dict(pair("s2", "a"), register="story"),
                     dict(pair("w1", "a"), register="wiki")]
            calls = []

            def fake_score(run, checkpoint, binary, scored, preamble=None):
                calls.append(([item["id"] for item in scored], preamble))
                return {"families": {"a": {"n": len(scored), "correct": 1}},
                        "overall": {"n": len(scored), "correct": 1}, "batching": {"mode": "fleet"}}

            fitted = {"bigram": {}}
            preambles = {"story": {"path": Path("preamble-story.bin")}}
            with mock.patch.object(honey_rubric, "load_pairs", return_value=items),                     mock.patch.object(honey_rubric, "run_score", fake_score):
                row = honey_rubric.sentence_scores("r", "a1", Path("score.exe"), fitted, "in-register", preambles)
                self.assertEqual(calls, [(["s1", "s2"], Path("preamble-story.bin"))])
                self.assertEqual((row["items"], row["registers"], row["overall"]["n"]), (2, ["story"], 2))
                self.assertEqual(row["continuations"], 4)
                self.assertEqual(row["pair_set"], "story-360-v5")
                self.assertNotIn("other_registers", row)
                calls.clear()
                row = honey_rubric.sentence_scores("r", "a1", Path("score.exe"), fitted, "in-register", preambles,
                                                   all_registers=True)
                self.assertEqual(calls[-1], (["w1"], None), "the other register has no preamble to use")
                self.assertEqual(row["other_registers"]["registers"], ["wiki"])
                self.assertEqual(row["overall"]["n"], 2, "the primary tally stays story-only")


class ReferenceCacheTest(unittest.TestCase):
    def test_a_cache_is_rebuilt_when_the_corpus_changes_and_short_corpora_are_refused(self):
        """The stamp (path, size, sha256, fit constants) decides reuse; the manifest decides registers."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "tales" / "train.txt"
            train.parent.mkdir()
            story = b"Once upon a time there was a cat. " * 3
            train.write_bytes(story + b"\x03" + story + b"\x03" + story + b"\x03")
            with mock.patch.object(honey_rubric, "DATA", root), mock.patch.object(honey_rubric, "OUT", root / "out"):
                corpus = honey_rubric.Corpus("tales", train, honey_rubric.cache_directory(train))
                corpus.out.mkdir(parents=True)
                path = corpus.out / "fit.json"
                self.assertIsNone(honey_rubric.stored(path, corpus))
                path.write_text(json.dumps({"stamp": honey_rubric.stamp(corpus)}))
                self.assertIsNotNone(honey_rubric.stored(path, corpus))
                train.write_bytes(train.read_bytes() + b"x")
                self.assertIsNone(honey_rubric.stored(path, corpus), "a changed train.txt invalidates the cache")
                with mock.patch.object(honey_rubric, "CEILING_FROM", 5000):
                    with self.assertRaisesRegex(ValueError, "needs more than"):
                        honey_rubric.build_reference({"bigram": {}}, corpus, ("story",))
                text = (story + b"\x03") * 200
                train.write_bytes(text)
                with mock.patch.object(honey_preamble, "MINIMUM_BYTES", 300), \
                        mock.patch.object(honey_preamble, "LARGEST_DOCUMENT", 400):
                    found = honey_preamble.load(train, 0, corpus.out)
                self.assertEqual(set(found), {"story"})
                self.assertIn("wiki documents", honey_preamble.dropped(corpus.out)["wiki"])
                (corpus.out / "preamble-wiki.bin").write_bytes(b"stray")
                self.assertEqual(set(honey_preamble.load(train, 0, corpus.out)), {"story"},
                                 "a stray file does not make a register")

    def test_length_readings_count_per_byte_and_equal_length_items(self):
        """Per byte can flip a total-bits verdict when sides differ in length; equal-length items agree."""
        items = [{"family": "a", "correct": True, "bits_good": 30.0, "bits_bad": 25.0, "bytes_good": 12, "bytes_bad": 10},
                 {"family": "a", "correct": True, "bits_good": 20.0, "bits_bad": 22.0, "bytes_good": 10, "bytes_bad": 10}]
        readings = honey_rubric.length_tallies(items)
        self.assertEqual(readings["per_byte"]["overall"], {"n": 2, "correct": 1})
        self.assertEqual(readings["equal_length"]["overall"], {"n": 1, "correct": 1})

    def test_mirrored_pairs_report_both_one_and_none_correct_with_ties_as_wrong(self):
        """Pair rates come from partner ids; a tie is wrong and counted; the Wilson interval brackets the rate."""
        rows = [{"id": name, "family": "a", "bits_good": good, "bits_bad": bad, "correct": good < bad,
                 "bytes_good": 4, "bytes_bad": 4}
                for name, good, bad in (("p1", 1, 2), ("p2", 1, 2), ("q1", 1, 2), ("q2", 3, 3), ("r1", 4, 2), ("r2", 5, 2))]
        mirrors = {"p1": "p2", "p2": "p1", "q1": "q2", "q2": "q1", "r1": "r2", "r2": "r1"}
        rates = honey_rubric.pair_rates(rows, mirrors)
        self.assertEqual((rates["pairs"], rates["both_correct"], rates["one_correct"], rates["both_wrong"], rates["ties"]),
                         (3, 1, 1, 1, 1))
        low, high = honey_rubric.wilson(3, 6)
        self.assertTrue(0.18 < low < 0.5 < high < 0.82, (low, high))
        report = {"overall": {"n": 6, "correct": 3}, "families": {"a": {"n": 6, "correct": 3}}, "items": rows}
        labels = {"p1": "x", "p2": "x", "q1": "y", "q2": "y", "r1": "y", "r2": "y"}
        family = honey_rubric.sentence_row(report, {"overall": {"n": 6, "correct": 3}, "families": {}},
                                           mirrors, labels)["families"]["a"]
        self.assertEqual({label: (part["correct"], part["n"], part["both_correct"]) for label, part in family["split"].items()},
                         {"x": (2, 2, 1), "y": (1, 4, 0)}, "sub-scores keep their own pair rates")
        self.assertFalse(family["shortcut_suspect"])
        self.assertTrue(honey_pairs_report.shortcut_suspect({"n": 10, "accuracy": 0.9, "both_correct_rate": 0.5}),
                        "high accuracy with few pairs both right is flagged")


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
    families = ("a", "word_order")
    words = "the cat sat on mat and then dog ran fox hid in box rat"
    vocabulary = set(words.split())
    counts = {"the": 100, "cat": 50, "sat": 40, "dog": 60, "ran": 45, "rat": 1}
    rules = {**honey_pairs_check.RULES["story-360-v5"], "subsets": {}, "subset_minimum": {}, "per_family": 2, "template_limit": 1, "repetition_limit": 0,
             "function_limit": 0, "gender_band": {}, "recent_band": {}, "cue_median": {"a": 20}, "far_items": {"a": 2},
             "first_band": {}, "last_clause_band": {}, "sentiment_limit": {}, "near_items": {}}

    @staticmethod
    def bits(context, text):
        """A stand-in bigram: each d costs a bit, and so does starting with ' sat' or ending in 'cat.'."""
        return text.count("d") + text.startswith(" sat") + text.endswith("cat.")

    def run_check(self, items, rules=None):
        return honey_pairs_check.check(items, self.vocabulary, self.counts, {**self.rules, **(rules or {})}, self.bits,
                                       self.families)[0]

    def test_a_balanced_set_passes_and_each_rule_refuses_a_broken_set(self):
        """Each v2-v5 rule (mirroring, word_order form, one-sided words, context repetition, heuristic bands,
        cue distance, sentiment balance, candidates present, subset labels and minimums) refuses a set breaking it; a case may tighten a rule of
        the v4 set to show its band; without bigram bits the bands fail rather than pass."""
        first, second = "the cat sat on the mat and then the dog ran", "the fox hid in the box and then the rat ran"
        ok = [dict(pair("a1", "a", first, good=" the cat ran", bad=" the dog ran"), mirror="a2", cue="sat"),
              dict(pair("a2", "a", second, good=" the dog ran", bad=" the cat ran"), mirror="a1", cue="fox"),
              pair("w1", "word_order", first, good=" the cat sat.", bad=" the sat cat."),
              pair("w2", "word_order", second, good=" the dog ran.", bad=" the ran dog.")]
        self.assertEqual(self.run_check(ok), [])
        cases = [("item count", 0, None, "expected 4 items"), ("register", 1, dict(register="wiki"), "register"),
                 ("length", 1, dict(bad=" the cat ran!"), "bytes differ"),
                 ("context vocabulary", 0, dict(context=first.replace("mat", "owl")), "vocabulary"),
                 ("frequency ratio", 0, dict(good=" the rat ran"), "ratio"),
                 ("word_order permutation", 2, dict(bad=" the dog sat."), "reorder"),
                 ("duplicate id", 1, dict(id="a1"), "duplicate id"),
                 ("shared frame", 1, dict(context=first), "frame"),
                 ("bigram floor band", 1, dict(good=" the cat sat", bad=" the dog sat"), "bigram floor"),
                 ("unigram band", 1, dict(good=" the dog sat", bad=" the dog ran"), "unigram share"),
                 ("unpaired", 1, dict(mirror="zz"), "unpaired"),
                 ("mirror swap", 1, dict(bad=" the rat ran"), "swapped"),
                 ("shared ending", 1, dict(context=second.replace("rat ran", "rat hid")), "shared context ending"),
                 ("first word kept", 2, dict(bad=" sat the cat."), "first word"),
                 ("same punctuation", 2, dict(bad=" the sat cat!"), "punctuation"),
                 ("function-word ending", 3, dict(good=" the dog ran in.", bad=" the ran dog in."), "function word"),
                 ("added word", 0, dict(good=" cat ran on", bad=" cat ran..."), "ratio inf"),
                 ("unigram skipped", 0, dict(good=" the cat ran", bad=" ran the cat"), "skips"),
                 ("context repetition", 1, dict(context=second.replace("fox", "dog")), "context repetition"),
                 ("nearest-gender band", 0, {}, "nearest-gender", {"gender_band": {"a": (0.35, 0.65)}}),
                 ("most-recent band", 0, dict(candidates=["cat", "dog"]), "most-recent", {"recent_band": {"a": (0.4, 0.6)}}),
                 ("cue absent", 0, dict(cue="owl"), "cue 'owl' missing"),
                 ("cue median", 1, dict(cue="rat"), "median cue distance"),
                 ("cue words before answer", 1, dict(cue="rat"), "words before the answer"),
                 ("first-gender band", 0, {}, "first-gender", {"first_band": {"a": (0.35, 0.65)}}),
                 ("last-clause band", 0, {}, "last-clause", {"last_clause_band": {"a": (0.0, 0.3)}}),
                 ("cue in final words", 1, dict(cue="rat"), "in the final 4 words", {"near_items": {"a": 0}}),
                 ("sentiment balance", 0, dict(sentiment="good"), "sentiment favours", {"sentiment_limit": {"a": 0}}),
                 ("sentiment label", 0, dict(sentiment="happy"), "must be one of", {"sentiment_limit": {"a": 6}}),
                 ("candidate absent", 0, dict(candidates=["cat", "owl"]), "'owl' does not occur"),
                 ("identical mirror context", 1, dict(context=first), "identical context"),
                 ("subset value", 0, dict(subset="odd"), "subset 'odd' must be one of", {"subsets": {"a": ("x",)}}),
                 ("subset outside its families", 2, dict(subset="x"), "has no subsets", {"subsets": {"a": ("x",)}}),
                 ("subset minimum", 0, dict(subset="x"), "subset x has 1 items, below 2",
                  {"subsets": {"a": ("x",)}, "subset_minimum": {"a": {"x": 2}}})]
        for label, index, change, expected, *rules in cases:
            broken = [dict(item) for item in ok]
            if change is None:
                del broken[index]
            else:
                broken[index].update(change)
            problems = self.run_check(broken, *rules)
            self.assertTrue(any(expected in problem for problem in problems), (label, problems))
        unscored = honey_pairs_check.check(ok, self.vocabulary, self.counts, self.rules, None, self.families)[0]
        self.assertTrue(any("no bigram" in problem for problem in unscored), unscored)

    def test_the_shipped_pair_sets_have_the_required_shape(self):
        """mixed-240-v1: 240 items, 40 per family; story-360-v2 to v5: 360 story items, 60 per family."""
        for name, total, per_family in (("mixed-240-v1", 240, 40), ("story-360-v2", 360, 60), ("story-360-v3", 360, 60),
                                        ("story-360-v4", 360, 60), ("story-360-v5", 360, 60)):
            lines = honey_rubric.PAIR_SETS[name].read_text(encoding="utf-8").splitlines()
            items = [json.loads(line) for line in lines]
            self.assertEqual(len(items), total, name)
            for family in honey_pairs_check.RULES.get(name, {}).get("families", honey_pairs_check.FAMILIES):
                self.assertEqual(sum(item["family"] == family for item in items), per_family, (name, family))
        self.assertEqual({item["register"] for item in items}, {"story"})

    def test_a_stories_only_corpus_defaults_to_the_story_set(self):
        """The pair set follows the registers unless chosen; the row label marks a file override."""
        self.assertEqual(honey_rubric.pair_set_for(["story"]), "story-360-v5")
        self.assertEqual(honey_rubric.pair_set_for(["story", "wiki"]), "mixed-240-v1")
        self.assertEqual(honey_rubric.pair_set_for(["story"], "mixed-240-v1"), "mixed-240-v1")
        with mock.patch.dict("os.environ", {"HEXWEAVE_PAIRS": "subset.jsonl"}):
            self.assertEqual(honey_rubric.pair_set_label("story-360-v2"), "story-360-v2+override:subset.jsonl")


if __name__ == "__main__":
    unittest.main()
