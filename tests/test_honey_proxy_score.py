"""Proxy far-lookup probe items: answer, distractors, distance, preamble and seeds (the binary is never run here)."""

import json
import pathlib
import re
import unittest

from scripts import honey_proxy_score as score


def stream_texts(kind: str, seed: int) -> set[str]:
    """Record texts of a train/held-out stream, generated in-process (never read from a corpus file)."""
    data, infos, _ = score.proxy.generate(kind, seed * 1000003 + len(kind), 40_000)
    return {data[i["record_start"]:i["record_end"] - len(score.proxy.END)].decode() for i in infos}


def queried_answer(kind: str, text: str) -> str:
    """The payload/object bound to the queried key, read from the record structure alone."""
    if kind == "copyfar":
        key = text[text.rindex("[") + 1:].split(":")[0]
        return dict(re.findall(r"\[([a-z]+):([a-z]+)\]", text))[key]
    name = re.search(r"([a-z]+) has [a-z]+\.$", text).group(1)
    return re.search(rf"(?:^|\. ){name} has ([a-z]+)\. ", text).group(1)


class ProxyScoreItemsTest(unittest.TestCase):
    def test_items_for_both_kinds(self):
        for kind in ("copyfar", "bind"):
            with self.subTest(kind=kind):
                items, preamble, skipped = score.build_items(kind, 80)
                records, _ = score.stream_records(kind, score.PROBE_SEED, 80, score.PREAMBLE_BYTES)
                texts = [record["text"] for record in records]
                self.assertEqual(len(items) + skipped, 80)
                self.assertGreaterEqual(len(items), 70)
                for item in items:
                    record = records[int(item["id"].rsplit("-", 1)[1])]
                    context, good, bad = item["context"], item["good"], item["bad"]
                    self.assertEqual(good, queried_answer(kind, record["text"]))
                    self.assertEqual(context + good, record["text"][:record["end"]])
                    self.assertEqual(len(bad), len(good))
                    self.assertNotEqual(bad, good)
                    self.assertEqual(item["distance"], len(context) - context.index(good))
                    self.assertEqual(context.count(good), 1)
                    if item["family"].endswith("in-record"):
                        self.assertEqual(context.count(bad), 1)
                        self.assertIsNotNone(item["nearer"])
                    else:
                        self.assertNotIn(bad, context)
                        self.assertIsNone(item["nearer"])
                self.assertIn(score.HEADLINE[kind], {item["family"] for item in items})
                data, infos, _ = score.proxy.generate(kind, 3 * 1000003 + len(kind), 80 * 700 + score.PREAMBLE_BYTES)
                self.assertIn(data.find(preamble), {info["record_start"] for info in infos})
                self.assertTrue(preamble.endswith(score.proxy.END))
                preamble_texts = {chunk.decode() for chunk in preamble.split(score.proxy.END)[:-1]}
                self.assertTrue(preamble_texts.isdisjoint(texts))
                self.assertTrue(set(texts).isdisjoint(stream_texts(kind, 1) | stream_texts(kind, 2)))
                for seed in (1, 2):
                    self.assertRaises(ValueError, score.build_items, kind, 5, seed)


CASES = pathlib.Path(__file__).with_name("pointer_matcher_cases.json")


def case_stream(parts) -> bytes:
    """A shared-table stream: a string as is, an int as that many filler bytes, a repeat object expanded."""
    def piece(part) -> bytes:
        if isinstance(part, int):
            return b"-" * part
        return (part["repeat"] * part["times"] if isinstance(part, dict) else part).encode()
    return b"".join(piece(part) for part in parts)


class PointerSplitTest(unittest.TestCase):
    def test_scorer_matcher_agrees_with_the_shared_trainer_table(self):
        """Every row is also asserted against the Rust matcher in connected_farsignal_match_contracts.rs."""
        for case in json.loads(CASES.read_text(encoding="utf-8")):
            with self.subTest(case["name"]):
                reason, distance, _ = score.match_pointer(case_stream(case["stream"]), case["n"], case["reach"], case["shift"])
                self.assertEqual(reason, case["reason"])
                if reason == "covered":
                    self.assertEqual(distance, case["distance"])

    def test_a_match_only_in_the_preamble_counts_as_the_binary_sees_it(self):
        preamble, context, window = b"WXYZhello" + b"-" * 40, "-" * 5 + "WXYZ", 4096
        self.assertEqual(score.pointer_class(context, "hello", (4, 512, 1)), "uncovered")
        stream = score.binary_stream(preamble, context, window)
        self.assertEqual(score.pointer_class(stream, "hello", (4, 512, 1)), "pointer-correct")
        self.assertEqual(score.pointer_class(stream, "world", (4, 512, 1)), "pointer-wrong")
        self.assertEqual(score.pointer_class(score.binary_stream(preamble, context, 20), "hello", (4, 512, 1)),
                         "uncovered")    # the window cut drops the source

    def test_settings_come_from_the_run_config(self):
        import tempfile
        honey_rubric = score.honey_rubric
        with tempfile.TemporaryDirectory() as root:
            runs = pathlib.Path(root) / "work/core-runs"
            runs.mkdir(parents=True)
            configs = {"on": {"connected": {"deep_source": "oracle", "farsignal": {"pointer_n": 10, "pointer_reach": 256}},
                              "data": {"window": 128}},
                       "off": {"connected": {"deep_far": True}, "data": {"window": 128}}}
            for name, config in configs.items():
                (runs / f"{name}.json").write_text(json.dumps(config), encoding="utf-8")
            original, honey_rubric.DATA = honey_rubric.DATA, pathlib.Path(root)
            try:
                self.assertEqual(score.pointer_settings("on"), (10, 256, 0, 128))
                self.assertIsNone(score.pointer_settings("off"))
            finally:
                honey_rubric.DATA = original

    def test_pointer_classes_mirror_the_trainer_matcher(self):
        far, near = "WXYZhello" + "-" * 40 + "WXYZ", "WXYZhello" + "-" * 10 + "WXYZ"
        cases = [("far, answer follows the match", far, "hello", (4, 512, 1), "pointer-correct"),
                 ("far, other bytes follow", far, "world", (4, 512, 1), "pointer-wrong"),
                 ("only a near match", near, "hello", (4, 512, 1), "uncovered"),
                 ("match beyond reach", far, "hello", (4, 40, 1), "uncovered"),
                 ("no earlier occurrence", "-" * 60 + "WXYZ", "hello", (4, 512, 1), "uncovered"),
                 ("oracle shift reaches one byte farther", "WXYZhello" + "-" * 24 + "WXYZ", "hello", (4, 512, 0),
                  "pointer-correct"),
                 ("previous shift: distance 32 is near", "WXYZhello" + "-" * 24 + "WXYZ", "hello", (4, 512, 1),
                  "uncovered")]
        for name, context, good, pointer, want in cases:
            with self.subTest(name):
                self.assertEqual(score.pointer_class(context, good, pointer), want)

    def test_every_score_splits_by_pointer_class(self):
        items, _, skipped = score.build_items("copyfar", 60)
        for item in items:
            item["pointer"] = score.pointer_class(item["context"], item["good"], (4, 512, 1))
        report = {"items": [{"id": i["id"], "family": i["family"], "correct": index % 2 == 0, "bits_good": 1.0,
                             "bits_bad": 2.0} for index, i in enumerate(items)],
                  "overall": {"n": len(items), "correct": sum(index % 2 == 0 for index in range(len(items)))}}
        summary = score.summarize(report, items, "copyfar", skipped)
        split = summary["headline_by_pointer"]
        self.assertEqual(set(split), set(score.POINTER_CLASSES))
        self.assertEqual(sum(row["n"] for row in split.values()), summary["by_family"][score.HEADLINE["copyfar"]]["n"])
        for family, rows in summary["by_family_pointer"].items():
            self.assertEqual(sum(row["n"] for row in rows.values()), summary["by_family"][family]["n"], family)
        self.assertIsNone(score.summarize(report, [{k: v for k, v in i.items() if k != "pointer"} for i in items],
                                          "copyfar", skipped)["by_family_pointer"])


if __name__ == "__main__":
    unittest.main()
