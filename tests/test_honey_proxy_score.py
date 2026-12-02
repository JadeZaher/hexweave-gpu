"""Proxy far-lookup probe items: answer spans, distractors and seeds (the binary is never run here)."""

import unittest

from scripts import honey_proxy_score as score


def stream_texts(kind: str, seed: int) -> set[str]:
    """Record texts of a train/held-out stream, generated in-process (never read from a corpus file)."""
    data, infos, _ = score.proxy.generate(kind, seed * 1000003 + len(kind), 40_000)
    return {data[i["record_start"]:i["record_end"] - len(score.proxy.END)].decode() for i in infos}


class ProxyScoreItemsTest(unittest.TestCase):
    def test_items_for_both_kinds(self):
        for kind in ("copyfar", "bind"):
            with self.subTest(kind=kind):
                items, preamble = score.build_items(kind, 60)
                records, _ = score.stream_records(kind, score.PROBE_SEED, 60, score.PREAMBLE_BYTES)
                self.assertEqual(score.PROBE_SEED, 3)
                self.assertGreaterEqual(len(items), 55)
                self.assertGreater(len(preamble), 10_000)
                for item in items:
                    record = records[int(item["id"].rsplit("-", 1)[1])]
                    self.assertEqual(item["context"] + item["good"], record["text"][:record["end"]])
                    self.assertEqual(len(item["bad"]), len(item["good"]))
                    self.assertNotEqual(item["bad"], item["good"])
                    if item["family"] == "bind-in-record":
                        self.assertIn(item["bad"], score.bound_objects(record["text"]).values())
                    if item["family"] == "bind-vocab":
                        self.assertNotIn(item["bad"], score.bound_objects(record["text"]).values())
                        self.assertFalse(any(len(o) == len(item["good"]) and o != item["good"]
                                             for o in score.bound_objects(record["text"]).values()))
                self.assertTrue({r["text"] for r in records}.isdisjoint(stream_texts(kind, 1) | stream_texts(kind, 2)))
                self.assertRaises(ValueError, score.build_items, kind, 5, 1)
                self.assertRaises(ValueError, score.build_items, kind, 5, 2)


if __name__ == "__main__":
    unittest.main()
