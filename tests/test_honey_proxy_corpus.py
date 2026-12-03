"""Far-lookup proxy corpora: the query answer is recoverable from the record alone, distances hold, statistics match a recount."""

import hashlib
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts import honey_proxy_corpus as proxy


def parse_copyfar(text: str) -> tuple[str, int, int, int]:
    """Query key's earlier cell gives (answer, answer start, answer end, distance) the way a lookup would."""
    *_, (key, answer) = re.findall(r"\[([a-z]+):([a-z]+)\]", text)
    query_key_start = text.rindex(f"[{key}:") + 1
    first = text.index(f"[{key}:")
    payload_end = first + len(f"[{key}:") + len(answer)
    return answer, text.rindex(answer), text.rindex(answer) + len(answer), query_key_start - payload_end


def parse_bind(text: str) -> tuple[str, int, int, int]:
    """The bound object is the one in the earlier `name has object.` statement for the queried name."""
    query = re.search(r"([a-z]+) has ([a-z]+)\.$", text)
    statement = re.search(rf"(?:^|\. ){query.group(1)} has ([a-z]+)\. ", text)
    return statement.group(1), query.start(2), query.end(2), query.start(2) - statement.start(1)


class ProxyCorpusTest(unittest.TestCase):
    def test_records_answers_distances_and_statistics(self):
        cases = {"copyfar": (parse_copyfar, proxy.COPYFAR_DISTANCE), "bind": (parse_bind, proxy.BIND_DISTANCE)}
        for kind, (parse, (low, high)) in cases.items():
            with self.subTest(kind=kind):
                root = Path(tempfile.mkdtemp())
                self.addCleanup(shutil.rmtree, root, ignore_errors=True)
                result = proxy.build(root / kind, kind, 60_000, 30_000, probe_records=20)
                heldout = (root / kind / "heldout.txt").read_bytes()
                records = heldout.split(proxy.END)[:-1]
                self.assertTrue(heldout.endswith(proxy.END))
                far, offset, distances = 0, 0, []
                for record in records:
                    text = record.decode("ascii")
                    answer, start, end, distance = parse(text)
                    self.assertEqual(text[start:end], answer)
                    self.assertTrue(low <= distance <= high, (distance, text))
                    far, distances = far + len(answer), distances + [distance]
                stats = result["stats"]["heldout.txt"]
                self.assertEqual(stats["records"], len(records))
                self.assertEqual(stats["far_determined_bytes"], far)
                self.assertAlmostEqual(stats["far_determined_fraction"], far / len(heldout))
                self.assertEqual((stats["distance_min"], stats["distance_max"]), (min(distances), max(distances)))
                self.assertLess(stats["optimum_bits_per_byte"], stats["context_blind_bits_per_byte"])
                probes = [json.loads(line) for line in (root / kind / "probe.jsonl").read_text().splitlines()]
                self.assertEqual(len(probes), 20)
                for probe in probes:
                    self.assertEqual(heldout[probe["start"]:probe["end"]], parse(records[probe["record"]].decode())[0].encode())
                manifest = json.loads((root / kind / "manifest.json").read_bytes())
                self.assertEqual(manifest["files"]["heldout.txt"]["sha256"], hashlib.sha256(heldout).hexdigest())

    def test_vocabularies_are_unique(self):
        self.assertEqual((len(proxy.NAMES), len(proxy.OBJECTS)), (len(set(proxy.NAMES)), len(set(proxy.OBJECTS))))
        self.assertEqual((len(proxy.NAMES), len(proxy.OBJECTS)), (40, 60))


if __name__ == "__main__":
    unittest.main()
