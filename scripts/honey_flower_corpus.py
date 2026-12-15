"""Flower corpus: multi-source real text plus cross-pollinated synthetic cue episodes (cue early, decision later).

An episode is a cue sentence and a later decision sentence whose answer depends only on the cue; the log-uniform
gap between them is real source text, switching source mid-gap under --cross. Re-reference docs decide an earlier
cue again without restating it. --unpaired permutes answers inside each family, keeping every byte count. Probe
items stay unseen: cue vocabulary is checked disjoint from honey_cue_gap's names and animals.
"""
import argparse, hashlib, json, random, shutil, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from honey_flower_families import FAMILIES, forbidden_pattern, load_families, probe_overlap, sample_gap, unpair  # noqa: E402

END = b"\x03"
DEFAULT_SOURCES = ["tinystories,0.6,work/corpora/tinystories/train.txt",
                   "wiki,0.2,work/corpora/mixed-tiny-wiki/train.txt,spaced"]
MAX_REREF_REACH = 2800
PLAIN_PIECE = 3500
GAP_BINS = [(0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 10**9)]


class Source:
    """One real-text source: END-separated documents, random sentence-start snippets and plain pieces."""

    def __init__(self, name, path, weight, spaced_only):
        docs = Path(path).read_bytes().split(END)[:-1]
        self.name, self.weight = name, weight
        self.docs = [doc for doc in docs if not spaced_only or b" , " in doc]
        self.blob = END.join(self.docs) + END

    def snippet(self, rng, length, pattern=None, whole_sentences=False):
        """Real text of about `length` bytes from a random sentence start, cut at a word (or sentence) boundary; None if unclean."""
        if length < 3:
            return b""
        for _ in range(400):
            found = self.blob.find(b". ", rng.randrange(len(self.blob) - 6000), len(self.blob))
            window = self.blob[found + 2:found + 3 + length] if found >= 0 else b""
            cut = window.rfind(b". ") + 1 if whole_sentences else window.rfind(b" ")
            text = window[:cut].strip() if cut > 0 else b""
            if END in window or len(text) < (4 if whole_sentences else max(4, length - 20)) or (pattern and pattern.search(text)):
                continue
            try:
                text.decode("utf-8")
            except UnicodeDecodeError:
                continue
            return text
        return None

    def plain_pieces(self, rng):
        """Endless shuffled whole documents, long ones cut into pieces of at most PLAIN_PIECE bytes at sentences."""
        order = list(range(len(self.docs)))
        rng.shuffle(order)
        for index in order:
            doc = self.docs[index]
            while len(doc) > PLAIN_PIECE:
                cut = doc.rfind(b". ", 0, PLAIN_PIECE)
                cut = cut + 2 if cut > 0 else doc.rfind(b" ", 0, PLAIN_PIECE) + 1
                yield doc[:cut].rstrip()
                doc = doc[cut:]
            yield doc


def pick_source(rng, sources, avoid=None):
    """Weighted source choice, excluding `avoid` when another source exists."""
    pool = [source for source in sources if source is not avoid] or sources
    return rng.choices(pool, [source.weight for source in pool])[0]




def fill_gap(rng, first, second, room, pattern):
    """Clean real text for `room` gap bytes, part from `first` and (when crossing) the rest from `second`."""
    cross = first is not second
    if room < 3:
        return b"", b"", False
    while room >= 3:
        head = round(room * rng.uniform(0.2, 0.8)) if cross else room  # cross-pollination: source switches here
        one = first.snippet(rng, head, pattern)
        two = second.snippet(rng, room - head - 1, pattern) if cross else b""
        if one is not None and two is not None:
            return one, two, False
        room //= 2
    return b"", b"", True


def render(record, sources, seed, answer):
    """One END-terminated doc plus synthetic bytes, real bytes per source, measured gap and answer offset."""
    rng = random.Random(f"{seed}/{record['index']}")
    first, second = sources[record["source_a"]], sources[record["source_b"]]
    before, after = record["cue_template"].split("{cue}")
    pre, post = record["decision_template"].split("{answer}")
    cue_sentence = b"" if record["reref"] else (before + record["cue"] + after).encode()
    decision = (pre + answer + post).encode()
    parts = {"lead": first.snippet(rng, rng.randint(0, 96), None, True) or b"", "cue": cue_sentence, "f1": b"", "f2": b"",
             "dec": decision, "tail": second.snippet(rng, rng.randint(0, 64)) or b""}
    shrunk = False
    if not record["reref"]:  # gap = bytes from the cue word's end to the answer's start
        room = record["gap"] - (len(after) + 1 + len(pre)) - 1
        parts["f1"], parts["f2"], shrunk = fill_gap(rng, first, second, room, forbidden_pattern(record["family"]))
    body, marks = bytearray(), {}
    for key in ("lead", "cue", "f1", "f2", "dec", "tail"):
        if parts[key]:
            body += b" " if body else b""
            marks[key] = len(body)
            body += parts[key]
    cue_end = marks["cue"] + len(before) + len(record["cue"]) if cue_sentence else None
    real = Counter()
    real[first.name] += len(parts["lead"]) + len(parts["f1"])
    real[second.name] += len(parts["f2"]) + len(parts["tail"])
    answer_at = marks["dec"] + len(pre)
    return {"data": bytes(body) + END, "synthetic": len(decision) + len(cue_sentence), "real": real,
            "gap": answer_at - cue_end if cue_sentence else None, "cue_end": cue_end, "answer_at": answer_at,
            "shrunk": shrunk and not record["reref"]}


def plan_episodes(arguments, sources, rng):
    """Episode and re-reference records until they cover cue_share of the train size; returns them with totals."""
    records, spent, synthetic, real, main = [], 0, 0, Counter(), 0
    budget = arguments.cue_share * arguments.train_bytes
    while spent < budget:
        family = list(FAMILIES)[main % len(FAMILIES)]
        main += 1
        spec = FAMILIES[family]
        cue = rng.choice(list(spec["cues"]))
        first = pick_source(rng, sources)
        second = pick_source(rng, sources, first) if arguments.cross else first
        episode = {"family": family, "cue": cue, "answer": spec["cues"][cue], "reref": False, "reref_record": None,
                   "cue_template": rng.choice(spec["cue_templates"]),
                   "decision_template": rng.choice(spec["decision_templates"]),
                   "source_a": sources.index(first), "source_b": sources.index(second),
                   "gap": sample_gap(rng, arguments.gap_min, arguments.gap_max)}
        group = [episode]
        if rng.random() < arguments.reref_rate:  # a later doc decides the same cue again, without restating it
            episode["reref_record"] = {**episode, "reref": True, "source_a": episode["source_b"],
                                       "decision_template": rng.choice(spec["decision_templates"])}
            group.append(episode["reref_record"])
        for record in group:
            record["index"] = len(records)
            records.append(record)
            rendered = render(record, sources, arguments.seed, record["answer"])
            record["length"] = len(rendered["data"])
            spent += rendered["synthetic"] if arguments.synthetic_basis else record["length"]
            synthetic += rendered["synthetic"]
            real.update(rendered["real"])
    return records, synthetic, real


def plain_units(arguments, sources, rng, synthetic, real):
    """Plain real-text docs per source, topping each source up to its weighted share of the real-text bytes."""
    total = sum(source.weight for source in sources)
    real_bytes = arguments.train_bytes - synthetic
    units = []
    for source in sources:
        need = real_bytes * source.weight / total - real[source.name]
        for piece in source.plain_pieces(rng):
            if need <= 0:
                break
            units.append({"plain": piece, "length": len(piece) + 1, "source": source.name})
            need -= len(piece) + 1
    return units


def arrange(rng, units):
    """Shuffle units; place each re-reference doc 300+ bytes after its episode and within MAX_REREF_REACH of it."""
    rng.shuffle(units)
    order, offset, pending = [], 0, []
    for unit in units:
        for item in [p for p in pending if p["due"] <= offset or offset + unit["length"] > p["limit"]]:
            pending.remove(item)
            order.append(item["unit"])
            offset += item["unit"]["length"]
        order.append(unit)
        offset += unit["length"]
        if unit.get("reref_record"):
            pending.append({"due": offset + rng.randint(300, MAX_REREF_REACH - 300), "limit": offset + MAX_REREF_REACH,
                            "unit": unit["reref_record"]})
    return order + [item["unit"] for item in pending]


def assemble(order, sources, arguments, answers):
    """Final train bytes plus per-record measurements, rendered with the (possibly permuted) answers."""
    parts, offset, cue_ends, stats = [], 0, {}, {"gaps": [], "reaches": [], "shrunk": 0, "synthetic": 0, "real": Counter()}
    for unit in order:
        if "plain" in unit:
            parts.append(unit["plain"] + END)
            stats["real"][unit["source"]] += len(unit["plain"])
        else:
            rendered = render(unit, sources, arguments.seed, answers[unit["index"]])
            parts.append(rendered["data"])
            stats["synthetic"] += rendered["synthetic"]
            stats["shrunk"] += rendered["shrunk"]
            stats["real"].update(rendered["real"])
            if unit["reref"]:
                stats["reaches"].append(offset + rendered["answer_at"] - cue_ends[unit["index"] - 1])
            else:
                stats["gaps"].append(rendered["gap"])
                cue_ends[unit["index"]] = offset + rendered["cue_end"]
        offset += len(parts[-1])
    return b"".join(parts), stats


def histogram(values):
    """Counts per byte-gap bin (lower bound inclusive)."""
    return {f"{low}-{high - 1}" if high < 10**9 else f"{low}+": sum(low <= v < high for v in values)
            for low, high in GAP_BINS}


def write_corpus(out, train, arguments, sidecar):
    """train.txt, a copy of the pinned held-out file (hashed, never inspected), manifest.json and flower.json."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.txt").write_bytes(train)
    shutil.copyfile(arguments.heldout_from / "heldout.txt", out / "heldout.txt")
    held, digest = (out / "heldout.txt").read_bytes(), hashlib.sha256()
    files = {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
             for name, data in (("train.txt", train), ("heldout.txt", held))}
    digest.update(train + held)
    manifest = {"schema": 1, "kind": "byte-corpus", "end_byte": END[0], "heldout_every": 20,
                "source": {"path": out.name, "bytes": len(train) + len(held), "sha256": digest.hexdigest()},
                "files": files}
    (out / "manifest.json").write_bytes(json.dumps(manifest, indent=1).encode("utf-8"))
    (out / "flower.json").write_text(json.dumps(sidecar, indent=1), encoding="utf-8")
    return manifest


def summarize(arguments, sources, records, answers, stats, train):
    """flower.json: counts per family, gap histogram, source shares and cue/answer match rates."""
    families = {}
    for family in FAMILIES:
        mine = [r for r in records if r["family"] == family]
        families[family] = {"episodes": sum(not r["reref"] for r in mine), "rerefs": sum(r["reref"] for r in mine),
                            "match_rate": sum(answers[r["index"]] == r["answer"] for r in mine) / len(mine)}
    real = sum(stats["real"].values())
    return {"seed": arguments.seed, "families_file": str(arguments.families or ""), "cross": arguments.cross, "unpaired": arguments.unpaired,
            "train_bytes": len(train), "synthetic_share": stats["synthetic"] / len(train),
            "episode_share": sum(r["length"] for r in records) / len(train), "families": families,
            "gap_histogram": histogram(stats["gaps"]), "gap_range": [min(stats["gaps"]), max(stats["gaps"])],
            "reref_reach_max": max(stats["reaches"]), "filler_shrunk": stats["shrunk"],
            "real_text_share": {name: count / real for name, count in stats["real"].items()},
            "sources": {s.name: {"weight": s.weight, "docs": len(s.docs)} for s in sources}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", action="append", metavar="NAME,WEIGHT,PATH[,spaced]",
                        help="repeatable; 'spaced' keeps only tokenized-wikitext docs of a mixed file")
    parser.add_argument("--train-bytes", type=int, default=26883156)
    parser.add_argument("--cue-share", type=float, default=0.2186, help="episode bytes / train bytes")
    parser.add_argument("--synthetic-basis", action="store_true", help="count only cue/decision sentence bytes")
    parser.add_argument("--gap-min", type=int, default=8)
    parser.add_argument("--gap-max", type=int, default=512)
    parser.add_argument("--reref-rate", type=float, default=0.25)
    parser.add_argument("--cross", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--unpaired", action="store_true", help="permute answers within each family")
    parser.add_argument("--heldout-from", type=Path, default=Path("work/corpora/tinystories-mix20-cue"))
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--families", type=Path, help="JSON file of extra flower families: {name: {cues, cue_templates, decision_templates}}")
    arguments = parser.parse_args()
    if arguments.families:
        load_families(arguments.families)
    if (arguments.out / "manifest.json").exists():
        raise SystemExit(f"{arguments.out} already holds a corpus; runs pin its manifest")
    if overlap := probe_overlap():
        raise SystemExit(f"cue vocabulary overlaps the probe: {overlap}")
    sources = [Source(name, path, float(weight), "spaced" in flags) for name, weight, path, *flags in
               (spec.split(",") for spec in arguments.source or DEFAULT_SOURCES)]
    rng = random.Random(arguments.seed)
    records, synthetic, real = plan_episodes(arguments, sources, rng)
    units = [r for r in records if not r["reref"]] + plain_units(arguments, sources, rng, synthetic, real)
    answers = [record["answer"] for record in records]
    if arguments.unpaired:
        slots = unpair([(r["family"], r["answer"]) for r in records], random.Random(f"{arguments.seed}/unpair"))
        answers = [answer for _, answer in slots]
    train, stats = assemble(arrange(rng, units), sources, arguments, answers)
    sidecar = summarize(arguments, sources, records, answers, stats, train)
    manifest = write_corpus(arguments.out, train, arguments, sidecar)
    print(json.dumps({"files": manifest["files"], **sidecar}, indent=1))


if __name__ == "__main__":
    main()
