"""Hard-position emphasis headroom: which positions gain from long context, and what are they.

Fits order-3 and order-8 Witten-Bell back-off byte models on the first half of the stories of a
bounded training-text prefix and scores the second half. A same-story cache mixed into order-3
gives the long-context predictor: the longest earlier same-story match among byte contexts of
6, 5, 4 and the current word prefix (2+ letters) supplies a follower distribution, mixed with
order-3 using one weight per match source (oracle-fit on the scored half, so an upper bound).
Gain g = s3 - min(s8, sc) in bits. Design: .omc/research/hard-position-weight-design-20261206.md.
Reads train text only; any path containing "heldout" is refused. CPU only; see scripts/AGENTS.md.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

TERMINATOR = 3
PAD = 8
PRIME = np.uint64(0x100000001B3)
MIX_A = np.uint64(0x9E3779B97F4A7C15)
MIX_B = np.uint64(0xC2B2AE3D27D4EB4F)
LOW_BYTE_MASK = np.uint64(0xFF)
PRONOUNS = {"he", "she", "his", "her", "him", "himself", "herself", "they", "their"}
LETTER = bytearray(256)
for _code in list(range(65, 91)) + list(range(97, 123)):
    LETTER[_code] = 1


def finalise(accumulated):
    """Mix a polynomial context hash and clear its low byte so a target byte can be OR-ed in."""
    mixed = accumulated * MIX_A
    mixed ^= mixed >> np.uint64(32)
    mixed *= MIX_B
    mixed ^= mixed >> np.uint64(29)
    return mixed & ~LOW_BYTE_MASK


def padded(data):
    """Byte array with PAD zero bytes in front so every position has a full-order context."""
    return np.frombuffer(bytes(PAD) + data, dtype=np.uint8)


def fit_order(final_hash, targets):
    """Sorted (context key, total, distinct followers) and (pair key, count) tables for one order."""
    pair_keys, pair_counts = np.unique(final_hash | targets.astype(np.uint64), return_counts=True)
    contexts = pair_keys & ~LOW_BYTE_MASK
    starts = np.concatenate(([0], np.flatnonzero(contexts[1:] != contexts[:-1]) + 1))
    totals = np.add.reduceat(pair_counts, starts)
    distinct = np.diff(np.concatenate((starts, [len(contexts)])))
    return contexts[starts], totals, distinct, pair_keys, pair_counts


def lookup(table, final_hash, targets, lower):
    """Witten-Bell probability of each target given its context, backing off to `lower`."""
    context_keys, totals, distinct, pair_keys, pair_counts = table
    slot = np.minimum(np.searchsorted(context_keys, final_hash), len(context_keys) - 1)
    found = context_keys[slot] == final_hash
    total = np.where(found, totals[slot], 0).astype(np.float64)
    spread = np.where(found, distinct[slot], 0).astype(np.float64)
    pair = final_hash | targets.astype(np.uint64)
    pair_slot = np.minimum(np.searchsorted(pair_keys, pair), len(pair_keys) - 1)
    count = np.where(pair_keys[pair_slot] == pair, pair_counts[pair_slot], 0).astype(np.float64)
    return np.where(total > 0, (count + spread * lower) / np.maximum(total + spread, 1), lower)


def order_probabilities(fit_text, score_text, orders=(3, 8)):
    """Back-off probability of every scored byte at each requested order, built from order 1 up."""
    fit_pad, score_pad = padded(fit_text), padded(score_text)
    fit_targets, score_targets = fit_pad[PAD:], score_pad[PAD:]
    unigram = (np.bincount(fit_targets, minlength=256) + 1.0) / (len(fit_targets) + 256.0)
    lower = unigram[score_targets]
    fit_acc = np.zeros(len(fit_targets), np.uint64)
    score_acc = np.zeros(len(score_targets), np.uint64)
    snapshots = {}
    with np.errstate(over="ignore"):
        for order in range(1, max(orders) + 1):
            weight = PRIME ** np.uint64(order - 1)
            fit_acc += (fit_pad[PAD - order:len(fit_pad) - order].astype(np.uint64) + np.uint64(1)) * weight
            score_acc += (score_pad[PAD - order:len(score_pad) - order].astype(np.uint64) + np.uint64(1)) * weight
            table = fit_order(finalise(fit_acc), fit_targets)
            lower = lookup(table, finalise(score_acc), score_targets, lower)
            del table
            if order in orders:
                snapshots[order] = lower.copy()
    return snapshots


def cache_pass(data):
    """Same-story cache: per position the match source (0 none, 1/2/3 order 6/5/4, 4 word prefix),
    whether the matched context was seen 2+ times, and the cache probability of the target."""
    size = len(data)
    source = np.zeros(size, np.uint8)
    many = np.zeros(size, np.uint8)
    cache_prob = np.zeros(size, np.float32)
    cache, story_start, run_start = {}, 0, -1
    for t in range(size):
        target = data[t]
        if t == 0 or data[t - 1] == TERMINATOR:
            cache.clear()
            story_start, run_start = t, -1
        keys = [(sid, data[t - n:t]) for sid, n in ((1, 6), (2, 5), (3, 4)) if t - n >= story_start]
        if run_start >= 0 and t - run_start >= 2:
            keys.append((4, data[run_start:t] + b"\xff"))
        matched = False
        for sid, key in keys:
            row = cache.get(key)
            if row is None:
                cache[key] = {target: 1, 256: 1}
                continue
            if not matched:
                matched = True
                source[t], many[t] = sid, row[256] >= 2
                cache_prob[t] = row.get(target, 0) / row[256]
            row[target] = row.get(target, 0) + 1
            row[256] += 1
        if LETTER[target]:
            run_start = t if run_start < 0 else run_start
        else:
            run_start = -1
    return source, many, cache_prob


def mix_with_cache(p3, source, many, cache_prob):
    """Mix order-3 with the cache, one weight per (source, repeated) bucket; returns bits and weights."""
    grid = np.linspace(0, 0.95, 20)
    mixed, weights = p3.copy(), {}
    bucket = source.astype(np.int16) * 2 + many
    for value in np.unique(bucket):
        if value < 2:
            continue
        index = bucket == value
        base, cached = p3[index], cache_prob[index].astype(np.float64)
        costs = [-np.log2((1 - w) * base + w * cached).sum() for w in grid]
        best = grid[int(np.argmin(costs))]
        weights[f"source{value // 2}_{'many' if value % 2 else 'once'}"] = round(float(best), 2)
        mixed[index] = (1 - best) * base + best * cached
    return -np.log2(mixed), weights


def word_features(text):
    """Per-byte flags from word spans: name word, pronoun after a name in the story, plus word table."""
    spans = [(m.start(), m.end(), m.group().decode()) for m in re.finditer(rb"[A-Za-z]+", text)]
    counts = Counter(word for _, _, word in spans)
    story_ids = np.cumsum(np.frombuffer(text, np.uint8) == TERMINATOR) - (np.frombuffer(text, np.uint8) == TERMINATOR)
    name, pronoun, pronoun_first, word_first = (np.zeros(len(text), bool) for _ in range(4))
    names_seen, story = set(), -1
    for start, end, word in spans:
        word_first[start] = True
        if story_ids[start] != story:
            story, names_seen = story_ids[start], set()
        is_name = word[0].isupper() and counts[word.lower()] * 20 <= counts[word] and len(word) > 1
        if is_name:
            name[start:end] = True
        if word.lower() in PRONOUNS and names_seen:
            pronoun[start:end] = True
            pronoun_first[start] = True
        if is_name:
            names_seen.add(word)
    return name, pronoun, pronoun_first, word_first, spans, story_ids


def describe_top(positions, gain, text, spans, count=40):
    """Most frequent (previous word, target word) pairs among positions, each with its best snippet."""
    starts = np.array([s for s, _, _ in spans])
    ends = np.array([e for _, e, _ in spans])
    word = np.searchsorted(starts, positions, side="right") - 1
    inside = (word >= 0) & (positions < ends[np.maximum(word, 0)])
    previous = np.where(inside, word - 1, word)
    groups = {}
    for position, w, p, inside_word in zip(positions, word, previous, inside):
        target = spans[w][2] if inside_word else "<" + chr(text[position]).encode("unicode_escape").decode() + ">"
        prior = spans[p][2] if p >= 0 else "<start>"
        entry = groups.setdefault((prior, target), [0, 0.0, position])
        entry[0] += 1
        entry[1] += float(gain[position])
        if gain[position] > gain[entry[2]]:
            entry[2] = position
    rows = []
    for (prior, target), (n, total, best) in sorted(groups.items(), key=lambda kv: -kv[1][0])[:count]:
        before = text[max(best - 20, 0):best].decode("latin-1").replace("\n", "|")
        snippet = f"{before}[[{chr(text[best]) if text[best] != 10 else '|'}]]"
        rows.append({"previous": prior, "target": target, "count": n, "mean_gain": round(total / n, 2), "snippet": snippet})
    return rows


def summarise(gain, s3, flags, top_share=0.1):
    """Top-decile statistics of one gain score against the rest and against the category flags."""
    top = np.zeros(len(gain), bool)
    top[np.argpartition(gain, -int(len(gain) * top_share))[-int(len(gain) * top_share):]] = True
    rest = ~top
    positive = np.maximum(gain, 0).sum()
    result = {
        "top_mean_bits": float(gain[top].mean()), "rest_mean_bits": float(gain[rest].mean()),
        "ratio_top_to_rest": float(gain[top].mean() / gain[rest].mean()) if gain[rest].mean() > 0 else None,
        "share_of_positive_gain": float(np.maximum(gain[top], 0).sum() / positive),
        "share_of_s3_bits": float(s3[top].sum() / s3.sum()), "categories": {},
    }
    for label, flag in flags.items():
        result["categories"][label] = {
            "base_share": float(flag.mean()), "top_share": float(flag[top].mean()),
            "mean_gain": float(gain[flag].mean()) if flag.any() else None,
            "count": int(flag.sum()),
        }
    return result, top


def load_mined(corpus_dir, cut, size):
    """Boolean mask over the scored range of offsets listed in the mined-anchor index, if present."""
    path = corpus_dir / "mined-anchors-n16.bin"
    if not path.exists():
        return None
    offsets = np.fromfile(path, dtype="<u8").astype(np.int64) - cut
    mask = np.zeros(size, bool)
    mask[offsets[(offsets >= 0) & (offsets < size)]] = True
    return mask


def verdict(entry):
    """Go/no-go rule from the design: >=1 bit, >=3x the rest, not dominated by openings/names/digits."""
    dominated = entry["dominated_share"] > 0.5
    ok = entry["top_mean_bits"] >= 1 and (entry["ratio_top_to_rest"] is None or entry["ratio_top_to_rest"] >= 3) and not dominated
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", help="training text file")
    parser.add_argument("--prefix-bytes", type=int, default=20_000_000)
    parser.add_argument("--out-dir", default="work/probes")
    args = parser.parse_args()
    if "heldout" in args.train.lower():
        raise SystemExit("refused: held-out text is never read")
    path = Path(args.train)
    with open(path, "rb") as handle:
        data = handle.read(args.prefix_bytes)
    data = data[:data.rfind(bytes([TERMINATOR])) + 1]
    cut = data.find(bytes([TERMINATOR]), len(data) // 2) + 1
    fit_text, text = data[:cut], data[cut:]
    print(f"prefix {len(data)} bytes; fit {len(fit_text)}, scored {len(text)} ({text.count(bytes([TERMINATOR]))} stories)")
    probabilities = order_probabilities(fit_text, text)
    source, many, cache_prob = cache_pass(text)
    sc, weights = mix_with_cache(probabilities[3], source, many, cache_prob)
    s3, s8 = (-np.log2(probabilities[k]).astype(np.float32) for k in (3, 8))
    sc = sc.astype(np.float32)
    del probabilities
    name, pronoun, pronoun_first, word_first, spans, story_ids = word_features(text)
    raw = np.frombuffer(text, np.uint8)
    boundaries = np.concatenate(([0], np.flatnonzero(raw == TERMINATOR) + 1))
    opening = (np.arange(len(text)) - boundaries[story_ids]) < 64
    digit = (raw >= 48) & (raw <= 57)
    mined = load_mined(path.parent, cut, len(text))
    flags = {"opening": opening, "name": name, "digit": digit, "word_first_byte": word_first & ~digit,
             "pronoun_after_name": pronoun, "pronoun_first_byte": pronoun_first}
    if mined is not None:
        flags["mined_index"] = mined
    scores = {"g = s3-min(s8,sc)": s3 - np.minimum(s8, sc), "s3-sc": s3 - sc, "s3-s8": s3 - s8}
    report = {"corpus": path.parent.name, "prefix_bytes": len(data), "fit_bytes": len(fit_text),
              "scored_bytes": len(text), "mean_bits": {"s3": float(s3.mean()), "s8": float(s8.mean()), "sc": float(sc.mean())},
              "cache_mix_weights": weights, "scores": {}}
    tops = {}
    for label, gain in scores.items():
        entry, tops[label] = summarise(gain, s3, flags)
        union = opening | name | digit
        entry["dominated_share"] = float(union[tops[label]].mean())
        entry["go"] = bool(verdict(entry))
        entry["deciles"] = [float(v) for v in np.percentile(gain, range(10, 100, 10))]
        entry["mean"] = float(gain.mean())
        report["scores"][label] = entry
    primary = report["scores"]["g = s3-min(s8,sc)"]
    gain = scores["g = s3-min(s8,sc)"]
    if mined is not None:
        top = tops["g = s3-min(s8,sc)"]
        report["mined_overlap"] = {
            "mined_in_range": int(mined.sum()),
            "jaccard_top_decile": float((top & mined).sum() / (top | mined).sum()),
            "share_of_mined_in_top_decile": float((top & mined).sum() / max(mined.sum(), 1)),
            "mean_gain_at_mined": float(gain[mined].mean()),
        }
    top_positions = np.flatnonzero(tops["g = s3-min(s8,sc)"])
    report["snippets"] = describe_top(top_positions, gain, text, spans)
    report["snippets_cache_only"] = describe_top(np.flatnonzero(tops["s3-sc"]), scores["s3-sc"], text, spans)
    if primary["go"]:
        positive = np.maximum(gain, 0)
        report["weight_candidate"] = {
            "rule": "w = clamp(1 + g_bits, 1, clip), per-wave normalised",
            "positions_gain_ge_1bit": int((gain >= 1).sum()),
            "clips": {str(c): {"share_clipped": float((1 + positive >= c).mean()),
                               "mean_weight": float(np.clip(1 + positive, 1, c).mean())} for c in (2, 4)},
        }
    out = Path(args.out_dir) / f"emphasis-headroom-{path.parent.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print_table(report)
    for row in report["snippets"][:20]:
        print(f"{row['count']:6d} {row['mean_gain']:5.2f} {row['previous'][:14]:14s} -> {row['target'][:14]:14s} {row['snippet']}")
    print("cache-only (s3-sc) top-decile snippets")
    for row in report["snippets_cache_only"][:20]:
        print(f"{row['count']:6d} {row['mean_gain']:5.2f} {row['previous'][:14]:14s} -> {row['target'][:14]:14s} {row['snippet']}")
    print(f"wrote {out}")


def print_table(report):
    """Compact human-readable table plus verdict."""
    print("mean bits/byte", {k: round(v, 3) for k, v in report["mean_bits"].items()}, "cache weights", report["cache_mix_weights"])
    print(f"{'score':20s} {'mean':>6s} {'top':>6s} {'rest':>6s} {'ratio':>6s} {'gain%':>6s} {'bits%':>6s} {'open%':>6s} {'name%':>6s} {'digit%':>6s} {'dom%':>6s} go")
    for label, e in report["scores"].items():
        c = e["categories"]
        print(f"{label:20s} {e['mean']:6.3f} {e['top_mean_bits']:6.2f} {e['rest_mean_bits']:6.3f} {e['ratio_top_to_rest'] or float('inf'):6.1f} "
              f"{100 * e['share_of_positive_gain']:6.1f} {100 * e['share_of_s3_bits']:6.1f} {100 * c['opening']['top_share']:6.1f} "
              f"{100 * c['name']['top_share']:6.1f} {100 * c['digit']['top_share']:6.1f} {100 * e['dominated_share']:6.1f} {e['go']}")
    print("deciles of g:", [round(v, 2) for v in report["scores"]["g = s3-min(s8,sc)"]["deciles"]])
    print(f"{'category (g)':22s} {'count':>9s} {'base%':>7s} {'top%':>7s} {'mean g':>7s}")
    for label, c in report["scores"]["g = s3-min(s8,sc)"]["categories"].items():
        print(f"{label:22s} {c['count']:9d} {100 * c['base_share']:7.2f} {100 * c['top_share']:7.2f} {c['mean_gain'] if c['mean_gain'] is None else round(c['mean_gain'], 3)!s:>7s}")
    for label in ("pronoun_after_name",):
        c = report["scores"]["s3-sc"]["categories"][label]
        print(f"pronoun_after_name mean s3-sc: {c['mean_gain']:.3f}")
    if "mined_overlap" in report:
        print("mined overlap", {k: round(v, 4) for k, v in report["mined_overlap"].items()})
    print("VERDICT:", "GO" if report["scores"]["g = s3-min(s8,sc)"]["go"] else "NO-GO")
    if "weight_candidate" in report:
        print("weight candidate", report["weight_candidate"])


if __name__ == "__main__":
    main()
