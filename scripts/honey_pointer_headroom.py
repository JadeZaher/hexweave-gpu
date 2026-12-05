"""Far match-pointer headroom on training text: coverage, precision and ideal-mixture saving.

For each position, the pointer is the most recent earlier position at distance FAR..=reach whose
preceding n bytes equal the reader's last n bytes; it predicts the byte that followed there. The
saving is measured against an order-k count model fitted on a disjoint slice, mixing the pointer in
with a weight chosen per bucket of the base model's probability of the pointed byte (an oracle-fit
upper bound for one pointer). Reads train text only; any path containing "heldout" is refused.
"""
import argparse
import math

FAR = 34
WEIGHTS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def fit(train, order):
    counts = {}
    for i in range(order, len(train)):
        row = counts.setdefault(train[i - order:i], {})
        row[train[i]] = row.get(train[i], 0) + 1
    totals = {context: sum(row.values()) for context, row in counts.items()}

    def probability(context, byte):
        row = counts.get(context)
        return 1 / 256 if not row else (row.get(byte, 0) + 0.05) / (totals[context] + 12.8)

    return probability


def pointer_rows(text, base, probability, order, n, reach):
    """(base probability of target, pointer correct, base probability of pointed byte) per covered position."""
    seen, rows = {}, []
    for t in range(16, len(text)):
        places = seen.setdefault(text[t - n:t], [])
        j = len(places) - 1
        while j >= 0 and t - places[j] < FAR:
            j -= 1
        if j >= 0 and t - places[j] <= reach:
            pointed = text[places[j]]
            rows.append((base[t - 16], pointed == text[t], probability(text[t - order:t], pointed)))
        places.append(t)
        del places[:-64]
    return rows


def saving(rows, length):
    buckets = {}
    for p, ok, q in rows:
        buckets.setdefault(min(int(-math.log2(max(q, 1e-6))), 9), []).append((p, ok))
    before = sum(-math.log2(p) for p, _, _ in rows)
    after = sum(
        min(sum(-math.log2((1 - w) * p + (w if ok else 0)) for p, ok in bucket) for w in WEIGHTS)
        for bucket in buckets.values()
    )
    return (before - after) / length


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", help="training text file")
    parser.add_argument("--orders", default="2,3,5")
    parser.add_argument("--pointers", default="3:512,4:512,4:4095,6:4095,8:4095", help="n:reach list")
    parser.add_argument("--score-bytes", type=int, default=1_200_000)
    parser.add_argument("--fit-bytes", type=int, default=7_000_000)
    args = parser.parse_args()
    if "heldout" in args.train.lower():
        raise SystemExit("refused: held-out text is never read")
    with open(args.train, "rb") as handle:
        data = handle.read(2_000_000 + args.fit_bytes)
    text, train = data[:args.score_bytes], data[2_000_000:]
    for order in (int(k) for k in args.orders.split(",")):
        probability = fit(train, order)
        base = [probability(text[t - order:t], text[t]) for t in range(16, len(text))]
        print(f"order-{order} base {sum(-math.log2(p) for p in base) / len(text):.3f} bits/byte")
        for n, reach in (map(int, item.split(":")) for item in args.pointers.split(",")):
            rows = pointer_rows(text, base, probability, order, n, reach)
            precision = sum(ok for _, ok, _ in rows) / max(len(rows), 1)
            print(f"  n={n} reach={reach} coverage {len(rows) / len(text):.3f} precision {precision:.3f} "
                  f"saving {saving(rows, len(text)):.3f} bits/byte")


if __name__ == "__main__":
    main()
