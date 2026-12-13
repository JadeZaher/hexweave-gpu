"""Positive control for the cue-gap probe: scorers known to use (or ignore) the far cue, read by honey_cue_gap.summarize.

The probe needs from a model only `score(items) -> {id: {bits_good, bits_bad}}` (the `hexweave score` contract that
`honey_rubric.run_score` wraps); its effect is the mirrored-twin mean margin. Scorers here:
- `skipgram`: trained from train.txt alone, task-blind: a mixture of lag-j byte bigrams P_j(y | x_{t-j}), j <= max_lag,
  weighted by bias-corrected mutual information (Miller 1955 correction). It uses a far cue iff the data pays it to.
- `oracle-R`: analytic, reads the cue when gap <= R (p = 1 - eps on sigma(K)), else uniform; R = inf is the ceiling.
- `blind`: unigram; mirrored twins cancel it, so its effect is exactly 0.
Usage: honey_planted_control.py work/corpora/planted-mix-paired [--max-lag 520] [--out path]
"""

import argparse
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import honey_cue_gap  # noqa: E402
from honey_planted_corpus import sigma  # noqa: E402

EPSILON = 1e-3


def lag_tables(data: bytes, max_lag: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per lag j: smoothed P_j(y | x) (256 x 256), bias-corrected MI weight, and the unigram."""
    x = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
    unigram = (np.bincount(x, minlength=256) + 1e-3) / (len(x) + 0.256)
    tables, weights = np.zeros((max_lag + 1, 256, 256), dtype=np.float32), np.zeros(max_lag + 1)
    for lag in range(1, max_lag + 1):
        joint = np.bincount(x[:-lag] * 256 + x[lag:], minlength=65536).reshape(256, 256).astype(np.float64)
        total = joint.sum()
        rows, cols = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
        mask = joint > 0
        mi = (joint[mask] / total * np.log2(joint[mask] * total / (rows @ cols)[mask])).sum()
        bias = (np.count_nonzero(rows) - 1) * (np.count_nonzero(cols) - 1) / (2 * total * math.log(2))
        weights[lag] = max(0.0, mi - 4 * bias)
        tables[lag] = (joint + 1e-3) / (rows + 0.256)
    return tables, weights / weights.sum() if weights.sum() > 0 else weights, unigram


def skipgram_scorer(data: bytes, max_lag: int):
    """Scorer from the trained lag mixture (falls back to the unigram where no lag carries information)."""
    tables, weights, unigram = lag_tables(data, max_lag)

    def probability(context: bytes, byte: int) -> float:
        lags = [lag for lag in range(1, min(max_lag, len(context)) + 1) if weights[lag] > 0]
        if not lags:
            return float(unigram[byte])
        mass = sum(weights[lag] for lag in lags)
        return float(sum(weights[lag] * tables[lag, context[-lag], byte] for lag in lags) / mass)
    return probability


def oracle_scorer(reach: float):
    """Analytic scorer that reads the cue byte (context[1]) iff the gap is within `reach`."""
    table = sigma()

    def probability(context: bytes, byte: int) -> float:
        if len(context) - 2 <= reach:
            return 1 - EPSILON if chr(byte) == table[chr(context[1])] else EPSILON / 15
        return 1 / 16
    return probability


def score(items: list[dict], probability) -> dict:
    """The `hexweave score` contract for one-byte continuations: id -> bits of good and bad."""
    scored = {}
    for item in items:
        context = item["context"].encode("ascii")
        bits = {key: -math.log2(probability(context, ord(item[key]))) for key in ("good", "bad")}
        scored[item["id"]] = {"bits_good": bits["good"], "bits_bad": bits["bad"]}
    return scored


def run(corpus: pathlib.Path, max_lag: int) -> dict:
    """Summaries of every scorer on the corpus's probe.jsonl (train.txt only is read)."""
    items = [json.loads(line) for line in (corpus / "probe.jsonl").read_text(encoding="utf-8").splitlines()]
    scorers = {"skipgram": skipgram_scorer((corpus / "train.txt").read_bytes(), max_lag), "blind": lambda c, b: 1 / 16,
               "oracle-inf": oracle_scorer(math.inf), "oracle-64": oracle_scorer(64)}
    return {name: honey_cue_gap.summarize(items, score(items, scorer)) for name, scorer in scorers.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=pathlib.Path)
    parser.add_argument("--max-lag", type=int, default=520)
    parser.add_argument("--out", type=pathlib.Path)
    arguments = parser.parse_args()
    if "heldout" in str(arguments.corpus).lower():
        raise SystemExit("refused: held-out text is never read")
    result = run(arguments.corpus, arguments.max_lag)
    for name, summary in result.items():
        print(name)
        honey_cue_gap.print_table(summary)
    out = arguments.out or pathlib.Path("work/probes") / f"planted-control-{arguments.corpus.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"corpus": str(arguments.corpus), "max_lag": arguments.max_lag, "summary": result},
                              indent=1), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
