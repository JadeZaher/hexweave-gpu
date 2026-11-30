"""Count-model and in-story copy baselines on the train text: bits per byte and where the bits go."""

import numpy as np

try:
    from honey_far_text import EOS, WORD, context_keys, count_triplets, group_ids
except ImportError:
    from scripts.honey_far_text import EOS, WORD, context_keys, count_triplets, group_ids


def interpolated_probabilities(t, cs, orders=(0, 1, 4, 8, 12, 16)):
    """Leave-one-out interpolated Witten-Bell probability of the true byte at every position."""
    prob = np.full(len(t), 1 / 256)
    for order in orders:
        idx, key, nxt = context_keys(t, cs, order)
        cb, c, types = count_triplets(key, nxt).astype(np.float64)
        del key, nxt
        sel = c > 1
        idx, cb, c, types = idx[sel], cb[sel], c[sel], types[sel]
        types = types - (cb == 1)
        prob[idx] = ((cb - 1) + types * prob[idx]) / ((c - 1) + types)
    return prob


def copy_predictor(t, cs, starts, min_distance=33, k=6, max_len=32):
    """Most recent in-story earlier occurrence of the last k bytes at distance >= min_distance."""
    idx, key, _ = context_keys(t, cs, k)
    order = np.argsort(key, kind="stable")
    gid = group_ids(key[order])
    del key
    pos = idx[order].astype(np.int64)
    del idx, order
    comp = (gid << 32) | pos
    j = np.searchsorted(comp, comp - min_distance, side="right") - 1
    ok = (pos >= min_distance) & (j >= 0)
    j = np.where(ok, j, 0)
    ok &= (comp[j] >> 32) == gid
    ok &= pos[j] >= starts[cs[pos]]
    p, q = pos[ok], pos[j][ok]
    del comp, j, gid, pos
    length = np.zeros(len(p), np.int64)
    alive = np.ones(len(p), bool)
    for step in range(max_len):
        a, b = p - 1 - step, q - 1 - step
        alive &= (a >= 0) & (b >= 0)
        x, y = t[np.maximum(a, 0)], t[np.maximum(b, 0)]
        alive &= (x == y) & (x != EOS)
        length += alive
    keep = length >= k
    return p[keep], t[q[keep]], length[keep]


def mix_bits(prob_true, hit, lam):
    """Bits of the true byte under (1-lam)*ngram + lam*[byte == copy prediction]."""
    return -np.log2((1 - lam) * prob_true + np.where(hit, lam, 0.0))


def tune_lambda(prob_true, hit):
    """Grid-search the single copy mixing weight minimising total bits."""
    grid = np.linspace(0.005, 0.95, 190)
    costs = [mix_bits(prob_true, hit, lam).sum() for lam in grid]
    return float(grid[int(np.argmin(costs))])


def copy_report(t, prob, fire_p, fire_pred, fire_len, tune_bytes=2_000_000):
    """Backoff-only vs backoff+copy bits per byte, tuned on the first tune_bytes, scored on the rest."""
    size = len(t)
    bits = -np.log2(prob)
    pf, hit = prob[fire_p], fire_pred == t[fire_p]
    tune = fire_p < tune_bytes
    lam = tune_lambda(pf[tune], hit[tune])
    edges = [8, 12, 16, 24, 32]
    bucket = np.digitize(fire_len, edges)
    lams = []
    for b in range(len(edges) + 1):
        sel = tune & (bucket == b)
        lams.append(tune_lambda(pf[sel], hit[sel]) if sel.sum() > 50 else lam)
    mixed = bits.copy()
    mixed[fire_p] = mix_bits(pf, hit, lam)
    bucketed = bits.copy()
    bucketed[fire_p] = mix_bits(pf, hit, np.array(lams)[bucket])
    rest, rest_fire = slice(tune_bytes, size), ~tune
    base = float(bits[rest].mean())
    return {"tune_bytes": tune_bytes, "backoff_bpb_eval": base,
            "copy_mix_bpb_eval": float(mixed[rest].mean()), "copy_bucketed_bpb_eval": float(bucketed[rest].mean()),
            "gap_eval": base - float(mixed[rest].mean()), "gap_bucketed_eval": base - float(bucketed[rest].mean()),
            "backoff_bpb_all": float(bits.mean()), "copy_mix_bpb_all": float(mixed.mean()),
            "lambda": lam, "lambda_by_match_length": dict(zip(["6-7", "8-11", "12-15", "16-23", "24-31", "32"], lams)),
            "fire_share_all": len(fire_p) / size, "fire_share_eval": float(rest_fire.sum() / (size - tune_bytes)),
            "copy_accuracy_when_fired": float(hit.mean()), "copy_accuracy_eval": float(hit[rest_fire].mean()),
            "backoff_true_byte_prob_when_fired": float(pf.mean()),
            "bits_per_fired_byte_backoff": float(bits[fire_p].mean()),
            "bits_per_fired_byte_mixed": float(mixed[fire_p].mean())}


def byte_categories(t):
    """Boolean masks: mutually exclusive categories plus capital and name-candidate subsets of word starts."""
    size = len(t)
    is_word = WORD[t]
    nxt_word = np.r_[is_word[1:], False]
    prev_word = np.r_[False, is_word[:-1]]
    in_word = is_word | ((t == 39) & prev_word & nxt_word)
    start = is_word & ~np.r_[False, in_word[:-1]]
    marks = np.where(t != 32, np.arange(size), -1)
    last_non_space = np.r_[-1, np.maximum.accumulate(marks)[:-1]]
    before = t[np.maximum(last_non_space, 0)]
    sentence_start = (last_non_space < 0) | np.isin(before, [46, 33, 63, 34, 10, EOS])
    capital = start & (t >= 65) & (t <= 90)
    pronoun_i = (t == 73) & ~nxt_word
    return {"word_start": start, "word_start_capital": capital,
            "word_start_capital_mid_sentence_not_I": capital & ~sentence_start & ~pronoun_i,
            "inside_word": in_word & ~start,
            "punctuation_quote": ~in_word & (t != 32) & (t != 10) & (t != EOS),
            "space": t == 32, "newline_or_eos": (t == 10) | (t == EOS)}


def bits_by_category(t, bits):
    """Share of bits and bytes, and mean bits, per category (word_start is a superset of its capital subsets)."""
    total = bits.sum()
    return {name: {"share_of_bits": float(bits[m].sum() / total), "share_of_bytes": float(m.mean()),
                   "mean_bits": float(bits[m].mean()), "bytes": int(m.sum())}
            for name, m in byte_categories(t).items()}
