"""Far-context headroom probe: count-only measurements on the stories train text (never heldout)."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "4"

import argparse
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "work/core-runs/honey-st-s6-noscale-rate2x-full-20261129.json"
OUT = ROOT / "work/probes/far-headroom-stories.json"
MAX_BYTES = 200_000_000
EOS = 3
LN2 = math.log(2)
SUFFIX_NS = (8, 12, 16, 24, 32)
TABLE = np.random.Generator(np.random.PCG64(0x5EED)).bit_generator.random_raw(256).astype(np.uint64)
BASE = 0x9E3779B97F4A7C15
WORD = np.zeros(256, bool)
WORD[48:58] = WORD[65:91] = WORD[97:123] = WORD[128:] = True
TOKEN = re.compile(rb"[A-Za-z0-9\x80-\xff]+")


def window_hashes(t, n):
    """64-bit polynomial hashes of every length-n window (random byte table, binary composition); out[i] = t[i:i+n]."""
    size = len(t)
    if n == 0:
        return np.zeros(size + 1, np.uint64)
    cur, cur_len, res, res_len = TABLE[t], 1, None, 0
    while n:
        if n & 1:
            if res is None:
                res, res_len = cur, cur_len
            else:
                keep = size - (res_len + cur_len) + 1
                res = res[:keep] * np.uint64(pow(BASE, cur_len, 2**64)) + cur[res_len:res_len + keep]
                res_len += cur_len
        n >>= 1
        if n:
            keep = len(cur) - cur_len
            cur = cur[:keep] * np.uint64(pow(BASE, cur_len, 2**64)) + cur[cur_len:cur_len + keep]
            cur_len *= 2
    return res


def context_keys(t, cs, n):
    """Positions p whose preceding n bytes lie inside one story (no EOS): returns (p, hash key, next byte)."""
    size = len(t)
    keys = window_hashes(t, n)[:size - n]
    ok = (cs[n:size] - cs[:size - n]) == 0
    idx = np.flatnonzero(ok) + n
    return idx, keys[ok], t[idx]


def group_ids(sorted_keys):
    """Run index of each element of a sorted key array."""
    new = np.empty(len(sorted_keys), bool)
    new[0] = True
    np.not_equal(sorted_keys[1:], sorted_keys[:-1], out=new[1:])
    return np.cumsum(new, dtype=np.int64) - 1


def count_triplets(key, nxt):
    """Per element: count of same (key,next), count of same key, number of distinct next under key."""
    order = np.argsort(key, kind="stable")
    gid = group_ids(key[order])
    packed = (gid << 8) | nxt[order]
    uniq, inverse, counts = np.unique(packed, return_inverse=True, return_counts=True)
    group_size = np.bincount(gid)
    types = np.bincount(uniq >> 8, minlength=len(group_size))
    out = np.empty((3, len(key)), np.uint32)
    out[0, order] = counts[inverse.reshape(-1)]
    out[1, order] = group_size[gid]
    out[2, order] = types[gid]
    return out


def collision_check(t, pos, gid, n, rng, samples=3000):
    """Byte-compare random group neighbours; returns the number of hash-collision mismatches."""
    r = rng.integers(0, len(pos) - 1, samples)
    same = gid[r] == gid[r + 1]
    a, b = pos[r][same], pos[r + 1][same]
    offsets = np.arange(-n, 0)
    return int((t[a[:, None] + offsets] != t[b[:, None] + offsets]).any(axis=1).sum())


def ambiguity(t, cs, n, rng, keep_extra=False):
    """Leave-one-out near-context ambiguity statistics for suffix length n."""
    size = len(t)
    idx, key, nxt = context_keys(t, cs, n)
    valid = len(idx)
    if valid == 0:
        return {"n": n, "valid_positions": 0, "covered": 0, "_extra": None}
    order = np.argsort(key, kind="stable")
    gid = group_ids(key[order])
    del key
    pos, nx = idx[order], nxt[order]
    del idx, nxt, order
    gsize = np.bincount(gid)
    inside = gsize[gid] >= 2
    covered = int(inside.sum())
    out = {"n": n, "valid_positions": valid, "covered": covered,
           "covered_share_of_valid": covered / valid, "covered_share_of_all": covered / size}
    if covered == 0:
        return {**out, "_extra": None}
    pos, nx, gid = pos[inside], nx[inside], gid[inside]
    out["hash_collisions_in_sample"] = collision_check(t, pos, gid, n, rng)
    uniq, cnt = np.unique((gid << 8) | nx, return_counts=True)
    ug = uniq >> 8
    ng = len(gsize)
    cf = cnt.astype(np.float64)
    clc = cf * np.log(cf)
    m = (gsize[ug] - 1).astype(np.float64)
    cm = cf - 1
    loo_sum = np.bincount(ug, weights=clc, minlength=ng)[ug] - clc + cm * np.log(np.maximum(cm, 1))
    entropy = (np.log(m) - loo_sum / m) / LN2
    distinct_others = np.bincount(ug, minlength=ng)[ug] - (cnt == 1)
    entropy_mm = entropy + (distinct_others - 1) / (2 * m) / LN2
    starts = np.flatnonzero(np.r_[True, ug[1:] != ug[:-1]])
    runs = np.diff(np.r_[starts, len(ug)])
    top = np.repeat(np.maximum.reduceat(cnt, starts), runs)
    n_top = np.repeat(np.add.reduceat((cnt == top).astype(np.int64), starts), runs)
    differs = ((cnt < top) | (n_top >= 2)).astype(np.float64)
    bucket = np.digitize(m, [2, 4, 10, 100])
    names = ["others=1", "others=2-3", "others=4-9", "others=10-99", "others>=100"]

    def summary(sel):
        weight = cf[sel].sum()
        return {"positions": int(weight), "entropy_bits": float((entropy[sel] * cf[sel]).sum() / weight),
                "entropy_bits_miller_madow": float((entropy_mm[sel] * cf[sel]).sum() / weight),
                "mode_differs": float((differs[sel] * cf[sel]).sum() / weight)}

    out.update(summary(np.ones(len(cnt), bool)))
    out["by_other_count"] = {names[b]: summary(bucket == b) for b in range(5) if (bucket == b).any()}
    if keep_extra:
        out["_extra"] = (pos, gid, nx)
    return out


def mined_pairs(cs, pos, gid, nx):
    """Cross-story, different-next pairs under shared contexts; per-position partner counts for sampling."""
    story = cs[pos].astype(np.int64)
    assert story.max() < 2**24
    ng = int(gid.max()) + 1
    gsize = np.bincount(gid, minlength=ng)
    ugx, inv_gx, c_gx = np.unique((gid << 8) | nx, return_inverse=True, return_counts=True)
    inv_gx = inv_gx.reshape(-1)
    gx_group = ugx >> 8
    ndist = np.bincount(gx_group, minlength=ng)
    sumsq = np.bincount(gx_group, weights=c_gx.astype(np.float64) ** 2, minlength=ng)
    diff_all = (gsize.astype(np.float64) ** 2 - sumsq) / 2
    u3, inv3, c3 = np.unique((gid << 32) | (story << 8) | nx, return_inverse=True, return_counts=True)
    inv3 = inv3.reshape(-1)
    gs = u3 >> 8
    new_run = np.r_[True, gs[1:] != gs[:-1]]
    run_start = np.flatnonzero(new_run)
    s_tot = np.add.reduceat(c3, run_start).astype(np.float64)
    sq = np.add.reduceat(c3.astype(np.float64) ** 2, run_start)
    same_story = np.bincount(gs[run_start] >> 24, weights=(s_tot ** 2 - sq) / 2, minlength=ng)
    cross = diff_all - same_story
    mined = cross > 0.5
    c_gs = s_tot[(np.cumsum(new_run) - 1)[inv3]]
    partners = (gsize[gid] - c_gx[inv_gx] - c_gs + c3[inv3]).astype(np.int64)
    gx_start = np.flatnonzero(np.r_[True, gx_group[1:] != gx_group[:-1]])
    cmax = np.zeros(ng, np.int64)
    cmax[gx_group[gx_start]] = np.maximum.reduceat(c_gx, gx_start)
    disjoint = np.minimum(gsize // 2, gsize - cmax)[mined].sum()
    ranked = np.sort(cross[mined])[::-1]

    def share(k):
        return float(ranked[:k].sum() / ranked.sum()) if len(ranked) else 0.0

    return {"contexts_multi_next": int((ndist >= 2).sum()), "contexts_mined": int(mined.sum()),
            "pairs": int(round(cross.sum())), "positions_in_mined_contexts": int(gsize[mined].sum()),
            "positions_with_partner": int((partners > 0).sum()), "disjoint_pair_upper_bound": int(disjoint),
            "top1_pair_share": share(1), "top10_pair_share": share(10), "top100_pair_share": share(100),
            "_cross": cross, "_partners": partners, "_story": story, "_gsize": gsize}


def esc(raw):
    """ASCII-safe rendering of bytes."""
    text = bytes(raw).decode("latin-1").replace(chr(10), "<NL>").replace(chr(EOS), "<EOS>")
    return "".join(c if 32 <= ord(c) < 127 else "?" for c in text)


class PairJudge:
    """Crude far-context decidability test on (i, j) pairs, case-insensitive whole-token matching."""

    def __init__(self, text, starts, common):
        self.text, self.starts, self.common = text, starts, common

    def side(self, p, story):
        """(token, earlier-token set) for position p; token is None if byte p is not a word byte."""
        lo, text = int(self.starts[story]), self.text
        a = b = p
        if WORD[text[p]]:
            while a > lo and WORD[text[a - 1]]:
                a -= 1
            while b < len(text) and WORD[text[b]]:
                b += 1
        token = text[a:b].lower() if b > p else None
        earlier = {m.group().lower() for m in TOKEN.finditer(text, lo, a)}
        return token, earlier

    def strict(self, token):
        """Content-word filter: at least 4 bytes and not among the 100 most frequent tokens."""
        return token is not None and len(token) >= 4 and token not in self.common

    def judge(self, i, si, j, sj):
        """Flags: true word of i occurs earlier in its story but not before j (and vice versa)."""
        ti, ei = self.side(i, si)
        tj, ej = self.side(j, sj)
        a = ti is not None and ti in ei and ti not in ej
        b = tj is not None and tj in ej and tj not in ei
        return {"both_words": ti is not None and tj is not None, "either": a or b, "both": a and b,
                "strict_either": (a and self.strict(ti)) or (b and self.strict(tj)),
                "strict_both": a and b and self.strict(ti) and self.strict(tj)}


def draw_pair(rng, mp, nx, bounds, group):
    """One uniformly random valid (i, j) pair inside a group; returns indices into the position arrays."""
    lo, hi = bounds[group], bounds[group + 1]
    weights = mp["_partners"][lo:hi].astype(np.float64)
    i = rng.choice(hi - lo, p=weights / weights.sum())
    story = mp["_story"][lo:hi]
    ok = np.flatnonzero((nx[lo:hi] != nx[lo + i]) & (story != story[i]))
    return lo + i, lo + int(rng.choice(ok))


def example_row(t, starts, pa, pb, sa, verdict):
    """Printable example: lead-in, marked 16-byte shared suffix, and both continuations."""
    pa, pb = int(pa), int(pb)
    lead = t[max(int(starts[sa]), pa - 60):pa - 16]

    def cont(p):
        raw = bytes(t[p:p + 24])
        return esc(raw[:raw.index(EOS) + 1] if EOS in raw else raw)

    return {"lead": esc(lead), "suffix": esc(t[pa - 16:pa]), "cont_a": cont(pa), "cont_b": cont(pb),
            "decidable_either": bool(verdict["either"]), "decidable_both": bool(verdict["both"])}


def sample_decidable(t, mp, pos, nx, starts, rng, samples, common):
    """Decidable fractions for pair-uniform and context-uniform samples, plus 15 examples."""
    cross, story = mp["_cross"], mp["_story"]
    bounds = np.r_[0, np.cumsum(mp["_gsize"])]
    mined = np.flatnonzero(cross > 0.5)
    judge = PairJudge(t.tobytes(), starts, common)
    result, examples = {}, []
    ctx_groups = rng.choice(mined, min(samples, len(mined)), replace=False)
    pair_groups = rng.choice(mined, samples, p=cross[mined] / cross[mined].sum())
    for label, groups in (("context_uniform", ctx_groups), ("pair_uniform", pair_groups)):
        tally = Counter()
        for g in groups:
            a, b = draw_pair(rng, mp, nx, bounds, int(g))
            verdict = judge.judge(int(pos[a]), int(story[a]), int(pos[b]), int(story[b]))
            tally.update(k for k, v in verdict.items() if v)
            if label == "context_uniform" and len(examples) < 15:
                examples.append(example_row(t, starts, pos[a], pos[b], story[a], verdict))
        result[label] = {"samples": len(groups), **{k: tally[k] / len(groups) for k in
                         ("both_words", "either", "both", "strict_either", "strict_both")}}
    return result, examples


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


def story_index(t):
    """Prefix count of EOS bytes (story id of each position) and the start offset of every story."""
    return np.r_[0, np.cumsum(t == EOS, dtype=np.int32)], np.r_[0, np.flatnonzero(t == EOS) + 1]


def load_train_text(config_path):
    """Read train.txt of the corpus the run config names; heldout is never opened."""
    root = ROOT / json.loads(Path(config_path).read_text())["data"]["root"]
    path = root / "train.txt"
    assert "heldout" not in str(path)
    with open(path, "rb") as handle:
        raw = handle.read(MAX_BYTES)
    return path, path.stat().st_size, np.frombuffer(raw, np.uint8)


def peak_mb():
    """Peak working set in MiB (Windows), else None."""
    try:
        try:
            import ngram_baseline
        except ImportError:
            from scripts import ngram_baseline
        value = ngram_baseline.peak_working_set_bytes()
        return None if value is None else round(value / 2**20)
    except Exception:
        return None


def table(title, rows, header):
    """Print a compact fixed-width table."""
    print("\n" + title)
    print("  ".join(f"{h:>14}" for h in header))
    for row in rows:
        print("  ".join(f"{v:>14.4f}" if isinstance(v, float) else f"{v!s:>14}" for v in row))


def mined_report(t, cs, starts, extra, rng, samples):
    """Part 2 report: mined pair counts, decidability estimates and examples."""
    pos, gid, nx = extra
    size = len(t)
    mp = mined_pairs(cs, pos, gid, nx)
    common = {w for w, _ in Counter(m.group().lower() for m in TOKEN.finditer(t.tobytes())).most_common(100)}
    decidable, examples = sample_decidable(t, mp, pos, nx, starts, rng, samples, common)
    out = {k: v for k, v in mp.items() if not k.startswith("_")}
    out["share_of_all_positions_in_mined_contexts"] = out["positions_in_mined_contexts"] / size
    out["share_of_all_positions_with_partner"] = out["positions_with_partner"] / size
    pairs, ctxs = decidable["pair_uniform"], decidable["context_uniform"]
    out["estimated_decidable_counts"] = {
        "pairs_either_side": pairs["either"] * out["pairs"], "pairs_both_sides": pairs["both"] * out["pairs"],
        "pairs_strict_either": pairs["strict_either"] * out["pairs"],
        "contexts_either_side": ctxs["either"] * out["contexts_mined"],
        "contexts_both_sides": ctxs["both"] * out["contexts_mined"],
        "contexts_strict_either": ctxs["strict_either"] * out["contexts_mined"]}
    return {**out, "decidable_fractions": decidable, "examples": examples}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--samples", type=int, default=40000)
    args = parser.parse_args()
    started = time.time()
    path, file_size, t = load_train_text(args.config)
    size = len(t)
    cs, starts = story_index(t)
    rng = np.random.default_rng(1)
    report = {"corpus_file": str(path.relative_to(ROOT)), "file_bytes": file_size, "bytes_used": size,
              "stories": int((t == EOS).sum()), "boundary_byte": EOS}
    print(f"[DATA] {report['corpus_file']} {file_size} bytes, used {size}, stories {report['stories']}")
    amb, extra = [], None
    for n in SUFFIX_NS:
        res = ambiguity(t, cs, n, rng, keep_extra=(n == 16))
        extra = res.pop("_extra", extra)
        amb.append(res)
        print(f"[ambiguity n={n}] {time.time() - started:.0f}s peak_mb={peak_mb()}", flush=True)
    report["ambiguity"] = amb
    table("1. near-context ambiguity (leave-one-out)", [
        (r["n"], r["valid_positions"], r["covered_share_of_valid"], r["entropy_bits"], r["entropy_bits_miller_madow"],
         r["mode_differs"], r["hash_collisions_in_sample"]) for r in amb],
        ["n", "valid_pos", "covered/valid", "H_bits", "H_MillerMadow", "mode_differs", "collisions"])
    report["mined_pairs_n16"] = mined_report(t, cs, starts, extra, rng, args.samples)
    del extra
    shown = {k: v for k, v in report["mined_pairs_n16"].items() if k != "examples"}
    print(json.dumps(shown, indent=1))
    for row in report["mined_pairs_n16"]["examples"]:
        print(f"{row['lead']}[[{row['suffix']}]] A:{row['cont_a']} | B:{row['cont_b']} either={row['decidable_either']}")
    print(f"[mined] {time.time() - started:.0f}s peak_mb={peak_mb()}", flush=True)
    prob = interpolated_probabilities(t, cs)
    fire_p, fire_pred, fire_len = copy_predictor(t, cs, starts)
    report["copy"] = copy_report(t, prob, fire_p, fire_pred, fire_len)
    report["bits_by_category"] = bits_by_category(t, -np.log2(prob))
    report["peak_working_set_mb"], report["seconds"] = peak_mb(), round(time.time() - started)
    OUT.write_text(json.dumps(report, indent=1))
    print(json.dumps(report["copy"], indent=1))
    table("4. bits by category (backoff model)", [
        (k, v["share_of_bits"], v["share_of_bytes"], v["mean_bits"]) for k, v in report["bits_by_category"].items()],
        ["category", "bit_share", "byte_share", "mean_bits"])
    print(f"wrote {OUT} peak_mb={report['peak_working_set_mb']}")


if __name__ == "__main__":
    main()
