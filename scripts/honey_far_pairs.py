"""Mined cross-story pairs and the crude far-context decidability test (train text only)."""

from collections import Counter

import numpy as np

try:
    from honey_far_text import EOS, TOKEN, WORD, esc
except ImportError:
    from scripts.honey_far_text import EOS, TOKEN, WORD, esc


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


class PairJudge:
    """Crude far-context decidability test on (i, j) pairs, case-insensitive whole-token matching."""

    def __init__(self, text, starts, common):
        self.text, self.starts, self.common = text, starts, common

    def side(self, p, story, min_gap=0):
        """(token, earlier-token set) for position p; earlier tokens must end at least min_gap bytes before p."""
        lo, text = int(self.starts[story]), self.text
        a = b = p
        if WORD[text[p]]:
            while a > lo and WORD[text[a - 1]]:
                a -= 1
            while b < len(text) and WORD[text[b]]:
                b += 1
        token = text[a:b].lower() if b > p else None
        earlier = {m.group().lower() for m in TOKEN.finditer(text, lo, a) if m.end() <= p - min_gap}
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
