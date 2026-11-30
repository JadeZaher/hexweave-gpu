"""Far-context headroom probe: count-only measurements on the stories train text (never heldout)."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "4"

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

try:
    from honey_far_text import EOS, context_keys, group_ids, story_index
except ImportError:
    from scripts.honey_far_text import EOS, context_keys, group_ids, story_index
try:
    from honey_far_pairs import mined_pairs, mined_report
except ImportError:
    from scripts.honey_far_pairs import mined_pairs, mined_report
try:
    from honey_far_copy import bits_by_category, copy_predictor, copy_report, interpolated_probabilities
except ImportError:
    from scripts.honey_far_copy import bits_by_category, copy_predictor, copy_report, interpolated_probabilities

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "work/core-runs/honey-st-s6-noscale-rate2x-full-20261129.json"
OUT = ROOT / "work/probes/far-headroom-stories.json"
MAX_BYTES = 200_000_000
LN2 = math.log(2)
SUFFIX_NS = (8, 12, 16, 24, 32)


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
