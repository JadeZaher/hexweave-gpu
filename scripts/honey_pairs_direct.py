"""Direct pair-set score with the standard in-register preamble: family counts and cue effect.

Skips the rubric's text sampling (slow or impossible for some checkpoints) and calls `hexweave score`
in chunks through `honey_rubric.run_score`. Writes work/probes/pairs-<run>-<checkpoint>.json.
Usage: honey_pairs_direct.py <run> [<run> ...] [--checkpoint aNNN] --score-binary <exe>
"""
import argparse, collections, json, pathlib, statistics, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import honey_cue_gap, honey_rubric  # noqa: E402

FAMILIES = ("word_order", "pronoun_agreement", "reference", "cause_effect", "contrast", "completion")


def cue_effects(pairs, scored):
    """Per family: mean cue effect in bits, its standard error, and pairs with a positive effect."""
    effects = collections.defaultdict(list)
    for key, item in pairs.items():
        twin = item.get("mirror")
        if not twin or key > twin or key not in scored or twin not in scored:
            continue
        effects[item["family"]].append(sum(scored[k]["bits_bad"] - scored[k]["bits_good"] for k in (key, twin)) / 2)
    return {family: {"mean": statistics.mean(values), "error": statistics.stdev(values) / len(values) ** 0.5,
                     "positive": sum(value > 0 for value in values), "pairs": len(values)}
            for family, values in effects.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--checkpoint", default="a000000098304")
    parser.add_argument("--score-binary", required=True)
    args = parser.parse_args()
    path = honey_rubric.PAIR_SETS["story-360-v5"]
    if "heldout" in str(path).lower():
        raise SystemExit("refusing a held-out path")
    items = [json.loads(line) for line in open(path, encoding="utf-8")]
    pairs = {item["id"]: item for item in items}
    for run in args.runs:
        preamble, digest = honey_cue_gap.story_preamble(run)
        scored = honey_cue_gap.score_items(run, args.checkpoint, args.score_binary, items, preamble)
        counts = collections.Counter(row["family"] for row in scored.values() if row["correct"])
        effects = cue_effects(pairs, scored)
        result = {"run": run, "checkpoint": args.checkpoint, "preamble_sha256": digest, "total": sum(counts.values()),
                  "families": {family: counts[family] for family in FAMILIES}, "cue_effect": effects}
        out = honey_rubric.DATA / "work/probes" / f"pairs-{run}-{args.checkpoint}.json"
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        cells = " ".join(f"{family[:9]} {counts[family]:2d}" for family in FAMILIES)
        cues = " ".join(f"{family[:7]} {effects[family]['mean']:+.2f}±{effects[family]['error']:.2f}" for family in FAMILIES if family in effects)
        print(f"{run}\n  total {result['total']}/360 | {cells}\n  cue effect (bits): {cues}", flush=True)


if __name__ == "__main__":
    main()
