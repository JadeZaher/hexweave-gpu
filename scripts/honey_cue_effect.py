"""Cue effect on mirrored pair families: bits by which swapping the cue shifts the preference the right way.

Reads `hexweave score` reports (their `items` carry bits_good / bits_bad per item) and the pair set's
`mirror` field. For twins A and B with swapped continuations, margin = bits_bad - bits_good; the cue
effect is (margin_A + margin_B) / 2: zero for a model that ignores the cue, positive when the cue
moves the choice the right way. Usage: honey_cue_effect.py <pairs.jsonl> <tag>=<glob> [...]
"""
import collections, glob, json, statistics, sys


def main():
    pairs = {item["id"]: item for item in map(json.loads, open(sys.argv[1], encoding="utf-8"))}
    families = sorted({item["family"] for item in pairs.values() if item.get("mirror")})
    print(f"{'tag':10}" + "".join(f"{name[:12]:>26}" for name in families))
    for argument in sys.argv[2:]:
        tag, pattern = argument.split("=", 1)
        scored = {item["id"]: item for path in glob.glob(pattern) for item in json.load(open(path))["items"]}
        cells = []
        for family in families:
            effects = collections.OrderedDict()
            for key, item in pairs.items():
                twin = item.get("mirror")
                if item["family"] != family or not twin or key > twin or key not in scored or twin not in scored:
                    continue
                margins = [scored[k]["bits_bad"] - scored[k]["bits_good"] for k in (key, twin)]
                effects[key] = sum(margins) / 2
            values = list(effects.values())
            if len(values) < 2:
                cells.append(f"{'-':>26}")
                continue
            mean, error = statistics.mean(values), statistics.stdev(values) / len(values) ** 0.5
            positive = sum(1 for value in values if value > 0)
            cells.append(f"{mean:+7.3f}±{error:.3f} {positive:2d}/{len(values):2d}+ ")
        print(f"{tag:10}" + "".join(f"{cell:>26}" for cell in cells))


if __name__ == "__main__":
    main()
