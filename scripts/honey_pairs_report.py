"""Pair-set sub-scores for rubric rows: by `subset` and `sentiment` label, a shortcut flag, display names.

Used by scripts/honey_rubric.py; the labels and their meaning are in docs/pairs-v5-20261129.md.
"""
import collections

DISPLAY_NAMES = {"pronoun_agreement": "reflexive binding", "reference": "reference (binding)"}
SPLIT_FIELDS = {"reference": "subset", "contrast": "subset", "cause_effect": "sentiment"}
SHORTCUT_ACCURACY, SHORTCUT_BOTH = 0.9, 0.6


def labels_of(items):
    """Item id -> the label its family is split by (SPLIT_FIELDS), for items that carry one."""
    return {item["id"]: item[SPLIT_FIELDS[item["family"]]] for item in items
            if item["family"] in SPLIT_FIELDS and SPLIT_FIELDS[item["family"]] in item}


def shortcut_suspect(entry):
    """High item accuracy with few mirrored pairs both right: the family is likely solved by a shortcut."""
    rate = entry.get("both_correct_rate")
    return entry["n"] > 0 and entry["accuracy"] >= SHORTCUT_ACCURACY and rate is not None and rate < SHORTCUT_BOTH


def split_scores(items, labels, family, scorer):
    """Per label of `family`: `scorer(rows)` over the scored items carrying that label (pair rates count only
    pairs whose partners share the label)."""
    groups = collections.defaultdict(list)
    for row in items:
        if row.get("family") == family and row.get("id") in labels:
            groups[labels[row["id"]]].append(row)
    return {label: scorer(rows) for label, rows in sorted(groups.items())}


def family_lines(sentence):
    """Printable per-family lines of a row's `sentence` block, with display names and sub-scores."""
    lines = []
    for family, entry in sentence.get("families", {}).items():
        low, high = entry.get("wilson", (0.0, 1.0))
        lines.append(f"  {DISPLAY_NAMES.get(family, family):<20} {entry['correct']:>3}/{entry['n']:<3} "
                     f"{100 * entry['accuracy']:5.1f}% [{100 * low:4.1f}-{100 * high:4.1f}]  ties {entry.get('ties', 0)}  "
                     f"pairs both/one/none {entry.get('both_correct', '-')}/{entry.get('one_correct', '-')}/"
                     f"{entry.get('both_wrong', '-')}{'  SHORTCUT?' if entry.get('shortcut_suspect') else ''}")
        for label, part in entry.get("split", {}).items():
            lines.append(f"    {label:<18} {part['correct']:>3}/{part['n']:<3} {100 * part['accuracy']:5.1f}%")
    return lines
