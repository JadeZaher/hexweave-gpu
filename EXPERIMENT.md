# Experiment: sentence-score

Fill every heading before code is written (docs/HONEY-GROUPS.md 18.4).

## Question
Can the rubric tell a model that composes sentences from one that only strings real words? A deterministic minimal-pair set scored from the model's own probabilities (`hexweave score`), plus blind-judged samples, answers it without sampling noise.

## Reference arm (same bench line: 98,304 anchors)
n/a for training: this is measurement tooling, not a training arm. It is applied to the existing bench-line checkpoints `honey-s1-sweep-fp32-s7-2h-20261128` and `honey-t1-tile-n32-fp32-s7-2h-20261129` at a000000098304; the floor is the byte-bigram model on the same pairs.

## Ledger rows this responds to (F-ids from 16.5), or "new idea"
New idea (measurement): docs/HONEY-GROUPS.md 18.5. It responds to no failure row.

## What this changes that those rows said could change the outcome
Nothing in training. It adds a read-only scoring command, a 240-item pair set, and rubric columns `reason` and `sent-acc`.

## Arms
n/a (no training arms).

## Signals to read first
Per-family accuracy against the bigram floor on the same pairs; identical output on repeated calls; forced bits equal to the evaluation scorer's nll_sum in the contract test; the unigram-frequency ratio per item from `scripts/honey_pairs_check.py`.

## Pre-registered failure hypothesis
Both bench-line models sit at or near the bigram floor on every family (about 50 percent), because 98k anchors of training do not yet encode agreement, reference or causal structure, so the set cannot separate arms yet. A second failure: a family is answerable from byte statistics alone (the bigram floor is far above 50 percent), meaning the pairs leak through spelling or length.

## Tuning arms if it fails
If the floor is above chance on a family, rewrite that family's pairs so the differing words match in letters and frequency and re-run the check. If models sit at chance, keep the set for later bench lines (196,608 and up) and rely on the judged score meanwhile. If scores depend on the window padding, add a second fixed padding passage and report both.

## Result (written when the experiment ends, before merge or parking)
