# Experiment: weight-mix

Fill every heading before code is written (docs/HONEY-GROUPS.md 18.4).

## Question
Are consecutive sweep-path tiles linearly connected in weight space? If one pass (or two) through the element-wise mean of tiles A and B costs little readout loss versus the normal two passes, a mixture of weights (HONEY-GROUPS 22) is viable as built; if it costs a lot, mixing needs the rotation alignment (15.2) first. W0 is measurement only, no training: `hexweave probe-rotation ... --mixes`.

## Reference arm (same bench line: 98,304 anchors)
Sweep on the same binary: the probe's own unreplaced readout loss on the report half, plus its single-skip losses, and a far-pair control (tiles j and j+9 each replaced by their mean).

## Ledger rows this responds to (F-ids from 16.5), or "new idea"
New idea (spec 22).

## What this changes that those rows said could change the outcome
Nothing in training. It adds a read-only measurement to the rotation probe (16.6/16.7) so a later X1 arm (2-tile mixture per path step) is only built if W0 is favourable.

## Arms
W0 variants per consecutive pair (A, B): mean_once (one pass, mean tile), mean_twice (two passes, mean tile), a_twice and b_twice (two passes through A or B: the "lost distinct weights" control), mean_both (both steps stay, each uses the mean tile). Far-pair control (j, j+9): mean_both, a_both, b_both. Later, only if W0 is favourable: X1 fixed 1/2 two-tile mixture per step, X2 router coefficients, X3 Lambert-charge coefficients; reference sweep on the same binary.

## Signals to read first
Report-half mean readout loss per variant against the unreplaced loss and the single-skip losses; consecutive versus far pairs on equal terms (mean_both); mean_* versus a_twice/b_twice. For X arms: rubric, anchors per second, loaded tiles at peak.

## Pre-registered failure hypothesis
Mixing averages away what distinguishes tiles, so the model behaves as fewer, blurrier tiles: mean_* loses about as much as skipping, or far-pair mean_both is no worse than consecutive mean_both.

## Tuning arms if it fails
Sparse coefficients (top-1 plus a small share); mixing only FFN weights and keeping attention per tile; rotation-aligned mixing (15.2).

## Result (written when the experiment ends, before merge or parking)
