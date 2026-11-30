# Experiment: farkeys

Fill every heading before code is written (docs/HONEY-GROUPS.md 18.4).

## Question
Does giving tile k the outputs of tile k-1 at the positions of the log-span rows 33 or more bytes back (`connected.deep_far`, R rows, newest byte of each span) lower held-out bits per byte or move a mirrored pair family, where the near deep rows (positions 1..=32, already single-byte window rows) did not? See src/causal/AGENTS.md §Far deep rows.
## Reference arm (same bench line: 98,304 anchors)
s6 (rates x2, full slice, rate scaling off): 2.260; arm config based on work/core-runs/honey-st-s6-noscale-rate2x-full-20261129.json plus `deep_rows: 32, deep_far: true`.
## Ledger rows this responds to (F-ids from 16.5), or "new idea"
F9 (deep rows R = 32 on stories: no change, the row repeats what the tile already has); 23.5 (context-blind past ~16 bytes).
## What this changes that those rows said could change the outcome
F9 named "rows that carry new information": a far row is a contextualised key (the previous tile's output at that position, which has attended its own window) at 34 to 183 bytes, where a window row is only a pooled raw byte embedding.
## Arms
far32: `deep_rows: 32, deep_far: true` (reach 183 positions). far16: R = 16 (reach 74). far48: R = 48 (reach 471). Detached (`deep_rows_credit: false`) first.
Window curriculum: far rows need offset < window bytes (`connected_deep.rs` `sources`). The window is `128 + 3967 * draw^e` bytes (`connected_landmark.rs:116-137`, draw uniform per anchor, e = 2.5 - 2 * progress, progress = clamp((4 - baseline) / 2) with baseline the loss starting at ln 256 = 5.55), so it is keyed to the loss baseline, not to an anchor count. At e = 2.5 (baseline >= 4): 82% of windows exceed 183 bytes (R = 32 rows all present) and 62% exceed 471 (R = 48); at e = 0.5 (baseline <= 2): 99.98% and 99.2%. The first 4,095 anchors have windows of t + 1 bytes as well. Watch `rows_present_mean` in the deep_rows log record.
## Signals to read first
Gate per tile (opens above 0?), `deep_mass`, `probe-attention` far-deep distance bins (mass and gradient share), mirrored pair families (28-31 of 60 now), held-out bits per byte at 32,768 anchors against s6 (2.922).
## Pre-registered failure hypothesis
The gate opens but the far rows add nothing the window already has: a 4-tile-deep contextual key at 100+ bytes carries no usable signal at this horizon (anchors and tile depth too few), same as F9.
## Tuning arms if it fails
Longer horizon; rows taken at the span's oldest byte instead; R = 48; credit on.
## Result (written when the experiment ends, before merge or parking)
Not run.
