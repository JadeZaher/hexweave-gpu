# Experiment: deepkeys

Fill every heading before code is written (docs/HONEY-GROUPS.md 18.4).

## Question
Do far rows carrying each position's deepest (final routed) state, readable by every tile, help where previous-tile rows (near-raw, 98% the input) did not? See src/causal/AGENTS.md §Final-state deep rows.
## Reference arm (same bench line: 98,304 anchors)
s6-noscale-rate2x-full (2.260) and the far-rows arms.
## Ledger rows this responds to (F-ids from 16.5), or "new idea"
F9 and the far-rows result: gates 0.0-0.5, 4-7% attention mass, no gain.
## What this changes that those rows said could change the outcome
The row is a contextualised state (what the readout sees), not one raw-ish byte, and tile 0 reads it too; cached keys are written once.
## Arms
`deep_rows: 32, deep_far: true, deep_source: "final", deep_rows_credit: false`, anchor_batch 32; also R = 48 and R = 83.
## Signals to read first
Gate per tile (including tile 0), `deep_mass`, `row_age_waves_mean`, probe far-bin mass, held-out bits per byte at 32,768 anchors, mirrored pairs.
## Pre-registered failure hypothesis
Final states from 2-6 waves old weights are too stale to be read as keys, or the gate stays near 0 as before.
## Tuning arms if it fails
Delayed key credit (sketched, unbuilt); smaller R; evaluate staleness by refreshing keys.
## Result (written when the experiment ends, before merge or parking)
