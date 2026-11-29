# Experiment: gpu-forward (HONEY §19, stages H0 and H1)

Branch `exp/gpu-forward` from b387258. Design: docs/HONEY-GROUPS.md §19 (main checkout).

## Question
Where does the time of a tile-order wave go inside the tile forward and backward, and does
batching a wave's N positions on the host (position-lane SIMD products, direct gradient
accumulation) raise anchors per second while staying bitwise identical?

## Reference arm
Per-visit path at b387258: one `Tile::cache` / `backward_rows` per position, scalar
`rows_product`, a fresh full-tile `TileGradients` per backward visit added into the
accumulator (`connected.batch_visits: false`).

## New idea (speed)
H0: a finer clock (`tile_seconds`) beside `phase_seconds`.
H1: one batched forward and backward per loaded tile over its N positions. Matrix-vector
products run one AVX2 lane per position, each lane repeating the scalar summation order
(mul then add, no FMA, no reassociation); transposes reuse each weight row across positions;
weight gradients accumulate straight into the per-tile sum in cursor order.

## Arms
- A: `batch_visits: false` (reference), two runs.
- B: `batch_visits: true`, two runs.
Same config copy of honey-t1-tile-n32-fp32-s7-2h (anchors 4096, eval off/minimal,
wall 600 s), outputs under this worktree's work/.

## Signals
anchors per second; `tile_seconds` (attn_fwd, pulse_fwd, ffn_fwd, norm_route, ffn_bwd,
pulse_bwd, attn_bwd, grad_object, task, credit, flush, apply); `phase_seconds`.
Bitwise identity tests (B vs A on the same state).

## Pre-registered failure hypothesis
The products are not the bottleneck: attention over ~120 log-span rows (rope dots, softmax,
weighted sums, prefix adjoints) and per-position bookkeeping dominate, so B is within
run-to-run noise of A. Or contention with the live training runs swamps the difference.

## Tuning arms (not run in H1)
Product row-block size (4 rows per pass), transpose column block (64), lanes of 8 vs 16
(two ymm per row), H2 scoped threads over positions.

## Results (2026-11-29, binary work/bins/gpu-forward-15541e54624f.exe, commit 2e263cd)
Config: copy of honey-t1-tile-n32-fp32-s7-2h with anchors 4096, eval at 4096 only
(budget 10 s, retention 0), wall 600 s; run directly (`hexweave.exe train --config`) from
this worktree, outputs in work/core-runs/h1-measure-*. Under contention: the live
honey-t1 training (main checkout) ran throughout. Order a1, b1, a2, b2.

| run | batch_visits | anchors/training s | training s |
|---|---|---|---|
| a1 | false | 18.49 | 221.6 |
| a2 | false | 18.60 | 220.2 |
| b1 | true | 24.74 | 165.6 |
| b2 | true | 24.67 | 166.0 |

tile_seconds (a1 / b1): grad_object 32.8 / 0.7, ffn_fwd 8.2 / 3.2, attn_fwd 6.4 / 4.6,
pulse_fwd 2.8 / 0.7, attn_bwd 11.0 / 7.5, ffn_bwd 4.2 / 2.8, pulse_bwd 4.5 / 1.7,
apply 18.6 / 17.4, flush 8.0 / 7.9, credit 5.8 / 5.6. Phase gather 101 -> 60, route 33 -> 23.
Identity: all four runs end with the same train loss and byte-identical checkpoint tiles.
Failure hypothesis rejected for this config: +33% anchors/s, far beyond the 0.6% run spread.
Next costs: apply (Adam step) and shared bookkeeping (phase `shared` ~51 s) are now the largest.

## Stage B/C (2026-11-29, all batched, sync_tiles false, 3 other hexweave.exe processes live)
| arm | anchors/s | observe s | decode s | hash s |
|---|---|---|---|---|
| 2426a0e7d9a2 (before) | 26.39 / 25.80 | 45.1 / 46.8 | 19.9 / 20.2 | 15.0 |
| predictor kernels | 30.08 / 29.40 | 24.6 / 25.3 | 19.9 / 20.2 | 15.0 |
| + verify_tiles false | 32.26 / 31.31 | 24.8 / 25.3 | 9.5 / 10.0 | 5.0 |
All runs: identical final train loss.
