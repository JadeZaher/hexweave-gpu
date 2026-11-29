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
