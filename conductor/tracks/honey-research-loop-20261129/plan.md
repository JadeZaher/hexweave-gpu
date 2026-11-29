---
type: Implementation Plan
title: HONEY research loop plan
description: Ordered work for the experiment loop; mirrors docs/HONEY-GROUPS.md sections 17-19.
tags: [research, honey-research-loop-20261129, in_progress]
timestamp: 2026-11-29T10:30:00-07:00
resource: ./metadata.json
---

# Plan
Spec: [./spec.md](./spec.md). Each item: design section -> critique -> build -> review -> one
test sweep -> arms to the bench line -> rubric row -> ledger row.

## Phase 1: tile order and its references
- [x] Tile-order waves and tile-major evaluation (13.9), reviewed
- [x] T1 to the bench line: 3.572 bits per byte, language 18.8
- [ ] T1n (seed 8): noise band for bits per byte and for the language score
- [ ] T1s (rate scaling off): is the early lag the curriculum scaling (ledger F6)
- [ ] T2 (N = 128, K = 8): supervision per second; if worse, rate arms (ledger F3)

## Phase 2: depth (D1)
- [x] Deep rows built, reviewed, fixes applied (mass gate, warm evaluation cache)
- [ ] Independent review of the fix round
- [ ] D0 / Dd / De to the bench line; read gate value, attention share on deep rows, loss by
      position in wave; expect the repeat and register measures to move first

## Phase 3: memory (M)
- [x] Trace memory built and reviewed (14.6)
- [ ] M0 / M1 / M3 to the bench line (`slice_mode: full`)
- [ ] R1 trace read as rotation; cascade; 4-bit chained traces (14.7, 15.2)

## Phase 4: routing (L), worktree `routing`
- [ ] Learned walk, Lambert inversion, rotation step built (15.6, 15.7), reviewed
- [ ] L1 / L2 / L4 / L5 against the sweep on that binary
- [ ] Merge or park with a ledger row

## Phase 5: speed (S), worktree `gpu-forward`
- [ ] H0 finer clock; H1 host batching bitwise-identical; measured before and after
- [ ] H2 threads; then G1-G3 only if each beats the stage before it (19)

## Phase 6: judging
- [x] Bench line 98,304; rubric with five word-level measures (18.2)
- [ ] R-sent: sentence-level scores (18.5): minimal-pair reasoning accuracy from the model's own
      probabilities, and a judged sentence score on samples
- [ ] Rubric row for every finished arm; raise the line when arms stop separating

## Phase 7: candidate gate, then quantization (spec 22.1)
- [ ] Second seed and a longer run for the best arm of each family
- [x] Candidate gate set (owner confirmed 2026-11-29, spec 18.7): 240 pairs, two seeds, overall >= 75%,
      every family >= 60%, agreement and cause-and-effect >= 65%, judged score agreeing, reached by
      98,304, 196,608 or 393,216 anchors
- [ ] An arm passes the candidate gate
- [ ] Per-tile capacity setting; post-training quantization of the candidate guided by per-tile
      measurements (skip cost, depth-curve share, mixability)
- [ ] Shape and tile count as run settings (21.1): stage 1 built, stages 2-4 to do
