---
type: Track Spec
title: HONEY research loop: worktree-driven experiments toward better language
description: Umbrella track for the autonomous experiment loop on hexweave-gpu.
tags: [research, honey-research-loop-20261129, in_progress]
timestamp: 2026-11-29T10:30:00-07:00
resource: ./metadata.json
---

# Overview
Run worktree-driven experiments on the hex-routed byte model until its sampled language improves,
judged at a common bench line. The detailed designs live in
[`docs/HONEY-GROUPS.md`](../../../docs/HONEY-GROUPS.md); this track holds the order of work and
who owns which files. Live state: [`../../RUNBOOK.md`](../../RUNBOOK.md).

# Success criteria
- Every arm reaches 98,304 anchors with full evaluations and has a rubric row.
- Every experiment ends with a result row (pass or fail) in the ledger before merge or parking.
- The best arm's language score rises above the current references (sweep 29.0, T1 18.8) by more
  than the seed band, with bits per byte not worse.
- The memory rule holds in every merged arm (peak loaded tiles within the cap, logged).

# Hypotheses under test (spec section)
| Id | Hypothesis | Section |
|---|---|---|
| D1 | depth across byte positions inside the wave, with cross-position credit | 16.3, 16.4 |
| M | per-tile trace memory with graded retention beats the record list | 14.6, 14.7 |
| L | a learned walk with Lambert inversion and/or a mesh rotation step keeps traffic even and gives tiles distinct work | 15.5-15.7 |
| R | tiles are related by rotations; closed-form rotations can serve as handoffs and memory reads | 15.2, 16.6 |
| S | host batching, then GPU batching, raises anchors per second without changing results | 19 |
| T | tile order matches the all-tiles-loaded sweep; larger waves help per second | 13.9 |

# Out of scope
A conventional-transformer ceiling baseline; publication; anything pushed or installed without the
owner.
