---
type: Runbook
title: HONEY research loop runbook
description: Live state and resume instructions for worktree-driven experimentation in hexweave-gpu.
tags: [honey, runbook, honey-research-loop-20261129]
timestamp: 2026-11-29T10:30:00-07:00
resource: ./tracks/honey-research-loop-20261129/metadata.json
---

# HONEY research loop runbook

The copy in the main checkout (`C:\Users\atooz\Programming\hexweave-gpu\conductor\RUNBOOK.md`) is
the live one. Copies inside worktrees are snapshots from when the worktree was created.

## Goal and owner's thesis
A competitive byte-level language model trained locally on one RTX 4060 under a bounded-memory
rule (charter: `docs/HONEY-CHARTER.md`). Owner's thesis (2026-11-29): the recipe is close and is
missing one to three components, all about capturing backpropagation's thoroughness by folding it
through the hex geometry into local-first training. Better language is the target; bits per byte
alone is not.

## How the owner wants this run
- **The memory bound is a goal, not a trade-off (owner, 2026-11-29).** Every performance gain is
  made inside it: at most `resident_tiles == workers` tiles decoded at once, one tile's weights on
  the device, the held-activation bound. Never propose, measure or build a relaxation of it;
  doing so is misaligned with the project's objective. Speed ideas that need more are listed as
  "outside the bound" and dropped.
- **The dial is what is fixed, not the model.** Tile shape and tile count may change, provided a
  memory dial always exists and holds for any shape and count (spec section 21).
- **Autonomous loop.** Propose -> independent critique -> build -> independent code review ->
  one test sweep -> arms to the bench line -> record -> next. No check-ins between items.
- **Go to the owner for:** changes to goal, memory rule, data, installs, pushes, dropping an idea.
- **A negative result is a failed experiment, never a refutation.** Ledger row with hypothesis,
  what could change it, tuning arms (`docs/HONEY-GROUPS.md` 16.5, ids F1..). Only the owner
  drops an idea.
- **No parked "deferred" items** in reports; do the work or queue it with an owner and next action.
- **FP32 first, quantize after.** The candidate search runs in FP32; quantization is post-training,
  on the first candidate that passes the sentence-level reasoning gate, guided by a per-tile
  capacity setting (spec 22.1). No training-time MXFP4 twins until then.
- **Stories only for the candidate search (owner, 2026-11-29).** Arms train on
  `work/corpora/tinystories` until an arm passes the sentence-level reasoning gate; encyclopedia
  text returns afterwards as its own experiment (spec 20.4, 20.5). Run names start `honey-st-`.
  Reference: `honey-i1-stories-only-fp32-s7-20261129` (2.516 bits per byte, language 71.8).
- **Candidate gate (owner confirmed 2026-11-29, spec 18.7).** 240 minimal pairs, same-style filler, two
  seeds: overall >= 75%, every family >= 60%, agreement and cause-and-effect >= 65%, judged score
  agreeing, reached by 98,304, 196,608 or 393,216 anchors. Quantization starts only after an arm passes.
- **No conventional-transformer ceiling baseline** (declined: different class of model).
- Never use the Workflow tool. Subagent tiers: haiku / sonnet / opus; executor-high only for
  architecture-level slices. Author and reviewer are always separate agents.
- Reports: link `file:line`, quote the load-bearing lines, end with a Sharpen block.

## Where things are
| Thing | Location |
|---|---|
| Designs, results, plan, ledger | `docs/HONEY-GROUPS.md` sections 13-19 (plan: 17; bench and rubric: 18; speed: 19; ledger: 16.5) |
| Baseline branch | `honey/tile-order-20261129` (local only, never pushed) |
| Worktrees | `C:\Users\atooz\Programming\hexweave-gpu-wt\<name>`, branch `exp/<name>`, each with `EXPERIMENT.md` |
| Runs | `work/core-runs/<run>/` (log.jsonl, checkpoints, pinned `bin/hexweave.exe`), configs beside them as `<run>.json` |
| Queue | `work/pilot-queue/queue.json` (re-read live), `queue.py` (tracked copy `scripts/honey_queue.py`), `queue.log`, `FAILED`, `STOP` cancels |
| Experiment binaries | `work/bins/<name>-<sha>.exe` + receipt |
| Probes | `work/probes/*.json` |
| Rubric rows | `work/rubric/<run>-<checkpoint>.json` |
| Session memory | `~/.claude/projects/C--Users-atooz-Programming-hexweave/memory/` (honey-auto-research-mode, honey-groups-design) |

## Commands
```
python -B scripts/honey_exp.py new <name>            # worktree + branch + EXPERIMENT.md
python -B scripts/honey_exp.py build <name> --test   # locked build, both test suites, binary to work/bins
python -B scripts/honey_exp.py board --since 2026112 --anchors 16384,32768,49152,65536,81920,98304
python -B scripts/honey_rubric.py score <run>        # language rubric at the bench line (about 8 minutes)
python -B scripts/honey_rubric.py table
work/target/release/hexweave.exe probe-rotation --config work/core-runs/<run>.json --checkpoint a000000098304 --positions 1024
```
Start the queue detached (PowerShell): `Start-Process python -ArgumentList '-B','work/pilot-queue/queue.py' -WorkingDirectory <repo> -WindowStyle Hidden`.
Stop a run gracefully: create `work/core-runs/<run>/STOP`. A queue arm may be
`{"name": "<run>", "binary": "work/bins/<name>-<sha>.exe"}`.

## Protocol (section 17 and 18 of the spec)
- **Bench line:** every arm trains to 98,304 anchors, evaluations and checkpoints every 16,384,
  full 4,096-byte evaluations only. Time to the line is a result.
- **Judged by:** language score (rubric, 0 = byte-bigram text, 100 = real text), bits per byte,
  training minutes; sentence-level scores are being added (track plan, item R-sent).
- FP32, seed 7, tile order, N = 32 unless the arm changes it; one variable per arm; reference on
  the same binary. Noise band comes from T1 against T1n (seed 8).
- Builds only with 6 GiB free; one build at a time (`work/build.lock`); a red binary never goes
  where the queue copies from (`work/target/release/hexweave.exe`).
- Four CPU threads per run; residency cap; nothing pushed.

## State at 2026-11-29 10:30 MST
- **Results (held-out bits per byte, 98,304 anchors):** stage-A sweep 3.515, language 29.0;
  T1 tile order 3.572, language 18.8 (graded repeat measure; ten samples per run, noise band pending T1n). Control (learned routes)
  4.472 at 16,384 against the sweep's 4.039.
- **Probes:** consecutive tiles related by near-rotation (rotation + scale explains 99.4% of the
  next tile's output, linear 99.6%, identity 98.2%); depth curve shows the tiles carry nearly the
  whole prediction cumulatively (6.19 nats with no tiles to 1.96 after 19 on the sweep).
- **Built and committed on the baseline:** tile-order waves and evaluation, trace memory, deep
  rows (mass gate, warm evaluation cache), rotation probe with depth curve, tooling.
  Tests 230 passed, 0 failed on both builds at `64081a2`.
- **Queue (all to the bench line):** T1 finishing -> T1n (seed 8) -> D0, Dd, De (deep rows) ->
  T1s (rate scaling off) -> M0, M1, M3 (memory) -> T2 (N = 128, K = 8).
- **Worktrees in progress:** `routing` (learned walk + Lambert inversion + rotation step; spec
  15.6, 15.7); `gpu-forward` (finer clock, then host batching bitwise-identical; spec 19).
- **Review debt:** the deep-row fix round (mass gate, warm-up) rests on its tests, not yet on a
  second independent review.

## Resuming in a fresh session
1. Read this file, then `docs/HONEY-GROUPS.md` sections 16.5, 17, 18, and the track plan.
2. `git worktree list`; `tasklist | grep -i hexweave`; `tail work/pilot-queue/queue.log`;
   `python -B scripts/honey_exp.py board --since 2026112`.
3. Before putting an author in a worktree, check it is idle: `git -C <worktree> status --short`
   and file modification times. A stale "nothing new" notification does not mean an agent
   ignored a follow-up message; two authors in one worktree overwrite each other.
   Background agents do not survive a session. For each open worktree read its `EXPERIMENT.md`,
   `git -C <worktree> log --oneline -5` and `git -C <worktree> status --short`, then brief a new
   author from the spec section named in the track plan. Uncommitted work in a worktree is the
   previous author's in-flight edit: review before building on it.
4. Score any finished arm that has no rubric row; update the spec's results table and ledger.
5. Take the next item from the track plan.

## Gotchas
- The machine runs short of memory and process slots (39 days uptime on 2026-11-29); launches
  can fail with `0xC0000142`. The queue retries three times and then halts with `FAILED`.
- Evaluation and any position-major loop thrash under the residency cap unless made tile-major;
  check `paging.cache_misses` on a short run before queueing a new kind of arm.
- `hexweave complete` pads the window with a fixed held-out passage before the prompt.
- Old tile files: `HWCONN02` plain, `03` traces, `05` deep rows (`04` is refused).
- PowerShell 5.1 mangles BOM-less UTF-8; edit with tools or Python.
- Foreground `sleep` is blocked in the agent shell; wait with `ping -n <s> 127.0.0.1`.
- The held-out text is read only by the trainer; scripts read `train.txt` only.
