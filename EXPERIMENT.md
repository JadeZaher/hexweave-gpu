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
Fleet scoring (stage 2): continuations of different items share each tile pass (`connected_eval_fleet*.rs`, CONNECTED.md Score probe). On honey-i1-stories-only at a000000098304, 157 story items (314 continuations): 72 s fleet against 142 s one continuation at a time, bits identical on all 157 items and on 20 items at a000000032768 too. The earlier 7 s per continuation did not reproduce on the merged baseline (0.74 s per continuation, same for the pre-merge binary), so tile loading is no longer the cost: store read time was 1.2 s of 18.8 s on 20 items, and building each position's 4,095-byte prefix is as large as the tile forward. The sha256 re-verify is therefore left on. Sentence accuracy on the story items: 89/157 (56.7 percent) at 98,304 and 86/157 (54.8 percent) at 32,768 against a stories-corpus bigram floor of 80/157 (51.0 percent).

## Baseline experiment (merged): geometry-dial

Fill every heading before code is written (docs/HONEY-GROUPS.md 18.4).

## Question
Can the tile shape (width, ffn, heads, context) be a run-config setting, with tile count still
compiled in (stage 1 of 21.1), so a non-candidate shape trains, evaluates and generates on the
host inside the same dials (resident tiles, held activations) as the candidate?

## Reference arm (same bench line: 98,304 anchors)
Existing 7- and 19-tile configs bitwise identical: same serialized config, run identity,
fingerprint and checkpoint bytes with no `geometry` block. No bench line is run; stage 1 is a
refactor and the identity is proven by the existing golden/identity tests plus a legacy-formula
identity test.

## Ledger rows this responds to (F-ids from 16.5), or "new idea"
New idea (dial principle, spec 21).

## What this changes that those rows said could change the outcome
Arms: n/a for stage 1 (no training arm). It removes the "fixture or candidate" gate and the
silent MXFP4 no-rotation fallback; it changes no numerics at the candidate or fixture shapes.

## Arms
n/a for stage 1.

## Signals to read first
Existing golden/identity tests unchanged; new shape tests (width 32/64, tile order, resume
bitwise, peak resident <= workers, held bytes <= estimate); admission table messages.

## Pre-registered failure hypothesis
Some code path outside the files scoped assumes width 16/128 (rope tables, MXFP4 rotation,
GPU kernels) and either panics or silently changes numerics at another width; or the held-bytes
estimate undercounts at a non-candidate shape.

## Tuning arms if it fails
Make the offending site parametric or refuse the shape explicitly; widen the estimate to the
measured held bytes; narrow the admissible-shape predicate.

## Result (written when the experiment ends, before merge or parking)
Stage 1 built and tested (tiles19 and default: 206 lib tests each, 0 failed). Hypothesis half-confirmed: rope tables (16/128 only), the silent MXFP4 fallback and the wave admission estimate (undercounted by ~6% under records memory, measured at width 32) all assumed a shape; each is now parametric or refuses. No bench line run; no numerics change at fixture or candidate shapes.

Re-admission (review item 4): `estimate_bytes` with the corrected frame term and the new scratch term, over every tile-order config in work/core-runs (ignored test `live_config_estimates`, `HEXWEAVE_LIVE_CONFIGS=<dir>`): N=32 4,095-window configs 25,631,488 bytes; deep_rows 32 46,160,640; memory_kind trace 35,312,824; N=128 (honey-t2) 92,328,448 bytes (88.05 MiB), the largest. Bound 256 MiB: none exceeds it, so no live or recent config is newly refused.

Re-admission after the live counter (batched baseline merged): the estimate now allows `TILES` tile-sized sets, because single-position frozen scoring and generation hold one gradient per path frame (`connected_anchor::gather`), a model-sized allocation the dial test exposed. Same 11 tile-order configs: N=32 43,703,040; deep_rows 32 64,232,192; trace memory 53,384,376; N=128 (honey-t2) 110,400,000 bytes (105.3 MiB), the largest. None exceeds 256 MiB.

# Stage 2: tile count at run time (HONEY-GROUPS.md 21.1)

## Question
Can one binary run 7-, 19- and 37-tile models chosen by the run config (`geometry.radius`, or
the `tiles` alias), with every existing 7- and 19-tile result, identity and checkpoint byte
unchanged?

## Reference arm
Existing 7- and 19-tile configurations: identical run identities (two recorded runs pinned:
19-tile `226ed685...`, 7-tile `d785c43a...`), golden losses and checkpoint bytes in both test
builds (`tiles19` is now a no-op for runs and only picks the test suite's default count), and
the same `probe-rotation` loss on a live 19-tile checkpoint as the baseline binary.

## Pre-registered failure hypothesis
A per-tile array whose length was implied by the build (a default-constructed array, a
process-wide telemetry sum, the E latent's owner id, a `u32` visit bitset) is sized or keyed
wrongly at run time: a panic at 37 tiles, or changed bytes at 7 or 19.

## Result
Built and tested at `a19a1d7` (`work/bins/geometry-dial-2cfde019df70.exe`): lib tests 228 passed
(default) and 227 (`tiles19`; one test is `cfg(not(tiles19))`), integration suites 28 each, 0
failed. The 19-tile flow test now runs in both builds; a new one-process test trains, checkpoints,
resumes bitwise, scores, evaluates and generates at radius 1, 2 and 3 and a radius-2 walk with
`0 < held <= estimate` and peak resident <= workers. Real run: `probe-rotation` on the live
19-tile `honey-i1` checkpoint a000000098304 (256 positions) returns a report identical to the
baseline `main-45f58e706f3a` binary's (`loss` 1.5917505472898483). Hypothesis confirmed in part:
default-constructed per-tile collections (store `written`, generation routes, lane sums, GPU wave
queues, telemetry intervals) and the E latent owner needed explicit sizing or mapping; the `u32`
visit bitset of the core path would have wrapped at 37 tiles and is now `u64`. No result of a 7-
or 19-tile configuration changed.
