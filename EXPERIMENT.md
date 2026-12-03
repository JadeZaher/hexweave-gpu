# exp/farsignal: match pointers (S1) and synthetic far adjoint (S2) — design draft v1 (2026-12-03)

Opt-in; defaults bit-identical; sweep route training; local credit; bounds unchanged (<= 4 resident
tiles, 256 MiB wave bound). Anchors under `src/causal/` from a read-only pass: re-verify.

## Findings that shape the design
1. Far rows are never in the same wave: far offsets start at `FAR_FROM = 33`
   (`connected_deep_far.rs:14`), wave index <= 31, `Cache::sources` only emits `Batch(index-j)`
   when `j <= index` (`connected_deep.rs:309-316`). Every far source is `Cached`, dropped by
   credit (`connected_deep_wave.rs:209`) whatever `deep_rows_credit` says.
2. Far rows are sparse single positions at log-span end offsets (`connected_deep_far.rs:20-33`),
   ~32 rows over a few hundred positions; proxy answers sit 48-250 bytes back. Most needed source
   bytes are on no row, even with oracle codes. UNVERIFIED: print `far_table()` and compute the
   coverage per answer byte; this may explain the oracle null better than "reader signal".
3. Gate 0 gives zero row gradient (`connected_deep_wave.rs:180-181`); ungated deep weights are
   kept (`attention.rs:22-24,108-109`), so a loss on the deep-only softmax learns with the gate
   closed.

## S1: match pointers
- New `connected_pointer.rs`: rolling-hash matcher (LZ77, Ziv-Lempel 1977) over the wave's window
  bytes (already passed to `.coded`, `connected_tile_wave.rs:84-85`); n-gram table keyed by hash,
  verified bytewise; O(window + wave). For position t take `x[t-n+1..=t]`, most recent s < t with
  the same n-gram; pointed `p = s + shift` (`shift = 1` for previous/final rows, 0 for
  final_next/oracle). No match: no aux term, no extra row; telemetry reason `none` / `near`
  (t-p < 33) / `beyond_reach`. Stream start cuts pointers (`connected_deep.rs:310`).
- (a) Row selection: add `Source::Cached(back)` for p within `pointer_reach`; cache reach becomes
  `max(reach, pointer_reach)` (`connected_deep.rs:213,269-282`). `"add"`: one pointer row after
  the fixed rows; `"replace"`: top-k most recent matches instead of fixed rows. RoPE: pointer rows
  carry their true distance t-p (`deep_distance(row)` is a table lookup at `attention.rs:50`;
  carry `distances: Vec<usize>` on the attention cache, used only when farsignal is on).
- (b) Auxiliary attention loss: per head, deep-only softmax `q_i = w_i / sum_j w_j` from
  `deep_weights` (`attention.rs:107`); `L_aux = -lambda * mean_h log q_ptr`; score gradient
  `delta_i = lambda (q_i - 1[i=ptr]) / heads`. New `attention_aux::backward(tile, cache, ptr,
  lambda, &mut TileGradients)` into K and Q projections only. Tile-local: the query adjoint is not
  added to upstream/prefix adjoints; rows get no adjoint. Called in `frame_backward` /
  `batch_backward` beside `credit.add` (`connected_tile_wave_backward.rs:169,251`), same
  `gradient` before `step_tile`.
- (c) `pointer_feature`: learned `has_pointer` bias on the gate row (`Gate::row`,
  `connected_deep.rs:102`). Off by default.
- Evaluation: refusal at `connected_eval.rs:177` covers only oracle / final_next; pointer arms on
  `final` / `previous` keep generating samples.

## S2: synthetic adjoint (DNI, Jaderberg et al. 2017, arXiv:1608.05343)
The same-wave training originally asked for is impossible (finding 1). Buildable variant:
- Real far adjoint exists in `rows_adjoint` chunks for `Cached` sources in `Credit::add`
  (`connected_deep_wave.rs:206-212`), paired with the stored output it read.
- Predictor per path depth (one for `final`): `M(o) = U V^T o`, U and V width x rank. Width 128,
  rank 8, FP32: 8 KiB per depth, 24 KiB with Adam moments; 19 tiles ~ 432 KiB. In state.
- Training: collect `(o, a)` for Cached rows; after the wave's backward one MSE Adam step at
  `synthetic_rate`; deterministic order (reader position ascending, row newest first).
- Application: in the producing wave, before pass 4 of tile d-1, add `beta * M_v(o_t)` to
  `adjoints[t].upstream`; `M_v` frozen at wave start, version in the trace, mismatch `ensure!`.
- Collapse guard: apply only while rolling cosine with the real adjoint >= `synthetic_min_cosine`
  (0.1) and prediction norm >= 1e-3 x real norm; else beta = 0, logged.
- Honest limit: M sees only o, not the reader's query: an expected far adjoint.

## Config (all off by default, skip-if-default)
`farsignal_pointer_n: 0`, `pointer_shift: auto`, `pointer_rows: off|add|replace`,
`pointer_reach: 512`, `pointer_aux: 0.0`, `pointer_aux_window: false`, `pointer_feature: false`,
`synthetic_rank: 0`, `synthetic_rate: 0.001`, `synthetic_scale: 0.0`,
`synthetic_min_cosine: 0.1`, `far_gain_samples: 0`.

## Telemetry (extend `connected_deep_telemetry.rs`)
Pointer coverage by no-match reason; mean deep-only q on the pointed row; `L_aux`; synthetic
cosine and norm ratio; far gain on `far_gain_samples` positions (rerun forward from the tile
cache with the gate forced to 0; ~4/32 of a forward, no backward).

## Admission and checkpoints
`connected_tile_wave_admit.rs:142-161`: add `pointer_reach` to the cache reach, hash table
(window x 8 B), RoPE distances, aux scratch, predictor. Predictor state in the state codec only
when on; refuse resume on a different farsignal identity.

## Tests (through `connected_train::run` unless noted)
1. Defaults unchanged (table of {off, explicit zeros}).
2. Pointer table unit test: match, no match, near, beyond reach, stream start.
3. Aux loss moves mass onto the pointed row over 64 waves vs lambda = 0 (tiny fixture).
4. S2 cosine rises above 0.3 on a fixture.
5. Evaluation not refused for a pointer arm on `final`.
6. Determinism: two runs byte-equal state.

## First arms (both proxy tasks; `farsignal_pointer_n: 4`, `far_gain_samples: 4`; answer-span score)
P0 oracle-16 + `pointer_rows: add` (coverage question); P1 = P0 + `pointer_aux: 0.1`;
P2 `final` + add + aux 0.1; P3 = P2 + `synthetic_rank: 8`, `synthetic_scale: 0.5`;
P4 `final`, fixed rows, aux only.

## Risks
S1 is a hand-built induction prior; in `add` mode close to wiring in the copy. Checks: score
exact-match vs off-match answer spans separately (bind: `has ` matches across records); pointers
on in training, off at evaluation; far gain on positions with no pointer. S2 may be biased.
Unverified: `head_backward` hook (`attention_reverse.rs:80+`); GPU path (`gpu_attention` is
skipped when deep rows are present, `attention.rs:68-71`).
