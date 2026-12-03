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

## Critic amendments (2026-12-03) — OVERRIDE the sections above where they conflict
Coverage (hand-derived): far table for `deep_rows: 32` is
34 36 38 40 42 44 46 48 51 54 57 60 63 66 70 74 78 82 87 92 97 103 109 115 122 129 137 145 154
163 173 183; ~13-15% of proxy answers have their source on a row; oracle codes are a hash of n
context bytes plus the next byte (`connected_deep_oracle.rs:46-50`), all-or-nothing, and cannot
match on bind at n = 6 or 16 nor on far-copy at n = 16. The earlier oracle null is withdrawn.
1. Pointer n per task: 4 on far-copy; >= 10 on bind (must cover `" " + name + " has "`). Config
   value, no auto.
2. Shift: `final`/`previous` use p = s + 1; `oracle`/`final_next` use p = s. Require t - p >= 33.
3. The matcher scans a rolling BYTE HISTORY sized to the cache reach, not the window (the
   curriculum cuts the window to 128 bytes, `connected_landmark.rs:106`). Same matcher in
   evaluation and generation.
4. RoPE: `distance()` / `deep_distance()` (`attention.rs:41-52`, `:91-97`) read a table by row;
   thread per-row distances through `forward_rows` AND `attention_reverse` together; assert every
   distance < 4096.
5. Gate: log `dL/dg` split into pointed row vs the rest (the aux term trains K/Q only; V never
   sees deep rows while the gate is closed).
6. Log the ratio |aux grad| / |main grad| for the K and Q matrices (lambda is not comparable to
   the main loss after Adam).
7. S2 in v1 is MEASURE-ONLY (owner asked for every signal to be tried; critic showed applying it
   now is unsound): train M on the real far adjoints `Credit::add` already computes (it returns
   early at g = 0, `connected_deep_wave.rs:192-194`, so there is data only once the gate is
   open), update M after the whole wave's backward, and log out-of-sample explained variance
   (`1 - |a - M o|^2 / |a|^2`, scored with the frozen M before its step) and cosine. No injection
   into the producer (`synthetic_scale` is refused unless 0 in v1). State only when
   `synthetic_rank > 0`. Applying it is a follow-up gated on explained variance > 0.
8. Scoring: with pointers on, report far-copy "in record" only; split every score by
   covered/uncovered and pointer-correct/pointer-wrong (scorer change, `scripts/`).
9. Cut from v1: `replace` mode, `pointer_feature`, `pointer_aux_window`, oracle-16 arms.
   Keep `far_gain_samples`. Add `pointer_decoy: true` (pointer drawn from the same distance
   distribution but a non-matching position; deterministic keyed hash) for the control arm.
10. Admission: `pointer_reach: 512` ~4.5 MiB per cache; count every cache against the 256 MiB
    bound; `pointer_reach`, n, shift, decoy in the options identity.
Arms (n = 4 far-copy, 10 bind): C1 oracle-6 + pointer add, no aux (pure coverage); C2 = C1 with
decoy pointer; C3 `final` + add, no aux; C4 = C3 + aux 0.1 (+ `synthetic_rank: 8` measure-only);
C5 `final`, fixed rows, aux only, evaluated with pointers off. C1/C3 test whether the reader can
read a supplied row; only C5 tests learned lookup.

## Built vs deferred (v1 implementation, 2026-12-03)
Built (opt-in `connected.farsignal: {...}`, nested object rather than flat keys: `Options` is
`deny_unknown_fields`, so it cannot flatten; all-off forms normalize to absent): match pointers
(`pointer_n`, `pointer_rows: off|add`, `pointer_reach`, `pointer_aux`, `pointer_decoy`), the
rolling byte history in the deep cache, per-row rope distances through forward and both reverses,
the tile-local aux loss, the decoy, S2 measure-only (`synthetic_rank`, `synthetic_rate`;
`synthetic_scale` refused unless 0), `far_gain_samples`, telemetry, admission bytes, options and
cache identity, scorer split (`scripts/honey_proxy_score.py --pointer-n`).
Corrections to the draft found in the code: shift is derived from `deep_source` (no `auto` knob);
the winning match is the nearest one at distance >= 33 (not the most recent match, which is
usually near); a final-state cache refuses same-wave pointer sources (distance 33 can land in the
wave, offset 34 cannot); `Batch::coded` is the shared hook (all five batch sites call it), so
evaluation and generation use the same matcher; `Credit::add` has no cache, so S2 resolves `o`
from the cache after each tile's backward; telemetry is thread-local.
Deferred: `replace` mode, `pointer_feature`, `pointer_aux_window`, S2 injection and its collapse
guard, the completion attention probe's far bins (still bin a pointer row at its table offset),
GPU attention (skipped whenever deep rows exist, unchanged). Unmeasured: everything; no run yet.
Test 4 (S2 cosine > 0.3) FAILED on the fixture before normalisation: 4608 samples, cosine 0.015, explained variance
-9.3 after 48 open-gate waves at `synthetic_rate: 0.01`; kept as an ignored test with that reason.
The S2 fit (rate, normalization of tiny adjoints) is unresolved, not tuned to pass.

## Review fixes (2026-12-03)
H1 scorer pointer class now runs over preamble + context cut to the config window, with n, reach and
shift read from the run's config (flags removed), the 256-candidate bound, and a table shared with
the Rust matcher. H2 S2 regresses on adjoints divided by a running RMS; after normalisation the
fixture gives cosine 0.188, explained variance 0.056 (pre-step predictor, normalised units) and 0.056
with the best scalar rescale (4608 samples, 48 waves at rate 0.01), so the fit is still below the
cosine 0.3 threshold: the test stays ignored, threshold and fixture unchanged. M1 aux and main
gradients share the apply step's visit divisor; the logged ratio is of the two means. M2 history
length is asserted against the cache. M3 `decoy_next_equals_target` is logged beside the real arm's.
