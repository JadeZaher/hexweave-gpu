# Connected local training

This describes `causal-connected-v5` (FP32 forward: `causal-connected-fp32-v5`).
It differs from v4 by the
[label-conditioned credit predictor and gain-scaled decay](#label-conditioned-credit-predictor-and-gain-scaled-decay-v5)
below; v4 differed from v3 by the
[residual normalization and readout prior](#residual-normalization-and-readout-prior-v4),
v3 differed from v2 by the
[scale control, saturating curve, readout bias and per-anchor local steps](#scale-control-saturating-curve-readout-bias-and-per-anchor-local-steps-v3),
and v2 differed from v1 only by the
[calibrated predictor](#calibrated-predictor-and-trust-scaled-local-updates-v2).
v4, v3, v2 and v1 runs remain reproducible only through their pinned binaries. Read
`docs/STATUS.md` for verification and run evidence. The earlier anchor-only
`causal-latent` training remains a reference. It does not test the
predictor-driven local mechanism described here.

## Learning loop

The model retains the seven-tile, width-128 byte-level candidate geometry.
Eight logical lanes share one memory region; at most four CPU workers can own
distinct decoded tile/Adam bundles. A lane starts at the center, visits one tile
at a time, and ends at halt or four visits. Colliding tile requests queue.
Hex geometry constrains routes; it does not supply eight independent neighbors.

An anchor predicts a byte before observing its target. A frozen reverse pass
provides real correction vectors, embedding credit and route-performance credit.
These observations fit a small FP32 correction predictor and the router.
Actual anchor credit does not train the tile's main transformation matrices.
After the embedding update, the visible prefix is embedded again. Local lanes
then train on that same already-observed prefix using predicted corrections.
The local function computes no loss and performs no full-route reverse pass. From
v5 its predictor reads the embedding feature of the anchor's already-observed
target byte ([v5](#label-conditioned-credit-predictor-and-gain-scaled-decay-v5)).
Its predictor and memory contain information learned from observed targets; this
is supervised learning with predicted local credit.

Each worker reads a fixed memory/predictor snapshot for its dispatch group,
forwards one tile, predicts correction and selects a legal next action from that
forward result. It then differentiates the tile locally and returns
the gradient without updating the tile (v3, see
[per-anchor local steps](#scale-control-saturating-curve-readout-bias-and-per-anchor-local-steps-v3)).
Complete records publish in lane order within each worker group. Subsequent
groups read them during the same local phase. No lane observes a partially
written record. After all lanes finish, each visited tile with nonzero trust
takes one update, the cursor advances and the state may checkpoint.

Eight consecutive future byte targets must not share unrestricted memory in
parallel: later prefixes contain earlier targets. The first protocol confines
concurrent lanes to the same observed-data boundary. Failure mid-step poisons
the state; it cannot create a resumable partial learning step.

## Full-precision learning and quantization comparisons

Owner direction on November 4 starts a fresh FP32-forward reference before
reducing weight precision. Select `connected.precision: "fp32"` for
`causal-connected-fp32-v5`; omitted or explicit `"ternary"` selects
`causal-connected-v5`. The precision belongs to run/checkpoint identity. This
is FP32 stored weights and activations with the existing FP64 Adam
intermediates, not an FP64-everywhere implementation. The predictor, shared memory, learned curves,
local correction updates, routing policy, gains and ownership rules remain.
Evaluation rows report `forward` as the store's precision. Executables pinned
before November 5, including the stopped `connected-fp32-full-s7-20261104` run,
label every connected evaluation `"ternary"`; read `protocol`/`precision` there.
Anchor-only `causal-latent-v2` uses `"float"` for its own FP32 forward, so
compare that field only within one protocol.

Continuous master weights are initialized before the first forward computation.
Explicit views supply every matrix product, transpose, attention row block,
curve coefficient and tied embedding/readout. They do not use the older
thread-local float-forward fallback. Continuous updates refresh the views and
advance numerical versions even when no stored trit changes. Checkpoint restore,
evaluation replay and completion reconstruct views from verified canonical
master weights; the active FP32 function is covered by checkpoint/state hashes.

Each resident bundle may hold one extra FP32 coefficient view, and shared E holds
one global view. The four-bundle limit still counts cached and leased tiles
together. For four distinct candidate tiles including the center, the extra
tile arrays contain 4,504,064 bytes (4.30 MiB); shared E adds 131,072 bytes.
Completion retains the source state and one replay state, so their shared-E
views together use 262,144 bytes; each sequential comparison reuses that bound.
These are array counts, not a process-memory guarantee. No all-tile continuous
weight map is retained. The pilot must measure actual process memory.

`complete --quantize-audit` on an FP32 checkpoint compares three frozen weight
views: FP32, symmetric INT8 and scaled ternary. The INT8 scale is each matrix's
maximum absolute master weight divided by 127; ternary uses its mean absolute
master weight. Values are rounded to the nearest level and clamped to the
corresponding range, then multiplied by the scale; all-zero matrices stay zero.
Tile matrices and the shared embedding/readout are included; the correction
predictor, the v3 readout bias and activation arithmetic remain FP32. Each view
uses identical prompt warmup policy and fresh scratch memory. The checkpoint,
master weights, Adam, predictor and gains remain unchanged.

These comparisons execute FP32 arithmetic on rounded weights. They are neither
native FP8 kernels nor compressed checkpoint exports, and do not perform
quantized fine-tuning. A 120-second request budget is divided among the views;
truncated variants are labeled and cannot establish a completed comparison.
Trace output and source fingerprints permit independent checking. Compare
prediction sensitivity and free generation as well as losses before choosing a
lower-precision training or deployment stage; no automatic promotion is defined.

Implementation/validation and launch outcomes are recorded in `docs/STATUS.md`;
this design section alone is not evidence that the new study has run.

## Shared signal and learned consumers

The one memory region holds at most 32 records by default, each with input,
output, historical input, correction, tile identity, runtime revision, embedding
revision, event epoch, lane identity and evidence type. The types distinguish
observed corrections, predicted corrections and generated-byte observations.
Only observed actual corrections may fit the predictor or calibrate gains.

Retrieval rejects future records, event age over 64, source-tile revision lag
over eight, or embedding Adam revision lag over one. Packed-trit versions alone
are insufficient because latent weights can change without changing a trit.
For eligible records its weight is

`exp(3*(0.75*cos(query,input)+0.25*cos(query,output))) * provenance * locality / (1+age)`.

Provenance weights are 1 for observed, 0.25 for predicted and 0.125 for generated
evidence; locality is 1 for the queried tile and 0.75 for other tiles. The
weighted correction mean is unit-clipped and detached. This is an explicit
initial retrieval rule, not a claim of optimal memory addressing.

The retrieved vector conditions the learned pulse and routing matrices. In
connected mode, the first three learned pulse heads additionally produce
`c[k] = 0.125*tanh(head[k])`, added to the corresponding three activation-knot
heights across FFN channels. Knot-control adjoints add to pulse-head credit and
continue through P and U. Per-channel knot weights remain trainable. This
changes curve shape, beyond the existing pulse's final FFN gain and shift.

The FP32 predictor takes normalized tile input/output, detached retrieved memory,
the observed target byte's embedding feature (from v5) and hex coordinates. It
learns clipped returned corrections at a per-tile
normalized scale and emits the calibrated correction defined below. Prefit
error, zero-predictor error and cosine compare that calibrated correction with
the target before current-target fitting. Learned local credit follows the idea of
[synthetic-gradient interfaces](https://proceedings.mlr.press/v70/jaderberg17a.html);
that precedent does not validate this particular architecture.

## Lambert W and update direction

Each tile starts with gain one. From prefit observed metrics define
`q = 0.5*cosine + 0.5*clip(1-MSE/(zero_MSE+1e-12), -1, 1)`.
Update `ema = 0.75*ema + 0.25*q`, then `u = 6*(0.75*ema + 0.25*q)`.
The saved gain is `clip(exp(sign(u)*W0(abs(u))), gain_min, gain_max)`, with
default bounds 0.25 and 4. This permits damping and bounded amplification.
Positive-domain principal Lambert W uses safeguarded Newton iteration; see
[NIST DLMF §4.13](https://dlmf.nist.gov/4.13).
Reference mean-square energy at or below `1e-12` supplies no directional gain
evidence: it neither increases the gain nor refreshes the previous observation.

The log-gain decays by `1+age/16`, returns to neutral after 64 events or source
revision lag over eight, and applies only to later work. It is an evidence-based
controller, not a fitted gain network. Predicted evidence never calibrates it.

Adam first computes the proposed continuous tile update. One positive gain and
one uniform total-norm cap scale the entire selected update vector. Coordinates
are not individually clipped. This preserves the continuous proposal's direction;
ternary projection can still change the pattern of discrete transitions. A
single SIMD broadcast applies the group gain where supported, with a scalar
fallback and numerical parity checks. Matrix products reuse existing packed
scalar/AVX2 kernels. Neither sharing a signal nor using SIMD establishes speedup.

Actual route updates touch ROUTER and P's route rows only. They have independent
Adam clocks; P route rows use an auxiliary optimizer slot. Local transformation
updates exclude those route parameters. This avoids unrequested movement from
old Adam momentum in a supposedly frozen component.

## Calibrated predictor and trust-scaled local updates (v2)

Protocol v2 makes the predictor learnable as one behavior, with no option. The
v1 network trained by Adam at a fixed rate directly on raw corrections. Real
corrections shrank to norm about 0.01, but Adam's step is scale-free, so each fit
moved the output by about the same amount whatever the target size. Across both
v1 FP32 studies the prefit error was 12-189 times the zero-prediction error at
cosine 0.002-0.04, and predicted memory records were about 100 times larger than
observed ones.

`connected_calibration` keeps per-tile statistics over evidence-bearing observed
fits: mean target energy `E|t|^2`, alignment `E[p.t_hat]`, prediction energy
`E[p.p]` and a count. Each is a running mean for the first 1,000 observations,
then an EMA with weight 0.001 (0.01 in v3). The network output
`p = unit_clip(tanh(W f / sqrt(F)))` trains on the unit-scale target
`t_hat = t / nu_k`, where `nu_k = sqrt(E|t|^2)` comes from earlier observations
(the first uses its own norm); v3 clips `t_hat` to norm 4.
Trust `clamp(E[p.t_hat] / max(E[p.p], 1e-12), 0, 1)` is the least-squares
shrinkage slope of `t_hat` on `p`, zero before a tile's first observation.
Lanes, published predicted records and prefit metrics all use the calibrated
correction `nu_k * trust_k * p`, so the Lambert gain sees calibrated evidence.
A target at or below the skip threshold (the gain's `1e-12` mean square in v2;
effectively zero, mean square at most `1e-30`, in v3) still counts in `fits` (and the counter
invariants) but changes no weight, Adam moment or statistic; the predictor's
Adam bias correction counts evidence-bearing fits.

The local update multiplier is the Lambert `value_at` gain times `trust_k`. Zero
trust skips local differentiation and the update while the job still forwards,
routes and publishes its record, so state validation requires only
`local_updates <= predicted_records`. In v3 the multiplier scales one update per
visited tile per anchor, not one per visit. Route updates from actual anchor
credit keep the plain Lambert gain. Logs and reports show that gain as `gains`
and the multiplier separately as per-tile `trust`; `local_boosted`/`local_damped`
compare the applied product with one.

Because prefit metrics now score the shrunk calibrated correction, its error
rarely exceeds the zero-correction error, so the Lambert gain rarely falls below
one. Route updates (`connected_step`) use that gain undamped, whereas v1 route
updates were damped by poor raw predictor metrics; account for this when
comparing v2 results with v1 runs. While a tile's trust is zero its predicted
records carry zero corrections: retrieved direction then comes only from
observed records, but those zero records still occupy FIFO memory capacity and
retrieval weight, shrinking retrieved magnitude and curve conditioning, and
`cross_lane_reads` counts only nonzero records.

Without the target byte (v1-v4), the predictable part of a correction is its
conditional expectation given the other features, so low single-sample cosine is
expected even from a good predictor; calibration targets magnitude. v5 conditions
the predictor on the target byte, removing the label from that limit
([v5](#label-conditioned-credit-predictor-and-gain-scaled-decay-v5)). Clamping
also removes anti-aligned output: on a sign-alternating target the network lags
one step and its alignment is negative.
The v2 loader rejects v1 manifests by protocol and run identity. These are
design statements, not evidence that calibrated credit improves training.

## Scale control, saturating curve, readout bias and per-anchor local steps (v3)

Protocol v3 bounds master-weight scale. Before Adam's delta is added, every
coefficient in each FP32 master region that an update touches is multiplied by
`1 - weight_decay * rate` (from v5 a tile step uses its rate times the multiplier it
received, and from v5.1 local tile steps use `local_rate` in place of `rate`,
scheduled by `local_decay` from v5.2; see
[v5](#label-conditioned-credit-predictor-and-gain-scaled-decay-v5)): decoupled weight
decay, as in
[Loshchilov & Hutter](https://arxiv.org/abs/1711.05101). It covers tiles and E;
route-only updates decay their route regions only. After the commit, a touched
master region (each matrix as a whole; P's local and route rows separately)
whose RMS exceeds the hard cap `connected.master_rms_cap` is scaled uniformly to
the cap and its trits are re-derived. The uniform update-norm cap
and the gain act on Adam's proposal as before. `connected.weight_decay` defaults
to 0.01 (range (0, 1]) and `connected.master_rms_cap` to 1.5 (range [1, 8]); both
enter run identity. The v4 configs set `weight_decay` to 0.001; the defaults are
unchanged (see [v4](#residual-normalization-and-readout-prior-v4)).

The activation curve clamps its input to the knot range [-2, 2] under the
connected protocol, so the slope is zero outside the knots and an FFN
preactivation beyond them no longer extrapolates linearly. Numerics outside the
connected protocol are unchanged.

A learned per-byte readout bias adds 256 FP32 offsets to the tied-readout logits;
its gradient is the softmax minus the one-hot target. It has its own Adam slot and
is decayed like E, but not RMS-capped. It is persisted in `connected.json`,
covered by the state hashes and kept FP32 under every quantized view. It starts
at zero in v3; v4 starts a fresh run from the
[corpus byte log-frequencies](#residual-normalization-and-readout-prior-v4).

Local lanes no longer apply an update per visit. Each job forwards, routes,
differentiates and publishes its record as before, but returns its
predicted-credit gradient instead of updating the tile; a job with a zero
multiplier returns none. After all lanes finish, each visited tile receives one
Adam step on the mean of that tile's lane-visit gradients, scaled by the Lambert `value_at`
gain times `trust_k` evaluated at that point. Tiles are therefore fixed for every
lane within a local phase, and `local_updates` counts at most one update per tile
per anchor. Record publication order and `local_visits` are unchanged.

The predictor skips a fit only for an effectively zero target (mean square at
most `1e-30`, norm about 1e-14); the Lambert gain keeps its `1e-12` evidence threshold. The normalized
target `t_hat` is clipped to norm 4 before the alignment statistic and Adam see
it, which bounds it while the calibration statistics lag the live target. After
the 1,000-observation warmup the calibration EMA weight is 0.01.

Log rows and the report add `readout_rms` (RMS of the routed output before
readout normalization) and `knot_overflow` (fraction of FFN preactivations beyond
the knots), both measured on the anchor's observed route, interval means in rows
and lifetime means in the report; per-tile `master_rms`, the run-long maximum
(never decreasing, persisted as `mechanism.master_rms_max`) of any updated master
region's RMS after projection, so a tile that once reached the cap reads the cap
thereafter and current per-matrix values come from the checkpoint; `embedding_rms`; and
`embedding_spectral_ratio`, the ratio σ1/σ2 of E's two largest singular values by
[power iteration](https://en.wikipedia.org/wiki/Power_iteration) with one
deflation. A training step fails if the routed output RMS exceeds 1e3 or a tile's
or E's master RMS exceeds the cap (beyond float rounding), and state validation
requires the readout bias to equal its Adam master, which steps once per anchor.
In v4 the routed output is normalized, so `readout_rms` reads about 1 by
construction and the 1e3 bound applies instead to each observed visit's raw RMS
before normalization (see v4); the master-RMS bounds are unchanged.

These changes follow the v2 FP32 study (`docs/STATUS.md`, "Calibrated predictor
v2 FP32 study"). The RMS-normalized readout hides the output scale from the loss
but returns the real correction multiplied by `1/RMS(output)`. With unbounded
masters, an offline probe of the anchor-86,016 checkpoint found one center-tile
visit mapping an RMS-1 prefix state to RMS 1.1e5 and the returned correction at
1.4e-5 (0.42 in the frozen ablation). The logged counters date the onset before
anchor 2,000: all eight lanes started from one prefix state and applied about ten
coherent updates per anchor to the center tile under Adam, whose step is
scale-free.

The v3 loader rejects v2 and v1 manifests by protocol and run identity. These are
design statements, not evidence that v3 trains better.

## Residual normalization and readout prior (v4)

Protocol v4 adds two behaviors, neither with a configuration option. Under the
connected protocol each tile's output, the residual sum of its attention and FFN
branches, is RMS-normalized before it leaves the visit (post-visit RMS
normalization of the residual stream). This is the existing `norm::rms`, an
[RMS normalization](https://arxiv.org/abs/1910.07467) without a learned gain; its
1e-5 epsilon on the mean square leaves the result at RMS 1 up to that epsilon. The
state that enters the next visit and the readout therefore has RMS 1. The adjoint
passes through the normalization before it reaches the residual branches, in the
real reverse pass and in the predicted-credit local backward alike. Numerics outside
the connected protocol are unchanged. No visit can then be bypassed by magnitude:
an earlier output can no longer outgrow, and so drown, what a later visit adds. The
readout still returns the real correction multiplied by the inverse RMS of its input
(see the v3 motivation above), but that input now has RMS 1, so the correction no
longer scales with the stream's magnitude at the readout, and `readout_rms` reads
about 1 by construction, which only confirms that normalization is on. Credit along
the residual path through a visit is still damped by that visit's raw 1/RMS, because
the normalization follows the residual sum (the Post-LN property;
[Xiong et al.](https://arxiv.org/abs/2002.04745)), so alignment growth now shows as
raw visit scale. Rows therefore carry `visit_rms`, the interval mean of each anchor's
mean raw visit RMS (the lifetime mean in the report), and `visit_rms_max`, the run
maximum, and a step fails if any observed visit's raw RMS exceeds 1e3.

On a fresh start, before the first step, the readout bias is initialized to the
public training corpus' byte log-frequencies,
`b[x] = ln((count_x + 0.5) / (total + 128))`: the add-half smoothed unigram over the
256 byte values ([Krichevsky and Trofimov](https://doi.org/10.1109/TIT.1981.1056331)),
whose probabilities sum to one. The pass that verifies the configured train file
against its manifest hash (already in the run identity) also counts its bytes, so the
counts are those of the verified bytes, with no second read. The route baseline
starts at the prior's entropy, `-Σ_x p_x ln p_x` (the expected loss of predicting the
prior), instead of ln 256, so early route advantages are not offset by the gap
between the uniform and unigram losses. The report and the first log row carry
`"readout_prior": "corpus-log-unigram"`. The first bias update creates its Adam
master from this value as in v3; until then state validation requires only a finite
bias, where v3 required zeros. Resume keeps the restored bias and baseline; the
counts go unused. The intent is that E need not encode the unigram in a rank-one
direction and that the mean readout gradient (softmax minus the one-hot target)
starts near zero.

The v4 pilot and full-run configs (`work/core-runs/connected-fp32-v4-*.json`) set
`connected.weight_decay` to 0.001; its default of 0.01, its range and
`master_rms_cap` are unchanged. In the v3 pilot, decay 0.01 shrank untouched
outer-tile masters by about 20% in 8.6k anchors (`docs/STATUS.md`, "Protocol v3
implemented and piloted; 24-hour launch held"), a rate that compounds over a 24-hour
run. The RMS cap remains the hard bound on growth.

That STATUS section also records the motivation. Master RMS stayed at or below 1.02,
so the cap never bound, yet over 8,580 anchors `readout_rms` rose from 1.45 to 12.7,
E's σ1/σ2 from 1.5 to 9.7, mean trust fell from 0.40 to 0.03 and interval `zero_mse`
from 2.7e-3 to 1.5e-5. An offline probe of the final checkpoint put the center
tile's attention output at RMS 25 on an RMS-1 input and the routed state at cosine
0.69 with E's top singular direction. The reading recorded there is an alignment
attractor that isotropic decay and an RMS cap cannot touch: the cap bounds a
matrix's Frobenius norm rather than its spectral norm. v4 targets the two channels
that reading names, the stream's growth along a common direction (normalization)
and the rank-one drive on E from the unigram (the prior), rather than bounding
scale again.

The v4 loader rejects v3, v2 and v1 manifests by protocol and run identity. These
are design statements, not evidence that v4 trains better.

## Label-conditioned credit predictor and gain-scaled decay (v5)

Protocol v5 makes two changes, neither with a configuration option. Both follow the
v4 full run `connected-fp32-v4-full-s7-20261107`, stopped at 81,920 anchors (its
record belongs in `docs/STATUS.md`). Held-out loss was best at 3.636 bits/byte at
57,344 anchors, while mean predictor trust was 0.108 over the first tenth of log
rows and 0.0065 over the last tenth, and the ratio of applied to base local step
fell from 0.17 in the first thousand anchors to about 0.01 after 60k. Prefit cosine
rose to 0.30-0.52 within the first 128 anchors, was about 0.13 near 3k and averaged
about 0.014 after 15k. Tiles were effectively frozen after about 15k anchors, so the
held-out gains most likely came from E, the readout bias, routing and memory; no
v4-protocol frozen-tile ablation was run to confirm that.

The structural cause was the predictor's input,
`[rms(input); rms(output); history; q; r]`, with no target. At a route's final
visit the real correction is `P_h E (softmax - onehot(y)) / sqrt(d)`, which depends
on the target byte `y`. Without `y` the best possible prediction is the conditional
expectation `P_h E (p - p*) / sqrt(d)`, where `p*` is the true next-byte
distribution, and that vanishes exactly as the readout fits. The prefit cosine's
rise and fall above fits that account: the expectation was large and learnable
while the readout was poor, then fitted away. An offline probe of the final
checkpoint (`work/inference/version-retro-20261107/credit-probe/`) fitted a
closed-form ridge map to the real corrections. From the v4 predictor inputs it
explained held-out R² -0.009, -0.014, -0.004 and +0.022 at visits 4, 3, 2 and 1;
adding `rms(E[:, y])` raised that to 0.968, 0.845, 0.779 and 0.751. v5 conditions the
predictor on the label: the conditional variant (cDNI) of the
[decoupled neural interfaces](https://proceedings.mlr.press/v70/jaderberg17a.html)
cited above (Jaderberg et al. 2017). The label feature `Shared::target_feature(y)`
is E's column for `y`, RMS-normalized, with no positional term. It reads the active
embedding view: the FP32 view under FP32 precision (the rounded view under
`--quantize-audit`) and the trits otherwise. The connected predictor's
features become `[rms(input); rms(output); history; target; q; r]`, `4d + 2`
values from a connected-local count. `Geometry::features` (`3d + 2`) still sizes
the anchor-only core predictor, history records and codecs, whose numerics are
unchanged. The connected predictor plus its Adam moments now hold
`d * (4d + 2) * 3 * 4` bytes, 789,504 at width 128. Memory records and checkpoints
carry no target.

Training computes the observed label feature right after the anchor's reverse
pass, before the E and bias updates, because the observed corrections were computed
with that E, and fits every observed record of the anchor with it. After the
embedding update the lane phase receives the byte and computes its feature once
from the updated E, matching the re-embedded prefix it trains on. Evaluation replay
passes the scored byte to its frozen lanes; generation passes the selected byte. A
lanes-level contract checks that trusted lane predictions change with the byte and
repeat exactly for the same byte.

The leak invariant: a label reaches the predictor only after its anchor's forward
pass has been read out, in training after `anchor_target`, in evaluation inside
`score` after the forward pass, and in generation after selection, so every score is
read from target-free logits. In frozen evaluation, records conditioned on `y_t`
reach later anchors only through memory, exactly as observed corrections already
do; in training `y_t` also reaches later anchors through the updated tiles, E and
predictor, as in any online learning. The evaluation contracts check the invariant
exactly: after the same warm-up, every byte's score equals, bit for bit, that byte's
loss under the readout of an identically warmed replay that observed nothing.

The second change decays at the realized step multiplier. Through v4 a touched tile
master kept `1 - weight_decay * rate` per update, while the step itself is scaled by
the gain (the Lambert value times trust for local updates, the plain Lambert value
for route updates) and then by the uniform norm cap. Tiles with trust near zero
therefore decayed at the full rate while barely stepping: in the v4 run tile 3's
masters, at RMS about 0.82 initially, read 0.73-0.84 after 61,004 Adam steps (Q 0.74,
U 0.73, K 0.76, O 0.75, V and A 0.80, G 0.82, DOWN 0.84). v5 keeps
`1 - weight_decay * rate * m` per touched tile master, `m` being the multiplier the
step actually received: the gain after the uniform norm cap, never above the gain.
The cap scales the post-Adam step directly, an effective learning-rate cut, and
AdamW's decoupled decay follows the realized learning rate
([Loshchilov & Hutter](https://arxiv.org/abs/1711.05101)). E and the readout bias
decay at the plain rate. Route updates thus decay at the rate times their realized
Lambert multiplier, up to `gain_max`; a working predictor raises the Lambert gains,
so route steps and route decay grow together. Admission refuses
`weight_decay * rate * gain_max >= 1`, so no realized multiplier can push a kept
fraction below zero mid-run.

v5.1 adds `connected.local_rate` (default 3e-4, range (0, 0.1], part of run
identity): the Adam rate of predicted-credit (`Mode::Local`) tile steps, whose decay
follows it at `local_rate` times the realized multiplier. E, the readout bias and
route updates keep `rate`, the predictor keeps `predictor_rate`, and the admission
bound above uses `max(rate, local_rate)`. The v5 pilot (`connected-fp32-v5-pilot-s7-20261107`, 8,750
anchors) passed every mechanism gate by wide margins (trust 0.78 and flat, prefit
cosine 0.82, relative MSE improvement 0.62) but failed held-out: 4.306 bits/byte at
8,192 anchors against v4's 4.066. Every tile's master RMS climbed from 0.82 to the
1.5 cap by about 3,800 anchors and stayed pinned, knot overflow rose to 0.29, and
prequential loss beat v4 early, then fell behind. With real-quality credit the local
step ran at about 0.003 per tile update at the measured realized multiplier
(applied/base 1.04 over the last third), roughly 30 times the anchor-only reference
path's 0.003/32 ≈ 9.4e-5 per anchor. Protocol strings stay v5; with `local_rate` equal to
`rate` the numerics equal the pilot's, while the run identity still differs because
the option is serialized.

v5.2 adds `connected.local_decay` (default `constant`, part of run identity), a
schedule on `local_rate` by anchor index: anchor `t`'s local tile steps, and so
their weight decay, run at `local_rate x factor(t)`. The new `inverse_sqrt` kind has
factor `1 / sqrt(1 + t / anchors)`, inverse square-root decay after
[Vaswani et al. 2017](https://arxiv.org/abs/1706.03762), whose schedule is the warmup
form `min(step^-0.5, step * warmup^-1.5)`; this is the shifted form without warmup.
The anchor-only path's `decay` accepts it too. Both v5.1 arms (`local_rate` 1e-4 and 3e-4) failed held-out
with excellent credit (prefit cosine 0.97), and the 1e-4 arm's prequential loss sat
at 6.0-6.4 nats per byte at 95-150 anchors, where v4 was at 4.85. v4 had an
accidental schedule: its effective local rate, `0.003 x trust x Lambert`, started
near 2e-3 and decayed roughly as `t^-0.6` while trust fell (7.6e-4 at 400 anchors,
2.5e-4 at 3k, 1.25e-4 at 10k, 3.7e-5 at 75k), so fast early tile learning escaped the
poor initial forward and the decay then kept tiles stable. v5's constant trust lost
that schedule. With `local_rate` 2e-3 and `anchors` 50, `inverse_sqrt` tracks v4's
effective rate within about 1.15x up to 10k anchors and 1.4x at 75k (ratios 0.88 at
400, 1.02 at 3k, 1.13 at 10k, 1.40 at 75k), now with accurate credit. That compares
the base rate with v4's realized rate, which already includes trust x Lambert; v5.2
realizes about 0.8 of its base rate through trust and Lambert (as in the v5.1 arms).
E, the readout bias and routes keep a constant `rate` and the predictor its
`predictor_rate`: in v4, whose schedule this restores, only the predicted-credit tile
steps decayed (through trust), while those learners ran at a constant rate on
observed credit. Admission applies the shared schedule rules (positive anchors, a
cosine floor in [0, 1]) and also refuses a `local_decay` whose factor can reach zero
(cosine with floor 0), which would hand Adam a zero rate mid-run.

The v5 loader rejects v4, v3, v2 and v1 manifests by protocol and run identity.
Manifests of pre-v5.2 v5 runs are refused by run identity: the serialized connected
options have since gained `local_rate` and `local_decay`.

v5.4 adds two optional fields to `connected` (`skip_serializing_if` default, so
default configs retain their pre-v5.4 run identity while non-default values enter
run identity):

- `connected.credit_mode`: selects how tile transformation matrices (`Mode::Local`)
  receive credit at each anchor:
  - `"lanes"` (default): runs the 8 post-anchor local lanes on the re-embedded
    prefix using predicted corrections, scaled by `Lambert(gain) * trust_k`.
  - `"anchor_exact"`: skips the 8 local lanes (`predicted_records = 0`) and applies
    one local Adam step per visited tile using the mean of the exact per-frame
    `TileGradients` gathered on the anchor's scored forward route, with unit
    gain (`1.0`).
  - `"anchor_predicted"`: skips the 8 local lanes (`predicted_records = 0`) and
    evaluates the calibrated label-conditioned predictor on the anchor's scored
    route frames, applying one local Adam step per visited tile scaled by
    `Lambert(gain) * trust_k`.
  - `"hybrid"`: accumulates both the anchor route's exact `TileGradients` and the
    8 local lanes' trusted predicted-credit gradients into one `Accumulator`,
    applying one step per visited tile (scaled by `Lambert(gain)` on tiles that
    received exact anchor credit and by `Lambert(gain) * trust_k` on tiles visited
    only by local lanes).
  When `credit_mode` disables lanes (`"anchor_exact"` or `"anchor_predicted"`),
  evaluation replay also skips frozen local-lane memory publication, and state
  validation bounds `local_updates` by `observed_records + predicted_records`
  instead of `predicted_records` alone.
- `connected.slice_mode`: selects how a tile's 384-channel FFN bank (`G`, `A`,
  `CURVE`, `DOWN`) is indexed per visit from a deterministic 64-bit SplitMix64 seed
  (`tuning::hash`) over `tile_id` and 64-bit packed 32-element trinary deadband
  signatures (`±0.05`) of `(memory_tail ^ (rows << 48), input, history)`:
  - `"full"` (default): evaluates all $M = 384$ channels with unit mask and
    `down_scale = 1 / sqrt(M)`.
  - `"windowed"`: selects an active window length $m_{\text{active}} \in \{M/2,
    3M/4, 7M/8\}$ (`{192, 288, 336}` at $M = 384$) from `(visit_seed >> 32) % 3`
    and circular start offset `(visit_seed as usize) % M`, zeroing inactive
    channels and scaling `DOWN` by $1 / \sqrt{m_{\text{active}}}$ so forward
    variance and backward adjoints match the active slice while on-disk tile shapes
    and the 4-bundle residency bound remain unchanged.
  - `"hybrid"`: selects the same active window length $m_{\text{active}} \in \{M/2,
    3M/4, 7M/8\}$ at weight `1.0`, sets background channels outside the window to
    alternating weights `0.5` and `0.25` shifted by `tile_id + (visit_seed >> 48)`,
    and scales `DOWN` by $1 / \sqrt{\sum_j \text{mask}[j]^2}$.

These are design statements, not evidence that v5 or v5.4 trains better.

## Persistence and measurements

The store retains slot metadata and at most four decoded tile/optimizer bundles,
counting idle LRU cache entries and uniquely owned worker leases together.
Read-only access exposes immutable references. Mutable lease access captures the
pre-update trits for transition tracking and prevents return as a read-only lease.
Runtime revisions advance even when trits do not change. Dirty bundles remain
authoritative in memory until eviction or an explicit flush writes, hashes and
syncs them. Their slot hash is blank until that durable publication succeeds;
a failed writeback poisons the store rather than exposing an older disk state.
Completed
checkpoints copy tile payloads without decoding the whole model, and include E,
its optimizer, the v3 readout bias and its optimizer, predictor and optimizer,
shared memory, gains, cursor and counters.
Hashed, fsynced staging becomes a checkpoint only after complete publication.
Checkpoint save flushes dirty cached bundles before copying payloads.
Restore validates one tile at a time; evaluation also pages. Superseded runtime
blobs can be retired after successful durable writeback because checkpoints are complete
independent copies. Checkpoint-backed source files are never retired as scratch.

Each tile also persists the last nonzero transition direction for every trit.
Runtime counters distinguish changed coefficients from transitions that reverse
that saved direction, including reversals across a restored checkpoint. These
counters reset per runtime session; the direction history persists.

Evaluation freezes all model/predictor parameters and uses its own scratch
memory. It flushes the store before recording its immutable-state fingerprint.
Score each public held-out byte before observing it. Free generation
distinguishes emitted-byte feedback from true target observations. Evaluation
must not train the predictor, alter gains, or mutate training memory or weights.

The owned run uses the existing STOP, resource admission, Job cap, pinned binary,
receipts and cleanup. Initial weights and every learned or adaptive state are
fresh; old `causal-latent-v2` checkpoint contents are not imported. Mechanism
counters, predictor quality, cross-lane memory reads, route visits, gains, trit
transitions, paging I/O, decoded residency, physical memory and generated
samples accompany held-out loss. Source and fixture checks establish the curve connection; the first run
does not separately measure curve-response quality. One bounded run can establish execution and measured behavior;
it cannot establish convergence, better routing or long-term language ability.

## Memory scaling

At fixed tile dimensions, context, worker count and global-state sizes, adding
more tiles is intended to keep the dominant resident tile/optimizer working set
approximately fixed. Cached entries and worker leases share the same four-bundle
cap. Total parameter count is not the same quantity as resident parameter count.
Current production code fixes seven tiles and radius-one routing; a larger or
growing tile bank has not been implemented or measured.

A useful accounting model is `resident_bundles * tile_bundle_bytes + bounded
worker_scratch + shared_state + per_tile_metadata`. The metadata term grows with
tile count, while the complete on-disk tile/optimizer bank and checkpoint copies
grow with all parameters. Wider tiles, larger FFNs, more simultaneous workers,
longer contexts, or larger global embeddings/predictors/memory also increase RAM.
For width d, FFN width m and r route actions, a tile has
`8*d*d + 3*d*m + 3*m + 3*r*d` coefficients; widening the current m=3d shape has a
dominant quadratic cost even when only four tiles are resident.

The anchor-186164 checkpoint contains 281,216 coefficients per outer tile and
282,368 in the center. An outer encoded bundle is 3,732,852 bytes (3.56 MiB):
70,304 bytes of packed trits, 3,380,736 bytes of FP32 shadow weights and Adam
moments including route slots, 281,216 bytes of trit-direction history, and
headers. The center bundle is 3,752,724 bytes (3.58 MiB). Training state, rather
than packed weights alone, dominates these bundles.

Four decoded bundles (about 14.26 MiB of array payload) are read-only during
lane jobs in v3; four job gradients add about 4.30 MiB and the per-tile gradient
sums held until all lanes finish add up to seven times 1.07 MiB (7.51 MiB); Adam
proposals and one before-update trit snapshot exist only for the single tile
being updated. This arithmetic excludes other allocations and is not an RSS
guarantee. The main always-resident arrays at width 128 are embedding plus Adam
(401,408 bytes), predictor plus Adam (789,504 bytes from v5; 592,896 before), and
the vectors in 32 shared memory records (65,536 bytes). One 512-byte prefix uses
264,704 bytes. Training data is streamed; the current public held-out bytes occupy
1,098,000 bytes.

Tile checkpoint copying uses a bounded streaming buffer and restoration loads
tiles sequentially. Common state is cloned and JSON-serialized, so checkpointing
temporarily duplicates some global state. OS file caches and allocator overhead
are outside the explicit bundle count. The earlier 52.48 MiB measured peak
working set and host-memory stop do not establish a parameter-capacity limit:
that stop observes system-wide available memory, independently of the trainer's
512 MiB Job commit cap.

## Read-only checkpoint completion

`hexweave complete --config <run.json> --checkpoint <aNNNNNNNNNNNN> --prompt
<text> --max-new-bytes <count>` supports this connected protocol, including beside
a live owner (`owner_lock_present` reports whether the run lock file existed).
Completion first copies the exact named checkpoint's hashed payload set into a
unique owned `work/inference/` directory with bounded, hashing reads, then loads
that snapshot through the existing verifying loader, which restores tiles into
its own scratch store. The live source is thus read once, the reported hash
covers exactly the loaded bytes, and later pruning cannot fail the request;
pruning during the copy fails it without affecting training. Inference opens
source files only for reading and never takes the run lock. Host memory admission
is the caller's job: inference (about 40 MB peak when measured) runs outside the
owner's Job, and the owner requests STOP after ten one-second samples below
256 MiB available, consuming one bounded recovery restart. Check available
memory first, as the `work/inference` scripts do with `owner_resources`.
It never calls training resume and rejects identity or corruption failures without
quarantining or falling back. It opens the verified corpus only for the public
held-out text that fills the generation window (below); it reads no evaluation files.
Config seed, connected options and the checkpoint cursor's corpus manifest/window
must agree. The run's STOP and runtime directories remain untouched.

Generation reuses frozen evaluation replay: prompt observations and generated
bytes update isolated scratch memory with their existing provenance, while the
source training memory, weights, predictor, optimizer and gains stay frozen.
Replay starts with empty scratch memory and event epoch zero; it does not carry
the checkpoint's training-memory records into generation. Warmup observes at
most the last two prompt bytes and runs predicted local replay. The full recent
prompt still enters the forward prefix. Thus trained parameters persist while
the dynamic signal-memory context is rebuilt for the request.
The corrected `connected-story-window-frozen-local-lanes-v2` generation policy
uses the recent bytes of the explicit `[END] + prompt + generated` stream. It
does not prepend another START marker. Warmup observes only the last one or two
real prompt bytes, never the synthetic leading END. Earlier connected generation
added that extra START for short prefixes and observed END for a one-byte prompt.
This correction affects generation; corpus scoring retains its actual stream's
START/window convention, and the running pinned training executable is unchanged.
The prompt plus leading marker must fit model context; the output cap is 1,023
bytes. A 120-second deadline starts before loading and is checked between bytes.
Policy v3 (2026-11-11, `connected-full-window-frozen-local-lanes-v3`): the short
`[END] + prompt` opening put the newest byte far from position `window - 1`, where
training always puts it, so earlier connected samples and next-byte probes were out
of distribution. Completion and evaluation samples now open with held-out text
ending at a story boundary, filling the window (`decoding::story_opening`, shared
with the reference path, `AGENTS.md` §Generation). `complete --top-p` selects
seeded nucleus sampling; evaluation samples use temperature 0.8, top-p 0.9, seed =
prompt index. An empty context (tests only) keeps the v2 opening.
Hash verification and cleanup may complete after that cooperative deadline.
An existing training STOP does not terminate this separate inference request.

Fingerprints compare the snapshot (whose hash is that of the source bytes read)
and complete loaded training state before and after generation. Tile fingerprints stream actual cached packed
weights, Adam weights/moments/clocks and trit-direction history through the
existing codec. Cache order and read counters are excluded. Loading and hashing
retain at most four decoded bundles. RAII owns scratch cleanup on success and
error; successful JSON reports cleanup, residency, deadline and fingerprint
evidence. The training protocol, checkpoint encoding and pinned run executable
are unchanged by this inference command.

`--trace-bytes N` records at most 16 generation readouts, including the full 256
finite logits, selected byte, probability, runner-up margin, ties, space rank,
visible prefix, route tiles and memory evidence counts. A scalar tied-embedding
transpose provides an independent readout-index check. The finite greedy selector
chooses the lowest byte index on a tie, including signed zero. Trace zero is the
default and performs no diagnostic readout work.

`--feedback prompt-only` requires a nonzero trace and labels the result as a
diagnostic ablation. It preserves prompt warmup and freezes subsequent memory
evolution: generated observations, their local replay and event aging are all
skipped. The default `--feedback generated` retains that post-prompt evolution.
Comparing these modes tests dependence on generated feedback; it is not a change
to training or an isolated test of a single evidence weight. Repetition alone
does not identify a decoder bug: the reported logits must establish whether the
selected byte is the model's actual maximum.

## Full-run measurements

The optional `connected_eval` object configures assessment time, retention probe
count and generated sample length. It is outside the training numerical identity.
Public held-out probes have fixed offsets; each reports actual target counts and
whether scoring completed. Separate fixed training-span probes become eligible
only after every scored target has already been observed by training. They use
the same frozen model and isolated memory as held-out assessment.

The first complete score for a previously observed span is a measurement-session
reference. Later complete scores over identical targets report their change;
partial scores do not produce a comparison. Resume begins a new reference
session. These measurements describe changes on previously observed text, not
verified mastery or semantic understanding. Interval predictor statistics report
predictions before individual fits between logged anchor boundaries, separately
from cumulative statistics.

The full study started from a fresh current-size model with a 24-hour or one-pass
budget. Its authorized continuation uses the verified checkpoint and bounded,
opt-in owner recovery after clean memory stops; see `scripts/AGENTS.md` at
repository root. Dynamic tile growth and training from corpus-verified generated
attempts remain later stages. The throughput change preserves the existing
training arithmetic and evidence provenance.
