# HONEY groups: wedge groups, cooling swap and tiered memory (draft v0.2)

Status: DESIGN DRAFT, 2026-11-27. v0.1 was rejected by adversarial review and
revised; the review record is section 6. No source code has been changed for it. Nothing here is implemented or measured unless a
line says "measured". Goal set by the owner: a competitive language model, not a
paper. This is the grouped design the sibling `honey` repository was reaching for;
it is specified here because the training machinery lives in this repository.

## 1. Measured facts the design rests on

From a read-only trace of `src/causal/` and the live run
`work/core-runs/connected-mxfp4-25h-4k-logspans-lr001-19t-s7-20261127` (957,024 anchors):

1. One scored byte per anchor: `shared.rs:180` takes one `target: u8`
   (`core_corpus.rs:264`, the byte after the window). 957k anchors = 957k predictions.
2. Credit is exact along the route (`credit_mode: anchor_exact`, `CONNECTED.md:494`);
   a route starts at `START_TILE` 9 and has at most 4 frames (`connected_anchor.rs:103,105`).
3. Under the Lambert law each tile has a `plasticity` dial `W(e * drift / bar)`, capped
   at 4, floored at `restart.floor` when applied (`connected_plasticity.rs:13-33`,
   `connected_restart.rs:134-154`). Drift is input-distribution distance, not loss.
4. Measured: no tile has cooled. Across the run, per-tile `plasticity` min / median / max
   stayed near 1.4 / 1.8 / 2.4; median `distance` 0.08 against `bar` 0.02; zero tiles at
   the 0.25 floor at any logged row.
5. Measured: traffic is concentrated. Latest interval `anchor_visits` per tile:
   `[1,13,11,9,26,56,6,32,156,199,12,3,84,46,8,1,20,7,0]`. Tiles 9 and 8 take 51% of
   visits; seven tiles take 8 or fewer.
6. Measured: shared memory is a one-anchor cache. `memory_reach`: `mean_lag 1.0`,
   `records_per_read 3.59`, with `memory_records 32`. The read is a fixed weighted mean
   of `correction` vectors with no learned parameters (`connected_retrieval.rs:101-113`).
7. Tile updates already skip a tile with no gradient (`connected_lane_apply.rs:102`);
   the forward pass is read-only (`connected_anchor.rs:107-109`). Route heads update on
   a separate path (`connected_lane_apply.rs:53-67`).
8. Packed MXFP4 trains at about 25–32 anchors/s against 46–49 for FP32; the gap is CPU
   requantization after tile commits (session record, 2026-11-27).
9. `TILES` is a compile-time constant; pools must be subsets of the 19.

External evidence (see `hexweave/.omc/research/*-20261127.md`): block-local training
gaps grow with the number of separately credited blocks; whitespace chunk boundaries
match learned ones on English (H-Net Table 2); every published hierarchy compresses
after a contextual encoder. No published work rotates or freezes blocks by a drift
signal; that part is untested anywhere.

## 2. Design

### 2.1 Wedge groups (geometry)
The radius-2 hexagon is the centre tile, 6 inner tiles and 12 outer tiles. A wedge is
one inner tile plus its outer corner tile and the next outer edge tile clockwise:
6 wedges of 3 tiles, plus the centre, is 19. Membership is computed from axial
coordinates in `geometry.rs`, never from literal ids. With `count` groups, wedge `w`
belongs to group `w mod count`; `count = 2` gives two interleaved groups of 9.
The centre tile belongs to no group and is always active.

### 2.2 Tile states and the cooling swap (statistics)
Each grouped tile is `Active` or `Frozen`.
- Frozen: runs forward and backward (adjoints still flow), takes no `Mode::Local` step
  and no `Mode::RouteOnly` step, is not requantized, keeps its restart bookkeeping
  running. Its memory records stop ageing by revision.
- `plasticity` is NOT the freeze signal (review B1): the dial and its reference update
  only on visits (`connected_plasticity.rs:23-31`), so a busy tile reads cool and a
  neglected tile reads hot. Ranking by it would freeze the hubs.
- Rule: every `period` anchors, within each group, among tiles the balance estimate
  has seen at least 256 times, freeze the `frozen` tiles with the highest
  `settled = (advantage_unvisited - advantage_visited) / gradient_norm_ema`
  (`connected_balance.rs:105-106`, `connected_tile_signal.rs:75`): a tile that lowers
  loss when visited and has a small gradient per step. A tile with zero or negative
  advantage never freezes. This requires `connected.balance` to be on.
- Before this rule is coded, the Q2 pilot's logs must show that `settled` separates
  tiles by more than its own interval-to-interval noise. If it does not, the rule is
  redesigned, not shipped.
- Dwell: a tile stays Frozen for at least 4 periods; it thaws when it leaves the top
  `frozen` by `settled` after its dwell.
- Each group always keeps at least 3 Active tiles.
- Required decisions (review M1, M2), fixed here:
  - A frozen tile's wave gradient queue is drained and discarded every wave
    (`connected_lane_apply.rs:102,122`, `gpu_live.rs:268-272`), never left populated.
  - A frozen tile's revision does not advance (`connected_store.rs:237-241`), so its
    gain is pinned to 1.0 while frozen (`connected_gain.rs:100-108`) and its memory
    records are excluded from retrieval until stage 2 defines long-lived records.
  - The freeze applies to the Local step, the RouteOnly step
    (`connected_lane_apply.rs:233-242`) and `update_tile` (`:148`).

### 2.3 Exposure rotation (pilot arm, addresses fact 5)
No hard route mask (review M3: masking training routes but not evaluation routes
trains and evaluates on different distributions). Exposure uses the existing
`connected.balance` machinery instead: `rate` raises the step size of rarely visited
tiles and `route` adds a bounded logit bonus toward them on training routes only
(`connected_balance.rs:190-221`). Group rotation, when added, is an extra additive
term inside that bonus toward the group whose turn it is. The balance options alone
are pilot Q2 and need no code.

### 2.4 Tiered memory (stage 2, not in the first pilots)
One memory region per group plus the global region. Group regions hold records from
that group's tiles with a longer lag and capacity; records written by Frozen tiles are
long-lived (stable keys), records from Active tiles are short-lived. Ring distance
(centre, inner, outer) orders the tiers: the centre reads bytes, inner tiles read and
write word-boundary summaries pooled after the centre pass, outer tiles read phrase
summaries. Needs `Vec<Memory>` and a checkpoint format change
(`connected_state.rs:175,227,278`).

### 2.5 MXFP4 (expressivity and speed)
All pilots run `precision: fp4` with an FP32 twin. A Frozen tile needs only its packed
4-bit view; the FP32 master and Adam moments are untouched while frozen. Expected,
unmeasured: fewer requantizations per wave, so the MXFP4 speed gap narrows with the
frozen fraction.

### 2.6 Out of scope for v0, recorded so they are not lost
- Scoring several consecutive bytes per window (fact 1). Likely the largest single
  lever; independent of grouping.
- Word-boundary context encoding replacing `log_spans` raw-embedding pooling.
- Run-time tile count above 19.
- Possible bug to confirm: under waves the window-curriculum rate scale is not applied
  (`connected_wave.rs` vs `connected_step.rs:62`).

## 3. Config and identity
`connected.groups` (absent = off, bit-identical to today; part of run identity when
present; `default` + `skip_serializing_if` so existing checkpoints load):
`{ "kind": "wedge", "count": 2, "period": 4096, "frozen": 2, "dwell": 4 }`,
placed under `connected.balance` (advocate: `connected_balance.rs:22,97`), which it requires.
Admission: requires `credit_mode: anchor_exact`, `restart.law: lambert`,
`restart.signal: tile`; `count` in {1, 2, 3, 6}; `frozen` leaves at least 3 Active per
group; `period` a multiple of `anchor_batch`.
State: per-tile `frozen: bool`, `freezes`, `thaws`, `skipped_steps`; logged per tile with
per-group Active counts.

## 4. Pilots

### 4.1 Config-only pilots (queued 2026-11-27, no code change)
Same binary as the 25 h run (sha256 `cd947150755f5e11…`, restored to
`work/target/release/`). 1 hour wall each, `precision: fp4`, the 2026-11-27 A/B config.
Queued by `work/pilot-queue/queue.py`, which waits for the 25 h run to release the GPU
and then runs them one at a time through `scripts/core_owner.py`. Create
`work/pilot-queue/STOP` to cancel.

| Order | Pilot | Change | Question |
|---|---|---|---|
| 1 | `honey-q0-control-s7` | none | control |
| 2 | `honey-q2-balance-s7` | `balance: {rate 0.5, route 1.0}` | does balancing traffic help; does `settled` carry signal |
| 3 | `honey-q1-control-s8` | seed 8 | seed-to-seed noise band |
| 4 | `honey-q3-batch128-s7` | `anchor_batch 128` | does anchors/s scale with wave size |

Reading the results (review B3): one seed and one hour cannot support "better". Q0
against Q1 gives the noise band; compare arms on the mean of the last three
evaluations at matched anchors; a difference inside the Q0–Q1 gap is no result.
Q3 changes updates per anchor, so only its anchors/s is interpretable.

### 4.2 Code pilots (not started; gated on 4.1)
1. Profile where MXFP4 wave time goes (review B2) before claiming any speed benefit.
2. Confirm or refute the wave curriculum-rate gap (section 2.6).
3. Freeze mask with the `settled` rule (2.2), only if Q2 shows the statistic separates
   tiles; two seeds against control.
4. Group memory, staged: tag records by writer state and prefer evicting Active-tile
   records (no format change); then per-group lag and capacity as index ranges of the
   one store; then `Vec<Memory>` (format change).

## 5. Known risks
- Freezing by input drift can freeze a tile that is stable but wrong (fact 3).
- With 1-hour pilots (about 110k–130k anchors) and `period 4096`, there are about 30
  swap decisions; effects may be too small to see.
- Frozen tiles stop bumping `revision`, which `Gain::value_at` and memory eligibility
  key on (`connected_gain.rs:100-108`, `connected_retrieval.rs:152-154`).
- The working tree has uncommitted changes from the 2026-11-27 session; new work must
  not be entangled with them.

## 6. Review record (2026-11-27)
Adversarial review (separate context, told to refute): REJECT v0.1. Advocate review
(separate context): viable if cut to a per-tile settled mask chosen by advantage and
built on `connected.balance`. Both agreed on the points marked *.
- B1* `plasticity` ranks by traffic, not by being settled. Fixed in 2.2.
- B2 No mechanism for better bits/byte; speed claim unproven (requantization site not
  found in `connected_store.rs:230`). Open: 4.2 item 1. Hypothesised mechanisms
  (advocate): lower variance of the route REINFORCE signal against fixed downstream
  tiles (`connected_lane_apply.rs:210`); frozen tiles as a stable feature bank.
- B3* One-seed 1-hour pilots sit inside the noise. Fixed in 4.1.
- M1 Wave gradient queue left populated on a skipped step. Fixed in 2.2.
- M2* Frozen tiles stop ageing (gain, memory). Fixed in 2.2.
- M3 Route mask train/eval mismatch. Replaced in 2.3.
- M4 Wedges. Partition VERIFIED 2026-11-28 against `topology.rs:22-28` (same loop,
  recomputed): the six wedges as (inner, corner, edge) tile ids are
  `[14,18,17] [13,16,12] [8,7,3] [4,0,1] [5,2,6] [10,11,15]`; they cover the 18
  non-centre tiles exactly once, and each wedge's three tiles are mutually adjacent.
  Functional meaning is still OPEN: an outer edge tile is adjacent to two inner tiles,
  so "clockwise" is an arbitrary tie-break (tile 12 is in wedge 1 but is also one hop
  from tile 8). Measured in one log interval, wedge visit totals are
  197 / 150 / 73 / 40 / 16 / 15, a 13x spread; the two interleaved groups total 285
  and 206. To settle: compare wedges against groups derived from route co-visit counts
  in the Q0 logs.
- Priority*: both reviews put raising the training signal per second ahead of
  freezing. Scoring more bytes per window means more anchors in this single-query
  design, so the practical lever is anchors/s (Q3, and 4.2 item 1).

## 7. Scale path: toward about 100 tiles in nested groups (owner direction, 2026-11-28)
Owner direction: many more tiles (about 100) in about 5 groups, groups nested inside
groups, each level with its own shared memory region. Nothing here is implemented.

Constraints measured or read from the code:
- A flat hexagon has `3R(R+1)+1` tiles: 19, 37, 61, 91, 127. Routes start at the
  centre and have at most 4 frames (`connected_anchor.rs:98`), so a flat mesh beyond
  radius 3 has rings no route can reach.
- At 19 tiles, two tiles take 51% of visits and seven are nearly idle (section 1,
  fact 5). More tiles without balanced routing means more idle tiles.
- Training signal is about 30 anchors/s times at most 4 tile visits. Spread over 100
  tiles, each tile is updated about 5 times less often than today.
- Memory is not the limit: the packed MXFP4 view of 19 tiles peaked at 3.65 MiB
  (about 0.19 MiB per tile; session record 2026-11-27), so 100 packed tiles are about
  20 MiB. Only Active tiles need FP32 masters and optimizer state.
- `TILES` is a compile-time constant behind fixed-size arrays (`geometry.rs:9-15`).

Design consequence: scale by nesting, not by a bigger flat mesh. Each group is itself
a small hexagon (7 or 19 tiles) with its own start tile and its own memory region;
groups are the tiles of a higher-level mesh with a group-level router and a
higher-level memory region. Reachability then holds at every level, depth compounds
(up to 4 hops per level), and the cooling swap applies per group and, one level up,
to whole groups. Five groups of 19 is 95 tiles.

Order (each step gated on the one before):
1. Q2: balanced traffic actually uses all 19 tiles.
2. A 37-tile flat build against 19 at matched anchors: does capacity help at all yet?
3. Two-level prototype: 2 groups of 7 with a group router and per-group memory.
4. Five groups of 19 with the cooling swap keeping few tiles Active.

## 8. Representation, not size; and the anchor budget (owner direction, 2026-11-28)
Owner direction: more tiles and nesting are about how the model represents things,
not about a larger memory footprint. Tiles may shrink so the total stays bounded.
Runs should be set by a predefined anchor budget, with memory as the lever that
decides how fast the budget is reached.

Representation at constant size:
- Today a tile is width 128 with a 384-channel FFN bank (`geometry.rs:77-78`); the
  FP32 view of 19 tiles is about 28.7 MiB, about 1.5 MiB or 0.4M weights per tile,
  about 7.5M in total (session record 2026-11-27; not recounted from shapes).
- The residual width is shared by the embedding and every tile, so "smaller tiles"
  means a smaller FFN bank and lower-rank attention per tile, not a narrower stream.
  Five times as many tiles at the same total is about 0.08M weights per tile.
- A finer level already exists: `slice_mode: windowed` selects a subset of a tile's
  FFN channels per visit from a hash of the input signature (`CONNECTED.md:511`).
  The nesting is therefore slice, tile, wedge, group; each level is a choice of where
  a prediction's computation lives.
- The comparison that tests the idea: 19 large tiles against many small tiles at
  equal total weights and equal anchors. Not yet designed in detail.

Anchor budget:
- `anchors` is only a stop condition (`core_train.rs:169`) plus a batch-multiple check
  when `local_decay` is constant, so a small target does not change the numerics.
- Pilots are now anchor-bound, not wall-bound: every arm stops at the same anchor
  count, so arms are compared at equal training signal, and time-to-budget is the
  speed result. `wall_seconds` remains only as a safety cap.
- Memory levers that buy speed without changing what is learned per anchor: wave
  size (`anchor_batch`, up to 128, though it also changes updates per anchor), GPU
  cache slots, resident tiles, and how many tiles hold FP32 masters (the cooling swap).
- The four queued pilots (section 4.1) were changed before launch to
  `anchors 131072`, `wall_seconds 9000`.

## 9. Parallel pilots and config-driven levers (owner direction, 2026-11-28)

Parallel pilots. Measured on the live run 2026-11-28: GPU 21% utilised with 2.0 of
8.2 GiB in use; the trainer has 4 threads, 154 MiB RSS and has used about 17% of one
core; the machine has 6 cores. The GPU and CPU have room for several runs. The
machine does not: 0.8 of 31.8 GiB physical memory was available, with 894 processes.
Each owner needs 768 MiB available at admission (`scripts/AGENTS.md`), so system
memory, not the GPU, bounds parallelism today.
- Numerics depend on the anchor index alone (`CONNECTED.md:829`), so anchor-bound
  arms sharing a GPU still give comparable bits per byte. Their anchors/s are not
  comparable.
- `work/pilot-queue/queue.json` drives the queue: `arms`, `parallel`,
  `min_available_gb`, `wait_for_lock`. It is re-read every poll, so it can be changed
  while the queue runs. Current: 2 at a time, 3 GiB floor, after the 25 h run.

Lever inventory (what a config can change today, and what needs code):
| Lever | Today | Where |
|---|---|---|
| Wave size, precision, credit mode, slice mode, restart law, balance | config | `connected_config.rs` |
| Route length | config, hard cap 4 | `connected_anchor.rs:98` |
| Memory capacity and lag | config, one global store | `connected_signal.rs:84`, `connected_config.rs:146` |
| Resident tiles, write-behind | config, not identity | `connected_config.rs:79-82` |
| Tile count | compile-time feature (`tiles19`) | `geometry.rs:9-15` |
| Tile width and FFN bank | compile-time constructor | `geometry.rs:77-78` |
| Groups, wedges, nesting, freeze rule | not implemented | this document |
| Memory regions per group | not implemented | `connected_state.rs:175,227,278` |
| Warm-up visits, signal EMA rates | constants | `connected_tile_signal.rs:11`, `connected_plasticity.rs:31` |

The engineering step that unlocks the rest is run-time geometry: tile count, per-tile
shape and group structure read from the run config and recorded in run identity,
replacing the compile-time constant and its fixed-size arrays (`CONNECTED.md:1279`).
It is the shared prerequisite of the 37-tile comparison, the many-small-tiles
comparison and the nested prototype, so it is designed once for all three.

## 10. Config-only pilot results (2026-11-28)

All four arms reached 131,072 anchors, exit code 0, MXFP4, run two at a time beside
the 25 h run (speeds not comparable). Score = mean of the last three dev evaluations.

| Arm | Change | Mean of last 3 (bits/byte) | Against q0 |
|---|---|---|---|
| q0 | control, seed 7 | 3.822 | — |
| q1 | control, seed 8 | 3.840 | +0.018 (noise band) |
| q2 | balance rate 0.5, route 1.0 | 3.814 | −0.008 (inside noise) |
| q3 | anchor_batch 128 | 4.075 | +0.253 (worse at equal anchors) |

- Q2 gives no score signal at this length. Its telemetry is bimodal: tiles 4 and 8
  have `advantage_visited` +0.96 / +0.87 and `advantage_unvisited` −0.22; the other
  16 non-centre tiles have visited −0.11 to −0.44 and unvisited near 0. So `settled`
  splits the mesh 2 against 16 rather than ranking it. The meaning of the sign is
  not yet confirmed from code; the freeze gate (section 4.2) stays closed.
- Q3 is about twice as fast per anchor (52 against 27 anchors/s, shared GPU) and
  0.25 worse per anchor. At roughly equal training time (q3 2,497 s: 4.055; q0
  2,688 s: 4.092) it is level. Not a win; needs a solo timing to say more.

## 11. Multi-query tail (owner decision 2026-11-28: build now, FP32 pilot)

Status: DESIGN, under review. No code yet.

### Fact that shapes it
An anchor is one query vector routed through up to four tiles; the window rows are
only read, never transformed (`tile.rs:97` `forward_cached(input, memory, history)`,
`connected_anchor.rs:76`). There are no per-row outputs, so extra targets are extra
routes. The only thing a shared window can save is the window build (read, embed,
prefix conv, span pooling) and its gradient scatter. That saving is unmeasured.

### Design
Config `connected.tail_queries: K` (default 1 = today's behaviour, bit-identical).
For a window ending at byte t (target = byte t+1... as today), also train queries
j = 1..K-1 whose target is the byte j positions earlier:
- Query j uses the same built prefix truncated by its last j rows:
  `memory = prefix.memory[..len - j*width]`, entry = the last remaining row.
  The newest rows are single raw bytes (`log_spans` width `(dist/16).max(1)`,
  `connected_landmark.rs:90`), so truncation is an exact causal mask for j < 16
  (to be confirmed by review: exact row/byte alignment, START row, short windows).
- Each query draws its own route, has its own trace, credit and memory read, and is
  one unit in the existing wave batching. K queries count as K anchors everywhere
  (`anchors`, eval and checkpoint cadence, curriculum), so runs stay comparable at
  equal anchors and at equal wall time.
- Prefix-side gradients (embedding, conv, context gate) from a truncated query are
  scattered into the rows it actually saw.
- The cursor advances by K supervised targets per window; windows do not overlap
  more than they do today.
- Known approximation: for j > 0 the pooled spans are aligned to t, not to t-j, so
  far rows sit j bytes off their evaluation-time alignment. Bound K <= 16.
- Telemetry: accumulated seconds spent building prefixes, in the log (to explain the
  result whichever way it goes).

### Pilot
FP32, same binary, solo, time-bound 2 h each, `eval_cases` raised: control K=1
against K=8 (and K=16 if time). Verdict by dev bits per byte at equal wall time,
mean of the last three evaluations, against the 0.018 seed band. MXFP4 twin only
for a winner.

### Risks
- Gain may equal q3 (bigger batch): more anchors per second, less per anchor.
- Correlated targets (K adjacent bytes) carry less information than K fresh windows.
- Checkpoint/resume and replay must stay exact with K > 1.

### 11.1 Review verdict and measurement (2026-11-28)
Critic verdict on the first draft: REJECT as written (B1 shared weights step per
anchor so a shared prefix goes stale, `shared.rs:226`; B2 truncated rows do not match
a fresh window under row-distance RoPE, `attention.rs:42`; B3 curriculum draw is per
anchor, `connected_landmark.rs:112`; B4 cursor order and epoch wrap unspecified).

Phase clock (`connected_phase_clock.rs`, 10-minute runs beside the 25 h run, so
absolute speeds are not comparable):

| Phase | FP32 | MXFP4 |
|---|---|---|
| boundary (wave-end tile steps) | 44.5% | 60.3% |
| shared (per-anchor E/bias/conv step, observe) | 23.5% | 18.0% |
| gather (backward) | 23.0% | 14.7% |
| route (forward) | 6.5% | 2.8% |
| prefix (window build) | 1.7% | 4.0% |

Sharing the window can therefore save at most about 4%. Owner decision after seeing
this: build it anyway. Any gain must come from a different learning dynamic (K
adjacent targets per window), not from speed.

### 11.2 Design v2 (as built)
- `connected.tail_queries: K` (1..=16, default 1, skipped when 1 so K=1 keeps today's
  options identity and is bit-identical).
- A group is K consecutive cursor positions n..n+K-1. The per-byte rows (embedding +
  prefix conv) are built once for the newest position; each query re-pools its own
  `log_spans` over the bytes it may see, so every query's prefix equals the prefix a
  fresh build at its position would give under the group's frozen shared weights.
- Shared weights (E, bias, conv) are frozen across a group; the K shared steps are
  applied in cursor order at the group end, each with its own credit and Adam tick,
  so `anchors == supervised_targets` and the Adam clock still hold.
- The curriculum draw is taken once per group (first anchor's index).
- Queries are served in cursor order with one `advance_anchor` each. Groups never
  cross the epoch wrap or the stream start; those positions run as groups of one.
- `anchors`, `checkpoint_every`, `eval_every` and `anchor_batch` must be multiples of
  K; resume only at group boundaries.
- Refused with K > 1: `context_rows`, replay, `restart.replay`, `connected.shared`.

## 12. Full sweep: every tile on every anchor (owner decision 2026-11-28)

Status: DESIGN, under review. Condition from the owner: the bounded-memory training
rule must hold.

### Why
Routing decides both which tiles compute and which tiles learn. In the 25 h run two
tiles took 50% of visits and twelve shared 17% (`anchor_visits`), so most parameters
get rare single-sample updates. A round-robin over wedges would even out exposure but
only makes six separate 4-tile experts, each on 1/6 of the data, and evaluation
(always greedy, `connected_route.rs`) would still use one path. The sweep instead
makes every tile part of every prediction.

### Design
- Config `connected.route_training: "sweep"` (a third `RouteTraining` value). Each
  anchor's query visits all 19 tiles once in a fixed geometric order: centre, the
  inner ring, then the outer ring, every step between mesh neighbours. No route
  draw, no route-policy gradient, no balance bonus. Evaluation and completion follow
  the same path when the run's options say sweep.
- Exact credit along the whole path as today (`anchor_exact`): `gather` already walks
  frames in reverse and reads one tile at a time.
- Every tile is touched by every anchor, so each wave-end step averages the full
  `anchor_batch`.

### Bounded memory (to be confirmed by review)
- Tile weights: still one tile checked out at a time (`store.read`), so the residency
  bound and ownership rules are unchanged.
- Per anchor, the trace holds 19 frame caches instead of at most 4. These are
  activations of one query, not weights; the bound becomes a fixed 19 x one cache.
- A wave holds per-tile gradient accumulators for touched tiles: today about 13 of
  19, then always 19 (already allowed by `resident_tiles: 19`).

### Cost (estimate from the phase clock, not measured)
Tile forward and backward grow 19/4; wave-end steps grow about 19/13. Expect roughly
half today's anchors per second.

### Risks
- A 19-deep chain of exact credit may be unstable or slow to train; watch
  `adjoint_norms` and the update clip.
- Fixed order removes the Lambert/route dynamism from the path itself; plasticity
  still acts on each tile's rate.
- Half the anchors per second: the gain must be per-anchor.

### Pilot
FP32, same binary, solo, 2 h each, raised `eval_cases`: control (`sampled`, visits 4)
against sweep. Judge at equal wall time and at equal anchors.

### 12.1 Review verdict and staged plan (2026-11-28)
Critic verdict on section 12: REJECT as written. Corrections:
- Memory: wave gradient accumulators are outside `resident_tiles` (CONNECTED.md:855,
  `connected_lane_apply.rs:17`); a sweep always holds 19 dense local gradient sets
  (about 21 MB). `resident_tiles: 19` decodes every bundle (about 70 MB), which is
  how today's runs already run although CONNECTED.md:1189 says at most four to seven;
  at `resident_tiles: 4` a sweep reloads about 38 bundles per anchor and the GPU slot
  cache (`gpu_queue.rs:19`, cap 4) misses every time.
- Cost: every frame repeats a synchronous GPU round trip and `observe`; expect up to
  19/4 slower, not 2x.
- `state.epoch` advances per published frame (`connected_step.rs:301`), so
  epoch-based windows (memory capacity, 64-epoch gain expiry and balance age) cover
  about 5x fewer anchors under a sweep. Accepted for stage A and recorded here.
- The route-policy gradient must be switched off under sweep.

Owner decision: stage A, a quick test with the small change at today's memory posture
(`resident_tiles: 19`), to see whether learning per anchor improves enough; stage B
only if it does: tile-major waves (all anchors through one tile, then the next), one
tile loaded at a time, shared weights and memory reads frozen per wave.

Stage A as built: `route_training: "sweep"`; fixed Hamiltonian path generated from
mesh coordinates (19 tiles: 9 4 5 10 14 13 8 7 12 16 17 18 15 11 6 2 1 0 3); only
with `credit_mode: anchor_exact`; refused with lanes replay, balance,
`route_explore`, replay and `shared`; no route gradient; evaluation, completion and
refill follow the same path; `visit_norm` required.

## 13. Tile-by-tile waves, dense targets, larger tiles (owner decision 2026-11-29)

### 13.0 Result that triggers this
Sweep pilot `honey-s1-sweep-fp32-s7-2h-20261128` (FP32, seed 7, 106,496 anchors, full 4,096-byte
evaluations): 4.039 at 16,384 anchors, 3.488 at 106,496, mean of last three 3.495, 21.4 anchors/s.
Same-binary control `honey-s0-control-fp32-s7-2h-20261128`, stopped by the owner after one
evaluation: 4.472 at 16,384. One matched point, gap 0.433 (seed band 0.018). The earlier 1 h FP32
run on an older binary was 4.484 at 16,384 and 3.80-3.83 at 131,072. Sampled text at 73,728
anchors: real words 64.5% (pilots 54-58%), real 4+ letter words 16.8% (unchanged), new repeat
fault (`@@@@@@`). Stage A ran with all 19 tiles loaded; this section is stage B.

The owner declined a conventional-model ceiling measurement (different class of model).

### 13.1 The wave, tile by tile (`connected.wave_order: "tile"`, requires `route_training: sweep`)
A wave of N scored positions (N = `anchor_batch`) runs as five passes. Only pass 2 and pass 4 load
tiles, one at a time.

1. **Build.** For the wave's N positions in cursor order, build each window (`Prefix`) with the
   shared weights (embedding, bias, conv, gate) as they stand at wave start, walking a copy of the
   cursor. Consecutive positions share the per-byte row build as `connected_tail::prefixes` does.
2. **Forward, tile-major.** For each step of `connected_sweep::path()`: check out that tile once,
   run `forward_cached` for all N positions, keep each position's frame (input, output, history,
   cache), release the tile.
3. **Readout.** Per position: `shared.task`, loss, output correction.
4. **Backward and step, tile-major in reverse.** For each path step in reverse: check out the
   tile, run `backward_with_cache` for all N positions (updating each position's upstream vector
   and window adjoint, adding the tile gradient to that tile's accumulator, then dropping that
   frame's cache), apply the tile's one mean local step while it is loaded, write it back.
   Stepping here is the same mathematics as today's boundary step: every backward through this
   tile has already used its pre-step weights, and no later pass reads it this wave.
5. **Shared weights and bookkeeping.** Per position in cursor order: window adjoint to embedding,
   conv and gate gradients; N deferred shared steps (the tail-query rule: frozen across the wave,
   one tick per position at its end); `observe`, counters, `advance`, restart settle.

### 13.2 What changes in meaning (each must be either shown harmless or refused)
- **Shared weights** step N times at wave end instead of after each position. Precedent:
  `tail_queries` groups.
- **Shared memory reads** (`connected_reach::anchor_read`) see only records written by earlier
  waves. Today the measured read lag is 1 position, so reads inside a wave see the positions
  before them. The implementer must locate every write to `state.memory` and `state.context`
  made per position and say which pass they move to.
- **Contextual rows** (`state.context`, `connected_context::push_anchor`): if a position's window
  depends on the previous position's routed output, tile order cannot honour it. Refuse
  `wave_order: tile` with any option that enables `state.context`, unless the code shows the
  dependency is absent in the pilot configuration.
- **GPU wave queue** (`gpu_live` wave-batched FFN backward reduction): must be drained for a tile
  before that tile's step in pass 4.
- **Restart, balance, sections, replay**: sweep already refuses balance, shared sections and
  replay. Restart stays admitted only if its per-position observations can run in pass 5.

### 13.3 Memory rule, stated and measured
- Tiles loaded at once: `resident_tiles` at its minimum admitted value (`workers`), not 19.
  Validation refuses `wave_order: tile` with a larger value.
- Held per wave: N windows and N x 19 frames. This grows with N and the window, not with tile
  size or tile count beyond the path length. The run logs `wave_activation_bytes` (peak) so the
  figure is measured, not estimated. Admission refuses a configuration whose estimate exceeds
  256 MiB.
- Accumulators: one tile's gradient accumulator at a time (pass 4 folds the boundary in).

### 13.4 Dense targets
`tail_queries > 1` is admitted with sweep under `wave_order: tile`: the K positions of a group
are K rows of the same wave. N counts scored positions, so supervision per wave is N regardless
of K; K only lowers the window-build cost. Density is raised by raising N (128, then higher,
which needs `MAX_ANCHOR_BATCH` lifted for tile order) once pass 2 and 4 are batched.

### 13.5 Curriculum rate on waves
The single-position path scales rates for short curriculum windows
(`connected_landmark::scaled`, `connected_step.rs:62`); the wave path does not. Under tile order
each position's shared step and its contribution to the tile mean are multiplied by its own
scale. The older wave path is left as it is so finished runs stay reproducible.

### 13.6 Larger tiles
Width, FFN and heads are fixed in `Geometry::candidate()` (128 / 384 / 4), and the GPU path
engages only when `state.geometry == Geometry::candidate()` (`connected_wave.rs`, `gpu_wave`).
Larger tiles therefore need a second admitted geometry (cargo feature `wide256`: 256 / 768 / 8),
the GPU gate widened to it, and every kernel in `gpu_ptx.rs` / `gpu_cuda.rs` / `gpu_live.rs`
checked for width assumptions against the CUDA documentation, not from memory. This is a second
slice after 13.1-13.5 compile and pass, so each change is measured on its own.

### 13.7 Tests (one sweep at the end)
- Tile order equals position order: on the fixture, a tile-order wave's per-tile gradient sums,
  losses and post-wave weights match a position-major computation under the same freezes
  (shared weights and memory frozen for the wave).
- Peak loaded tiles never exceeds the cap during a tile-order wave (store counter).
- Refusals: tile order without sweep; with context; with `resident_tiles` above the minimum.
- Checkpoint and resume at a wave end reproduce an uninterrupted run.

### 13.8 Pilots
All FP32, seed 7, same binary, 2 h wall, `eval_every` 16384, 600 s evaluation budget.
- T0: stage A sweep (already run, 3.495) is the reference.
- T1: tile order, N 32, K 1. Question: same learning per position as T0 at the strict memory rule,
  and what speed.
- T2: tile order, N 128, K 8. Question: does more supervision per second lower bits per byte at
  equal training seconds.
- T3: `wide256` on the better of T1/T2.
MXFP4 twin of the best arm follows on the same binary.

### 13.9 Review verdict (2026-11-29) and design v2 — v2 overrides 13.1–13.8 where they differ
Critic verdict: REJECT as written; the reorder is sound, five points had to change. Verified
findings and the decisions taken:

- **C1 memory.** A record is eligible only when `shared - record.shared_revision <= lag`
  (`connected_retrieval.rs:155-157`), records are stamped `shared_revision: state.anchors`
  (`connected_step.rs:290`), published in `observe` (`:300`) from backward-pass corrections, and
  the pilot's `memory_lag` is 1 (`connected_config.rs:149`). Position i therefore reads what
  position i-1 learned; tile order cannot give that. **Decision:** under tile order all N
  positions read with the wave-start revision, and records are published in pass 5. Admission
  requires `memory_lag >= anchor_batch` so the previous wave's records are eligible. This is a
  change in what memory carries (previous wave, not previous position), not a reordering. The run
  log must show `reach` records per read above zero; a pilot with zero is a failed pilot.
- **C2 backward.** `gather` checks all 19 versions (`connected_anchor.rs:163-166`) and fails once
  one tile is stepped. Pass 4 uses a new per-frame backward keeping only
  `tile.version == frame.version` (`:179-182`). This is a new contract, documented as such.
- **H1 shared weights.** With K=1 today's wave steps shared weights after every position
  (`connected_wave.rs:290-291`). Deferring all N to wave end is a semantic change for T1.
- **H2 curriculum rate.** The tile step is Adam, so weighting gradients by the scale is not rate
  scaling, and the GPU reduction applies a fixed `1/b` (`gpu_live.rs:274-288`). **Decision:** the
  tile step's rate is multiplied by the wave's mean scale; each position's deferred shared step
  uses its own scale (`connected_landmark::scaled`, `connected_landmark.rs:72-86`).
- **H3 memory rule.** Loaded tiles are bounded by `workers` + `write_behind_tiles` + 4 GPU slots
  (`connected_store_cache.rs:44`, `connected_store_paging.rs:102`, `gpu_queue.rs:19`), not by
  one. Tile order requires `resident_tiles == workers` and logs the store's `peak_resident`;
  pilots set `write_behind_tiles: 0`.
- **M1** the tile step's anchor is `start + N - 1`, as today's boundary. **M2** restart
  observations move to pass 5; the implementer confirms they are order-independent sums or
  refuses `restart` under tile order. **M3** admission computes the activation estimate from the
  window and `log_spans` (about 19 MB at N=32, 75 MB at N=128 with `log_spans`; over the bound
  without it at N=128).
- **M4 larger tiles.** `Geometry::candidate()` is used in 21 files; the GPU kernels take sizes as
  parameters. `wide256` is a geometry and checkpoint-format slice, not a GPU slice.
- **L1 where the time goes.** In this pilot the GPU does only the FFN backward reduction: the
  forward is on the host inside a wave (`gpu_live.rs:143-145`) and GPU attention is skipped under
  `rope` (`gpu_attention.rs:19-21`). `flush_wave_tile` already runs inside the tile step
  (`connected_lane_apply.rs:122`), so pass 4 drains each tile without kernel changes. Speed gains
  from tile order are therefore host-side until the forward is batched on the GPU.
- **Identity test (replaces 13.7 first bullet).** Fixture geometry, no GPU, `window_curriculum`
  off, memory off (`history: false`), `tail_queries = anchor_batch = 8` so shared steps are
  deferred in both paths: tile order equals the existing `wave()` bitwise in losses, per-tile mean
  gradients, post-wave tile bytes and revisions, shared weights and counters. Second test at
  candidate geometry with the GPU queue: 19 flushes per wave.

## 14. Trace memory: per-tile matrices with graded retention (owner direction 2026-11-29)

### 14.0 Owner's statement
"Several matrices each with some level of historical retention from previous anchors, both the
training bytes as well as an artifact of what was applied to the previous anchor; it should carry
across bytes and be dynamic enough to retain a representation of a record for every anchor passed."

### 14.1 What exists and why it is not this
Shared memory is a list of at most `memory_capacity` (32) `Record`s (`connected_signal.rs:24`:
input, output, history, correction, tile, revisions, epoch), read by similarity, eligible only
within `memory_lag` shared revisions and 64 epochs. Measured: a one-position cache (lag 1, about
3.6 records per read); under tile order every position of a wave reads the same 32 records. It
retains nothing of older anchors and is global, not owned by a tile.

### 14.2 Design (`connected.memory_kind: "trace"`)
Each tile owns two families of K square matrices (width x width), stored and paged with the tile:
- **content traces** C_k: what the tile saw mapped to what it produced;
- **credit traces** A_k: what the tile saw mapped to the correction that was applied.

Write, once per visit of an anchor to the tile, with key = unit-normalised tile input:
`C_k <- r_k C_k + (1 - r_k) output (x) key`, `A_k <- r_k A_k + (1 - r_k) correction (x) key`.
Retention r_k is set by half-lives spaced geometrically (default K = 4: 8, 128, 2048, 32768
anchors), the same log spacing as `log_spans` uses over bytes. The slowest trace keeps a decaying
superposition of every anchor the tile has seen.

Read: `history = sum_k (c_k C_k + a_k A_k) q`, q = unit-normalised input, with 2K learned scalar
gates per tile (start small, trained by the exact history adjoint if the backward exposes one;
otherwise fixed). The result enters the tile through the existing `history` input
(`tile.forward_cached(input, memory, history)`), so the tile interface does not change.

### 14.3 Why this fits the other rules
- **Bounded memory:** 2K matrices of width^2 floats per tile, fixed for the whole run (K = 4,
  width 128: 0.5 MiB per tile, 10 MiB for 19 tiles), loaded only with their tile.
- **Tile order:** a write is a sum of outer products, so a wave's N writes for a tile are applied
  in pass 4 while that tile is loaded, each weighted r_k^(N-1-i); no eligibility rule, no
  position-to-position read dependency inside a wave.
- **Honest limit:** a width x width matrix holds on the order of `width` distinct associations
  cleanly; older ones remain as interference-prone superposition, not exact records.

### 14.4 Open points for review
Whether the backward exposes a history adjoint for the gates; RMS bound on traces (cap like
`master_rms_cap`); behaviour at evaluation and completion (content traces can keep updating
without a target, credit traces cannot); checkpoint format; whether traces replace the record
list or coexist; MXFP4 treatment (traces stay FP32 unless measured otherwise).

### 14.5 Pilot
On the tile-order binary, FP32, seed 7, N = 32: record memory (T1) against trace memory, equal
anchors and equal training seconds, plus `history: false` as the no-memory floor so the value of
either memory is measured at all.

### 14.6 Review verdict (2026-11-29) and design v2 — v2 overrides 14.2–14.5 where they differ
Critic verdict: ACCEPT WITH CHANGES. Verified facts the design must respect:
- Today's `history` is a similarity-weighted mean of other visits' **corrections**, unit-clipped
  (`connected_retrieval.rs:109-112,132`); the tile refuses `||history||^2 > 1.000002`
  (`tile.rs:283-284`). It feeds the pulse heads (`pulse.rs:33-36`), the router features
  (`routing.rs:20`) and the FFN slice-mask hash (`ffn.rs:74,121`, only when `slice_mode != Full`).
- The `Record` built in `observe` also feeds `predictor.fit`, the Lambert gain and restart
  (`connected_step.rs:283-299`, `connected_predictor.rs:154-184`).
- A history adjoint exists on the pulse path and is discarded (`pulse.rs:90-92`).
- Evaluation runs on the live store and fails if tile metadata changes (`connected_eval.rs:81-110`).

Decisions:
1. **Update rule: delta rule, not a plain Hebbian sum.** `T <- T + b_k (v - T q) q^T` with q the
   centred, unit-normalised tile input and v the centred value (Schlag et al. 2021, "Linear
   Transformers Are Secretly Fast Weight Programmers"). It writes only what the trace does not
   already predict, so it stores more and interferes less in the same fixed memory. Rates b_k are
   set from the half-lives (8, 128, 2048, 32768 anchors).
2. **Centring.** Each trace keeps running means of its keys and values and writes centred
   quantities; without this the slow traces converge to a constant bias.
3. **Read.** `history = unit_clip(sum_k g_k T_k q)`, gates start at 0.1, each trace RMS-capped.
   This keeps the tile's unit bound.
4. **Families.** Content traces (input -> output direction) at all four rates; credit traces
   (input -> correction) at the two fast rates only, since a correction map goes stale as the
   tile's weights move.
5. **Gates** are trained from the pulse-path history adjoint (keep the `[d..2d]` tail in
   `pulse.rs` and return it from `backward_with_cache`); router and slice hash receive no credit,
   and the docs say so.
6. **Records stay.** `observe` still builds the Record and feeds predictor, gain and restart;
   only the tile's `history` input changes source. Lanes are refused under `trace`.
7. **Slice hash.** Trace pilots require `slice_mode: full` so the history does not also decide
   which FFN channels are active (the windowed-slice pilots are not directly comparable; the
   record-memory arm is rerun at `full` as the reference).
8. **Evaluation and completion never write traces to the store.** They work on a copy-on-read
   overlay held by the replay and dropped at the end; content traces update after each scored
   byte, credit traces only from post-score corrections (today's policy). Test: tile hashes
   unchanged by an evaluation.
9. **Storage.** Traces are FP32, in the tile bundle under a new format magic, covered by the tile
   hash, refused on mismatch, exempt from MXFP4. 0.5 MiB per tile at K = 4 (6 traces: 0.4 MiB).
10. **Writes** happen in pass 4 inside the tile's step lease, after the step, each position
    applied in cursor order.
11. **Honest limit, stated to the owner:** fixed memory cannot hold a separate record for every
    anchor. Every anchor contributes to the traces, and what survives is a blended representation
    weighted toward what was surprising; a per-tile reservoir sample of whole records
    (Vitter's Algorithm R) is the alternative if exact records for a uniform sample of all
    anchors are wanted instead.

Pilots (tile order, FP32, seed 7, N = 32, `slice_mode: full`, equal anchors): M0 `history: false`
(floor); M1 record memory; M2 content traces only; M3 content + credit traces. Log `||sum T q||`
before the clip and gate values.

### 14.7 Chained traces and compression as the chain step (owner direction 2026-11-29)
Owner's idea: carry forward the Merkle-Damgard / Davies-Meyer shape
(`H_i = E_{M_i}(H_{i-1}) xor H_{i-1}`: fixed-size state, one block absorbed per step, old state
fed forward), and when the traces are quantized let compression take the place of the hash.

**Chain 1, across anchors (built in 14.6).** The delta rule is already this fold:
`T_i = T_{i-1} + b (v_i - T_{i-1} q_i) q_i^T`.

**Chain 2, across retention levels (cascade).** Instead of every level reading the raw record,
level k+1 absorbs level k: every `stride_k` anchors (stride = the level's half-life ratio, 16),
level k+1 takes one delta-rule step toward what level k currently holds, on the keys level k has
seen since the last merge (their running mean and top directions, or simply
`T_{k+1} <- T_{k+1} + b (T_k - T_{k+1})` as the first version). Every anchor then passes through
every level in turn, fast to slow, as in a log-structured merge. Slow levels are written rarely
and with large consolidated steps.

**Chain 3, compression as the step (for the MXFP4 twin).** The stored trace is 4-bit: rotate
(Walsh-Hadamard), quantize in blocks of 32 with a shared scale (`quantize_block32`), store.
The chain step becomes `T_i = Q(T_{i-1} + delta_i + e_{i-1})`,
`e_i = (T_{i-1} + delta_i + e_{i-1}) - T_i`: the quantizer is the lossy compression function and
the carried residual e is the Davies-Meyer feed-forward. Two facts make this workable:
- A step of size 1/32768 never crosses a 4-bit quantization step, so slow levels cannot be
  updated per anchor in 4 bits. The cascade (chain 2) fixes that: slow levels receive rare, large
  merges that survive rounding. Fast levels use unbiased stochastic rounding
  (`stochastic_round_e2m1`) or keep e in FP32 for the one or two fastest levels only.
- Size: 6 traces of 128 x 128 at 4 bits is about 49 KiB per tile (0.4 MiB in FP32), so the same
  budget holds eight times as many traces or wider keys.

**Addressing by code, not by hash.** The quantized code of the rotated key is itself a
similarity-preserving code. If a slotted store is added (exact records for a sample of anchors),
its slot address is the leading bits of that code; no separate hash function is needed.

Order of work: 14.6 traces in FP32 (in progress) -> cascade as an option on the same binary,
measured against independent levels -> 4-bit chained traces with the MXFP4 twin.

## 15. Rotations between tiles and branching experts (owner direction 2026-11-29)

### 15.0 Owner's statement
Treat cross-anchor training steps as rotations. Each tile is a subset of the weights of its own
larger model (grow a tile far enough and it is a standard transformer); the mesh uses
mixture-of-experts thinking to branch across them. Source: "Plato's Key" (Hazy Research,
2026-11-25; notes in `hexweave/.omc/research/platos-key-hybrid-20261127.md`).

### 15.1 What the source measured, and what is extrapolation here
Measured there: between separately trained large LLMs, an orthogonal rotation plus one global
scale, fit in closed form (orthogonal Procrustes) on under 5,000 paired facts, lets one model use
the other's hidden state; rotation retained a median 73% of self-swap accuracy (range 60-93%).
Not measured anywhere: the same property between width-128 tiles of one small model. Everything
below is a hypothesis to test.

### 15.2 Three uses of rotation
1. **Tile-to-tile handoff.** If tiles are slices of different larger models, each has its own
   coordinate frame and the handoff along the path is a change of frame. Per path edge A -> B keep
   a width x width orthogonal R_AB, fit in closed form, no gradient:
   `R_AB = polar(sum target (x) source)`, source = A's output, target = the input B would have
   preferred = B's input minus a step along B's exact input adjoint (already computed in pass 4).
   The sum is a running cross-covariance, which is the same object as a section-14 trace.
2. **Trace read as a rotation.** `history = polar(T_k) q`. A rotation of a unit vector is a unit
   vector, so the tile's unit bound holds without clipping, and a chain of rotations neither
   decays nor blows up across anchors (the orthogonal-recurrence result, Arjovsky et al. 2016).
3. **Chain step as a rotation.** With 14.7: the carried state is updated by a rotation chosen by
   the incoming record, then compressed. Norm is conserved, so information is mixed, not lost,
   until compression.
Polar factor by Newton-Schulz iteration on a 128 x 128 matrix (no SVD dependency), refreshed once
per wave for the loaded tile.

### 15.3 Branching (experts)
The learned router concentrated half of all visits on two tiles; the sweep fixed coverage by
removing choice. Branching returns choice without that collapse:
- **Trunk and wedges.** Every position walks the inner 7 tiles (rings 0-1), then one of the six
  outer wedges (2 tiles each). 9 visits per position instead of 19.
- **Address by code, not a learned gate.** The wedge is chosen by the leading bits of the
  compressed code of the trunk output (14.7), balanced by construction (rotate the code's
  projection so wedges receive equal traffic, re-estimated per wave). Similar contexts reach the
  same wedge, so wedges specialise.
- **Rotation at the branch.** Each wedge has an entry rotation (15.2.1), so wedges need not be
  co-adapted with the trunk through gradients; the closed-form fit restores alignment. This is
  what would allow wedges to be trained in separate waves, or grown separately.
- **Tile order still applies:** within a wave, positions are grouped by wedge; trunk tiles see
  all N positions, each wedge tile sees its share.

### 15.4 Tests of the hypothesis, cheapest first
R0. Offline, on an existing checkpoint, no training: for each path edge fit R_AB by Procrustes on
    saved (output, next input) pairs from a few thousand positions and report how much of the
    variance a rotation plus scale explains against an unconstrained linear map. If rotations
    explain little between tiles of this model, record it as a failed experiment under 16.5.
R1. Trace read as rotation (15.2.2) against the clipped read, on the section-14 binary.
R2. Trunk-and-wedge branching with code addressing against the full sweep, equal training
    seconds and equal anchors.

## 16. Research queue (owner direction 2026-11-29: run this as an autonomous research loop)
Owner's thesis: the recipe is close and is missing one to three critical components, all about
capturing backpropagation's thoroughness by folding it, through the geometry, into local-first
training. The loop: one written question per run, a reference on the same binary, read at equal
anchors and equal training seconds, record here, pick the next item. No check-ins needed between
items; decisions that change the charter (goal, memory rule, data) still go to the owner.

### 16.1 Results so far (FP32, seed 7, held-out bits per byte, full 4,096-byte evaluations)
| Run | What | 16,384 | 32,768 | end |
|---|---|---|---|---|
| s0 control | learned routes, 4 visits | 4.472 | – | stopped |
| s1 sweep | all 19 tiles, all loaded | 4.039 | 3.879 | 3.488 at 106,496 |
| s2 tail K=8 | control + 8 queries per window | 4.473 | – | stopped |
| T1 tile order N=32 | strict memory rule, rate scaling on | 4.450 | pending | running |
T1 training loss lags the sweep from 8k to 16k anchors and closes most of the gap by 32k
(3.32 against 3.24). Suspect: curriculum rate scaling (13.9 H2). Not isolated.

### 16.2 Queue, in order
1. **T1, T2** (running / queued): tile order at N = 32 and N = 128 x K = 8.
2. **T1s**: T1 with the curriculum rate scaling switched off, to isolate the early lag.
3. **Memory arms** (after trace review fixes; `slice_mode: full`): M0 no history, M1 records,
   M3 traces.
4. **R0** rotation fit between path tiles on a tile-order checkpoint, offline (15.4).
5. **D1 depth through the wave** (hypothesis for the main missing component, 16.3).
6. **R1** trace read as a rotation. **R2** trunk-and-wedge branching addressed by code.
7. Cascade and 4-bit chained traces (14.7); MXFP4 twin of the best arm; `wide256`.

### 16.3 D1: the wave as a layer-wise pass over consecutive positions (hypothesis)
What backpropagation in a standard transformer has that this recipe lacks: at layer k, position t
attends to layer k-1's outputs at every earlier position, and credit flows back across positions
as well as down the layers. Here every tile attends only to the shallow window rows (embeddings,
conv, pooled spans); no tile ever sees another position's tile output, so depth exists along the
path but not across bytes. Exact credit is already taken along the path for one position
(`anchor_exact`); it is the cross-position half that is missing.

Tile order makes the fix geometric and local. A wave's N positions are consecutive bytes, and in
pass 2 tile k holds all N outputs of tile k-1. Give tile k, for position t, those outputs for
positions < t in the wave as extra attended rows (causal). In pass 4 the adjoints on those rows
are added to the upstream of the earlier positions at tile k-1, which the reverse pass reaches
next. Still one tile loaded at a time; held activations unchanged in order (N x 19 frames).
The wave becomes a 19-layer causal transformer pass over an N-byte span on top of the long
log-span window, with every position scored. Design and critique before code.

### 16.4 D1 review verdict (2026-11-29) and design v2
Critic verdict: SOUND WITH CHANGES. Verified: tiles attend only to window rows (`tile.rs:294`);
no admitted run gives a tile another position's deep state. The existing `context_rows` adds each
older position's *final* routed output, detached, into its window row (`connected_context.rs:139-151`):
one state per position, not per depth, no credit to the tiles that wrote it; its pilot stalled
0.65 bits per byte worse (CONNECTED.md:1667-1669) and it cannot run with `prefix_conv`. The
backward already returns per-row adjoints (`tile.rs:185-186`) and the reverse tile order makes
them available in time.

Design v2 (`connected.deep_rows: R`, tile order only):
1. **Rows.** Tile at path depth k >= 1, position t, attends to the window rows plus the outputs of
   tile k-1 for the R most recent earlier positions (R <= 32). Depth 0 keeps window rows only.
2. **Position encoding.** Rope distance is the row index from the newest (`attention.rs:42`), and
   under `log_spans` the newest 32 rows are single bytes (`connected_landmark.rs:95`), so a deep
   row for position t-j takes rope distance j, the same as that byte's shallow row. This is why
   R is capped at 32.
3. **Marker and gate.** Deep rows carry a learned per-tile type vector and pass through a learned
   scalar gate starting at 0 (the lesson of the `context_rows` stall); log the deep/shallow RMS
   ratio.
4. **Rolling cache.** Each tile keeps its last R outputs across waves (detached), so every
   position sees exactly R deep rows in training, evaluation and completion alike; rows from the
   same wave carry exact credit. 19 x 32 x 128 floats, about 0.3 MiB, session state cleared at
   stream start and refilled on resume.
5. **Credit.** In pass 4 the adjoint on a deep row of position s (same wave) is added to
   `adjoints[s].upstream` before depth k-1 is processed. `deep_rows_credit: false` drops those
   adjoints (the detached arm).
6. **Admission.** Refuses `context_rows`; first pilots run `history: false`; the activation
   estimate counts the extra rows.

Pilots (N = 32, seed 7, `history: false`, about 16k-32k anchors, loss logged by `t mod N`):
D0 no deep rows; Dd deep rows detached; De deep rows with credit. Dd about equal to D0 is a failed
experiment for deep states as configured (handled under 16.5, not a refutation); De better than Dd
shows cross-position credit itself is what helps. Also log
the share of attention mass on deep rows per depth.

### 16.5 How a negative result is handled (owner direction 2026-11-29)
A run that does not help is a **failed experiment**, not a refutation of the idea. For each one
record: (1) what was measured; (2) a hypothesis for why it failed; (3) what could have changed the
outcome; (4) tuning arms that test that. An idea is dropped only by the owner.

**Ledger**

| Experiment | Measured | Failure hypothesis | What could change it | Tuning arms |
|---|---|---|---|---|
| Learned routing, 4 visits (25 h runs, s0) | two tiles took half of all visits; 4.472 at 16k against the sweep's 4.039 | router and tiles train each other: early winners get more credit and more traffic; twelve tiles shared 17% | traffic made equal by construction, choice kept | R2 trunk-and-wedge with balanced code addressing; visit-balance bonus with a hard floor per tile; route temperature annealed from uniform |
| Visit balance q2 | 3.814 against controls 3.822 / 3.840 (inside the 0.018 band) | bonus too weak against the routing gradient; only 4 visits per anchor so most tiles still starved | stronger or hard constraint; more visits | balance weight x4 and x16; visits 8; balance as a constraint (round-robin entry tile) |
| Batch 128, q3 | 4.075 (+0.25), text worse, about 2x faster | one mean step per 128 anchors with the rate unchanged: 4x fewer tile steps at the same step size | rate scaled with the batch; warm-up | rate x2 and x4 at batch 128; batch grown 32 -> 128 during the run |
| Multi-query tail K = 8, s2 | 4.473 against control 4.472 at 16k | K does not add targets per wave (N counts scored positions); it only shares the window build, which was 7% of time | a setting where the window build dominates, or K used to raise targets per second | T2 (N = 128, K = 8 in tile order); K with N raised in proportion |
| `context_rows` (earlier pilot) | 0.65 bits per byte worse (CONNECTED.md:1667-1669) | final-output states added into rows at full scale with no credit to their writers; positions disturbed | gate from zero, per-depth states, credit, aligned positions | D1 arms Dd / De (16.4); `context_rows` with gate at 0 as a fourth arm if D1 helps |
| Tile order T1, early phase | 4.450 at 16k against 4.039; 3.970 against 3.879 at 32k | curriculum rate scaling shrinks early tile steps; shared weights step once per wave; memory reads lag a wave | scaling off; shared steps more often | T1s (scaling off); shared steps every 8 positions; N = 16 |
| Record memory under tile order | all positions read the same 32 records, about two positions old | capacity 32 and 64-epoch expiry bound what a wave can see | memory sized to the wave; traces | M0 / M1 / M3 (section 14); capacity and expiry raised together |
| Deep rows R = 32 on stories (F9) | off / detached / credit: 2.521 / 2.520 / 2.519 against 2.516, band 0.005; gates opened to 0.02-0.43 | the row repeats what the tile already has (R0: 98% identity) and nothing in the target needs clause-level content from it | rows that carry new information; a measure that needs it | deep rows from the last path tile; R = 128; on top of scaling-off; judged by the mirrored pair score (23.1) |

### 16.6 R0 result (2026-11-29): rotation probe on T1 at 49,152 anchors
`work/probes/r0-t1-a49152.json`; 1,024 training-stream positions, fit on 512, reported on 512.
Unskipped loss 2.4268 nats (3.50 bits).
- **Representation, next tile's output explained by the previous tile's output** (mean over 18
  path steps): identity 98.2%, rotation + scale 99.4%, unrestricted linear 99.6%. A rotation
  captures almost everything a linear map does (0.2 points short); the frames of consecutive
  tiles differ by close to a rotation. But identity already explains 98%: each tile changes the
  state very little.
- **Function, skipping one tile:** loss moves by between -0.020 and +0.020 nats (mean +0.0005
  with identity, -0.0027 with the fitted rotation). On the first five path steps a rotation skip
  costs less than an identity skip (for example step 2: +0.0197 against +0.0068); on later steps
  both are within noise and often below the unskipped loss.
- **Reading:** supports "consecutive tiles are related by a rotation". It also shows that at this
  stage no single tile matters measurably, and tiles late on the path contribute nothing
  detectable. 512 report positions make differences of 0.01 nats noise-level.
- **Follow-up measurements:** a depth curve (loss when the path stops after j tiles, j = 0..19),
  to learn how much the 19 tiles add in total, and the same probe on the stage-A sweep at 106,496
  anchors and on a 25 h checkpoint, to see whether tiles differentiate with training.
- **Hypotheses for near-identity tiles (16.5 style):** (a) too little supervision so far (49,152
  scored bytes in total); (b) post-visit RMS normalisation plus a residual path keeps each tile's
  contribution small unless its rate is higher (`local_rate` 0.0008 against shared 0.0015);
  (c) credit through 19 near-identity tiles divides one position's error thinly across them.
  Arms: `local_rate` x2 and x4; fewer tiles on the path (trunk of 7); the depth build (D1), which
  gives each tile something no other tile supplies.

### 15.5 Lambert inversion routing (owner direction 2026-11-29)
Owner's statement: smart (learned) routing is what gives non-monotonic routing; for collapses
caused by training, lean on the Lambert vortex method: invert the selected tile's weight, forcing
new selections.

**What exists.** The Lambert law today acts on learning rates only: a per-tile plasticity dial
scales the tile step (`connected_restart.rs:148`, `Law::Lambert => entry.plasticity.max(floor)`).
Routing has a separate additive balance bonus on route logits (`connected_balance.rs:224`), which
measured inside the noise band (q2). Nothing inverts a route preference.

**Design.** Each tile carries a traffic charge u = its recent share of selections divided by its
fair share (an average over waves). The router's learned preference for a tile is multiplied by
`s(u) = 2 u e^(1-u) - 1` for u >= 1 and by 1 for u < 1. `u e^(1-u)` is the curve whose inverse is
Lambert W: it peaks at fair share and falls beyond it. At fair share the learned preference is
honoured in full; as a tile becomes overused the factor passes through zero and turns negative,
so the more the router wants that tile the less likely it is chosen, and traffic is forced onto
new tiles. As the charge decays the preference returns. The response is non-monotonic in the
router's own logit, which an additive bonus cannot be. Lambert W gives the dwell in closed form:
the charge at which the factor crosses a chosen level, hence how long a tile can hold traffic.

**Fit with tile order.** A wave's positions are consecutive bytes, so the route is chosen once
per wave from the wave's mean entry state: a walk of V tiles on the hex mesh from the centre. All
positions of the wave take that walk, so the wave stays tile-major with V tile loads, and V < 19
makes each position cheaper than the sweep (V = 7: about 2.7 times fewer tile visits).
Inversion makes successive waves circulate over the mesh; coverage is logged per tile.

**Why now.** R0 (16.6) shows every tile near identity and the late path tiles contributing
nothing detectable under the fixed 19-tile sweep. Shorter, chosen walks give tiles distinct work.

**Arms** (tile order, FP32, seed 7, N = 32, equal training seconds and equal anchors):
L0 sweep (reference); L1 learned walk V = 7 without inversion (expected to collapse; measures the
collapse on this binary); L2 learned walk V = 7 with Lambert inversion; L3 as L2 with V = 4.
Log per-tile traffic share, the inversion factor, and how often inversion changed the choice.
This is the routing rule for the branching item R2; code addressing remains an alternative arm.

**R0 on the stage-A sweep at 106,496 anchors** (`work/probes/r0-sweep-a106496.json`, same
protocol): unskipped loss 1.9577 nats. Identity 97.9%, rotation + scale 99.2%, linear 99.3%.
Skipping one tile: identity +0.0092 nats on average, fitted rotation +0.0113; 14 of 17 identity
skips now cost something (largest +0.026) where at 49k on T1 they were split around zero. With
about twice the training, single tiles matter slightly more but each is still within 0.03 nats,
and the fitted rotation no longer beats a plain skip. T1 held-out at 65,536: 3.747 (sweep 3.698).

### 15.6 Lambert inversion routing: review verdict (2026-11-29) and design v2
Critic verdict: ACCEPT WITH CHANGES. Verified constraints:
- Tile order knows only the sweep path: admission (`connected_tile_wave_admit.rs:49-51`), forward
  (`connected_tile_wave_forward.rs:101`), backward (`connected_tile_wave.rs:131-132`), evaluation
  (`connected_eval_tile.rs:49,100`); route training is off under sweep (`connected_lane_apply.rs:219`).
- A walk may return to a visited tile (`execution.rs:60-66`), which breaks "a tile is stepped once
  per wave".
- Route probabilities are a softmax over neighbour moves plus halt (`routing.rs:21-25`,
  `geometry.rs:107`); multiplying a raw logit has no fixed meaning.
- The router reads a tile's output and history, one decision per step (`routing.rs:19-21`).
- Evaluation takes the raw argmax (`connected_route.rs:129-134`).
- The policy gradient uses the unadjusted probabilities (`routing.rs:79-87`).
- Plasticity is `W(e d / bar)` of gradient drift (`connected_plasticity.rs:12-23`): how fast a
  tile's gradient is changing, not how much traffic it gets.

Design v2 (`route_training: "walk"`, `walk_visits: V`, `route_inversion: true`, tile order):
1. **Wave route.** Built step by step in pass 2: run tile k for all N positions, then choose the
   next move from the mean of their outputs and histories. Passes 4, evaluation and completion
   iterate over that route.
2. **No revisits.** Visited tiles are masked at each decision; if no neighbour is free the walk
   ends.
3. **Inversion, well defined.** Per decision, centre the logits over legal moves. For the move to
   tile `next` with centred logit l: use `l * s(u_next)` if l > 0, else l (a tile the router
   dislikes is not flipped into a favourite). `s(u) = 2 u e^(1-u) - kappa` for u >= 1, 1 below;
   kappa = 1 puts the zero crossing at u about 2.68, kappa = 1.5 earlier.
4. **Charges.** Per tile, share of walks over an averaging horizon tau waves divided by fair
   share (V-1)/18; the centre tile is exempt; stored in state and checkpointed.
5. **Gradient on the executed distribution**, so inversion is not hidden from the router; the
   raw-argmax tile share is logged as the collapse indicator inversion cannot mask.
6. **Evaluation and completion** use the inversion with charges frozen at the checkpoint; charges
   never update there. Evaluation is deterministic.
7. **Traffic charge and plasticity stay separate quantities.** One later arm scales the dwell by
   plasticity.
Tests: no repeated tile and length V; inversion invariant to adding a constant to all logits;
s = 1 for u <= 1 and sign change at the crossing; evaluation deterministic across two runs; each
route tile stepped once; with inversion off the gradient equals the existing policy gradient.

Pre-registered failure hypothesis: inversion stops the traffic collapse, but with near-identity
tiles (16.6) the router has little real advantage signal, so walks circulate close to at random
and each tile is trained on about a third of waves. Tuning arms: tau 32 / 128; kappa 1 / 1.5;
V = 10; importance-corrected gradient; uniform temperature annealed into inversion; tile rate x2
for less-visited tiles. Logged per tile: steps, waves since last visit, mean update size.

### 15.7 Rotation as the anti-collapse step, alone or with inversion (owner direction 2026-11-29)
Owner's statement: the mechanism need not be inversion; it could be a rotation step that turns
the routing, or both, evened across the grouping strategy.

**The geometric fact.** The hex mesh has a six-fold rotation about the centre tile that maps
tiles to tiles and neighbours to neighbours (a mesh automorphism `rot`): the centre is fixed, each
ring is carried onto itself, and the six wedge groups are permuted cyclically. Any legal walk
mapped through `rot^k` is a legal walk.

**Rotation step.** The router chooses its walk as it does today, in its own frame. The executed
walk is that walk mapped through `rot^k`, with the turn k (0..5) chosen from the wedge charges:
keep k while the wedge receiving the traffic is at or below fair share, advance k by one when its
charge passes the Lambert dwell level. Traffic then swirls around the centre, one wedge after
another, without changing what the router prefers.

**Why rotation is different from inversion.**
- It is a bijection on moves. The executed distribution is the learned one, relabelled, so the
  policy gradient is exact after mapping the taken move back through `rot^-k`; inversion needs an
  executed-distribution gradient (15.6 item 5).
- It keeps the shape of the router's preference; inversion reverses it for the overused tile.
- It works between groups (which wedge), where inversion works on single tiles.
- It makes the six wedges play the same role in turn. Their weights differ, so the same role is
  met in six frames; the closed-form entry rotations of 15.2.1 are what align those frames.

**Both, evened across the grouping.** Rotation evens traffic across the six wedge groups;
inversion evens it among the tiles inside a group and on the trunk ring. Two charges are kept:
one per wedge (fair share 1/6) driving the turn, one per tile driving inversion.

**Arms added to 15.5 / 15.6** (same protocol): L4 learned walk with the rotation step only;
L5 rotation across wedges plus inversion within. L1 (neither) and L2 (inversion only) stay.
Logged: turn k per wave, traffic share per wedge and per tile, raw first-choice share.
Pre-registered failure hypothesis for L4: rotation equalises wedges but the router's walk in its
own frame still collapses onto one shape, so within a wedge the same two tiles take the traffic;
that is the case L5 exists for.

## 17. Execution and test plan (2026-11-29)
One place for what is built, how it is checked, and how it is measured. Sections 13-16 hold the
designs; this section is the order of work.

### 17.1 Measurement protocol (applies to every arm)
- FP32, seed 7, tile order, N = 32 unless the arm changes it; one variable per arm against a named
  reference on the same binary (the reference is rerun when the binary's behaviour for it changes).
- **Screening arm:** anchor-bound at 49,152 positions (about 50 minutes), evaluations at 16,384,
  32,768 and 49,152, each over the full 4,096 held-out bytes (`partial: false` required).
- **Confirmation arm:** the best screening arm of a family, 2.5 h wall, plus a second seed.
- Read at equal anchors first, then equal training seconds. A difference inside the noise band is
  "no difference". The noise band for tile order at 49,152 is measured by T1n (seed 8 against
  T1); until then the older 0.018 band is a placeholder.
- Every run logs: full-evaluation flag, anchors per second, peak loaded tiles, saved-activation
  bytes, memory reach, and the signals listed for the arm in 17.3.
- A sampled-text check (real-word rate, repeats) on the final checkpoint of each confirmation arm.
- A negative result is entered in the 16.5 ledger with hypothesis and tuning arms.

### 17.2 Build slices, in order (one author at a time in the wave code)
Each slice: design in this file -> independent critique -> build -> independent code review ->
fixes -> one test sweep on both builds (`cargo test --release`, and with `--features tiles19`)
-> binary built only when green -> arms queued. The shared binary is not replaced while red.

| # | Slice | Design | State | Tests that must pass |
|---|---|---|---|---|
| 1 | Tile-order wave and tile-major evaluation | 13.9 | built, reviewed, in use | bitwise identity with the position-order wave; peak loaded tiles within cap; exact resume; 19 GPU flushes per wave; evaluation equals position order with bounded checkouts |
| 2 | Trace memory | 14.6 | built, reviewed, fixes applied; fix round not yet re-reviewed | delta-rule recall and idempotent rewrite; unit bound and RMS cap; evaluation leaves stored traces unchanged; exact resume; records checkpoints still load; admission |
| 3 | Rotation probe (R0) | 15.4 | built, used; depth curve being added | Procrustes recovers a known rotation; probe leaves the store unchanged; depth curve's last entry equals the loss |
| 4 | Deep rows (D1) | 16.4 | being built | off-equivalence bitwise; finite-difference gradient check through the deep-row path, and zero when credit is off; shallow-row positions unchanged; training, evaluation and completion see the same rows; resume; admission |
| 5 | Learned walk, inversion, rotation step | 15.6, 15.7 | built on exp/routing (CONNECTED.md §Walk routes), awaiting review | no repeated tile, length V; inversion invariant to a logit shift; factor 1 below fair share and sign change at the crossing; turned walk is legal and the gradient maps back exactly; evaluation deterministic; each route tile stepped once |
| 6 | Trace read as rotation (R1), cascade, 4-bit chained traces | 15.2, 14.7 | designed | rotation read keeps unit norm without clipping; cascade equals independent levels when the merge rate is zero; error-feedback quantiser conserves the sum of state and carried error |
| 7 | `wide256` geometry | 13.6, 13.9 M4 | scoped | checkpoint format refuses a width mismatch; GPU path engages at the new width |
| 8 | Batched GPU forward for tile order | 13.9 L1 | not designed | match with the host forward to a stated tolerance; written against the CUDA documentation |

Outstanding review debt: slice 2's fix round and slice 3 have had no independent review; they are
reviewed together with slice 4.

### 17.3 Arms, in queue order
| Arm | Question | Reference | Signals to read first |
|---|---|---|---|
| T1 (running) | does tile order match the sweep under the strict memory rule | s1 sweep | gap by evaluation so far: 0.41, 0.09, 0.05, 0.05, 0.05 |
| T2 | does N = 128, K = 8 help at equal training seconds | T1 | anchors per second; if worse, first tuning arm is the rate (16.5) |
| T1n | seed noise for tile order | T1 | absolute difference at 16k / 32k / 49k |
| T1s | is the early lag the curriculum rate scaling | T1 | held-out at 16,384 |
| M0, M1, M3 | does any memory help; do traces beat records | each other (`slice_mode: full`) | history strength, gate values, trace size |
| D0, Dd, De | do deep rows help; does cross-position credit add to them | D0 (`history: false`) | gate value, attention share on deep rows, loss by position in wave |
| L1, L2, L4, L5 | does a learned walk with inversion, rotation or both hold traffic even and learn | sweep on that binary | traffic share per tile and wedge, raw first-choice share, turn k |
| R1 | trace read as rotation against clipped read | M3 | history norm, clip rate |
| Depth curve | how much the 19 tiles add in total | none | loss after 0..19 tiles, on T1 and sweep checkpoints |

After each family: a confirmation arm for its best member, then the MXFP4 twin of the best overall.

### 17.4 Stop and escalate rules
- A launch failure is retried three times, then the queue halts and writes `FAILED`.
- An arm whose training loss is not finite, or whose evaluation is partial, is stopped and logged.
- Compiles run only with at least 6 GiB free; pilots keep running during builds.
- To the owner: changes to goal, memory rule, data, installs, commits, and dropping any idea.

### 17.5 Worktree-driven experiments (owner permission 2026-11-29)
The baseline is committed as `ea05869` on branch `honey/tile-order-20261129` (local only, not
pushed). Experiments that change code run in their own git worktree so several can be written at
once without sharing a working tree.

- **Create:** `python -B scripts/honey_exp.py new <name>` makes `../hexweave-gpu-wt/<name>` on
  branch `exp/<name>`. Agents may commit on their own `exp/` branch; nothing is pushed.
- **Build:** `python -B scripts/honey_exp.py build <name> [--test]` takes `work/build.lock` (one
  build at a time across worktrees), waits for 6 GiB free, runs both test suites when `--test`
  is given, builds, and copies the binary to `work/bins/<name>-<sha>.exe` with a receipt (commit,
  dirty flag, tested flag). `build main` does the same for the main checkout.
- **Run:** runs always execute from the main checkout, where the corpora and run directories are.
  A queue arm may name its binary: `{"name": "<run>", "binary": "work/bins/<name>-<sha>.exe"}`.
  The owner pins that file (`HEXWEAVE_BINARY`, `scripts/core_owner.py` `source_binary`) and
  records its hash in the run's start receipt. Arms without a binary use the main release build.
- **Compare:** `python -B scripts/honey_exp.py board [--anchors ...] [--since <text>]` prints one
  row per run: state, anchors, speed, binary hash, held-out score at the chosen anchors, with a
  star on evaluations that were cut short.
- **Merge:** an experiment whose arms pass review and beat its reference is merged into the
  baseline branch after the single test sweep on the merged tree; one that fails stays on its
  branch with its ledger entry (16.5), so it can be resumed.
- **Rules that do not change:** pilots keep running during builds; a red binary is never placed
  where the queue can pick it up; four CPU threads per run; the residency cap; nothing is pushed
  or published without the owner.

Open worktrees: `routing` (slice 5: learned walk, inversion, rotation step) and `gpu-forward`
(slice 8: design first).

### 17.6 Gaps closed on 2026-11-29, and those still open
Closed:
- Single plan (this section), failure ledger (16.5), results board (`honey_exp.py board`).
- Queue retries launch failures and halts (`scripts/honey_queue.py`, live copy in
  `work/pilot-queue/queue.py`); per-arm binaries.
- Seed-noise arm for tile order (T1n); screening arms shortened to 49,152 anchors.
- Uncommitted tree: committed; worktrees available.
- Review debt: trace fix round and rotation probe reviewed (approved).
- Depth curve measured (16.7).
Open, each with its next action:
- Deep rows: mass gate that is exactly off at zero, and warm evaluation cache (fix in progress;
  D arms wait for it).
- Rotation probe skip losses are a lower bound (fix or label, with the deep-row fixes).
- Slice 8 design (in progress in `gpu-forward`).
- MXFP4 twin: after the first confirmed FP32 winner among D, L and M families.
- Sampled-text check: scripted (`scratchpad wordrate`), to be moved into `scripts/` and run on each
  confirmation arm.
- Monitor (`honey-monitor`) not scheduled; the board command covers its run summary for now.
- The machine: 39 days of uptime and heavy commit charge; a reboot between queue batches remains
  the most effective memory fix and needs the owner.

### 16.7 Depth curve (2026-11-29): the tiles do nearly all the work, cumulatively
`work/probes/depth-t1-a000000081920.json`, `work/probes/depth-sweep-a106496.json`; readout loss
in nats when the path stops after j tiles (1,024 training-stream positions, reported on 512).

| Tiles | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|
| T1 at 81,920 | 6.14 | 5.77 | 5.16 | 4.46 | 3.87 | 3.29 | 3.07 | 2.93 | 2.86 | 2.81 |
| Sweep at 106,496 | 6.19 | 5.75 | 4.96 | 4.04 | 3.29 | 2.68 | 2.34 | 2.18 | 2.05 | 1.96 |

With no tiles the readout is worse than uniform (5.55 nats); every tile lowers the loss, steeply
through the first ten or eleven and more slowly after. This corrects the reading in 16.6: no
single tile matters much when removed alone because the others compensate, but together the
tiles carry almost the whole prediction. The stack behaves as iterative refinement. The late
tiles add less on T1 (0.26 nats over the last seven) than on the longer-trained sweep (0.38),
so their share grows with training. Caveats: the readout was trained only on the final state, so
early-depth losses overstate; skip losses in 16.6 are lower bounds (the probe reused the
unskipped memory reads).

## 18. The bench line and the language rubric (owner direction 2026-11-29)

### 18.1 The bench line
Every experiment is trained to the same anchor count, **98,304 scored positions** (the bench
line), for however long that takes, and is judged there. Evaluations and checkpoints fall every
16,384 anchors, so every arm also yields the same six-point curve. Wall-clock caps are set high
enough not to bind (6 h); training time to the line is a reported result, not a limit.
98,304 was chosen because the stage-A sweep and T1 already have checkpoints there and it is a
multiple of every wave size in use (32, 128, 256, 512). The line is raised (to 196,608, then
393,216) once the best arm's language score stops separating arms at the current line; arms on
the old line are not compared with arms on the new one.
This replaces the 49,152-anchor screening arms of 17.1.

### 18.2 The rubric (`scripts/honey_rubric.py`)
Judged on the bench-line checkpoint, with the run's own pinned binary.
**Sampling:** two fixed prompts (a story opening, an encyclopedia passage), five seeds each, 200
generated bytes, top-p 0.9, temperature 0.8.
**Measures** (each placed on a scale where 0 is byte-bigram text and 100 is real training text;
both references are computed by the same code, fitted on the first 10 MB of the training text
and, for the ceiling, sampled from the part after 11 MB):

| Measure | What it asks | Floor (bigram) | Ceiling (real) |
|---|---|---|---|
| real words | share of words that occur in the training text | 39% | 96% |
| long real words | the same for words of four or more letters | 5% | 94% |
| word pairs | share of adjacent word pairs that occur in the training text | 3% | 67% |
| no repeats | freedom from runs of three identical characters | 0.94 | 1.00 |
| register | story prompts continued without encyclopedia markup or digits | 15% | 100% |

**Language score** = the mean of the five placed measures (0-100).
**Reported beside it, never folded in:** held-out bits per byte at the line (full 4,096-byte
evaluation), training minutes to the line, anchors per second, peak loaded tiles.
Only the public training text is read; the held-out file is touched only by the trainer.

### 18.3 Judging an arm
- **Better language** means a higher language score at the line by more than the seed band
  (measured by T1 against T1n), with bits per byte not worse by more than its own band.
- **Anchor time** is the second axis: training minutes to the line. Two arms with the same
  language are ranked by time; an arm that is slower but better is kept and the speed work
  (section 19) is applied to it.
- Results are reported as a table of (language, bits per byte, minutes) per arm
  (`honey_rubric.py table`), so a strategy that only improves bits per byte through markup, or
  only goes faster, is visible as such.
- The rubric is blunt at this stage on purpose: all five measures are far from the ceiling.
  When long real words pass about 60 on the scale, add measures that separate better text
  (sentence boundaries, agreement over longer spans).

### 18.4 Failure reports feed the next worktree
Every failed experiment already gets a ledger row (16.5): measured, hypothesis, what could change
it, tuning arms. From now on each row also carries an id (F1, F2, ...) and each new worktree
starts from an `EXPERIMENT.md` written by `honey_exp.py new`, which must name:
the question; the reference arm; the ledger rows it responds to; what it changes that those
rows said could change the outcome; its arms; its own pre-registered failure hypothesis and
tuning arms. A worktree with no ledger row to cite is a new idea and says so. When an
experiment ends, its row (pass or fail) is written before its worktree is merged or parked.

Ledger ids for the rows in 16.5, in order: F1 learned routing collapse; F2 visit balance;
F3 batch 128; F4 multi-query K = 8; F5 `context_rows`; F6 tile order early lag; F7 record
memory under tile order. Open worktrees: `routing` responds to F1 and F2; `gpu-forward`
responds to no failure (speed).

## 19. Speed: where the time goes and the staged plan (design 2026-11-29)
From a read-only design pass over the code (architect, `exp/gpu-forward` at ea05869). Operation
counts are estimates until the finer clock (H0) confirms them.

**Findings.**
- The host forward that waves fall back to is named `host_avx2_fma_fastpath`
  (`gpu_live.rs:143-145`) but runs `Tile::project` -> `rows_product`, a plain iterator sum
  (`weights.rs:24-32`, `:100-115`): one serial chain of dependent adds per row. The AVX2 `dot_fma`
  (`connected_simd.rs:151-216`) is used only by the benchmark path.
- Every backward visit allocates a full tile-sized gradient object (about 282k floats,
  `tile_gradients.rs:22-28`), scans it twice in `validate` (`tile_reverse.rs:23-25`, `:82-84`) and
  then adds it to the accumulator, to do what one accumulation into a per-tile sum would do.
- The windowed FFN slice saves nothing: masking happens after the full products (`ffn.rs:53-86`).
- GPU: four kernels exist (batched matvec, batched outer product that overwrites, attention
  weighted sum, an MXFP4 matvec that nothing calls); every call copies up, launches and copies
  back; GPU attention is off under rope because rope needs a different rotation per row.

**Staged plan** (each stage behind a switch; decided on a fixed 5-minute tile-order run):
| Stage | Change | Test | Continue if |
|---|---|---|---|
| H0 | finer clock laps inside the tile forward and backward | laps sum to the phase totals | shows where time goes |
| H1 | batch the N positions on the host: one SIMD lane per position keeping each lane's scalar summation order, and accumulate gradients directly into the per-tile sum | bitwise equal to per-visit results for N in {1, 7, 32}, with and without deep rows | anchors per second up beyond run-to-run noise |
| H2 | up to four scoped threads over gradient rows and positions (no new dependency) | still bitwise | further gain |
| G1 | batched FFN forward on the GPU | error-bound test and GPU self-determinism | beats H2 |
| G2 | batched attention with rope on the GPU, windows uploaded once per wave | tolerance tests with ragged rows | beats G1 |
| G3 | whole tile on the device, forward recomputed in the backward pass | one-wave loss within tolerance; activation peak drops | beats G2 |
H1 comes first: it can stay bitwise identical to today's results, needs no new kernel, and
removes the two largest avoidable costs. Device memory under G3: one tile's weights and gradient
sum (about 2.3 MB), the wave's windows and one tile's caches; never a second tile's weights.

### 18.5 Sentence-level scores (owner direction 2026-11-29)
The five word-level measures cannot tell a model that strings real words together from one that
forms sentences that mean something. Two sentence-level scores are added to every rubric row.

**Reasoning score (deterministic, from the model's own probabilities).** A fixed set of minimal
pairs: a short context and two continuations of matched length, one that makes sense and one
that does not. The model is right when it gives the sensible continuation fewer bits. Six
families: word order (same words, shuffled); agreement; reference (the thing just introduced
against an unrelated thing); cause and effect (a fitting consequence against a contrary one);
contrast and negation; sentence completion. All words in both continuations occur in the training
text with similar frequency, so the test measures composition, not vocabulary. Reported per
family and overall, placed between the byte-bigram model's accuracy on the same pairs (0) and
all correct (100). Needs no sampling and no judge, so it is exact and repeatable. Tool:
`hexweave score` (teacher-forced bits for given continuations) and
`datasets/rubric/minimal_pairs.jsonl`.

**Judged sentence score (on the generated samples).** Each stored sample is rated by a fixed
judge instruction (`docs/rubric-judge.md`) on three 0-3 scales: are the sentences grammatical;
do they mean something; do they follow from the prompt. Samples are exported blind and shuffled
together with bigram-floor and real-text samples, so the judge is calibrated in the same batch
and cannot tell which run a sample came from. The judge is a small Claude model run from the
session; its ratings are imported into the rubric row. This score is noisier than the reasoning
score and is used to check that the reasoning score and the samples agree.

**Repeat measure (changed 2026-11-29).** `no_repeats` is now the share of bytes outside runs of
three or more identical characters, on an absolute scale (0 when a tenth of the bytes are in
such runs), because bigram text and real text both sit near 1 and cannot anchor it.

### 15.8 Walk routing: build and review (2026-11-29)
Built in worktree `routing` (`exp/routing`, `737518e`; 207 library and 28 integration tests pass on
both builds). Review: APPROVE WITH FIXES; training pass, rotation bijection, masking, slot mapping,
short-route mechanics and frozen evaluation charges verified. Fixes required before arms run:
- **Routes must be decided the same way in training, evaluation and completion.** Completion chose
  a route per byte from one position (`connected_anchor.rs:43`), training one per wave from the
  mean of 32; rubric samples would have run routes the router never trained on. Decision: one
  route per block of `anchor_batch` stream positions, from the mean over the most recent observed
  positions, in all three.
- Charges start at fair share (they started at zero, so the second wave inverted hard).
- Inversion cannot flip a preference when V >= 8 at kappa 1 (charge is bounded by 18/(V-1), below
  the crossing at about 2.68); admission refuses that combination unless marked soft, and the
  minimum reachable factor is logged.
- The advantage gets its own once-per-wave baseline; the per-position baseline tracked the
  previous wave's data difficulty.
Kept as built: the inversion gradient on the adjusted distribution. Deep-row fix round reviewed
at `081f135`: gate mathematics, gradient at zero, clamp and warm-up verified correct; with `rope`
on, GPU attention is off in every arm, so the zero-gate arm and the no-deep arm take the same
host path. One low numerical item (softmax shift when the gate is tiny) is queued with the next
main-tree change; the depth arms are pinned to `work/bins/main-45a7f2b274a6.exe`.

### 18.6 First rubric rows at the bench line (2026-11-29, graded repeat measure)
| Run | Bits per byte | Language | Real words | Long real | Word pairs | No repeats | Register | Minutes |
|---|---|---|---|---|---|---|---|---|
| s1 sweep (all tiles loaded) | 3.515 | 29.0 | 32 | 26 | 27 | 55 | 6 | 77 |
| T1 tile order | 3.572 | 18.8 | 29 | 20 | 23 | 22 | 0 | 77 |
Raw: 57% / 56% of words real; 28% / 23% of long words real; 20% / 18% of word pairs seen;
4.5% / 7.8% of generated bytes inside repeat runs; story prompts kept in register 2 of 10 / 0 of 5.
Sampling is deterministic for fixed seeds (rescoring reproduced the word measures exactly). Ten
samples per run: the 10-point language gap is mostly the repeat measure and is not yet separable
from seed noise (T1n pending).

## 20. Data: what the runs actually train on (2026-11-29, owner question: is interleaving poisoning the runs)

### 20.1 Measured facts
- **Order.** Target n is training byte n (`core_corpus.rs:165-170`,
  `completion_offset: n % self.length`). A run reads `train.txt` from byte 0, once, in file order.
- **Coverage.** A bench-line run (98,304 anchors) trains on the first 98,304 bytes: 44 documents,
  0.66% of the 14.9 MB corpus. The 25 h runs covered the first 1.9 MB (13%).
- **Mixture.** The corpus (`mixed-tiny-wiki`) is 75% encyclopedia text by bytes. The first 16 KB
  is one encyclopedia article; the first 98 KB is 69% encyclopedia. A bench-line run has seen about
  30 KB of stories.
- **Interleaving** is by whole document: story segments (median 0.5 KB, mean 2 KB) alternate with
  encyclopedia segments (median 2 KB, mean 2.9 KB), separated by the END byte.
- **The window crosses documents.** The window is the previous 4,095 bytes regardless of END
  (`pending_prefix`, `core_corpus.rs:255-262`); only the start of the stream gets `[START]`. For a
  typical story position most of the window is the preceding encyclopedia article.
- **Sampling.** `hexweave complete` pads a short prompt with a fixed encyclopedia passage, so a
  story prompt is sampled with about 3.9 KB of encyclopedia text in front of it.
- A stories-only corpus already exists (`work/corpora/tinystories`, 21 MB).

### 20.2 What this does and does not explain
- It explains much of the **register** failure (story prompts continued with markup and digits):
  three quarters of the training bytes are encyclopedia text, markup bytes are the easiest to
  predict, the context in front of a story is usually an unrelated article, and the rubric's own
  padding puts an article in front of the story prompt. The last point is a flaw in the
  measurement, fixed by in-register window filler (18.5 tooling).
- It makes "language at the bench line" a **low-data** measurement: under 20,000 words seen once.
  Arms are still comparable (all see the same bytes in the same order), but the absolute level is
  bounded by exposure, which makes anchors per second (section 19) part of the language goal.
- It does not by itself explain the repeat fault or the weak long-word rate.
- Order effects: every run's first 16,384 anchors are one article, so the early curve
  (and the tile-order "early lag", ledger F6) is measured on a single document.

### 20.3 Hypotheses and arms (bench line, tile order, seed 7)
| Arm | Change | Question |
|---|---|---|
| I0 | none (T1) | reference |
| I1 | stories-only corpus | how much of the language gap is the mixture; judged on the story prompt and story pairs |
| I2 | window stops at the last END (rows before it masked or replaced by `[START]`), deep rows and traces cleared at END | does cross-document context hurt |
| I3 | same corpus, documents grouped by register in long runs (for example 64 KB of stories, then 64 KB of articles) | is fine-grained alternation the problem, or the mixture itself |
| I4 | several passes over the first 98 KB against one pass over 393 KB at equal anchors | reuse against fresh data at this scale |
Signals: rubric register and repeats; the cross-register contrast (story items scored after an
article preamble against after a story preamble); per-register bits per byte.
Failure hypothesis for I1: language on stories improves but only because the task is easier;
check by scoring I0 and I1 on the same story pairs and story prompt with the same story preamble.
I1 needs no code and is queued second. I2-I4 need a corpus tool and a window option.

### 19.1 Speed work stays inside the memory bound (owner decision 2026-11-29)
The bounded-memory rule is a hard requirement, not a cost to be traded. The suggestion to run
experiments with all tiles resident is withdrawn and will not be measured. Measured breakdown of a
170 s tile-order run with batching (two to three other trainings live): tile store 59 s (decode,
sha256, encode; 142 MB read and 72 MB written per wave), record observation 45 s, tile forward
and backward 29 s, file syncing 17-20 s, tile update 17 s, GPU flush 7 s. Gains so far, all
bitwise identical: 18.5 -> 24 anchors per second (batched visits) -> 26 (no fsync of working
files). Next, all under the same rule: a cheaper working-file format (fast checksum, bulk
encode and decode, untouched regions not rewritten; checkpoints unchanged and still sha256),
cheaper record observation, and the baseline merged into the speed branch.

## 21. The dial principle: shape and tile count may change, the dial may not disappear (owner, 2026-11-29)
Owner's statement: "the shape and tile number should be able to change so long as we can always
have a dial."

**Reading.** The memory rule is not "four tiles of width 128". It is: memory in use is set by a
dial and never by the size of the model. A model may get wider tiles, more tiles or a different
mesh, and it must still train, evaluate and generate at the dial's lowest setting.

**The dials that exist today**
| Dial | Where | What it bounds | Holds for any shape or count? |
|---|---|---|---|
| `resident_tiles` | `connected_config.rs` (`resident`) | tiles decoded in host memory | yes in principle; under tile order it is pinned to `workers` |
| held activations | `connected_tile_wave_admit.rs` (estimate, 256 MiB bound) | windows and frames kept for a wave | scales with N, window and path length, and with width |
| device slots | `gpu_queue.rs:19` (4-slot cache) | tile weights on the GPU | fixed at 4, not a setting |
| `write_behind_tiles` | config | encoded tiles pending write | refused under tile order |
| `memory_capacity`, trace count and width | config, section 14 | memory per tile | traces scale with width squared |

**What is not a dial today (the gap)**
- Tile count is compile-time (`TILES` from `RADIUS`, cargo feature `tiles19`; arrays `[T; TILES]`
  throughout). Shape is the constant `Geometry::candidate()` (128 / 384 / 4), referenced in 21
  files, and the GPU path engages only for exactly that shape.
- So a different shape or count is a different binary, and nothing tests that the dials still
  hold for it.

**Requirement for every future change**
1. Any shape and tile count the code admits must run at the lowest dial setting; admission
   computes the bounds from the actual shape and count, never from the candidate constants.
2. Each dial is a run setting with a logged peak beside it (`peak_resident`,
   `wave_activation_bytes`, device bytes), so a run proves it stayed inside.
3. A test for each admitted shape and count: peak resident tiles and held bytes within the dial
   during training, evaluation and generation.
4. No feature may need the whole model in memory at once; per-tile state (traces, deep-row
   gates, caches) is stored and paged with its tile.

**Slice 7, restated.** "wide256" becomes "shape and tile count as run settings": geometry read
from the run configuration (width, FFN, heads, mesh radius), the GPU path keyed on the run's
shape, the device cache size a setting with one slot as its minimum, and the dial tests above.
Scoping first (what the compile-time tile count touches), then design, critique, build in a
worktree `geometry-dial`.

### 21.1 Scoping result and staged design (architect, read-only, 2026-11-29)
**Where count and shape are baked in.** `TILES` (`geometry.rs:8-15`, from the `tiles19` feature)
appears 373 times in 94 files; 124 lines use `[_; TILES]` arrays, the hard ones being serialised
state (`checkpoint_state.rs:16,35`, `connected_state.rs:32-59`, `connected_restart_config.rs:62`,
`connected_store.rs:80-81`). `Geometry::candidate()` has 39 references in 25 files;
`Geometry::validate` accepts only the fixture or candidate shape (`geometry.rs:83-86`), which is
the main gate. Admission estimates memory for the candidate shape whatever the run's shape is
(`connected_tile_wave_admit.rs:76`). The device cache is a constant 4 slots (`gpu_queue.rs:19`).
MXFP4's rotation accepts only length 128 and otherwise falls back silently to no rotation
(`mxfp4.rs:112-113`, `:174-178`): a silent change in numerics at other widths.

**The real break in the dial.** The held-activation bound grows with the tile count:
```
frame    = (16 + h + t)·d + 6m + h·(R + D) + 2·D·d
position = 2·R·d + 256·d + N·frame
held     = 4·A·position + [traces]·N·bytes(d) + (N-1)·D·d·4
```
(A positions per wave, R rows, N tiles on the path, d width, m FFN, h heads, D deep rows.) A wave
keeps every tile's forward cache for every position until the backward pass, evaluation copies
every tile's traces at once (about 59 MiB at 37 tiles of width 256), and the deep-row cache is
per depth. For a large enough model no setting of the existing dials brings this under the bound.
**Decision:** a dial for it. `frame_cache: keep | recompute`: under `recompute` a wave keeps only
each tile's input and history per position (N·d floats) and recomputes that tile's forward in
the backward pass while the tile is loaded, trading compute for memory; evaluation overlays are
copied per loaded tile, not all at once. With that, held memory per wave no longer depends on N
except through vectors of width d.

**Design.** A `geometry` block in the run config (`width, ffn, heads, context, radius`), absent
meaning today's behaviour. `Geometry::validate` becomes a predicate over admissible shapes:
heads divide width; head width even (rope); width a multiple of 32 under MXFP4 and MXFP4 refused
unless width is a multiple of 128 until a general rotation is measured; radius 1 to 4; each
matrix at most 2^20 entries. Per-tile arrays become validated vectors (JSON checkpoints of 7 and
19 tiles load unchanged, since arrays and vectors serialise alike); the mesh and sweep path move
from process singletons into a `Topology` owned by the run; the build-time tile refusal is
replaced by a config-against-checkpoint check; the GPU path is keyed on the run's shape with
`device_slots` a setting (minimum 1); admission computes every bound from the run's shape and
count and names the dial in each refusal.

**Stages** (existing 7- and 19-tile configurations bitwise identical at each):
1. shape from the run config, count still compiled in (`geometry.rs`, `config.rs`,
   `core_config.rs`, `core_train.rs`, admission); no wave files.
2. count at run time: topology, then serialised state, then balance / predictor / restart, then
   the transient arrays in the wave code last, as a mechanical diff.
3. GPU keyed on shape; `device_slots`; MXFP4 width rule.
4. `frame_cache: recompute`, per-tile evaluation overlays, the dial tests over
   (16,48,2,r1), (16,48,2,r2), (128,384,4,r2), (256,768,8,r2), (128,384,4,r3), and the first runs
   at a non-candidate shape.
Risks: the sweep-path search is backtracking without memoisation and is untested beyond radius 2
(test radius 3 and 4 or replace it with a constructive spiral); the wedge and turn code lives on
`exp/routing` and must adopt `Topology`; not verified: widths in `shared.rs`, rope table sizes,
binary payload formats, kernel width assumptions.

**Stage 2 status (2026-11-29, `exp/geometry-dial`).** Tile count is a run setting:
`geometry.radius` 1-3 (or `tiles` 7/19/37), one binary, `tiles19` a no-op for runs. The
interned `Topology` (mesh, sweep path, start, turn tables) is owned by state, stores and tiles;
per-tile arrays are length-checked `Vec`s (JSON identical); bundle and `tiles.bin` bytes carry
no count; core `latent.bin` keeps E's owner as the tile count. The backtracking sweep search
never backtracks on a hex (37 calls at radius 3, 61 at radius 4); radius 4 is not admitted yet.
Details: `src/causal/CONNECTED.md` §Tile count.

### 19.2 Speed branch, second stage: results and review (2026-11-29)
`exp/gpu-forward` at `946d49c` (baseline merged at `1ff6ab0`), binary
`work/bins/gpu-forward-943e7ecdef76.exe`. Anchors per second on the real tile-order config with
three other trainings live: 18.5 (start) -> 24 (batched visits) -> 26 (`sync_tiles: false`) ->
30 (predictor kernels: observe 45 s -> 25 s) -> 31.8 (`verify_tiles: false`). All bitwise
identical; residency rule unchanged. Declined as outside the bound: keeping tiles decoded
between the forward and backward passes.
Review: APPROVE. Verified bitwise-safe: telemetry, decode, the batched mass gate against the
per-visit path at g = 0 and 0 < g <= 1, predictor kernels (no fused multiply-add, per-row
summation order kept, Adam expression unchanged, test pins the old loop). Two points recorded:
- "Identical to older binaries" holds for runs without deep rows; deep-row runs, their
  evaluations and probe metrics are comparable only among binaries at or after `081f135`
  (the mass-gate change). Each arm's ledger row names its binary.
- `verify_tiles: false` leaves one path by which a disk bit-flip in a working tile could be
  trained on, rewritten with a fresh hash and checkpointed as valid. Arms therefore run with
  verification ON (about 5% slower: decode and hash back to about 20 s and 15 s per 170 s);
  the switch stays off until checkpoints re-check every tile read without verification since
  its last write.

## 22. Mixture of weights (owner direction 2026-11-29)
Owner's statement, made about the dial and geometry work: "this may be a good candidate for
mixture of weights as well."

**Reading.** So far tiles are combined by passing a state through them one after another
(mixture in activation space: sweep, walks). A mixture of weights combines them in weight space:
the tile that runs is `W = sum_i a_i W_i` over a few loaded tiles, with coefficients a_i chosen
per wave (by the router, by the charges, or fixed), and one forward pass through W.

**Why it fits the dial.**
- The number of tiles mixed is the number of tiles loaded, so the residency dial becomes a model
  dial too: at dial k a step uses up to k tiles' weights at once, at dial 1 it is today's single
  tile. Memory is still set by the dial, never by the model.
- Credit is exact and local: the gradient for W_i is a_i times the gradient for W, computed once.
- It is cheaper than a walk of k tiles (one pass, not k), which matters now that speed is part of
  the language goal.
- It gives a way to change shape or count without starting over: a new or wider tile can be
  initialised as a mixture (or a rotation, section 15) of existing ones.

**Why it might work here, from R0.** Weight mixing fails when the things mixed live in different
coordinate frames. The rotation probe (16.6) found consecutive tiles' outputs 98% explained by
identity and 99.4% by a rotation, on a shared residual stream: these tiles are close to a common
frame, which is the favourable case; where they are not, the closed-form rotation of 15.2 is the
alignment step.

**Cheapest test first (W0, no training).** On existing checkpoints, for each pair of consecutive
path tiles (A, B): readout loss when the pair is replaced by (i) one pass through the mean of
their weights, (ii) two passes through the mean, compared with the normal two passes, with
skipping one, and with a random-pair control (two tiles far apart on the path). If mean weights
cost little, tiles are linearly connected in weight space and mixing is viable as built; if they
cost a lot, mixing needs the rotation alignment first. This extends the rotation probe.

**Arms if W0 is favourable** (bench line, tile order): X1 per wave, each path step runs a
2-tile mixture of the step's tile and its wedge neighbour, coefficients fixed at 1/2;
X2 coefficients from the router (soft walk); X3 coefficients from the Lambert charges (traffic
spread in weight space where inversion spreads it in route space). Reference: sweep on the same
binary. Signals: rubric, anchors per second, loaded tiles at peak.
Pre-registered failure hypothesis: mixing averages away what distinguishes tiles, so the model
behaves as fewer, blurrier tiles; tuning arms: sparse coefficients (top-1 plus a small share),
mixing only FFN weights and keeping attention per tile, rotation-aligned mixing.

### 22.1 Re-scoping: a per-tile capacity setting, and quantization after the candidate (owner, 2026-11-29)
Owner's statement: mixture of weights "may just mean a per tile capacity indicator as a
configuration", "more a dial for efficiency than learning shapes", and "may also be the right way
to approach post training quantization" once there is a candidate that forms sentence-level
reasoning over a reasonable training horizon at a competitive number of anchors.

**What changes.**
1. Mixture of weights is not a learning experiment for now. Arms X1-X3 leave the queue. The W0
   probe stays, because it measures what a capacity setting needs: how much each tile matters and
   how interchangeable tiles are.
2. **Per-tile capacity setting.** A run setting with one entry per tile saying how much that tile
   is given: its numeric precision (FP32, 8-bit, MXFP4, ternary), and later its width or how many
   tiles' weights it may draw on. It is an efficiency dial alongside the memory dials of section
   21: it changes cost per tile, not what the model is asked to learn. Uniform by default.
3. **Quantization is post-training.** The search for a candidate runs in FP32. The 4-bit work is
   applied afterwards, to the candidate, as mixed precision: each tile gets the cheapest setting
   that keeps the scores, chosen from per-tile measurements, not one precision for the whole model.
   The training-time MXFP4 twin after every family (17.3, plan phase 7) is withdrawn.

**The candidate gate** (what "a candidate" means before any quantization starts). An FP32 arm
that, at a stated anchor count and on a second seed:
- passes a sentence-level reasoning threshold (18.5 reasoning score, overall and per family),
- with the judged sentence score agreeing,
- at a number of anchors and training hours that count as competitive.
The thresholds are set from the first reasoning-score rows (the two reference runs and the
bigram floor) and proposed to the owner; until they exist the gate is unnamed numbers and no arm
is called a candidate.

**Per-tile measurements available to drive the setting** (all read-only probes on a checkpoint):
depth-curve share (loss drop when the tile is added, 16.7), single-skip cost (16.6), mixability
with neighbours (W0), and, to be added when quantization starts: loss change when one tile alone
is quantized to each precision (the existing quantize-audit path works per run; it needs a
per-tile form). Procedure then: rank tiles by cost of quantizing; quantize greedily from the
cheapest; stop at the score tolerance; report bits per weight overall and per tile.
Bounded memory is unaffected: a tile's precision changes its size on disk and when loaded, and
the residency dial still counts tiles.

### 20.4 Result: seed band and the stories-only arm at the bench line (2026-11-29)
Rubric rows at 98,304 anchors (old fixed padding; word-level measures only):
| Run | Bits per byte | Language | Real | Long real | Pairs | No repeats | Register |
|---|---|---|---|---|---|---|---|
| s1 sweep, mixed corpus | 3.515 | 29.0 | 32 | 26 | 27 | 55 | 6 |
| T1 tile order, mixed, seed 7 | 3.572 | 18.8 | 29 | 20 | 23 | 22 | 0 |
| T1n tile order, mixed, seed 8 | 3.593 | 20.6 | 18 | 14 | 19 | 53 | 0 |
| I1 tile order, stories only | 2.516 (story text) | 71.8 | 62 | 48 | 49 | 100 | 100 |
- **Seed band.** Bits per byte: 0.043 / 0.001 / 0.021 at 32k / 65k / 98k. Language score: 18.8
  against 20.6 overall, but single measures move by 10 to 30 points between seeds (real words 29
  against 18; repeats 22 against 53) with ten samples each. Until samples per run are raised,
  only differences of about 10 points in the overall score, or consistent across all measures,
  are callable.
- **Stories only** is outside that band on every measure. Raw: 74% of words real (mixed runs
  49-57%), 48% of long words real (17-28%), 34% of word pairs seen (15-20%), no repeat runs.
  On the story prompt alone, to remove the register measure and the article prompt: placed
  mean of the four word measures 61.8 for I1 against 24.0, 29.8 and 34.8 for the three mixed runs.
- **What this does and does not show.** The mixed corpus is costing most of the measurable
  language at this anchor count. Two things are confounded in I1: it saw about three times as
  much story text (98 KB against about 30 KB), and its task is a single register. I1's bits per
  byte is on story text and is not comparable with the mixed runs. The vocabulary and pair
  references were fitted on the mixed corpus, which contains stories, so they are fair to both.
- **Ledger F8 (mixed corpus at the bench line).** Measured: above. Hypothesis: three quarters of
  the bytes are articles whose markup is the cheapest thing to predict, stories arrive in
  half-kilobyte pieces behind unrelated articles, and each register gets too little exposure in
  98 KB. What could change it: one register at a time; context that stops at document
  boundaries; more anchors. Tuning arms: I2 (window stops at END), I3 (long single-register
  runs), I4 (reuse against fresh data), and an equal-exposure control (stories only, stopped at
  the anchor count where it has seen 30 KB: its 32,768 checkpoint) scored with the rubric.

### 20.5 Decision: the candidate search runs on stories only (owner, 2026-11-29)
Approved by the owner after 20.4. Every architecture arm now trains on `work/corpora/tinystories`
(21 MB of stories; a bench-line run reads its first 98 KB) to the same bench line. The mixed
corpus returns once an arm passes the sentence-level reasoning gate (22.1), as its own
experiment (ledger F8 arms I2-I4).
- **Reference:** I1, `honey-i1-stories-only-fp32-s7-20261129`: tile-order sweep, N = 32, record
  memory on; 3.198 / 2.770 / 2.516 bits per byte at 32k / 65k / 98k; language 71.8.
- **Requeued on stories** (names `honey-st-*`): seed-8 copy of I1 (noise band on stories), D0 / Dd
  / De, rate scaling off, M0 / M1 / M3, L1 / L2 / L4 / L5, N = 128 x K = 8. Non-routing arms use
  the merged-baseline binary `work/bins/main-45f58e706f3a.exe`; routing arms use
  `work/bins/routing-2055786e3796.exe` until that branch is merged.
- **Mixed-corpus arms stopped** when the decision was made: Dd, De and L1 on the mixed corpus
  (16,992, about 15,000 and about 2,000 anchors). Completed on the mixed corpus and kept as
  records: sweep, T1, T1n, D0 (3.563 at the bench line with the memory input off, against T1's
  3.572 and T1n's 3.593: record memory makes no measurable difference).
- Bits per byte from mixed and stories-only runs are never compared with each other.

### 20.6 Equal-exposure check on the stories-only run (2026-11-29)
I1 scored at its 32,768-anchor checkpoint, where it had seen about as much story text (33 KB) as
a mixed-corpus run has by the bench line (about 30 KB). Story prompt only, four word measures:
| Run | Story text seen | Placed mean | Real words | Long real | Word pairs |
|---|---|---|---|---|---|
| Mixed runs at 98,304 (sweep, T1, T1n) | about 30 KB | 24.0 / 29.8 / 34.8 | 54% / 58% / 47% | 24% / 25% / 14% | 15% / 19% / 13% |
| I1 at 32,768 | 33 KB | 40.8 | 59% | 15% | 16% |
| I1 at 98,304 | 98 KB | 61.8 | 70% | 45% | 33% |
At equal story exposure the stories-only run is at the top of the mixed runs' range, not far
above it: its lead there is mostly the absence of repeat runs, and its long-word and word-pair
rates are no better. Most of I1's advantage at the bench line therefore comes from seeing three
times as much story text for the same anchors, and a smaller part from not sharing the model with
article text. Both point the same way for the candidate search: anchors spent on one register
buy language faster. Five samples per cell; treat single measures as within noise.

### 22.2 W0 result: tiles are close to interchangeable in weight space (2026-11-29)
`exp/weight-mix` at `c7d5340`, `probe-rotation --mixes`, 512 report positions, mixed-corpus
checkpoints (sweep at 106,496; T1 at 114,688, its 98,304 checkpoint having been pruned).
Mean readout loss in nats, change against the unreplaced path:
| Replacement | Sweep (1.9577) | T1 (1.8358) |
|---|---|---|
| skip one tile | +0.009 | +0.006 |
| pair replaced by ONE pass through the mean of the two tiles | +0.024 | +0.019 |
| pair replaced by two passes through the mean | +0.020 | +0.013 |
| both steps keep their place, each using the mean tile | +0.020 | +0.013 |
| both steps use tile A / tile B | +0.019 / +0.016 | +0.015 / +0.015 |
| far pair (9 steps apart), both use their mean | +0.018 | +0.009 |
- Using the average of two tiles costs the same as using either tile twice, about 0.02 nats, and
  a pair nine steps apart averages as well as neighbours. Tiles are linearly connected in weight
  space and nearly interchangeable.
- The first path steps are the least interchangeable (T1 steps 1-3: +0.035 to +0.079; sweep
  steps 1, 13, 17: +0.036 to +0.040); the late steps on T1 improve slightly when averaged
  (steps 14-16: -0.005 to -0.012).
- Reading for the capacity setting: at this stage tiles carry heavily shared function, so
  per-tile precision can probably be lowered a long way, and late tiles first. Reading for the
  thesis: the fixed sweep has not made tiles different from one another; each is one more step
  of the same refinement. That is the condition the routing arms (distinct work per tile) and
  deep rows (information no other tile supplies) are meant to change, and this probe is how to
  see whether they do. Rerun it on stories-only checkpoints of the sweep reference and of each
  routing and depth arm.
- Not shown: anything about training with mixed weights. Checkpoints are from the mixed corpus.

### 18.7 Sentence-level scoring built; first readings and the candidate gate (2026-11-29)
**Gate confirmed by the owner 2026-11-29** ("the proposed horizon is reasonable the gate numbers look good"): the thresholds and the 98,304 / 196,608 / 393,216 ladder below are in force.
`exp/sentence-score` (18a38fd): `hexweave score` (teacher-forced bits for two continuations of a
context), 240 minimal pairs in six families of 40 (`datasets/rubric/minimal_pairs.jsonl`; every
continuation word in the training vocabulary, differing words within a factor 4.7 in frequency,
lengths within 2 bytes), in-register window filler, judge export/import. Not yet merged; being
made fast enough to run the full set on every arm (it took about 7 s per continuation).

**First readings** (mixed-corpus checkpoints, every fourth item = 60 items, so about +/-6 points):
| Run | Overall | Word order | Agreement | Reference | Cause-effect | Contrast | Completion |
|---|---|---|---|---|---|---|---|
| Byte bigram (floor, full 240) | 48.8% | 68% | 43% | 38% | 48% | 48% | 50% |
| Sweep at 98,304 | 62% | 10/10 | 5/10 | 7/10 | 3/10 | 5/10 | 7/10 |
| T1 at 114,688 | 68% | 10/10 | 5/10 | 6/10 | 4/10 | 8/10 | 8/10 |
Both models get word order right (so does the bigram model, mostly) and are at chance or below
on agreement and cause-and-effect: no sentence-level reasoning yet, as the samples suggest.
In-register filler changed overall accuracy by 1 to 2 items and the cross-register contrast was
+6.7 and -1.7 points: no consistent leak from the previous document at this resolution.

**Proposed candidate gate (for the owner to confirm or change).** On the full 240 pairs, with
in-register filler, on two seeds:
- overall accuracy at least 75%;
- every family at least 60% (26 of 40 is the smallest count clearly above chance);
- agreement and cause-and-effect, the two families at chance today, each at least 65%;
- the judged sentence score on samples agreeing in direction;
- reached within the current bench-line ladder (98,304 -> 196,608 -> 393,216 anchors).
What counts as a competitive anchor count beyond that ladder is left to the owner.

## 23. Stories-only bench line: first arms, the gate instrument, and the context-blindness reading (2026-11-29)

### 23.1 Arms at 98,304 anchors (stories corpus, tile order, N = 32, held-out bits per byte)
| Arm | Change from the reference | 32,768 | 65,536 | 98,304 |
|---|---|---|---|---|
| I1 reference, seed 7 | none | 3.198 | 2.770 | 2.516 |
| i1n, seed 8 | seed | 3.182 | 2.766 | 2.521 |
| d0 | `history: false` | 3.200 | 2.761 | 2.521 |
| dd | deep rows 32, detached | 3.198 | partial | 2.520 |
| de | deep rows 32, with credit | 3.198 | 2.759 | 2.519 |
| m0 | `slice_mode: full`, `history: false` | 3.120 | 2.700 | 2.448 |
| t1s | `wave_rate_scale: false` | 3.065 | 2.635 | 2.408 |
Seed band on stories: 0.005 at the bench line.

- **Rate scaling off (t1s): -0.108.** The largest effect measured in this series, from one setting.
  Follow-ups queued: s1n (seed 8), s2 (all rates x2), s3 (all rates x0.5), s4 (plus full slice).
- **Full slice (m0): -0.068**, with history off. History off alone (d0) moved nothing, so the gain
  is attributed provisionally to the full slice; m1 (records, full slice) separates the two.
- **Deep rows: failed experiment (ledger F9).** Off, detached and with credit all land inside the
  seed band. The mass gates did open (final values between 0.02 and 0.43 across tiles in both
  arms), so the input was used and bought nothing in bits per byte.
  *Failure hypothesis:* a deep row carries the previous tile's output at a neighbouring position,
  which R0 showed is 98% the same as what the tile already receives; it adds little new
  information, and with exact credit only along the route there is no pressure to make it carry
  clause-level content. *What could change the outcome:* rows that carry something the tile does
  not already have (the final-depth state of earlier positions, or a compressed trace), and a
  target that needs it. *Tuning arms:* deep rows fed from the last path tile instead of tile k-1;
  R = 128 with the 23.3 probe as the measure; deep rows on top of t1s; judge by the mirrored
  pair score, not bits per byte.

### 23.2 The gate instrument: story-360 (pair set versions 2 to 5)
The original 240-pair set could not judge stories-only arms: 25-27 story items per family, bigram
floors between 31% and 89%, unequal lengths. Rebuilt as 360 story items, 60 per family, equal
length, mirrored outside word order (two contexts with the same ending and the continuations
swapped, so a context-blind model scores exactly 50%). Three independent reviews each found a
shallow rule that solved a family; each is now a checker statistic with an enforced band
(`scripts/honey_pairs_rules.py`): nearest and first gendered word, last clause alone, most recent
candidate, context-word repetition, sentiment labels. Version 5 adds 20 same-gender reference
items and 12 contrast controls and reports sub-scores and mirrored both-correct rates. Rows record
`sentence.pair_set`; rows from different versions are never compared. Docs:
`docs/pairs-v2..v5-20261129.md`.
Known limits: pronoun agreement measures reflexive binding; reference outside the same-gender
subset measures binding by gender or repeated name; sentiment and cue fields are author-labelled.
Statistics: at 60 items, 60% (36/60) is p = 0.08 against chance; 63% (38/60) is the smallest
significant floor; the natural unit is the mirrored pair (12 of 30 both correct for 95%).
**Open with the owner:** raise the family floor to 63% and add the both-correct pair measure.

### 23.3 First reading: the reference is context-blind at clause distance
I1 at 98,304 anchors, story-360-v4: word order 49/60 (82%, floor 48%); pronoun agreement 30/60;
reference 29/60; cause and effect 30/60; contrast 29/60; completion 29/60; overall 196/360.
Every mirrored family is at 50%: the model prefers the same continuation for both contexts of a
pair, so text 25-50 bytes before the answer has no measurable effect on its choice. Earlier
above-floor readings on the 240 set were cues inside the continuations.
Bits per byte fell from 3.2 to 2.5 over the same run with no change here, so bits per byte does
not rank arms on the gate. Consequence for the queue: every arm is scored on story-360 at the
bench line; an arm that moves any mirrored family off 50% outranks one that only lowers bits per
byte. A context ablation curve (`scripts/honey_reach.py`: bits on true text against the number
of true context bytes kept) is being measured on I1 and t1s to find how far back predictions
depend on the input.

### 23.4 All six arms on story-360-v5: none moves a mirrored family (2026-11-29)
Correct of 60 at 98,304 anchors (both-correct mirrored pairs of 30 in brackets):
| Arm | bits/byte | word order | agreement | reference | cause-effect | contrast | completion |
|---|---|---|---|---|---|---|---|
| I1 reference | 2.516 | 49 | 30 (0) | 29 (0) | 31 (1) | 29 (0) | 29 (0) |
| i1n seed 8 | 2.521 | 45 | 30 (0) | 30 (0) | 27 (1) | 33 (4) | 32 (2) |
| d0 no history | 2.521 | 49 | 30 (0) | 30 (0) | 33 (3) | 28 (0) | 29 (0) |
| de deep rows, credit | 2.519 | 49 | 30 (0) | 29 (0) | 32 (2) | 30 (0) | 30 (1) |
| m0 full slice, no history | 2.448 | 48 | 30 (0) | 30 (0) | 31 (1) | 30 (1) | 29 (0) |
| t1s rate scaling off | 2.408 | 50 | 30 (0) | 29 (0) | 29 (1) | 28 (0) | 30 (0) |
Every mirrored family is at chance in every arm; at most 4 of 30 pairs are both correct (12 needed).
A 0.11 gain in bits per byte changes nothing here.

Further bench-line results: **m1** (records, full slice) 2.447, equal to m0 2.448, so the -0.068
is the full slice and history contributes nothing measurable; **s1n** (rate scaling off, seed 8)
2.408, equal to t1s, so the -0.108 replicates.

### 23.5 Context ablation curve and the diagnosis (2026-11-29)
`scripts/honey_reach.py` (branch `exp/pairs`): bits per byte on a fixed 24-byte true target when
only the last k true context bytes are kept (fixed filler before them), 200 positions.
| k | I1 @ 98,304 | I1 @ 32,768 | t1s @ 98,304 |
|---|---|---|---|
| 0 | 2.684 | 3.242 | 2.611 |
| 2 | 2.631 | 3.217 | 2.555 |
| 8 | 2.603 | 3.216 | 2.517 |
| 16 | 2.594 | 3.214 | 2.504 |
| 32 | 2.590 | 3.211 | 2.501 |
| 64 to 1,024 | 2.587 to 2.591 | 3.211 to 3.215 | 2.500 to 2.503 |
| full | 2.588 | 3.215 | 2.500 |
Last k with a gain above two standard errors: 16 at 98,304 anchors, 2 at 32,768. The whole
window is worth about 0.1 bits per byte over no context, nearly all of it from the last 16 bytes.
Yardsticks on the same targets (fit on 10 MB of training text, positions outside the fit region):
byte bigram 3.34; interpolated n-gram with 4 context bytes 1.60.
Independent review: valid with caveats. Contexts can cross the story separator, so large k is
diluted; power is 0.002 to 0.004, so the claim is "no gain above about 0.005 detected beyond 16
bytes"; the n-gram comparison is not like for like (the model sees a mid-document window). A
second version restricted to same-story context with more positions is being run (`reach2-*`).

**Two facts from the design that line up with this** (section 11, `tail_queries` default 1, and
`connected_landmark.rs` span pooling):
1. One anchor is one supervised byte prediction. A run to the bench line has 98,304 supervised
   predictions in total; the n-gram yardstick was fit on 10,000,000.
2. Window rows are never transformed: byte embedding, prefix convolution, then `log_spans`
   pooling with width `(dist/16).max(1)` (`connected_landmark.rs:95`). Integer division makes
   the width 1 for every distance below 32, so rows 16 to 31 bytes back are single raw bytes and
   are still unused. **Pooling therefore does not explain the 16-byte reach** (an earlier draft
   of this section said it did; corrected after the design critique).

**Working diagnosis after critique:** too few supervised predictions is the reading that fits
(reach grew 2 to 16 bytes between 32,768 and 98,304 anchors; the model is 0.9 bits per byte
behind a 4-byte n-gram inside 3 bytes of context, where composition and pooling play no part).
Not yet excluded: local credit failing to train attention toward far rows. Dense waves as first
proposed (previous-tile outputs as extra rows) is **not built**: deep rows already tested that
inside 32 bytes (F9), and the cost is per supervised position (about 20 ms, against under 1 ms of
arithmetic by estimate), not the window build (1.7% of time), so more rows per query makes it
worse. Next, in order: (1) probe attention mass and gradient by row distance on the 98,304
checkpoint; (2) profile the per-position time; (3) by the outcome, either cut per-position
overhead and use the existing consecutive dense supervision (`tail_queries`, `anchor_batch`),
or build a match row (previous occurrence of the last 4 to 8 bytes, one extra raw row).
Arms queued meanwhile: t1s continued to 393,216 anchors; r0 raw rows (tests pooling beyond 32).

### 23.6 Rate arms, attention by distance, and the copy diagnostic (2026-11-29, evening)
Bench line, all with rate scaling off (reference for this table: t1s 2.408):
| Arm | Change | 32,768 | 65,536 | 98,304 |
|---|---|---|---|---|
| s3 | all three rates x0.5 | 3.330 | 2.899 | 2.669 |
| t1s | none | 3.065 | 2.635 | 2.408 |
| s2 | all three rates x2 | 2.953 | 2.442 | 2.290 |
| s4 | `slice_mode: full` | 3.007 | 2.594 | 2.360 |
| m3 | trace memory, full slice, scaling on | 3.119 | 2.700 | 2.447 |
Bits per byte is monotone in the rate over a 4x range and has not turned: the reference was
under-stepped. Queued: s5 (x4), s7 (x8), s6 (x2 with full slice). Full slice stacks with rate
scaling off (-0.048). m3 equals m0 and m1: no memory kind moves the result under full slice.

**Attention by row distance** (`hexweave probe-attention`, merged `a7bec0b`; 256 positions, 116
rows per window; the gradient is the trainer's `anchor_exact` adjoint at the attention logits):
| | I1 @ 32,768 | I1 @ 98,304 | t1s @ 98,304 |
|---|---|---|---|
| attention mass beyond 16 bytes (uniform share 0.862) | 0.775 | 0.714 | 0.696 |
| gradient share beyond 16 bytes | 0.659 | 0.604 | 0.594 |
| effective rows attended per head, of 116 | 73.9 | 59.2 | 55.2 |
| mean largest single-row weight | 0.083 | 0.144 | 0.165 |
Attention reaches far rows and gradient reaches them too, so local credit starving far rows is
excluded. Attention is diffuse: a head spreads over about half the window, which averages rows
and cannot retrieve a specific earlier word. It is sharpening with training (73.9 to 59.2
effective rows) and faster with rate scaling off. The most selective heads (tiles 2 and 15 to 18,
largest weight about 0.3) peak at 0 to 3 and 16 to 31 bytes.

**Copy diagnostic** (probe corpora, not candidate data): `copy24` (`<24 letters>|<same>`, copy
distance 25, optimum about 2.35 bits per byte, context-blind about 4.5) and `copyvar` (lengths
20 to 40), t1s settings, running. Generator `scripts/honey_copy_corpus.py`.

**Corrected context ablation** (`reach2-*`, after review fixes: same-story context only, 400
positions, 48-byte target, one pre-declared test of whole-story context against k = 16):
| true context kept | t1s @ 98,304 | I1 @ 98,304 |
|---|---|---|
| 0 | 2.612 | 2.691 |
| 8 | 2.566 | 2.651 |
| 16 | 2.559 | 2.648 |
| 64 | 2.559 | 2.647 |
| 256 | 2.562 | 2.651 |
| whole story | 2.565 | 2.651 |
Whole story against 16 bytes: t1s 0.006 worse (se 0.002), I1 0.003 worse (se 0.002). The story
separator was not the cause of the flat curve: context beyond 16 bytes does not help either
checkpoint. The whole window is worth about 0.05 bits per byte.

**Copy diagnostic results** (held-out bits per byte; optimum for `copy24` about 2.35,
context-blind about 4.5):
| Arm | 16,384 | 32,768 | 49,152 | 65,536 | 81,920 | 98,304 |
|---|---|---|---|---|---|---|
| copy24 (distance 25) | 4.857 | 4.036 | 2.711 | 2.711 | 2.693 | 2.688 |
| copyvar (distance 21 to 41) | 4.898 | 4.839 | 4.822 | 4.788 | 4.747 | 4.712 |
Attention probe at 98,304: copy24 has heads with 1.9 to 4.3 effective rows and largest weight
0.59 to 0.80, peaked in the 16 to 31 byte bin (tiles 12, 16, 7, 18); copyvar has heads with 4.5
to 6.2 effective rows peaked at 32 to 63 bytes. The stories checkpoints have none below 30
effective rows. So the mechanism forms sharp far-reading heads within about 50,000 anchors when
the task rewards one lookup plainly; a content-matched lookup forms far more slowly; on stories
no such head has formed by 98,304 anchors. `eff_rows` of the most selective heads is the cheap
early signal for an arm learning to retrieve.
Rates x4 (s5): 2.498 at 65,536 against 2.442 for x2, so the best rate is near x2.

### 23.7 Overnight arms: long run, wave size, raw rows, walk, seven tiles (2026-11-30)
Held-out bits per byte, stories corpus. Arms marked (s) have rate scaling on and compare with I1
(2.516); the others have it off and compare with t1s (2.408) or s2 (2.290).
| Arm | Change | 32,768 | 65,536 | 98,304 | Anchors per second |
|---|---|---|---|---|---|
| s5 | rates x4 | 2.934 | 2.498 | 2.346 | 27.7 |
| s6 | rates x2, full slice | 2.922 | 2.457 | **2.260** | 18.3 |
| w64 | rates x2, wave 64 | 3.004 | 2.534 | 2.355 | 34.3 |
| r0 | raw rows, window 512, no pooling | 3.072 | 2.678 | 2.507 | 16.3 |
| g7 (s) | 7 tiles (radius 1) | 3.506 | 2.868 | 2.672 | 69.4 |
| l1 (s) | walk, 7 of 19 tiles | 3.901 | 3.192 | 2.884 | 42.2 |
| l2 (s) | walk + inversion | 3.915 | 3.261 | 2.922 | 61.1 |
| l4 (s) | walk + turn | 3.920 | 3.213 | 2.910 | 63.1 |
| l5 (s) | walk + both | 3.915 | 3.261 | 2.922 | 62.8 |
Anchors per second depend on how many runs shared the machine and are not like for like.

**Long run (t1s continued):** 2.408 at 98,304; 2.249 at 196,608; 2.062 at 294,912; 2.004 at
393,216. Bits per byte keep falling with no sign of a floor.

- **Best setting so far: rates x2 with the full slice (s6), 2.260.** Second seed owed.
- **Wave 64 (w64): failed experiment at equal anchors** (2.355 against 2.290 for wave 32, both at
  rates x2). It ran faster, so at equal wall time it may be level or ahead; the speeds above were
  taken under different load, so this is not settled. *Tuning arm:* w64 and s2 alone on the
  machine, compared at equal seconds.
- **Raw rows (r0): failed experiment** (2.507 against 2.408). Giving every byte of a 512 window
  its own row is worse than pooled rows over 4,095 bytes, so pooling is not what hides far context.
- **Walk arms (l1 to l5): failed experiments at equal anchors** (0.37 to 0.41 worse than the
  sweep). *Failure hypothesis:* a walk trains 7 of 19 tiles per anchor, so each tile receives
  about a third of the updates; the comparison at equal tile-updates has not been made. l2 and
  l5 are identical to three decimals at every checkpoint, which suggests the turn setting has no
  effect once inversion is on; to be checked in code. *Tuning arms:* walk with rate scaling off
  and rates x2; walk compared at 3x the anchors.
- **Seven tiles (g7): 0.156 worse than 19 tiles at equal anchors, at several times the speed.**
  The tile-count dial works end to end. *Tuning arm:* g7 with rate scaling off, compared at equal
  seconds.
- **Not run:** 37 tiles (my config error: `connected evaluation budget must be in 10..=600
  seconds`; the queue halted on it), rates x8 (behind the halt), N = 128 (stopped by the owner's
  512 MiB commit cap, as were waves of 128 and 256).

**Pair set (story-360-v5) at 98,304:** s2 word order 53, mirrored families 28 to 31 of 60; s6
word order 54, mirrored families all exactly 30 of 60. Both context-blind.

**Long run at 393,216 anchors (2.004 bits per byte), story-360-v5:** word order 52; agreement
30 (0 both correct); reference 30 (1); cause and effect 30 (1); contrast 30 (0); completion 30
(0). Attention probe: 35.7% effective rows on average; the five most selective heads span 28 to
30 of 116 rows and all peak at 0 to 3 bytes. **Four times the anchors lowered bits per byte by
0.40 and moved no mirrored family.** More of the same training is a failed route to the gate at
this horizon; the horizon in the gate (393,216) is now exhausted for this setting.

### 23.8 Owner ruling on the signal, and what the training text offers (2026-11-30)
**Ruling (owner):** a training signal is not accepted as honest unless it rewards far lookups as
well. Applied as: (1) the loss or the anchor choice must contain a part that only improves when
far context is used; (2) no arm is recorded as an improvement on bits per byte alone; the far
gain (bits with the last 16 bytes only, minus bits with the full window) and the mirrored pair
families are reported beside it. The owner also allowed the run owner's commit cap to be raised
for wave runs (`--child-commit-limit-mib`, default 512, queue key `commit_mib`).

**Critiques.** The match row was rejected (a literal-continuation lookup raises both members of
a mirrored pair equally). Deep rows never tested contextualised keys at distance (`MAX_ROWS = 32`
keeps them within 32 bytes); far deep rows are being built (`exp/farkeys`). Residual credit over
a shared-weight near predictor was rejected (the two objectives pull the same weights in opposite
directions; test-time scoring changes). Ranked signals: anchors weighted toward near-model
surprisal; mined mirrored pairs as a batch fraction; residual over a count table; contrast with
swapped far context (can be gamed by style).

**Counts on the training text** (`scripts/honey_far_headroom.py`, 21.0 MB, 26,247 stories; the
held-out text is not read):
- A count model on the last 16 bytes, with backoff, reaches 1.125 bits per byte (optimistic: its
  counts include the whole text). The model is at 2.0. **Next-byte loss still has about 0.9 bits
  per byte to gain from near context alone, so it will not reward far lookup for a long time.**
  This is why bits per byte fell for 393,216 anchors with no far use.
- A within-story copy predictor adds only 0.023 bits per byte on top of that count model.
- Mined mirrored material is plentiful: 626,462 sixteen-byte contexts occur with two or more
  continuations (24.3% of positions); by a crude test (the true next word occurs earlier in its
  own story), 12.5% to 38.6% of contexts are decidable from far context. Decidable cases are
  mostly in-story references (a name, a repeated noun).
- First bytes of words carry 52.7% of the bits on 20% of the bytes; capitalised mid-sentence
  words cost 5.3 bits each.
Next arm: a fraction of each wave's anchors drawn from decidable mined contexts (at most a few
per context, so common contexts do not dominate), on top of far deep rows.

### 23.9 Far deep rows and mined-anchor weighting: first arms (2026-11-30 to 2026-12-01)
Builds: far deep rows (`exp/farkeys`: `deep_rows: R, deep_far: true`, previous-tile outputs at the
log-span positions 34 to 183 bytes back for R = 32; reviewed, fixes applied); mined-anchor loss
weight (`exp/faranchors`: `data.mined_anchors {path, weight, normalise}`, 285,078 positions =
1.357% of the stream; reviewed, fixes applied); both merged in `exp/farcombo` (251 library tests
pass). Owner commit cap is a per-run option (`--child-commit-limit-mib`, queue key `commit_mib`).
All arms on rates x2 + full slice unless noted; held-out bits per byte at 98,304 anchors;
story-360-v5 mirrored families of 60.
| Arm | Bits per byte | Mirrored families | Word order |
|---|---|---|---|
| s6 seed 7 / seed 8 (reference) | 2.260 / 2.273 | 28 to 31 | 54 / 47 |
| rates x8 (s7) | 2.476 | not scored | |
| far rows detached, wave 32 | 2.348 (partial evaluation) | 29 to 30 | 55 |
| far rows with credit, wave 64 (10.7% credited) | 2.332 | 29 to 31 | 50 |
| plain wave 128 | 2.419 | not scored | |
| far rows with credit, wave 128 (36.4% credited) | 2.421 | not scored | |
| mined weight 16 | 2.601 | 29 to 31 | 43 |
| far rows + mined weight 16 | 2.619 | 30 (all five) | 43 |
- **Far deep rows: failed experiment in this form.** Gates opened (0.0 to 0.5 per tile), all 32
  rows present, 4% to 7% of attention mass on 19% to 20% of the rows; no gain against the matched
  baseline at wave 128 (2.421 against 2.419); mirrored families at chance. Training loss on
  mined positions is the same with and without far rows (2.702 against 2.703), so the far keys
  bought nothing on the bytes they were built for. *Failure hypotheses:* the rows are tile k-1's
  outputs, which R0 showed are 98% the input embedding, so a far row is close to the raw byte at
  that position and carries no summary of its neighbourhood; one row per span samples a single
  byte of a 2 to 64 byte span; credit reaches at most 36% of rows under the 256 MiB wave bound.
  *Tuning arms:* far rows taken from the last path tile at that position (the deepest state);
  far rows that are a pooled mean of outputs over the span; R = 48.
- **Mined-anchor weighting: failed experiment at weight 16.** Costs 0.34 bits per byte and word
  order (43 against 47 to 54); mirrored families at chance. Mined positions remain much harder
  (train loss 2.70 against 2.03) and did not become learnable by being weighted. *Failure
  hypothesis:* weighting raises the reward for a lookup the model has no way to express; the
  missing piece is on the input or attention side, and the signal cannot create it. Weight 4 and
  64 arms are running to complete the curve.
- **Larger waves cost bits per byte at equal anchors** on this setting: 2.260 (wave 32), 2.419
  (wave 128). Wave 256 with far rows is not admissible: activation estimate 346 MiB against the
  256 MiB wave bound, with either slice mode. Wave 128 is the largest credited far-rows arm the
  memory rule allows.
- Rates x8: failed experiment (2.476); x2 stays the best rate.

### 23.10 Remaining arms, deepest-state keys, and the reflection (2026-12-01)
| Arm (rates x2; 98,304 anchors) | Bits per byte | Note |
|---|---|---|
| far rows + mined weight 4 | 2.306 | pairs not scored |
| far rows + mined weight 16 | 2.619 | pairs at chance, word order 43 |
| far rows + mined weight 64 | 3.144 (partial evaluation) | pairs not scored |
| plain wave 256, windowed slice, cap 4,096 MiB | 2.625 | against 2.290 at wave 32; about twice the anchors per second |
- Mined-weight curve complete: cost in bits per byte rises with the weight (0.04, 0.34, 0.88); no
  scored arm moved a mirrored family. Wave 256: failed experiment at equal anchors.
- **Deepest-state keys** (`exp/deepkeys`, `deep_source: "final"`: the far row at offset j is the
  final routed state of position p-j, one vector per position, detached, written once; every
  tile including the first reads them; R up to 83 rows = reach 3,877; waves above 34 refused;
  reviewed and approved). Arms at R = 32 and R = 48 reached only about 10,900 anchors before
  their wall limit: the machine was saturated by other work (0.2 to 1.1 anchors per second).
  Gates had opened to 0.01 to 0.28 by then. No result yet.
- **Interference probe** (`exp/interfere`, `probe-interference`): written, not yet built or run.
- **Critique of two opposing waves with agreement filtering:** agreement between unrelated
  stories favours local statistics and would damp context-specific far-lookup gradients; only
  per-coordinate masks or projections survive Adam; two cursors need a second cache, anchor
  counter and restart bookkeeping. Measure first with the probe; if mined gradients conflict
  with the ordinary mean, test protecting that component in one stream.

**Reflection.** Nine interventions (anchors, rates, wave size, deep rows, trace memory, raw
rows, far rows detached and partly credited, mined weighting) changed bits per byte and none
moved a mirrored family. Each added an input or re-weighted the signal; none gave the writer of
a key credit from the reader that later used it. That cross-position credit is how lookup forms
under end-to-end training, and tile-major waves make it unreachable even within a wave for a
final-state key. **Delayed key credit** (the reader's adjoint stored beside the key, delivered
to its writer later through the correction predictor) is the component that addresses it.

**Process changes (owner accepted 2026-12-01):**
1. The variable-distance copy task is the inner loop: an idea must improve it before it gets a
   stories arm. Run on 7 tiles; add a small binding task shaped like the pair families.
2. Deepest-state keys on that task first; stories arms resume only if lookup shows.
3. Build delayed key credit; test on the same task.
4. Run the interference probe when the machine is quiet.
5. Dry admission check for every config before queueing; one arm at a time on a shared machine.
The earlier pre-set test (far rows on the copy task) was skipped; four queue halts were config
errors an admission dry run would have caught.

### 23.11 Interference probe: wave gradients are almost orthogonal (2026-12-01)
`probe-interference` (`exp/interfere`, binary `interfere-6f53e4214238`; probe tests not yet run)
on s6 at 98,304 anchors, 64 waves, exact per-position tile gradients folded into group sums;
cosine and sign agreement averaged over the 19 tiles:
| Pair of gradient sums | Cosine | Sign agreement |
|---|---|---|
| A: two halves (16 + 16) of one wave, same story | +0.053 ± 0.015 | 0.515 |
| B: half-waves from different stories | +0.021 ± 0.007 | 0.506 |
| C: shuffled split (noise baseline at 16) | +0.032 ± 0.009 | 0.508 |
| E: full waves (32) from different stories | +0.039 ± 0.011 | 0.510 |
| D: mined positions against ordinary, same wave | +0.021 ± 0.010 | 0.507 |
| D: mined against mined, two stories | +0.019 ± 0.006 | 0.503 |
Mined positions: gradient norm 1.13x ordinary; opposing the ordinary sum 43% of the time.
- **Two independent waves agree on about 4% of their gradient.** Each wave-32 step is dominated
  by per-position noise; the shared direction is a small fraction. Same-story halves are barely
  above the shuffled baseline.
- **Agreement filtering has nothing to act on at this wave size:** sign agreement is a coin flip
  (0.50 to 0.52), so a sign mask would zero about half the coordinates at random; mined
  gradients neither align with nor oppose the ordinary direction, and mined positions in two
  stories share no direction. The two-wave interference update is a failed idea at wave 32 by
  the pre-set reading. *What could change it:* the same probe on sums over many waves (does a
  shared direction appear at 256 to 1,024 positions), and on a checkpoint that has a working
  lookup (proxy task with oracle keys).
- *Implication to test:* with this little shared signal per step, averaging matters. Arms:
  evaluate an average of recent weights (no training change); accumulate several waves per
  step with the rate raised in proportion (wave 128 and 256 were run at the wave-32 rate).

### 23.12 Forecast probe, two literature strands, and the first proxy arms (2026-12-01 to 2026-12-02)
**Forecast probe** (`scripts/honey_forecast.py`, greedy 32-byte continuations, s6 at 98,304
anchors, 60 mined and 60 ordinary positions, full window against the last 16 bytes only):
| Set | First-word accuracy, full / short | Mean exact-match length, full / short |
|---|---|---|
| Mined (far-determined) | 0% / 0% | 0.08 / 0.12 bytes |
| Ordinary | 10% / 8% | 0.50 / 0.37 bytes |
- **The greedy forecast is wrong at the first word almost always** (first-word mismatches are 56
  of 60 mined, 52 of 60 ordinary) and full context does not beat 16 bytes (paired z = 1.3 at
  best). Forecasts collapse into repeated words. A forecast-driven training signal built on
  this checkpoint would train on wrong text; first-word accuracy is kept as a standing readout.
- Owner correction (2026-12-01): read "forecast" as the optimizer's projection (Adam's first
  moment, or a projection through other tiles and groups), not as decoded text. Built, unrun:
  `connected.adam_beta1` / `adam_beta2` with forecast telemetry (`exp/adamk`).

**Literature** (raw notes in the sibling repo, `.omc/research/far-lookup-literature-20261201.md`
and `biology-and-metric-literature-20261201.md`; the second file read no paper verbatim and
its items are unverified):
- Best-supported explanation of the pattern: keys lack composition. Content lookup needs a key
  that encodes "what preceded this token", built by an earlier layer and trained end to end
  (Bietti 2023: about 55% recall with one layer against over 99% with two). Our window rows
  are a byte embedding plus a three-byte mix, and far-row keys are detached.
- Long plateaus before lookup forms are expected (Edelman 2024; Reddy; Singh 2024), and
  next-token loss is a poor readout of context use (Khandelwal 2018; Sun 2021).
- Biology strand: conductance with a floor reinforced by flux (Physarum), bounded pheromone
  (MAX-MIN), synaptic caching (Li and van Rossum 2020). Candidates for routing far gain as a
  resource once a working lookup exists; none tested.

**Proxy tasks** (`scripts/honey_proxy_corpus.py`; `work/corpora/copyfar`, `work/corpora/bind`;
7 tiles; held-out bits per byte; context-blind level and generator optimum in the header):
| Arm | copyfar (blind 4.593, optimum 4.331) | bind (blind 0.423, optimum 0.373) |
|---|---|---|
| Baseline | 4.703 at 49,152 | 0.524 at 196,608 |
| Far rows, previous tile (R = 32) | 4.667 at 196,608 | 0.584 at 196,608 (0.556 at 163,840) |
| Far rows, deepest state (R = 32) | 4.703 at 49,152 | 0.533 at 196,608 |
- **No arm has reached the context-blind level on either task**, so none has been asked the
  lookup question yet and the arms cannot be ranked. Bits per byte is the wrong readout here
  (about 3% of bytes are far-determined); answer-span accuracy against a same-length
  distractor is being added (`scripts/honey_proxy_score.py`).
- Deepest-state gates opened (0.08 to 0.20 on bind) with no gain in bits per byte, the same
  signature as the stories far-row arms.
- Next: copyfar baseline and deepest-state at 196,608; oracle-key and final-plus-next-byte key
  arms (`exp/keycheck`) on both tasks, read by answer-span accuracy. Oracle keys decide
  whether the reader or the keys are the limit.

### 23.13 Answer-span scores, oracle keys, optimizer arms, and what the walk arms tested (2026-12-02 to 2026-12-03)
**Answer-span accuracy** (`scripts/honey_proxy_score.py`; fresh generator seed, true answer
against a same-length distractor; 7 tiles, 196,608 anchors; chance is about 50%). "In record":
the distractor is another payload or object of the same record. "Absent": the distractor never
appears, so preferring any string seen earlier would score 100%.
| Arm | Far-copy in record | Far-copy absent | Binding in record | Binding absent |
|---|---|---|---|---|
| Baseline | 112/226 | 189/374 | 61/127 | 36/72 |
| Far rows, previous tile | 36/72 | 66/128 | 60/127 | 38/72 |
| Far rows, deepest state | 111/226 | 199/374 | 64/127 | 33/72 |
| Oracle keys (6 context bytes + next byte) | 107/226 | 189/374 | 91/184 | 58/113 |
| Final state + next byte | 107/226 | 196/374 | 89/184 | 60/113 |
Held-out bits per byte for the last two rows: far-copy 4.672 and 4.669, binding 0.553 and 0.541
(context-blind 4.593 and 0.423).
- **No arm shows far lookup, including the oracle-key arm.** The largest deviation is 199/374
  (1.2 standard errors). Even the copy-anything case is at chance.
- **Reading (WITHDRAWN 2026-12-03, see correction below):** ~~with keys supplied from the text
  itself the reader still learns no lookup in 196,608 anchors, so key quality is not the only
  limit; the reader's training signal is.~~
- **Correction, 2026-12-03 (design review of `exp/farsignal`).** The far-row arms could not have
  shown lookup, for reasons unrelated to the reader. (1) Coverage: with `deep_rows: 32` the far
  rows sit at 32 fixed single positions, offsets 34 36 .. 48 51 .. 66 70 .. 173 183
  (`connected_deep_far.rs:20-31`, widths `max(1, dist/16)` from `connected_landmark.rs:90-101`),
  so reach is 183 bytes and density falls from 1/2 to about 1/10. Far-copy answers sit about
  60-219 back and binding answers 40-250 back: roughly 13-15% of answers have their source on a
  row at all (hand-derived, not simulated). Perfect use would move in-record accuracy from 50%
  to about 56%, some 2 standard errors at these item counts. (2) Key design: the oracle code is
  a hash of the n bytes before the source plus its next byte, matched all or nothing
  (`connected_deep_oracle.rs:46-50`). On binding neither n = 6 (the key `a has ` fits about 15
  names) nor n = 16 (takes in the previous object or filler) can match; on far-copy n = 16
  takes in filler and never matches. (3) Far rows are never in the reader's wave (offsets start
  at 33, wave index at most 31), so their correction is always dropped. The data neither show
  nor rule out a limit in the reader. The 16-byte binding arm scored 88/184 and 59/113 and is
  uninformative for the same reasons.
  Caveat for binding: 6 context bytes cover only the last letter of the name (16-byte arm
  queued). Rows were detached (`deep_rows_credit: false`) in all of these arms.
- First launch of the oracle and next-byte arms failed before the first wave: evaluation
  samples are free generation, which has no target byte. Evaluations of such runs now skip
  samples (`samples_refused_by_deep_source`); the run-entry test covers both sources.

**Optimizer arms** (`exp/keyadam`, s6 setting, 98,304 anchors, 19 tiles):
| Arm | 65,536 | 98,304 |
|---|---|---|
| beta1 0.9 (default) | 2.457 | 2.260 (bit-identical to s6) |
| beta1 0.99 | 2.665 | 2.390 |
| beta1 0.99, `adam_rate_match` | 2.783 | 2.604 |
- **A longer first moment is a failed experiment at this setting**, with and without the
  step-size correction. Telemetry at the default, mid-run: the first moment's cosine with the
  next gradient is -0.01, consecutive gradients -0.004, step signal over its noise floor 1.02.
  A tile's own gradient history does not predict its next gradient at wave 32.
- This arm is not the owner's forecast (2026-12-03: a region-held, learned prediction of the
  next geometrically distinct tile set's transformations, trained on its error, sampled, and
  entering the applied update; with weight transformations swapped across groups and bytes
  routed non-monotonically: different paths, early exit, different directions).

**What the walk arms (23.7) tested.** One route per wave shared by all 32 positions
(`connected_tile_wave.rs:82`), exactly 7 tiles, halting never legal
(`connected_walk_route.rs:127`); l1, l2 and l5 all used `walk_visits: 7` and differed in
`route_inversion` / `route_turn`. The turn needs wedge charge x 6 above 1.96 and the logged
charge peaked near 1.11, so it never fired: l2 and l5 computed the same routes. The arms also
ran at the older rates with rate scaling on (fair reference 2.516, not 2.260) and trained
about a third of the tile updates per anchor. They are not a test of per-byte paths or early
exit. Queued: `walk_visits: 19` on the s6 setting. Per-position routes with learned early exit
in the wave trainer are unbuilt; the older per-position route is `core_route.rs` (`exp/routing`).

### 23.14 Per-byte routes with learned early exit: first results (2026-12-03)

Three opt-in builds exist on branches forked from `exp/keyadam`, each designed, criticised,
built, independently reviewed and fixed before one test sweep: `exp/byteroute` (per-byte
routes, `route_training: "byte"`), `exp/routesig` on top of it (route signals: value table,
far gain with placebo, content prior, agreement telemetry, signal log) and `exp/farsignal`
(match-pointer far rows, attention target, measure-only predictor of the dropped far-row
correction). Designs are in each worktree (`EXPERIMENT.md`, `SIGNALS.md`). The fix rounds have
not been re-reviewed.

**Results on the s6 setting (held-out bits per byte; one seed).**

| Arm | 32,768 | 65,536 | 98,304 | Tile visits per position |
|---|---|---|---|---|
| Fixed sweep (s6) | 2.922 | 2.457 | 2.260 | 19 |
| Byte mode forced onto the sweep path (`br-a0`) | 2.922 | 2.457 | 2.260 | 19 |
| Shared walk, 19 visits (`wk19`) | 3.028 | 2.610 | 2.422 | 19 |
| Per-byte free exit, min 4 (`br-b`) | 3.211 | 2.786 | 2.641 | 6.2 to 7.1 (evaluation) |

- **Machinery.** The forced-path arm reproduces the sweep at all three checkpoints, on the
  GPU, so the ragged forward, backward and one-step-per-touched-tile path are exact.
- **Free exit is worse per anchor and better per tile visit.** At 98,304 anchors it loses
  0.381 to the sweep. It also spent about a third of the tile visits: 98,304 anchors at about
  6.5 visits is roughly the visits of the sweep at 32,768 anchors, where the sweep scores
  2.922 against 2.641. This is one seed and the visit count is an evaluation-route figure, so
  the per-visit reading is a lead, not a result. Wall time did not improve (18.6 anchors/s).
- **The route policy barely moved.** Halt probability where legal went 0.33 to 0.29 and
  executed entropy stayed near 1.2 from the first to the last interval; evaluation visits
  rose 6.2 to 7.1. Positions took about 24 distinct tile sets per 32 and no tile went
  untouched. The routes are close to the initial policy, so this arm measures "random-ish
  short routes", not learned routing. That is the case for the route-signal arms.
- **Not yet run:** direction-only at full coverage (`br-a2`), exit cost (`br-c`), every
  route-signal arm and every far-read arm. A stray character in the queued binary paths
  halted the queue for eight hours on 2026-12-03; it was restarted at 16:44.

**Far-read arms with match-pointer rows (2026-12-03, `exp/farsignal`, 196,608 anchors).**
The oracle row (source hidden state plus the next byte) is added at the nearest earlier match
of the current 4-byte (far-copy) or 10-byte (bind) context, with its true distance.

| Task | Baseline | Pointer rows (c1) | Decoy rows (c2) | Answer spans, pointer correct (c1) |
|---|---|---|---|---|
| Far-copy | 4.668 | 4.673 | 4.672 | 37 of 72 |
| Bind | 0.524 | 0.525 | 0.527 | 41 of 100 |

- The pointed row carried the correct next byte in 890 of 972 training checks (far-copy) and
  4,310 of 4,754 (bind), so coverage (23.13 correction) is no longer the limit.
- Attention mass on the pointed row stayed between 0.028 and 0.036 for the whole run on all
  four arms; uniform over the 33 far rows is 0.030. The reader never learns to select the row
  that holds the answer, and far gain on covered positions stays within noise of zero.
- Reading: with the answer present and addressable, the next-byte loss alone gives the
  reader's key and query matrices no usable signal to select a far row. Arm c6 (oracle pointer
  rows plus the tile-local attention target, `pointer_aux: 0.1`) was added to test that
  directly and runs ahead of c4 and c5.

**Attention target: selection is learned, use is not (2026-12-04).** Remaining far-read arms
at 196,608 anchors. "Target" is the tile-local attention target `pointer_aux: 0.1` on the
reader's key and query matrices.

| Arm | Bind: attention on pointed row | Bind bits/byte | Bind answer spans (pointer correct) | Far-copy bits/byte | Far-copy answer spans |
|---|---|---|---|---|---|
| Baseline | n/a | 0.524 | n/a | 4.668 | 112 of 226 |
| c1 oracle rows | 0.03 | 0.525 | 41 of 100 | 4.673 | 37 of 72 |
| c6 oracle rows + target | 0.5 to 0.65 | 0.529 | 43 of 100 | 4.671 | 35 of 72 |
| c3 deepest-state rows | not read | 0.541 | not scored | 4.667 | not scored |
| c4 deepest-state rows + target | about 0.6 | 0.528 | not scored | 4.669 | not scored |
| c5 target only, no pointer row | 0.13 to 0.15 | 0.526 | not scored | 4.669 | not scored |

- The target moves attention on the pointed row from uniform (0.03) to above 0.5 on bind
  within about 65,000 anchors (0.2 by 17,000); far-copy is noisier (0.04 to 0.2 in c6, up to
  0.70 in c4).
- Far gain on covered positions stays at 0.00 to 0.03 nats and answer spans stay at chance.
  The reader selects the row that holds the answer and the prediction does not change.
- Reading: selecting a far row and using what is read are separate credit problems. A local
  target solves the first. Nothing yet trains the consumers of the read value.
- The S2 predictor of the dropped far-row correction explained no variance in real runs
  (cosine 0.012 and 0.001, explained variance about 0), so injection is not justified.

**Route-signal arms (s6 setting, 98,304 anchors, one seed).** Free exit 2.641; telemetry-only
control 2.641 (identical); exit cost (`br-c`) 2.636; far-gain reward 2.640; far-gain placebo
2.618; value table 2.611; value table with bonus 2.605; content prior 2.625; direction only at
full coverage (`br-a2`) 2.318 against sweep 2.260 and shared walk 2.422. Measured far gain at
exit is about zero, so the far-gain reward has nothing to select on; the placebo beating the
real reward by 0.022 puts single-seed noise for these arms above the 0.005 band assumed.

**Owner direction (2026-12-04):** "another way to simulate backprop is to do local anchors
multiple times allowing tiles is by doing local training driven by look ups by existing
weights that have endured training on the pass they are on - maybe using the shared memory
region as well as the look up data from nearest weight measurement neighboors in other areas
could drive the work". Next build: repeat passes on the same anchor, on the c6 setting, so
consumers of the far read train against the already-updated reader.

**Correction, 2026-12-04: "attention on the pointed row" was the share among far rows only.**
`pointed_deep_mass` is `q[pointed]` with `q = w / total` over the deep rows
(`connected_farsignal_aux.rs:32-34`), before the shared scalar gate. The probability the
forward uses is `g * exp(s) / (W + g * D)` (`attention.rs:197-209`). Total gated far mass
(`deep_mass`) and gate at the end of each run: bind c1 0.081 at gate 0.228; bind c6 0.151 at
gate 0.096 (gate fell from 0.137); bind c4 0.025 at gate 0.053; far-copy c6 0.109 at gate
0.163. So the pointed row's real attention in bind c6 is about 0.15 x 0.6 = 0.09, against
about 0.002 in c1: a real rise, but the read is a tenth of the mix, not half. One scalar gate
is shared by the pointer row and the 32 other far rows, and it closes when the target is on.
Under `anchor_exact` the reader's value and output matrices, the FFN, later tiles and the
readout already receive the exact gradient through the read, scaled by that probability; the
read is diluted, not stale. Next build therefore puts a gate-exempt pointer row (and the
effective-probability telemetry) ahead of repeat passes.

### 23.15 Open pointer gate: first far read that reaches held-out, and far-signal headroom (2026-12-04 to 2026-12-05)

**Build.** `connected.farsignal.pointer_gate: "open"` (exp/farsignal `2f2e78f`, binary
`farsignal-d30af484ad20`): the pointer row has constant gate 1, the other far rows keep the
learned shared gate, and the row survives a shared gate of 0. The critic rejected the first
plan (a zero gate dropped every deep row structurally; repeat passes cut from the build; a
learned separate gate deferred; decoy must use the same gate mode; success criterion fixed
in advance: answer spans clearly above 43 of 100 where the pointer is correct, decoy at
chance, positive far gain). Independent review: no blockers. New telemetry
`pointed_effective_mass` (the probability the forward uses) and `window_mass`.

**Proxy results (7 tiles, 196,608 anchors, one seed; held-out bits/byte).**

| Arm | Far-copy | Bind | Real attention | Far gain, covered (nats) | Answer spans, pointer correct |
|---|---|---|---|---|---|
| Baseline | 4.668 | 0.524 | - | - | - |
| Shared gate + target (c6) | 4.671 | 0.529 | ~0.09 | ~0 | 35/72, 43/100 |
| Open gate + target (g1) | 4.473 | 0.509 | 0.45 | 1.4-7.0, 0.1-1.0 | 146/146, 170/192 |
| Open gate + target, decoy | 4.666 | 0.517 | 0.02 | 0.00 | -, 43/100 |
| Open gate, no target (g0) | - | 0.520 | 0.05 | 0.0-0.3 | - |

The criterion is met on both tasks. Far-copy fresh-payload spans are 254/254. The attention
target is still required with the gate open. These are handed rows (`deep_source: "oracle"`,
the answer byte is coded in the row): the result shows the value path carries a far read once
the row is not diluted by the shared gate, not that the model learns the row content.
Attention plateaus near 0.45; the telemetry is a mean over heads
(`connected_farsignal_aux.rs:70-74`) and the target only selects among deep rows, so the
plateau may be half the heads staying local (per-head telemetry not built).

**Headroom on training text** (`scripts/honey_pointer_headroom.py`, train text only): bits
per byte one far match pointer (distance 34..=reach) saves over an order-k count model with
the mixing weight fitted after the fact (upper bound). TinyStories: 0.053 (n 4, reach 512)
and 0.048 (reach 4,095) against order 5 at 1.585; 0.081 and 0.089 against order 3. Mixed
TinyStories + WikiText: 0.127 and 0.208 against order 5 at 2.295; 0.135 and 0.220 against
order 3. Coverage 0.36 / 0.67 and precision 0.63 / 0.62 on TinyStories at n 4. TinyStories
holds little far signal (about four times the 0.013 seed noise of the s6 reference); the mixed
corpus holds three to four times more and rewards reach.

**Critic on the real-text matrix (2026-12-05):** no leak found (matcher and oracle row use
no byte at or after the reader's target, `connected_farsignal_match.rs:85,139,160-164`,
`connected_deep_oracle.rs:46-49`); the bar for a pointer arm is "far rows on, pointer off",
not the reference without deep rows; second seed for any real-text gain under 0.03; a larger
target weight cannot lift the plateau. The matcher's joined-stream risk is cleared by
training telemetry on TinyStories: coverage 0.35 and precision 35/56, matching the direct
measurement.

### 23.16 The far read does not move the gate; what selection needs (2026-12-05 to 2026-12-06)

**Verdict.** The learned-row far read lowers held-out bits per byte on TinyStories on two seeds and
leaves the story pair set unchanged. Under section 23.8 it is **not recorded as an improvement**.
The byte-match pointer line is closed for tuning; the three match-length arms were dropped unrun.

**Pair set (story-360-v5, seed 8, 98,304 anchors, direct `hexweave score` in 30-item chunks).**

| Family | Learned row (2.195) | Reference (2.273) | Gate |
|---|---|---|---|
| word_order | 43/60 | 48/60 | 36 |
| pronoun_agreement | 30/60 | 30/60 | 39 |
| reference | 31/60 | 30/60 | 36 |
| cause_effect | 27/60 | 29/60 | 39 |
| contrast | 31/60 | 30/60 | 36 |
| completion | 31/60 | 29/60 | 36 |
| total | 193/360 | 196/360 | 270 |

No pronoun item changed outcome. Mean good-over-bad margin: word order +3.20 vs +5.90 bits; every
mirrored family within 0.3 bits of zero on both checkpoints. The objection in 23.8 (a continuation
lookup raises both members of a mirrored pair equally) held. The reference is itself at chance on
four families, so the far read is not the first-order gap.

**TinyStories, held-out bits per byte at 98,304 anchors** (`*` = held-out pass cut short).

| Arm | Seed 7 | Seed 8 |
|---|---|---|
| reference (s6) | 2.260 | 2.273 |
| far rows only, pointer off (ts-a0) | 2.281 | |
| handed pointer, oracle rows (ts-g1) | 2.261 | |
| handed pointer, decoy (ts-g1d) | 2.353 | |
| learned row `final_next` (ts-g2, ts-g2s8b) | 2.226 | 2.195 |
| learned row, decoy (ts-g2d) | | 2.350* |

The first seed-8 attempt (ts-g2s8, 2.177*) is superseded. Partial passes came from machine
contention; on short proxy runs the `partial` flag is set by sample generation alone
(`connected_eval.rs:195-200`), so read `heldout_budget_exhausted`, not `partial`.

**Bind proxy, 196,608 anchors, baseline 0.524.** Only one cell works.

| Arm | Score | Attention on answer row | Far gain (nats) |
|---|---|---|---|
| pointer + target, other rows behind the shared gate (g1) | 0.509 | 0.44 | 0.3-0.5 |
| same, `final_next` rows (g2; g2s2 reproduces on the new binary) | 0.500 | 0.67 | 0.49 |
| every row at gate 1, no pointer, oracle rows (p1o) | 0.524 | 0.007 | 0.02 |
| every row at gate 1, no pointer, `final` rows (p1) | 0.544 | | 0.005 |
| every row at gate 1 + pointer row + target 0.1 (m4) | 0.523 | 0.35 | 0.02 |
| same, target 0.5, 98,304 anchors (m5) | 0.607 at 98k | 0.34 | 0.04 |

Far-copy agrees: every row at gate 1 with no pointer gives 4.672 against baseline 4.668 and the
handed pointer's 4.473. So: (a) holding the gate open does not produce selection; (b) with a
target and every row open the tile learns selection (share among far rows 0.56) and still gets
no benefit; (c) the working cell needs the answer row admitted while the others are kept out. The
shared gate's closing was protective as well as starving. Why (b) fails is not established (the
early-phase reading, that the value pathway learns to ignore far rows while they are mostly
unhelpful, is untested; the target weight is a weak lever under per-tile Adam).

**Credit rank (measure-only, `connected_farsignal_credit.rs`, hook in `gate_gradient`).** Share of
(position, head) where the matcher's row ranks first by `-dL/d(attention)`, chance 0.030: no
scaffold 0.031 (z +0.06), working scaffold 0.07 (z +0.4), decoy 0.027 (z 0.00). Pre-set bar was
0.15 and z 1. A target built from the first-order gradient was **not built**.

**S2 predictor re-measure** (gate fixed, attention on the row 0.70): cosine 0.00, explained
variance 0.0. The earlier null was not caused by the closed gate.

**Builds on `exp/farsignal`** (each: separate author and reviewer, review verdict "approve with
fixes", one sweep; last sweep 285 library tests plus integration).
`fb7067e` generation with far rows (late-filled next byte) and per-tile-head telemetry;
`81882c0` `deep_gate: "open"`; `4ac303a` credit rank and `pointer_measure`;
`97c6d59` `pointer_aux_until` (built, unused: the open gate it relies on gives no benefit).

**Designs stopped before a build** (files in `.omc/research/`, each with its critic verdict):
multi-length pointer; per-head far bias alone; hindsight target from the loss gradient; exact
per-row counterfactual; state-match pointer (expected to reduce to a soft byte match; if revisited,
do it offline with order-k and short-suffix nulls and a pair-item probe first); wave accumulation
(mostly repeats the larger-wave runs; two wave-64 rate arms queued as the no-code test).

**Outside critique (2026-12-05)** was right on: the scaffold trap, the missing pair-set score, the
S2 re-test, and the CPU attention path for far rows (`attention.rs:130-134`; a far-row checkpoint
scores a 30-item chunk in about 290 s against 9 s for the reference).

**Samples.** Reference and learned-row samples are both word-shaped story fragments without
sentence sense. The owner reads the learned-row sample as smoother continuous grammar; a larger
batch is being drawn to quantify it.

**Still handed:** row selection (byte match), admission (one row exempt), the attention target.
**Next:** arms that change the training signal for every position, already queued on TinyStories:
dense supervision at wave 32 (`tail_queries` 4 and 8), wave 64 at scaled rates, and a
same-binary reference. Judge each on the pair set first, bits per byte second.

**Failed-experiment hypotheses to revisit:** (1) far rows help only if the value pathway meets
useful far content early: test by admitting rows on a schedule; (2) binding needs a signal that
differs between the members of a pair, which no continuation row provides.
