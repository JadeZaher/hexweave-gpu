# HONEY charter

The project monitor (`~/.claude/agents/honey-monitor.md`, haiku) checks the work
against this file and writes `work/monitor/BOARD.md`. Change the charter here, not in
the monitor.

## Goal
A competitive byte-level language model, trained locally on one RTX 4060 under a
fixed memory bound. Publication is secondary.

## Principles
1. Geometry: the hex mesh, ring depth and wedge groups carry structure; a design
   choice should say which geometric fact it uses.
2. Statistics: decisions rest on measured per-tile signals and on differences larger
   than the measured noise band.
3. Locality: credit, memory and ownership stay bounded and local; no change may
   require holding the whole model's training state at once.
4. Lambert vortices: dynamism comes from the Lambert plasticity dial, which tiles are
   moving and which have settled, not from fixed schedules.
5. MXFP4: 4-bit weights are part of the design; every result has an FP32 twin until
   parity is shown on more than one seed.
   Sequencing (owner, 2026-11-29): the search for a candidate runs in FP32. Quantization is
   applied after training, to the first candidate that forms sentence-level reasoning over a
   reasonable training horizon at a competitive number of anchors, using a per-tile capacity
   setting (`docs/HONEY-GROUPS.md` 22.1). Training-time 4-bit twins are not required before then.
6. Memory bound: four CPU threads, 1 GiB device reserve, 12 GiB owned-tree RSS
   ceiling (`AGENTS.md`). The bound is part of the goal: performance gains are made inside it
   (bounded tile residency, one tile's weights on the device, bounded held activations);
   relaxing it to go faster is out of scope (owner, 2026-11-29).
   What is fixed is the dial, not the model: tile shape (width, FFN, heads) and tile count may
   change freely as long as a memory dial always exists and is honoured, so that memory in use
   is set by the dial and never by the size of the model (owner, 2026-11-29).

## Data (owner, 2026-11-29)
The candidate search trains on the stories-only corpus (`work/corpora/tinystories`). The mixed
stories-and-encyclopedia corpus returns after a candidate passes the sentence-level reasoning
gate, as an experiment in its own right. Milestone figures below were measured on the mixed
corpus and are not comparable with stories-only runs.

## Milestones (best held-out bits per byte, same corpus)
| Milestone | Target | State |
|---|---|---|
| Beat the byte bigram | 3.31 | passed, single seed: FP32 2.9164 at 1,425,408 anchors (`connected-fp32-gpuv2-25h…20261126`); MXFP4 2.8958 at 1,769,472 (`connected-mxfp4-25h…20261127`, ended 2026-11-28 09:39 at 1,882,240 anchors on an owner memory stop; last five evaluations 2.95–3.09) |
| Beat our own true-credit reference | 2.216 (different setup, indicative) | open |
| Compressor anchor on our dev set (xz, PPMd) | not yet measured | open |
| Competitive with small published byte models | about 1.3 | open |

Secondary metric: anchors per second (FP32 about 46–49, packed MXFP4 about 25–32).

## Working habits the monitor enforces
1. Question first: every run has a written question and a control on the same binary
   before it launches.
2. Noise before claims: no "better" or "worse" inside the control-versus-control gap;
   one seed supports "advance", nothing stronger.
3. Runs launch detached through `scripts/core_owner.py`, never owned by a chat
   session. Parallel runs are allowed only when every arm is anchor-bound (results
   compared at equal anchors) and the queue's memory floor holds; speed numbers from
   runs that shared the GPU are not comparable and are labelled as such.
4. Gates hold: no code for a spec item whose gate in `docs/HONEY-GROUPS.md` is open.
5. Author and reviewer are separate; all fixes land before one test sweep.
6. Every started process is recorded and reaped; nothing runs that nobody reads.
7. Clean as you go: obsolete weights and scratch builds are removed; results and
   receipts are kept. Disk free space stays above 20 GB.
8. Cheapest tier that works: haiku for bookkeeping, sonnet for implementation, opus
   for design review. No Workflow tool.
9. Results are recorded where the next session finds them: spec, charter, receipts.
10. The working tree is committed at milestones; long-lived uncommitted work is flagged.
