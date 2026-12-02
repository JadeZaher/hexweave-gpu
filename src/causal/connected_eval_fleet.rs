//! Fleet scoring: many frozen replays' batches share each tile pass; see CONNECTED.md §Score probe.
//! Every continuation keeps its own scratch state, replayed unit by unit exactly as
//! `Replay::score_batch` does; only the tile read is shared, so each tile is decoded once per pass.

use super::super::super::connected_anchor::{Frame, Trace};
use super::super::super::connected_deep::{self as deep, Batch, Cache as DeepCache};
use super::super::super::connected_signal::Memory;
use super::super::super::connected_state::State;
use super::super::super::connected_store::Store;
use super::super::super::connected_tile_wave as wave;
use super::super::super::connected_trace::Overlay;
use super::super::super::connected_walk::{self as walk, Walker, Window};
use super::super::super::generation::recent_window;
use super::super::super::shared::{Prefix, Task};
use anyhow::{ensure, Result};
use std::ops::Range;

#[path = "connected_eval_fleet_passes.rs"]
mod passes;
use passes::{apply, backward, finish_forward, forward};

/// One continuation to score: its true opening bytes and the forced bytes after them.
pub(in crate::causal) struct Request<'a> {
    pub opening: &'a [u8],
    pub continuation: &'a [u8],
}

/// What a fleet run did: deterministic counts, for the score report. `estimate_bytes` is the largest
/// `fleet_bytes` of any group run (peaks stay within it); `over_bound_lanes` counts lanes admitted alone over the bound.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::causal) struct Stats {
    pub passes: usize,
    pub lanes_peak: usize,
    pub peak_bytes: u64,
    pub bound_bytes: u64,
    pub estimate_bytes: u64,
    pub over_bound_lanes: usize,
}

/// One continuation's own scratch (what a `Replay` holds besides the store).
pub(super) struct Lane {
    state: State,
    overlay: Option<Overlay>,
    deep: Option<DeepCache>,
    walk: Option<Window>,
}

/// A continuation in flight: its text, the units (batches) still to run and the losses so far.
pub(super) struct Job {
    lane: Lane,
    text: Vec<u8>,
    end: usize,
    units: Vec<Range<usize>>,
    next: usize,
    losses: Vec<f32>,
}

/// Store facts every unit of a run reads, taken once: the store never changes during scoring.
pub(super) struct Facts {
    window: usize,
    state_bytes: usize,
    revisions: Vec<u64>,
    versions: Vec<u64>,
}

/// One unit (a batch of consecutive positions of one job) travelling through a pass.
pub(super) struct Chunk {
    job: usize,
    range: Range<usize>,
    prefixes: Vec<Prefix>,
    inputs: Vec<Vec<f32>>,
    frames: Vec<Vec<Frame>>,
    batch: Option<Batch>,
    window: Option<Window>,
    walker: Option<Walker>,
    live: bool,
    traces: Vec<Trace>,
    tasks: Vec<Task>,
    upstreams: Vec<Vec<f32>>,
    corrections: Vec<Vec<Vec<f32>>>,
}

/// Scores every request's continuation bytes (nats per byte, in request order), putting as many
/// requests as `bound` bytes of estimated held activations allow into each shared pass.
pub(in crate::causal) fn score_fleet(
    state: &State,
    store: &mut Store,
    window: usize,
    requests: &[Request<'_>],
    bound: u64,
) -> Result<(Vec<Vec<f32>>, Stats)> {
    ensure!(
        state.options.anchor_batch > 1 && !state.options.wave_order.is_position(),
        "fleet scoring is tile-major"
    );
    ensure!(
        state.sections.is_none() && !state.options.context_rows,
        "tile-major evaluation refuses contextual rows and shared sections"
    );
    super::super::super::tuning::set_connected(&state.options);
    let options = state.options;
    let geometry = state.geometry;
    let topology = state.topology;
    let payloads = state.payloads()?;
    let overlay = (!options.memory_kind.is_records())
        .then(|| Overlay::copy(store, &options))
        .transpose()?;
    // One lane's scratch state, measured once: its restoring payloads less the trained memory it empties.
    let trained = serde_json::to_vec(&state.memory)?.len();
    let state_bytes = payloads.values().map(Vec::len).sum::<usize>().saturating_sub(trained);
    let lane_state = state_bytes + Memory::full_bytes(options.memory_capacity, geometry.width);
    let facts = Facts {
        window,
        state_bytes,
        revisions: store.revisions(),
        versions: store.versions()?,
    };
    let batch = options.anchor_batch as usize;
    let mut stats = Stats { bound_bytes: bound, ..Stats::default() };
    let mut results = vec![Vec::new(); requests.len()];
    let mut next = 0;
    while next < requests.len() {
        let (mut positions, mut group) = (0, Vec::new());
        while let Some(request) = requests.get(next) {
            let size = batch.min(request.continuation.len() + 2 + deep::reach_of(&options));
            let shape = (positions + size, group.len() + 1, lane_state);
            let bytes = wave::fleet_bytes(&options, geometry, topology, window, shape);
            if !group.is_empty() && bytes > bound {
                break;
            }
            // A lone lane is the one-at-a-time path (admitted by `validate_run`); count it if over.
            stats.over_bound_lanes += usize::from(group.is_empty() && bytes > bound);
            stats.estimate_bytes = stats.estimate_bytes.max(bytes);
            positions += size;
            group.push(next);
            next += 1;
        }
        let mut jobs = group
            .iter()
            .map(|&index| {
                let lane = Lane {
                    state: super::scratch_state(state, &payloads, store.view)?,
                    overlay: overlay.clone(),
                    deep: super::super::super::connected_deep::fresh(&options, topology.tiles()),
                    walk: options.walks().then(Default::default),
                };
                job(lane, &requests[index], window, batch)
            })
            .collect::<Result<Vec<_>>>()?;
        stats.lanes_peak = stats.lanes_peak.max(jobs.len());
        while jobs.iter().any(|job| job.next < job.units.len()) {
            pass(&mut jobs, store, &facts, &mut stats)?;
        }
        for (&index, job) in group.iter().zip(jobs) {
            results[index] = job.losses;
        }
    }
    Ok((results, stats))
}

/// A job's text and units: positions from the first observed one, in batches of `batch`
/// (walk runs split further at stream-block boundaries, as `score_batch` does).
fn job(lane: Lane, request: &Request<'_>, window: usize, batch: usize) -> Result<Job> {
    let text = [request.opening, request.continuation].concat();
    let end = request.opening.len();
    // As `generate`: the true opening is observed from two bytes before its end.
    let start = end.saturating_sub(2).max(1);
    let first = lane
        .deep
        .as_ref()
        .map_or(start, |cache| {
            start.saturating_sub(cache.reach().saturating_sub(2))
        })
        .max(1);
    ensure!(window > 0 && first < text.len(), "score request has nothing to score");
    let block = lane.walk.as_ref().map(|_| u64::from(lane.state.options.anchor_batch));
    let mut units = Vec::new();
    for at in (first..text.len()).step_by(batch) {
        let stop = (at + batch).min(text.len());
        let mut from = at;
        while from < stop {
            let to = block.map_or(stop, |b| (((from as u64 / b) + 1) * b) as usize).min(stop);
            units.push(from..to);
            from = to;
        }
    }
    Ok(Job {
        lane,
        text,
        end,
        units,
        next: 0,
        losses: Vec::with_capacity(request.continuation.len()),
    })
}

/// One pass: each active job's next unit goes forward, then backward, tile by tile together.
fn pass(jobs: &mut [Job], store: &mut Store, facts: &Facts, stats: &mut Stats) -> Result<()> {
    let mut chunks = Vec::new();
    for index in 0..jobs.len() {
        if jobs[index].next < jobs[index].units.len() {
            chunks.push(begin(&mut jobs[index], index, facts.window)?);
        }
    }
    forward(&mut chunks, jobs, store, facts)?;
    for chunk in &mut chunks {
        finish_forward(chunk, &mut jobs[chunk.job].lane, facts)?;
    }
    let geometry = jobs[0].lane.state.geometry;
    let held = wave::observe_fleet(
        chunks
            .iter()
            .map(|c| (&c.traces[..], &c.prefixes[..], &c.tasks[..])),
        (
            jobs.len(),
            jobs.iter()
                .map(|job| {
                    let deep = job.lane.deep.as_ref().map_or(0, |cache| cache.bytes());
                    deep + facts.state_bytes + job.lane.state.memory.held_bytes()
                })
                .sum(),
        ),
        (geometry, jobs[0].lane.state.topology),
        jobs[0].lane.overlay.is_some(),
    );
    stats.peak_bytes = stats.peak_bytes.max(held as u64);
    stats.passes += 1;
    backward(&mut chunks, jobs, store)?;
    for chunk in &mut chunks {
        let job = &mut jobs[chunk.job];
        apply(chunk, job, facts)?;
        job.next += 1;
    }
    Ok(())
}

/// Builds the next unit of `job`: prefixes, initial inputs, deep batch and walker.
fn begin(job: &mut Job, index: usize, window: usize) -> Result<Chunk> {
    let range = job.units[job.next].clone();
    let lane = &mut job.lane;
    let keys: Vec<u64> = range.clone().map(|t| t as u64).collect();
    let conv = super::super::super::connected_prefix_conv::weights(&lane.state.prefix_conv);
    let prefixes = range
        .clone()
        .map(|t| lane.state.shared.prefix_with_conv(recent_window(&job.text[..t], window), conv))
        .collect::<Result<Vec<_>>>()?;
    let geometry = lane.state.geometry;
    let inputs = prefixes.iter().map(|p| p.initial(geometry).to_vec()).collect();
    let batch = lane
        .deep
        .as_ref()
        .map(|cache| {
            let lengths: Vec<usize> = prefixes.iter().map(|p| p.bytes.len()).collect();
            let bytes: Vec<&[u8]> = prefixes.iter().map(|p| &p.bytes[..]).collect();
            let targets: Vec<u8> = range.clone().map(|t| job.text[t]).collect();
            let seed_width = (lane.state.seed, lane.state.geometry.width);
            Batch::windowed(cache, keys.clone(), vec![false; keys.len()], &lengths)?
                .coded(cache, seed_width, (&bytes, Some(&targets)))
        })
        .transpose()?;
    // Walk runs: the block's route, decided once from this replay's own previous block.
    let mut block = lane.walk.take();
    let walker = walk::block_walker(&lane.state, block.as_mut(), &keys)?;
    Ok(Chunk {
        job: index,
        frames: prefixes.iter().map(|_| Vec::new()).collect(),
        range,
        prefixes,
        inputs,
        batch,
        window: block,
        walker: Some(walker),
        live: true,
        traces: Vec::new(),
        tasks: Vec::new(),
        upstreams: Vec::new(),
        corrections: Vec::new(),
    })
}

impl Chunk {
    /// The tile this unit runs next in its forward.
    pub(super) fn current(&self) -> usize {
        self.walker.as_ref().expect("a unit in flight has a walker").current()
    }
}

/// `(unit index, tile)` pairs grouped by tile in order of first appearance: each group is one
/// tile read. Computed before any unit advances, so a unit never runs twice in one step.
pub(super) fn grouped(tiles: impl Iterator<Item = (usize, usize)>) -> Vec<(usize, Vec<usize>)> {
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    for (index, tile) in tiles {
        match groups.iter_mut().find(|(id, _)| *id == tile) {
            Some((_, members)) => members.push(index),
            None => groups.push((tile, vec![index])),
        }
    }
    groups
}

/// The units at `members`, as disjoint mutable borrows in index order.
pub(super) fn members_mut<'a>(chunks: &'a mut [Chunk], members: &[usize]) -> Vec<&'a mut Chunk> {
    chunks
        .iter_mut()
        .enumerate()
        .filter(|(index, _)| members.contains(index))
        .map(|(_, chunk)| chunk)
        .collect()
}
