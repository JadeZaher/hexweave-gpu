//! Tile-order anchor waves: every position forward and backward one tile at a time along the
//! wave's route (sweep path or walk), each tile stepped while loaded; see CONNECTED.md
//! §Tile-order waves and §Walk routes.

use super::connected_anchor::{Credit, Trace};
use super::connected_config::Options;
use super::connected_deep::{self as deep, Batch};
use super::connected_lane_apply::record;
use super::connected_phase_clock::{self as phase_clock, lap};
use super::connected_restart::{self as restart, Mark};
use super::connected_state::State;
use super::connected_step::{self, Tally};
use super::connected_store::Store;
use super::connected_update::UpdateMetrics;
use super::connected_walk as walk;
use super::execution::TrainingSource;
use super::norm;
use super::shared::{Shared, Task};
use anyhow::{ensure, Result};
use std::time::Instant;

#[path = "connected_tile_wave_admit.rs"]
mod admit;
#[cfg(test)]
pub(super) use admit::estimate_bytes;
use admit::rate_scale;
#[cfg(test)]
pub(super) use admit::reset_peak_activation;
pub(super) use admit::{
    fleet_bytes, max_batch, observe_activation, observe_fleet, observe_frozen, peak_activation,
    validate, validate_run, WaveOrder, MAX_WAVE_ACTIVATION_BYTES,
};

#[path = "connected_tile_wave_forward.rs"]
mod passes;
pub(super) use passes::{build, forward, Window};

#[path = "connected_tile_wave_backward.rs"]
mod reverse;
use reverse::backward;

/// One position's backward state across pass 4: the running adjoint and per-frame records.
struct Adjoint {
    upstream: Vec<f32>,
    corrections: Vec<Vec<f32>>,
    norms: Vec<f64>,
    prefix: Vec<f32>,
}

/// The five passes of a tile-order wave of `length` positions; returns the mean loss.
pub(super) fn wave<S: TrainingSource>(
    state: &mut State,
    store: &mut Store,
    source: &S,
    options: Options,
    rate: f64,
    length: u64,
) -> Result<f32> {
    ensure!(
        options.wave_order == WaveOrder::Tile && length > 0,
        "connected tile-order wave misdispatched"
    );
    // Tiles commit only in pass 4, after every forward, so one snapshot serves every read.
    let revisions = store.revisions();
    let start = Mark::of(state);
    let clock = Instant::now();
    let windows = build(state, source, &options, length)?;
    let clock = lap(phase_clock::PREFIX, clock);
    // The rolling cache leaves the state for the wave and returns with this wave pushed.
    let mut held = state.deep.take();
    let batch = held
        .as_ref()
        .map(|cache| {
            let keys = (0..length).map(|i| state.anchors + i).collect();
            Batch::new(cache, keys, windows.iter().map(|w| w.start).collect())
        })
        .transpose()?;
    let rows = batch.as_ref().zip(held.as_ref());
    let (walker, mut window) = walker(state, &options);
    let route = (revisions.as_slice(), walker, window.as_mut());
    let (mut traces, reads, route) = forward(state, store, &options, route, (&windows, rows))?;
    walk::log_routes(state.anchors..state.anchors + length, &route.tiles);
    if let (Some(charges), Some(window)) = (state.walk.as_mut(), window) {
        charges.window = window;
    }
    let clock = lap(phase_clock::ROUTE, clock);
    let started = Instant::now();
    let tasks = traces
        .iter()
        .zip(&windows)
        .map(|(trace, window)| state.shared.task(&trace.output, window.target))
        .collect::<Result<Vec<_>>>()?;
    phase_clock::tile_lap(phase_clock::TASK, started);
    let clock = lap(phase_clock::GATHER, clock);
    let mean = windows.iter().map(|window| window.scale).sum::<f64>() / windows.len() as f64;
    let scale = rate_scale(&options, mean);
    // The tile step's schedule anchor is the wave's last, as at the position-order boundary.
    let anchor = state.anchors + length - 1;
    // Walk routes train on the wave's mean loss against the route baseline before this wave.
    let losses = tasks.iter().map(|task| f64::from(task.loss)).sum::<f64>() / tasks.len() as f64;
    let baseline = state.walk.as_ref().map_or(0.0, |charges| charges.baseline);
    let advantage = (losses - baseline) as f32;
    let (adjoints, updates) = backward(
        state,
        store,
        &options,
        (windows.as_slice(), traces.as_mut_slice(), reads.as_slice()),
        (&tasks, rows),
        (anchor, scale),
        (&route, rate, advantage),
        clock,
    )?;
    if let (Some(batch), Some(cache)) = (&batch, held.as_mut()) {
        let outputs: Vec<Vec<&[f32]>> = traces
            .iter()
            .map(|t| {
                t.frames[..state.topology.tiles() - 1]
                    .iter()
                    .map(|f| &f.output[..])
                    .collect()
            })
            .collect();
        batch.push(cache, &outputs);
    }
    state.deep = held;
    let clock = Instant::now();
    let started = clock;
    let credits = windows
        .iter()
        .zip(tasks)
        .zip(adjoints)
        .map(|((window, task), adjoint)| credit(&state.shared, window, task, adjoint))
        .collect::<Result<Vec<_>>>()?;
    phase_clock::tile_lap(phase_clock::CREDIT, started);
    let clock = lap(phase_clock::GATHER, clock);
    let (loss, visited) = positions(
        state,
        source,
        &options,
        rate,
        &revisions,
        (windows.as_slice(), traces.as_slice(), credits.as_slice()),
        updates,
    )?;
    store.quiescent()?;
    if options.walks() {
        walk::settle(state, &route, losses)?;
    }
    let clock = lap(phase_clock::SHARED, clock);
    restart::settle(state, store, source, &start, visited, length)?;
    lap(phase_clock::SETTLE, clock);
    Ok((loss / length as f64) as f32)
}

/// The wave's route builder: the sweep path, or a walk deciding from the previous wave's
/// inputs, with the block window taken out of the state to gather this wave's.
fn walker(state: &mut State, options: &Options) -> (walk::Walker, Option<walk::Window>) {
    let steering = walk::Steering::of(options, state.walk.as_ref(), state.topology);
    let random = walk::random(state, state.anchors);
    let block = state.anchors / u64::from(options.anchor_batch);
    match (steering, state.walk.as_mut()) {
        (Some(steering), Some(charges)) => {
            let mut window = std::mem::take(&mut charges.window);
            window.begin(block);
            let walker = walk::Walker::deciding(steering, random, &window, state.geometry);
            (walker, Some(window))
        }
        _ => (walk::Walker::new(state.topology, None, None), None),
    }
}

/// Pass 5a: a position's window adjoint into its E, conv and gate credit, as `gather` ends.
fn credit(shared: &Shared, window: &Window, task: Task, adjoint: Adjoint) -> Result<Credit> {
    let Adjoint {
        upstream,
        mut corrections,
        mut norms,
        prefix: mut prefix_adjoint,
    } = adjoint;
    corrections.reverse();
    norms.reverse();
    let final_row = prefix_adjoint.len() - shared.geometry.width;
    let upstream = super::connected_sections_read::entry_adjoint(None, upstream)?;
    norm::add(&mut prefix_adjoint[final_row..], &upstream)?;
    let mut embedding = task.embedding_gradient;
    let prefix = &window.prefix;
    let conv_gradient =
        shared.add_prefix_gradient_with_conv(prefix, &prefix_adjoint, &mut embedding)?;
    let gate_gradient =
        super::connected_context_gate::gradient(prefix, &prefix_adjoint, shared.geometry.width)?;
    Ok(Credit {
        loss: task.loss,
        corrections,
        gradients: Vec::new(),
        embedding,
        bias_gradient: task.bias_gradient,
        output_rms: task.output_rms,
        adjoint_norms: norms,
        read_adjoint: None,
        gate_gradient,
        conv_gradient,
    })
}

/// Pass 5b: per position in cursor order the position-order bookkeeping (observe and publish,
/// visits, advance, loss folds); before the last advance, the N shared steps at each position's
/// own scale, then the tile steps' counters in tile order. Returns summed loss and visits.
fn positions<S: TrainingSource>(
    state: &mut State,
    source: &S,
    options: &Options,
    rate: f64,
    revisions: &[u64],
    (windows, traces, credits): (&[Window], &[Trace], &[Credit]),
    mut updates: Vec<(usize, UpdateMetrics)>,
) -> Result<(f64, Vec<u64>)> {
    let (mut loss, mut visited) = (0.0f64, vec![0u64; state.topology.tiles()]);
    let last = traces.len() - 1;
    for (index, (trace, credit)) in traces.iter().zip(credits).enumerate() {
        let mark = Mark::of(state);
        let target = state.shared.target_feature(windows[index].target)?;
        let tally = Tally::of(trace, credit)?;
        if options.deep_rows > 0 {
            deep::observe_loss(index, traces.len(), tally.loss);
        }
        let started = Instant::now();
        connected_step::observe(state, trace, credit, &target, revisions, *options)?;
        let started = phase_clock::tile_lap(phase_clock::OBSERVE, started);
        for frame in &trace.frames {
            state.counters.local_visits[frame.tile] += 1;
        }
        if index == last {
            for (credit, window) in credits.iter().zip(windows) {
                connected_step::step_shared(
                    state,
                    credit,
                    rate * rate_scale(options, window.scale),
                    options,
                )?;
            }
            // Tile order matches `apply_with_trust`, so float counters sum in the same order.
            updates.sort_by_key(|(tile, _)| *tile);
            for (tile, update) in &updates {
                record(&mut state.counters, *tile, update);
            }
            state.counters.waves.completed += 1;
            state.counters.waves.tiles_stepped += updates.len() as u64;
        }
        let started = phase_clock::tile_lap(phase_clock::SHARED_STEP, started);
        let seen = restart::visited(state, &mark);
        connected_step::advance(state, source, &tally)?;
        restart::observe_loss(state, &seen, tally.loss)?;
        for (count, flag) in visited.iter_mut().zip(seen) {
            *count += u64::from(flag);
        }
        loss += f64::from(tally.loss);
        phase_clock::tile_lap(phase_clock::ADVANCE, started);
    }
    Ok((loss, visited))
}

#[cfg(test)]
#[path = "connected_tile_wave_contracts.rs"]
mod contracts;

#[cfg(test)]
#[path = "connected_batch_contracts.rs"]
mod batch_contracts;
