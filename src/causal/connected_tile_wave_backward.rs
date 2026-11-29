//! Tile-order wave pass 4: reverse-path backward and each tile's step while loaded, with
//! deep-row credit to earlier positions; see CONNECTED.md §Tile-order waves and §Deep rows.

use super::super::connected_anchor::Frame;
use super::super::connected_config::Options;
use super::super::connected_deep::{self as deep, Batch};
use super::super::connected_lane_apply::Accumulator;
use super::super::connected_phase_clock::{self as phase_clock, lap};
use super::super::connected_restart as restart;
use super::super::connected_state::State;
use super::super::connected_store::Store;
use super::super::connected_walk::{Move, WaveRoute};
use super::super::routing;
use super::super::connected_trace::{train as train_traces, Read, Traces, Writes, COUNT};
use super::super::connected_update::{apply, Mode, UpdateMetrics};
use super::super::geometry::TILES;
use super::super::norm;
use super::super::shared::Task;
use super::super::tile::{Cache, Tile};
use super::super::tile_gradients::TileGradients;
use super::{admit, Adjoint, Trace, Window};
use anyhow::{ensure, Context, Result};
use std::time::Instant;

/// Pass 4: along the reversed route, every position's backward through one tile (only that
/// frame's version is checked), then that tile's route step (walks) and one mean local step
/// while it is resident; under trace memory the step also trains the gates and applies the
/// wave's trace writes.
#[allow(clippy::too_many_arguments)]
pub(super) fn backward(
    state: &mut State,
    store: &mut Store,
    options: &Options,
    (windows, traces, reads): (&[Window], &mut [Trace], &[Vec<Read>]),
    (tasks, rows): (&[Task], Option<(&Batch, &deep::Cache)>),
    (anchor, scale): (u64, f64),
    steer: Steer<'_>,
    mut clock: Instant,
) -> Result<(Vec<Adjoint>, Vec<(usize, UpdateMetrics)>)> {
    use super::super::store_api::TileStore;
    let (geometry, traced) = (state.geometry, !options.memory_kind.is_records());
    let mut adjoints: Vec<Adjoint> = windows
        .iter()
        .zip(tasks)
        .map(|(window, task)| Adjoint {
            upstream: task.input_correction.clone(),
            corrections: Vec::with_capacity(TILES),
            norms: Vec::with_capacity(TILES),
            prefix: vec![0.0; window.prefix.memory.len()],
        })
        .collect();
    admit::observe_activation(admit::held_bytes(windows, traces, &adjoints, tasks));
    let mut updates = Vec::with_capacity(TILES);
    for depth in (0..steer.0.tiles.len()).rev() {
        let tile_id = steer.0.tiles[depth];
        let mut sum = Accumulator::default();
        let mut gates = [0.0f64; COUNT];
        let mut credit = rows
            .filter(|_| depth > 0)
            .map(|_| deep::Credit::new(geometry.width));
        let previous: Vec<Vec<f32>> = match &credit {
            Some(_) => traces
                .iter()
                .map(|t| t.frames[depth - 1].output.clone())
                .collect(),
            None => Vec::new(),
        };
        let previous: Vec<&[f32]> = previous.iter().map(Vec::as_slice).collect();
        store.read(tile_id, |tile| {
            let zero = deep::Gate::new(geometry.width);
            let gate = tile.deep.as_deref().unwrap_or(&zero);
            let jobs = windows.iter().zip(traces.iter()).zip(adjoints.iter_mut());
            for (index, ((window, trace), adjoint)) in jobs.enumerate() {
                let frame = &trace.frames[depth];
                ensure!(
                    frame.tile == tile_id && tile.version == frame.version,
                    "stale connected anchor frame"
                );
                adjoint
                    .corrections
                    .push(norm::unit_clip(&adjoint.upstream)?);
                adjoint
                    .norms
                    .push(super::super::connected_signal::length(&adjoint.upstream));
                let mut gradient = TileGradients::zeros(geometry, tile_id)?;
                let deep = match (&mut credit, rows) {
                    (Some(credit), Some((batch, held))) => {
                        Some((credit, (batch, held, previous.as_slice()), gate))
                    }
                    _ => None,
                };
                let at = (index, depth, options.deep_rows_credit);
                let (upstream, history_adjoint) = frame_backward(
                    tile,
                    (frame, window, &mut *adjoint),
                    &mut gradient,
                    deep,
                    at,
                )?;
                adjoint.upstream = upstream;
                if let Some(read) = reads.get(index).and_then(|reads| reads.get(depth)) {
                    let gate = Traces::gate_gradient(read, &history_adjoint);
                    gates.iter_mut().zip(gate).for_each(|(sum, g)| *sum += g);
                }
                sum.add_exact(tile_id, gradient)?;
            }
            Ok(())
        })?;
        let deep_gradient = match credit {
            Some(credit) => Some(credit.settle(&mut adjoints, |a| &mut a.upstream)?),
            None => None,
        };
        for trace in traces.iter_mut() {
            trace.frames[depth].cache = Cache::released();
        }
        clock = lap(phase_clock::GATHER, clock);
        let corrections = adjoints.iter().map(|adjoint| &adjoint.corrections);
        let writes = traced.then(|| Writes::of(&gates, depth, traces, corrections, options));
        let decided = steer.0.moves.iter().find(|decided| decided.tile == tile_id);
        let route = decided.map(|decided| (decided, steer.1, steer.2));
        let tail = (writes, deep_gradient, route);
        let update = step_tile(state, store, options, sum, tile_id, (anchor, scale), tail)?;
        updates.push((tile_id, update));
        clock = lap(phase_clock::BOUNDARY, clock);
    }
    Ok((adjoints, updates))
}

/// The deep-row context of one tile's backward: its credit, the batch, cache and previous
/// outputs the rows were built from, and the tile's gate.
type Deep<'a, 'b> = (
    &'a mut deep::Credit,
    (&'a Batch, &'a deep::Cache, &'a [&'b [f32]]),
    &'a deep::Gate,
);

/// One position's backward through one tile; a frame that attended deep rows also hands their
/// adjoints to the tile's deep-row credit.
fn frame_backward(
    tile: &Tile,
    (frame, window, adjoint): (&Frame, &Window, &mut Adjoint),
    gradient: &mut TileGradients,
    deep: Option<Deep<'_, '_>>,
    (index, depth, upstream): (usize, usize, bool),
) -> Result<(Vec<f32>, Vec<f32>)> {
    let attended = Tile::deep_rows(&frame.cache);
    let memory = &window.prefix.memory;
    match deep {
        Some((credit, (batch, held, previous), gate)) if !attended.is_empty() => {
            let mut rows_adjoint = vec![0.0; attended.len()];
            let result = tile.backward_deep(
                &frame.cache,
                memory,
                &frame.history,
                &adjoint.upstream,
                Some(&mut adjoint.prefix),
                &mut rows_adjoint,
                Some(gradient),
            )?;
            let at = (index, depth);
            credit.add(batch, held, previous, at, gate, &rows_adjoint, upstream);
            Ok(result)
        }
        _ => tile.backward_with_cache(
            &frame.cache,
            &frame.input,
            memory,
            &frame.history,
            &adjoint.upstream,
            Some(&mut adjoint.prefix),
            Some(gradient),
            None,
        ),
    }
}

/// The wave's route, the shared `rate` its route steps take and the wave's mean advantage.
pub(super) type Steer<'a> = (&'a WaveRoute, f64, f32);

/// A walk decision taken at a tile, with the route rate and the wave's mean advantage.
type RouteStep<'a> = (&'a Move, f64, f32);

/// One tile's unit-gain mean local step at `local_rate x scale x factor(anchor)`; the GPU wave
/// queue for the tile is drained into the mean first, a walk decision's route step precedes the
/// local step and trace `writes` follow it inside the same lease. Counters are recorded in
/// pass 5, except the route step's.
fn step_tile(
    state: &mut State,
    store: &mut Store,
    options: &Options,
    mut sum: Accumulator,
    tile: usize,
    (anchor, scale): (u64, f64),
    (writes, deep_gradient, route): (Option<Writes<'_>>, Option<Vec<f64>>, Option<RouteStep>),
) -> Result<UpdateMetrics> {
    let (mut mean, count) = sum
        .take_mean_with_count(tile)
        .context("connected tile-order wave tile without credit")?;
    let route_gain = super::super::connected_lane_apply::route_gain(state, store, tile, options);
    let routed = options;
    let options = Options {
        local_rate: options.local_rate * scale,
        ..*options
    };
    let mut lease = store.checkout(tile)?;
    let update = (|| {
        super::super::gpu_live::flush_wave_tile(lease.tile(), &mut mean, count)?;
        if let Some(route) = route {
            route_step(state, &mut lease, route, route_gain, routed)?;
        }
        restart::observe_gradient(state, tile, &mean);
        let factor =
            super::super::connected_balance::rate_factor_at(&options, state, tile, anchor)?;
        let rate = options.local_rate * factor;
        let (tile_ref, latents) = lease.parts_mut()?;
        let update = apply(tile_ref, latents, &mean, rate, 1.0, &options, Mode::Local)?;
        if let Some(writes) = &writes {
            train_traces(tile_ref, writes, rate)?;
        }
        if let Some(gradient) = &deep_gradient {
            deep::train(tile_ref, gradient, rate);
        }
        Ok(update)
    })();
    match update {
        Ok(update) => {
            store.commit(lease)?;
            restart::mark_stepped(state, tile);
            Ok(update)
        }
        Err(error) => {
            store.abort(tile);
            Err(error)
        }
    }
}

/// The walk decision's policy-gradient step on its executed distribution (CONNECTED.md §Walk
/// routes), scored on the frozen tile before it changes; counted as a route update.
fn route_step(
    state: &mut State,
    lease: &mut super::super::connected_store::Lease,
    (decided, rate, advantage): RouteStep,
    gain: f32,
    options: &Options,
) -> Result<()> {
    let mean = &decided.mean;
    let mut gradient = TileGradients::zeros(state.geometry, decided.tile)?;
    routing::policy_on(
        lease.tile(),
        (&mean.output, &mean.latent, &mean.history),
        &decided.executed,
        decided.slot,
        advantage,
        &mut gradient,
    )?;
    let (tile, latents) = lease.parts_mut()?;
    let update = apply(tile, latents, &gradient, rate, gain, options, Mode::RouteOnly)?;
    super::super::connected_lane_apply::count_route(&mut state.counters, decided.tile, &update);
    Ok(())
}
