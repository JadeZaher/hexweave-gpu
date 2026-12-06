//! Tile-order wave pass 4: reverse-path backward and each tile's step while loaded, with
//! deep-row credit to earlier positions; see CONNECTED.md §Tile-order waves and §Deep rows.

use super::super::attention_reverse::DeepSink;
use super::super::connected_anchor::Frame;
use super::super::connected_config::Options;
use super::super::connected_deep::{self as deep, Batch};
use super::super::connected_farsignal::{self as farsignal, synthetic::Fit};
use super::super::connected_lane_apply::Accumulator;
use super::super::connected_phase_clock::{self as phase_clock, lap, tile_lap};
use super::super::connected_restart as restart;
use super::super::connected_state::State;
use super::super::connected_store::Store;
use super::super::connected_trace::{train as train_traces, Read, Traces, Writes, COUNT};
use super::super::connected_update::{apply, Mode, UpdateMetrics};
use super::super::connected_walk::{route_step, RouteStep, WaveRoute};
use super::super::shared::Task;
use super::super::tile::{Cache, Reverse, Tile};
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
) -> Result<(Vec<Adjoint>, Vec<(usize, UpdateMetrics)>, Option<Fit>)> {
    use super::super::store_api::TileStore;
    let (geometry, traced) = (state.geometry, !options.memory_kind.is_records());
    let tiles = state.topology.tiles();
    let mut adjoints: Vec<Adjoint> = windows
        .iter()
        .zip(tasks)
        .map(|(window, task)| Adjoint {
            upstream: task.input_correction.clone(),
            corrections: Vec::with_capacity(tiles),
            norms: Vec::with_capacity(tiles),
            prefix: vec![0.0; window.prefix.memory.len()],
            weight: window.weight,
        })
        .collect();
    let deep_cache = rows.map_or(0, |(_, cache)| cache.bytes());
    // From here the live counter adds the tile-sized gradient, delta and view allocations.
    super::super::live_bytes::set_base(admit::held_bytes(
        windows,
        traces,
        &adjoints,
        tasks,
        (deep_cache, geometry),
    ));
    let mut updates = Vec::with_capacity(tiles);
    let synthetic = rows.and_then(|(_, cache)| cache.synthetic.as_ref());
    let mut fit = synthetic.map(|s| s.fit());
    // Any farsignal run visits `wave_terms` for its telemetry; the aux loss needs a pointer.
    let aux = options.farsignal.map(|f| if f.pointer_n > 0 { f.aux_at(state.anchors) } else { 0.0 });
    for depth in (0..steer.0.tiles.len()).rev() {
        let tile_id = steer.0.tiles[depth];
        let mut sum = Accumulator::default();
        let mut gates = [0.0f64; COUNT];
        let mut credit = rows
            .filter(|(_, held)| held.reads(depth))
            .map(|_| deep::Credit::for_source(geometry.width, options.deep_source.is_next()))
            .map(|credit| credit.collecting(synthetic.is_some()));
        let aux = aux.filter(|_| credit.is_some());
        store.read(tile_id, |tile| {
            let zero = deep::Gate::new(geometry.width);
            let gate = deep::Gate::of(tile, &zero, options.deep_source.is_next())?;
            let batched = tile.batched(options.batch_visits);
            phase_clock::count_pass(phase_clock::BACKWARD, batched);
            if batched {
                let deep = match (&mut credit, rows) {
                    (Some(credit), Some((batch, _))) => Some((credit, batch, gate)),
                    _ => None,
                };
                let positions = (windows, &*traces, adjoints.as_mut_slice());
                let at = (depth, options.deep_rows_credit);
                batch_backward(tile, positions, at, deep, (&mut sum, &mut gates), reads)?;
                let caches = traces.iter().map(|trace| &trace.frames[depth].cache);
                return aux.map_or(Ok(()), |lambda| farsignal::aux::wave_terms(tile, caches, lambda, &mut sum));
            }
            let jobs = windows.iter().zip(traces.iter()).zip(adjoints.iter_mut());
            for (index, ((window, trace), adjoint)) in jobs.enumerate() {
                let frame = &trace.frames[depth];
                ensure!(
                    frame.tile == tile_id && tile.version == frame.version,
                    "stale connected anchor frame"
                );
                let (correction, length) = super::super::core_mined::unweighted_adjoint(
                    &adjoint.upstream,
                    adjoint.weight,
                )?;
                adjoint.corrections.push(correction);
                adjoint.norms.push(length);
                let started = Instant::now();
                let mut gradient = TileGradients::zeros(geometry, state.topology, tile_id)?;
                tile_lap(phase_clock::GRAD_OBJECT, started);
                let deep = match (&mut credit, rows) {
                    (Some(credit), Some((batch, _))) => Some((credit, batch, gate)),
                    _ => None,
                };
                let at = (index, options.deep_rows_credit);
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
                let started = Instant::now();
                sum.add_exact(tile_id, gradient)?;
                tile_lap(phase_clock::GRAD_OBJECT, started);
            }
            let caches = traces.iter().map(|trace| &trace.frames[depth].cache);
            aux.map_or(Ok(()), |lambda| farsignal::aux::wave_terms(tile, caches, lambda, &mut sum))
        })?;
        if let (Some(fit), Some(credit), Some((_, cache))) = (fit.as_mut(), credit.as_mut(), rows) {
            let samples = credit.samples.take().unwrap_or_default();
            farsignal::synthetic::absorb(cache, depth, samples, fit);
        }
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
    super::super::live_bytes::set_base(0);
    Ok((adjoints, updates, fit))
}

/// The deep-row context of one tile's backward: its credit, the batch and the tile's gate.
type Deep<'a> = (&'a mut deep::Credit, &'a Batch, &'a deep::Gate);

/// One position's backward through one tile; a frame that attended deep rows also hands their
/// adjoints to the tile's deep-row credit.
fn frame_backward(
    tile: &Tile,
    (frame, window, adjoint): (&Frame, &Window, &mut Adjoint),
    gradient: &mut TileGradients,
    deep: Option<Deep<'_>>,
    (index, upstream): (usize, bool),
) -> Result<(Vec<f32>, Vec<f32>)> {
    let attended = Tile::deep_rows(&frame.cache);
    let memory = &window.prefix.memory;
    match deep {
        Some((credit, batch, gate)) if !attended.is_empty() => {
            let (mut rows_adjoint, mut gate_gradient) = (vec![0.0; attended.len()], 0.0);
            let result = tile.backward_deep(
                &frame.cache,
                memory,
                &frame.history,
                &adjoint.upstream,
                Some(&mut adjoint.prefix),
                (&mut rows_adjoint, &mut gate_gradient),
                Some(gradient),
            )?;
            credit.add(batch, (index, gate), &rows_adjoint, gate_gradient, upstream);
            if batch.effective_gate(gate) > 0.0 {
                let weights = tile.deep_weights(&frame.cache, memory.len() / tile.geometry.width);
                let reader_norm = adjoint.norms.first().copied().unwrap_or(0.0);
                deep::keys::observe(batch, index, (&rows_adjoint, &weights), reader_norm);
            }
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

/// Pass 4 for one loaded tile as one batch: the per-visit bookkeeping in cursor order around
/// one `backward_batch` whose weight terms add straight into the tile's exact sum, checked
/// once (CONNECTED.md §Batched visits).
fn batch_backward(
    tile: &Tile,
    (windows, traces, adjoints): (&[Window], &[Trace], &mut [Adjoint]),
    (depth, upstream_credit): (usize, bool),
    mut deep: Option<Deep<'_>>,
    (sum, gates): (&mut Accumulator, &mut [f64; COUNT]),
    reads: &[Vec<Read>],
) -> Result<()> {
    for (trace, adjoint) in traces.iter().zip(adjoints.iter_mut()) {
        let frame = &trace.frames[depth];
        ensure!(
            frame.tile == tile.id && tile.version == frame.version,
            "stale connected anchor frame"
        );
        let (correction, length) =
            super::super::core_mined::unweighted_adjoint(&adjoint.upstream, adjoint.weight)?;
        adjoint.corrections.push(correction);
        adjoint.norms.push(length);
    }
    let mut sinks: Vec<Option<(Vec<f32>, f64)>> = (traces.iter())
        .map(|trace| {
            let attended = Tile::deep_rows(&trace.frames[depth].cache);
            (deep.is_some() && !attended.is_empty()).then(|| (vec![0.0; attended.len()], 0.0))
        })
        .collect();
    let started = Instant::now();
    let visits = u32::try_from(traces.len())?;
    let summed = sum.exact_sum(tile.id, (tile.geometry, tile.topology), visits)?;
    tile_lap(phase_clock::GRAD_OBJECT, started);
    let jobs = traces
        .iter()
        .zip(windows)
        .zip(adjoints.iter_mut())
        .zip(&mut sinks);
    let jobs = jobs
        .map(|(((trace, window), adjoint), rows)| {
            let Adjoint {
                upstream, prefix, ..
            } = adjoint;
            Reverse {
                cache: &trace.frames[depth].cache,
                memory: &window.prefix.memory,
                upstream,
                prefix: Some(prefix.as_mut_slice()),
                deep: rows.as_mut().map(|(rows, gate)| DeepSink { rows, gate }),
            }
        })
        .collect();
    let results = tile.backward_batch(jobs, Some(&mut *summed))?;
    let started = Instant::now();
    summed.validate(tile.geometry, tile.topology, tile.id)?;
    tile_lap(phase_clock::GRAD_OBJECT, started);
    let positions = adjoints.iter_mut().zip(results).zip(sinks);
    for (index, ((adjoint, (upstream, history_adjoint)), rows)) in positions.enumerate() {
        if let (Some((rows, gate_gradient)), Some((credit, batch, gate))) = (rows, deep.as_mut()) {
            credit.add(batch, (index, gate), &rows, gate_gradient, upstream_credit);
            if batch.effective_gate(gate) > 0.0 {
                let shallow = windows[index].prefix.memory.len() / tile.geometry.width;
                let weights = tile.deep_weights(&traces[index].frames[depth].cache, shallow);
                let reader_norm = adjoint.norms.first().copied().unwrap_or(0.0);
                deep::keys::observe(batch, index, (&rows, &weights), reader_norm);
            }
        }
        adjoint.upstream = upstream;
        if let Some(read) = reads.get(index).and_then(|reads| reads.get(depth)) {
            let gate = Traces::gate_gradient(read, &history_adjoint);
            gates.iter_mut().zip(gate).for_each(|(sum, g)| *sum += g);
        }
    }
    Ok(())
}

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
        let started = Instant::now();
        super::super::gpu_live::flush_wave_tile(lease.tile(), &mut mean, count)?;
        let started = tile_lap(phase_clock::FLUSH, started);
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
            train_traces(tile_ref, writes, rate, options.adam_betas())?;
        }
        if let Some(gradient) = &deep_gradient {
            deep::train(tile_ref, gradient, rate, options.adam_betas());
        }
        tile_lap(phase_clock::APPLY, started);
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
