//! Tile-order wave pass 4: reverse-path backward and each tile's step while loaded, with
//! deep-row credit to earlier positions; see CONNECTED.md §Tile-order waves and §Deep rows.

use super::super::connected_anchor::Frame;
use super::super::connected_config::Options;
use super::super::connected_deep::{self as deep, Batch};
use super::super::connected_lane_apply::Accumulator;
use super::super::connected_phase_clock::{self as phase_clock, lap, tile_lap};
use super::super::connected_restart as restart;
use super::super::connected_state::State;
use super::super::connected_store::Store;
use super::super::connected_sweep::path;
use super::super::connected_trace::{train as train_traces, Read, Traces, Writes, COUNT};
use super::super::connected_update::{apply, Mode, UpdateMetrics};
use super::super::geometry::TILES;
use super::super::norm;
use super::super::shared::Task;
use super::super::tile::{Cache, Reverse, Tile};
use super::super::tile_gradients::TileGradients;
use super::{admit, Adjoint, Trace, Window};
use anyhow::{ensure, Context, Result};
use std::time::Instant;

/// Pass 4: along the reversed path, every position's backward through one tile (only that
/// frame's version is checked), then that tile's one mean local step while it is resident;
/// under trace memory the step also trains the gates and applies the wave's trace writes.
pub(super) fn backward(
    state: &mut State,
    store: &mut Store,
    options: &Options,
    (windows, traces, reads): (&[Window], &mut [Trace], &[Vec<Read>]),
    (tasks, rows): (&[Task], Option<(&Batch, &deep::Cache)>),
    (anchor, scale): (u64, f64),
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
    for depth in (0..TILES).rev() {
        let tile_id = path()[depth].tile;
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
            let batched = tile.batched(options.batch_visits);
            phase_clock::count_pass(phase_clock::BACKWARD, batched);
            if batched {
                let deep = match (&mut credit, rows) {
                    (Some(credit), Some((batch, held))) => {
                        Some((credit, (batch, held, previous.as_slice()), gate))
                    }
                    _ => None,
                };
                let positions = (windows, &*traces, adjoints.as_mut_slice());
                let at = (depth, options.deep_rows_credit);
                return batch_backward(tile, positions, at, deep, (&mut sum, &mut gates), reads);
            }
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
                let started = Instant::now();
                let mut gradient = TileGradients::zeros(geometry, tile_id)?;
                tile_lap(phase_clock::GRAD_OBJECT, started);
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
                let started = Instant::now();
                sum.add_exact(tile_id, gradient)?;
                tile_lap(phase_clock::GRAD_OBJECT, started);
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
        let tail = (writes, deep_gradient);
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

/// Pass 4 for one loaded tile as one batch: the per-visit bookkeeping in cursor order around
/// one `backward_batch` whose weight terms add straight into the tile's exact sum, checked
/// once (CONNECTED.md §Batched visits).
fn batch_backward(
    tile: &Tile,
    (windows, traces, adjoints): (&[Window], &[Trace], &mut [Adjoint]),
    (depth, upstream_credit): (usize, bool),
    mut deep: Option<Deep<'_, '_>>,
    (sum, gates): (&mut Accumulator, &mut [f64; COUNT]),
    reads: &[Vec<Read>],
) -> Result<()> {
    for (trace, adjoint) in traces.iter().zip(adjoints.iter_mut()) {
        let frame = &trace.frames[depth];
        ensure!(
            frame.tile == tile.id && tile.version == frame.version,
            "stale connected anchor frame"
        );
        adjoint
            .corrections
            .push(norm::unit_clip(&adjoint.upstream)?);
        adjoint
            .norms
            .push(super::super::connected_signal::length(&adjoint.upstream));
    }
    let mut sinks: Vec<Option<Vec<f32>>> = (traces.iter())
        .map(|trace| {
            let attended = Tile::deep_rows(&trace.frames[depth].cache);
            (deep.is_some() && !attended.is_empty()).then(|| vec![0.0; attended.len()])
        })
        .collect();
    let started = Instant::now();
    let visits = u32::try_from(traces.len())?;
    let summed = sum.exact_sum(tile.id, tile.geometry, visits)?;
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
                deep: rows.as_deref_mut(),
            }
        })
        .collect();
    let results = tile.backward_batch(jobs, Some(&mut *summed))?;
    let started = Instant::now();
    summed.validate(tile.geometry, tile.id)?;
    tile_lap(phase_clock::GRAD_OBJECT, started);
    let positions = adjoints.iter_mut().zip(results).zip(sinks);
    for (index, ((adjoint, (upstream, history_adjoint)), rows)) in positions.enumerate() {
        if let (Some(rows), Some((credit, (batch, held, previous), gate))) = (rows, deep.as_mut()) {
            credit.add(
                batch,
                held,
                previous,
                (index, depth),
                gate,
                &rows,
                upstream_credit,
            );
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
/// queue for the tile is drained into the mean first, and trace `writes` follow the step inside
/// the same lease. Counters are recorded in pass 5.
fn step_tile(
    state: &mut State,
    store: &mut Store,
    options: &Options,
    mut sum: Accumulator,
    tile: usize,
    (anchor, scale): (u64, f64),
    (writes, deep_gradient): (Option<Writes<'_>>, Option<Vec<f64>>),
) -> Result<UpdateMetrics> {
    let (mut mean, count) = sum
        .take_mean_with_count(tile)
        .context("connected tile-order wave tile without credit")?;
    let options = Options {
        local_rate: options.local_rate * scale,
        ..*options
    };
    let mut lease = store.checkout(tile)?;
    let update = (|| {
        let started = Instant::now();
        super::super::gpu_live::flush_wave_tile(lease.tile(), &mut mean, count)?;
        let started = tile_lap(phase_clock::FLUSH, started);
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
