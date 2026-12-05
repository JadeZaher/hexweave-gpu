//! Fleet scoring passes: the tile-sharing forward and backward of `connected_eval_fleet.rs`, each
//! unit step the loop body of `Replay::forward_batch` / `Replay::score_run`.

use super::super::super::super::connected_anchor::{Frame, Trace};
use super::super::super::super::connected_deep::Gate;
use super::super::super::super::connected_phase_clock as clock;
use super::super::super::super::connected_signal::{Kind, Record};
use super::super::super::super::connected_state::State;
use super::super::super::super::connected_store::Store;
use super::super::super::super::connected_walk as walk;
use super::super::super::super::norm;
use super::super::super::super::store_api::TileStore;
use super::super::super::super::tile::{Cache, Tile, Visit};
use super::super::tile::observe_batch;
use super::{grouped, members_mut, Chunk, Facts, Job, Lane};
use anyhow::{ensure, Result};

/// Forward over depth: at each depth every live unit runs its current tile, units on the same
/// tile sharing one read (the sweep route puts every unit of a depth on one tile).
pub(super) fn forward(chunks: &mut [Chunk], jobs: &[Job], store: &mut Store, facts: &Facts) -> Result<()> {
    let tiles = store.topology().tiles();
    for depth in 0..tiles {
        let live = chunks
            .iter()
            .enumerate()
            .filter(|(_, chunk)| chunk.live)
            .map(|(index, chunk)| (index, chunk.current()));
        let groups = grouped(live);
        if groups.is_empty() {
            break;
        }
        for (tile_id, members) in groups {
            let mut members = members_mut(chunks, &members);
            store.read(tile_id, |tile| {
                let batch_visits = jobs[members[0].job].lane.state.options.batch_visits;
                clock::count_pass(clock::EVAL_FORWARD, tile.batched(batch_visits));
                ensure!(tile.version == facts.versions[tile_id], "anchor tile changed");
                for chunk in &mut members {
                    let lane = &jobs[chunk.job].lane;
                    forward_step(chunk, lane, tile, (tile_id, depth), facts)?;
                }
                Ok(())
            })?;
        }
    }
    Ok(())
}

/// Each position history at `tile_id`: the trace overlay read, or the lane memory query.
fn histories(inputs: &[Vec<f32>], lane: &Lane, tile_id: usize, facts: &Facts) -> Result<Vec<Vec<f32>>> {
    let state = &lane.state;
    let shared_revision = state.shared_latent.as_ref().map_or(0, |value| value.step);
    inputs
        .iter()
        .map(|input| {
            if let Some(overlay) = &lane.overlay {
                return Ok(overlay.read(tile_id, input)?.history);
            }
            let retrieved = state.memory.query(
                input,
                tile_id,
                state.epoch,
                &facts.revisions,
                shared_revision,
            )?;
            Ok(state.options.history_input(retrieved))
        })
        .collect()
}

/// One unit's forward at `depth` on `tile`: the loop body of `Replay::forward_batch`.
fn forward_step(
    chunk: &mut Chunk,
    lane: &Lane,
    tile: &Tile,
    (tile_id, depth): (usize, usize),
    facts: &Facts,
) -> Result<()> {
    let state = &lane.state;
    let geometry = state.geometry;
    let batch_visits = state.options.batch_visits;
    let Chunk {
        prefixes,
        inputs,
        frames,
        batch,
        window,
        walker,
        live,
        ..
    } = chunk;
    let rows = batch.as_ref().zip(lane.deep.as_ref());
    let previous: Vec<&[f32]> = match (depth, rows) {
        (1.., Some(_)) => frames.iter().map(|f| &f[depth - 1].output[..]).collect(),
        _ => Vec::new(),
    };
    let histories = histories(inputs, lane, tile_id, facts)?;
    let zero = Gate::new(geometry.width);
    let gate = Gate::of(tile, &zero, lane.state.options.deep_source.is_next())?;
    let jobs = prefixes.iter().zip(inputs.iter()).zip(&histories).enumerate();
    let visits = if tile.batched(batch_visits) {
        let visits = jobs.map(|(index, ((prefix, input), history))| Visit {
            input,
            memory: &prefix.memory,
            deep: match rows {
                Some((batch, held)) if held.reads(depth) => batch.rows(held, &previous, (index, depth), gate),
                _ => Default::default(),
            },
            history,
        });
        tile.forward_batch(visits.collect())?
    } else {
        jobs.map(|(index, ((prefix, input), history))| match rows {
            Some((batch, held)) if held.reads(depth) && !batch.sources[index].is_empty() => {
                let deep = batch.rows(held, &previous, (index, depth), gate);
                tile.forward_deep(input, &prefix.memory, deep, history)
            }
            _ => tile.forward_cached(input, &prefix.memory, history),
        })
        .collect::<Result<Vec<_>>>()?
    };
    if let Some(window) = window.as_mut() {
        window.observe_visits(geometry, depth, (&visits, &histories))?;
    }
    let action = walker
        .as_mut()
        .expect("a unit in flight has a walker")
        .advance(tile)?;
    let rows = frames.iter_mut().zip(inputs.iter_mut()).zip(histories);
    for (((frames, input), history), (visit, cache)) in rows.zip(visits) {
        let input = std::mem::replace(input, visit.output.clone());
        frames.push(Frame {
            tile: tile_id,
            version: facts.versions[tile_id],
            input,
            output: visit.output,
            history,
            heads: visit.heads,
            latent: visit.latent,
            action,
            knot_overflow: visit.knot_overflow,
            raw_rms: visit.raw_rms,
            steer: None,
            cache,
        });
    }
    *live = action.is_some();
    Ok(())
}

/// After the forward loop: the unit outputs enter its lane deep cache and block window, and
/// the traces are built.
pub(super) fn finish_forward(chunk: &mut Chunk, lane: &mut Lane, facts: &Facts) -> Result<()> {
    if let (Some(batch), Some(cache)) = (&chunk.batch, lane.deep.as_mut()) {
        let outputs: Vec<Vec<&[f32]>> = chunk
            .frames
            .iter()
            .map(|f| f[..lane.state.topology.tiles()].iter().map(|f| &f.output[..]).collect())
            .collect();
        batch.push(cache, &outputs)?;
    }
    if let Some(mut window) = chunk.window.take() {
        let route = chunk.walker.take().expect("a unit in flight has a walker").finish();
        walk::log_routes(chunk.range.clone().map(|t| t as u64), &route.tiles);
        window.route.get_or_insert((route.tiles, route.actions));
        lane.walk = Some(window);
    }
    let frames = std::mem::take(&mut chunk.frames);
    chunk.traces = frames
        .into_iter()
        .zip(std::mem::take(&mut chunk.inputs))
        .map(|(frames, output)| Trace {
            frames,
            output,
            versions: facts.versions.clone(),
            read: None,
        })
        .collect();
    Ok(())
}

/// Readout tasks, then backward over depth from the end of every unit route, one read per
/// tile per step shared by the units whose route has that tile there.
pub(super) fn backward(chunks: &mut [Chunk], jobs: &[Job], store: &mut Store) -> Result<()> {
    let tiles = store.topology().tiles();
    for chunk in chunks.iter_mut() {
        let shared = &jobs[chunk.job].lane.state.shared;
        let text = &jobs[chunk.job].text;
        chunk.tasks = chunk
            .traces
            .iter()
            .zip(chunk.range.clone())
            .map(|(trace, t)| shared.task(&trace.output, text[t]))
            .collect::<Result<Vec<_>>>()?;
        chunk.upstreams = chunk
            .tasks
            .iter()
            .map(|task| task.input_correction.clone())
            .collect();
        chunk.corrections = chunk.traces.iter().map(|_| Vec::with_capacity(tiles)).collect();
    }
    let longest = chunks.iter().map(|c| c.traces[0].frames.len()).max().unwrap_or(0);
    for step in 0..longest {
        let due = chunks.iter().enumerate().filter_map(|(index, chunk)| {
            let length = chunk.traces[0].frames.len();
            (step < length).then(|| (index, chunk.traces[0].frames[length - 1 - step].tile))
        });
        for (tile_id, members) in grouped(due) {
            let mut members = members_mut(chunks, &members);
            store.read(tile_id, |tile| {
                let batch_visits = jobs[members[0].job].lane.state.options.batch_visits;
                let batched = tile.batched(batch_visits);
                clock::count_pass(clock::EVAL_BACKWARD, batched);
                for chunk in &mut members {
                    let depth = chunk.traces[0].frames.len() - 1 - step;
                    backward_step(chunk, tile, depth, batched)?;
                }
                Ok(())
            })?;
        }
    }
    Ok(())
}

/// One unit observe backward at `depth` on `tile`: the loop body of `Replay::score_run`.
fn backward_step(chunk: &mut Chunk, tile: &Tile, depth: usize, batched: bool) -> Result<()> {
    let Chunk {
        prefixes,
        traces,
        upstreams,
        corrections,
        ..
    } = chunk;
    if batched {
        observe_batch(tile, depth, (traces, prefixes), upstreams, corrections)?;
    } else {
        let jobs = traces.iter().zip(prefixes.iter()).zip(upstreams.iter_mut());
        for (((trace, prefix), upstream), corrected) in jobs.zip(corrections.iter_mut()) {
            let frame = &trace.frames[depth];
            ensure!(tile.version == frame.version, "stale connected anchor frame");
            corrected.push(norm::unit_clip(upstream)?);
            *upstream = tile
                .backward_with_cache(
                    &frame.cache,
                    &frame.input,
                    &prefix.memory,
                    &frame.history,
                    upstream,
                    None,
                    None,
                    None,
                )?
                .0;
        }
    }
    for trace in traces.iter_mut() {
        trace.frames[depth].cache = Cache::released();
    }
    Ok(())
}

/// The unit results enter its job: overlay writes or published records in position order,
/// then the continuation losses.
pub(super) fn apply(chunk: &mut Chunk, job: &mut Job, facts: &Facts) -> Result<()> {
    let corrections = std::mem::take(&mut chunk.corrections);
    for (trace, mut corrected) in chunk.traces.iter().zip(corrections) {
        corrected.reverse();
        match &mut job.lane.overlay {
            Some(overlay) => overlay.write(&trace.frames, &corrected)?,
            None => publish(&mut job.lane.state, trace, corrected, facts)?,
        }
    }
    for (t, task) in chunk.range.clone().zip(&chunk.tasks) {
        if t >= job.end {
            job.losses.push(task.loss);
        }
    }
    Ok(())
}

/// One position observed records, as `Replay::publish` does (revisions from the store facts).
fn publish(state: &mut State, trace: &Trace, corrections: Vec<Vec<f32>>, facts: &Facts) -> Result<()> {
    let shared_revision = state.shared_latent.as_ref().map_or(0, |value| value.step);
    for (frame, correction) in trace.frames.iter().zip(corrections) {
        state.memory.publish(Record {
            input: frame.input.clone(),
            output: frame.output.clone(),
            history: frame.history.clone(),
            correction,
            tile_id: frame.tile,
            revision: facts.revisions[frame.tile],
            shared_revision,
            epoch: state.epoch,
            kind: Kind::Observed,
            lane: None,
        })?;
        state.epoch += 1;
    }
    Ok(())
}
