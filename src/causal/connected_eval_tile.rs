//! Tile-major frozen scoring for tile-order runs: a batch of positions reads each route tile once
//! for its forward and once for its observe backward; see CONNECTED.md §Tile-order waves.

use super::super::super::connected_anchor::{Frame, Trace};
use super::super::super::connected_deep::{Batch, Gate};
use super::super::super::connected_phase_clock as clock;
use super::super::super::connected_signal::{Kind, Record};
use super::super::super::connected_walk::{self as walk, Window};
use super::super::super::norm;
use super::super::super::store_api::TileStore;
use super::super::super::tile::{Reverse, Tile, Visit};
use super::Replay;
use anyhow::{ensure, Result};

/// Policy label of tile-major evaluation: memory reads see only earlier batches' records.
pub(in crate::causal) const MEMORY_POLICY: &str =
    "isolated-observe-then-frozen-local-lanes-tile-batch-v1";

impl Replay<'_> {
    /// Test view of the replay's store (paging counters).
    #[cfg(test)]
    pub fn store(&self) -> &super::Store {
        self.store
    }

    /// Test view of what scoring published: the scratch record memory
    /// and every tile's overlay traces (trace memory), as exact debug text.
    #[cfg(test)]
    pub fn published(&self) -> Result<String> {
        let traces = self.overlay.as_ref().map(|overlay| {
            (0..self.state.topology.tiles())
                .map(|tile| format!("{:?}", overlay.traces(tile)))
                .collect::<String>()
        });
        Ok(format!("{:?}{traces:?}", self.state.memory))
    }

    /// Scores `(window bytes, target, key)` positions as one batch: every forward reads the
    /// scratch memory as it stands at batch start, then each position is observed in order.
    pub fn score_batch(&mut self, items: &[(Vec<u8>, u8, u64)]) -> Result<Vec<f32>> {
        // Walk runs: one route per stream block (key div anchor_batch), so a batch splits there.
        let Some(block) = self
            .walk
            .as_ref()
            .map(|_| u64::from(self.state.options.anchor_batch))
        else {
            return self.score_run(items);
        };
        let mut losses = Vec::with_capacity(items.len());
        for run in items.chunk_by(|a, b| a.2 / block == b.2 / block) {
            losses.extend(self.score_run(run)?);
        }
        Ok(losses)
    }

    /// `score_batch` for positions sharing one route.
    fn score_run(&mut self, items: &[(Vec<u8>, u8, u64)]) -> Result<Vec<f32>> {
        ensure!(
            self.context.is_none() && self.state.sections.is_none(),
            "tile-major evaluation refuses contextual rows and shared sections"
        );
        let prefixes = items
            .iter()
            .map(|(bytes, _, key)| self.prefix(bytes, *key, 0))
            .collect::<Result<Vec<_>>>()?;
        let keys: Vec<u64> = items.iter().map(|(_, _, key)| *key).collect();
        let targets: Vec<u8> = items.iter().map(|(_, target, _)| *target).collect();
        let mut traces = self.forward_batch(&prefixes, &keys, Some(&targets))?;
        let shared = &self.state.shared;
        let tasks = traces
            .iter()
            .zip(items)
            .map(|(trace, (_, target, _))| shared.task(&trace.output, *target))
            .collect::<Result<Vec<_>>>()?;
        let mut upstreams: Vec<Vec<f32>> = tasks
            .iter()
            .map(|task| task.input_correction.clone())
            .collect();
        let batch_visits = self.state.options.batch_visits;
        let route_capacity = self.state.topology.tiles();
        let mut corrections: Vec<Vec<Vec<f32>>> = items
            .iter()
            .map(|_| Vec::with_capacity(route_capacity))
            .collect();
        // Every position of the batch took the same route.
        let route: Vec<usize> = traces[0].frames.iter().map(|frame| frame.tile).collect();
        for (depth, &tile_id) in route.iter().enumerate().rev() {
            self.store.read(tile_id, |tile| {
                let batched = tile.batched(batch_visits);
                clock::count_pass(clock::EVAL_BACKWARD, batched);
                if batched {
                    return observe_batch(
                        tile,
                        depth,
                        (&traces, &prefixes),
                        &mut upstreams,
                        &mut corrections,
                    );
                }
                let jobs = traces.iter().zip(&prefixes).zip(&mut upstreams);
                for (((trace, prefix), upstream), corrected) in jobs.zip(&mut corrections) {
                    let frame = &trace.frames[depth];
                    ensure!(
                        tile.version == frame.version,
                        "stale connected anchor frame"
                    );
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
                Ok(())
            })?;
            for trace in &mut traces {
                trace.frames[depth].cache = super::super::super::tile::Cache::released();
            }
        }
        for (trace, mut corrected) in traces.iter().zip(corrections) {
            corrected.reverse();
            match &mut self.overlay {
                Some(overlay) => overlay.write(&trace.frames, &corrected)?,
                None => self.publish(trace, corrected)?,
            }
        }
        Ok(tasks.iter().map(|task| task.loss).collect())
    }

    /// Pass along the route (sweep path or argmax walk): each tile read once and run for every
    /// prefix of consecutive `keys`; under deep rows each tile below the first also reads the replay's own deep-row
    /// cache and this batch's earlier outputs, and the batch is pushed into that cache.
    pub(super) fn forward_batch(
        &mut self,
        prefixes: &[super::Prefix],
        keys: &[u64],
        targets: Option<&[u8]>,
    ) -> Result<Vec<Trace>> {
        // Late fill before any row is built: a generated newest position's target is this
        // batch's own byte (see AGENTS.md §Generation with far rows).
        // An empty window fills nothing, so the unfilled guard refuses the next push.
        if let (Some(cache), Some(&byte)) = (self.deep.as_mut(), prefixes.first().and_then(|p| p.bytes.last())) {
            cache.fill(keys[0], byte, self.state.seed);
        }
        let (state, overlay) = (&self.state, self.overlay.as_ref());
        let batch = self
            .deep
            .as_ref()
            .map(|cache| {
                let lengths: Vec<usize> = prefixes.iter().map(|p| p.bytes.len()).collect();
                let bytes: Vec<&[u8]> = prefixes.iter().map(|p| &p.bytes[..]).collect();
                let seed_width = (state.seed, state.geometry.width);
                Batch::windowed(cache, keys.to_vec(), vec![false; keys.len()], &lengths)?
                    .coded(cache, seed_width, (&bytes, targets))
            })
            .transpose()?;
        let rows = batch.as_ref().zip(self.deep.as_ref());
        let revisions = self.store.revisions();
        let shared_revision = state.shared_latent.as_ref().map_or(0, |value| value.step);
        let versions = self.store.versions()?;
        let (geometry, batch_visits) = (state.geometry, state.options.batch_visits);
        let mut inputs: Vec<Vec<f32>> = prefixes
            .iter()
            .map(|p| p.initial(geometry).to_vec())
            .collect();
        let mut frames: Vec<Vec<Frame>> = prefixes.iter().map(|_| Vec::new()).collect();
        // Walk runs: the block's route, decided once (argmax, checkpointed charges never
        // updated) from the previous block's inputs, which this batch's inputs then extend.
        let mut window = self.walk.take();
        let mut walker = walk::block_walker(state, window.as_mut(), keys)?;
        let tiles = state.topology.tiles();
        for depth in 0..tiles {
            let tile_id = walker.current();
            let previous: Vec<&[f32]> = match (depth, rows) {
                (1.., Some(_)) => frames.iter().map(|f| &f[depth - 1].output[..]).collect(),
                _ => Vec::new(),
            };
            let histories = inputs
                .iter()
                .map(|input| {
                    if let Some(overlay) = overlay {
                        return Ok(overlay.read(tile_id, input)?.history);
                    }
                    let retrieved = state.memory.query(
                        input,
                        tile_id,
                        state.epoch,
                        &revisions,
                        shared_revision,
                    )?;
                    Ok(state.options.history_input(retrieved))
                })
                .collect::<Result<Vec<_>>>()?;
            let (visits, action) = self.store.read(tile_id, |tile| {
                ensure!(tile.version == versions[tile_id], "anchor tile changed");
                let zero = Gate::new(geometry.width);
                let gate = Gate::of(tile, &zero, state.options.deep_source.is_next())?;
                let jobs = prefixes.iter().zip(&inputs).zip(&histories).enumerate();
                let batched = tile.batched(batch_visits);
                clock::count_pass(clock::EVAL_FORWARD, batched);
                let visits = if batched {
                    let visits = jobs.map(|(index, ((prefix, input), history))| Visit {
                        input,
                        memory: &prefix.memory,
                        deep: match rows {
                            Some((batch, held)) if held.reads(depth) => {
                                batch.rows(held, &previous, (index, depth), gate)
                            }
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
                let action = walker.advance(tile)?;
                Ok((visits, action))
            })?;
            let rows = frames.iter_mut().zip(inputs.iter_mut()).zip(histories);
            for (((frames, input), history), (visit, cache)) in rows.zip(visits) {
                let input = std::mem::replace(input, visit.output.clone());
                frames.push(Frame {
                    tile: tile_id,
                    version: versions[tile_id],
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
            if action.is_none() {
                break;
            }
        }
        if let (Some(batch), Some(cache)) = (&batch, self.deep.as_mut()) {
            let outputs: Vec<Vec<&[f32]>> = frames
                .iter()
                .map(|f| f[..tiles].iter().map(|f| &f.output[..]).collect())
                .collect();
            batch.push(cache, &outputs)?;
        }
        if let Some(mut window) = window {
            let route = walker.finish();
            walk::log_routes(keys.iter().copied(), &route.tiles);
            window.route.get_or_insert((route.tiles, route.actions));
            self.walk = Some(window);
        }
        let traces: Vec<Trace> = frames
            .into_iter()
            .zip(inputs)
            .map(|(frames, output)| Trace {
                frames,
                output,
                versions: versions.clone(),
                read: None,
            })
            .collect();
        super::super::super::connected_tile_wave::observe_frozen(
            (&traces, prefixes),
            (
                self.overlay.is_some(),
                self.deep.as_ref().map_or(0, |cache| cache.bytes()),
            ),
            (self.state.geometry, self.state.topology.tiles()),
        );
        Ok(traces)
    }

    /// Test hook: start this replay's block window from `window` (a training window).
    #[cfg(test)]
    pub fn seed_walk(&mut self, window: Window) {
        self.walk = Some(window);
    }

    /// Publishes one position's observed records, as `observe` does for a single position.
    fn publish(&mut self, trace: &Trace, corrections: Vec<Vec<f32>>) -> Result<()> {
        let shared_revision = self
            .state
            .shared_latent
            .as_ref()
            .map_or(0, |value| value.step);
        for (frame, correction) in trace.frames.iter().zip(corrections) {
            self.state.memory.publish(Record {
                input: frame.input.clone(),
                output: frame.output.clone(),
                history: frame.history.clone(),
                correction,
                tile_id: frame.tile,
                revision: self.store.slots[frame.tile].meta.revision,
                shared_revision,
                epoch: self.state.epoch,
                kind: Kind::Observed,
                lane: None,
            })?;
            self.state.epoch += 1;
        }
        Ok(())
    }
}

/// One tile's observe backward for the whole batch (no parameter sink), per-position
/// corrections first in order, as the per-visit loop records them.
pub(super) fn observe_batch(
    tile: &Tile,
    depth: usize,
    (traces, prefixes): (&[Trace], &[super::Prefix]),
    upstreams: &mut [Vec<f32>],
    corrections: &mut [Vec<Vec<f32>>],
) -> Result<()> {
    for ((trace, upstream), corrected) in traces.iter().zip(upstreams.iter()).zip(corrections) {
        ensure!(
            tile.version == trace.frames[depth].version,
            "stale connected anchor frame"
        );
        corrected.push(norm::unit_clip(upstream)?);
    }
    let jobs = (traces.iter().zip(prefixes).zip(upstreams.iter()))
        .map(|((trace, prefix), upstream)| Reverse {
            cache: &trace.frames[depth].cache,
            memory: &prefix.memory,
            upstream,
            prefix: None,
            deep: None,
        })
        .collect();
    let results = tile.backward_batch(jobs, None)?;
    for (upstream, (result, _)) in upstreams.iter_mut().zip(results) {
        *upstream = result;
    }
    Ok(())
}
