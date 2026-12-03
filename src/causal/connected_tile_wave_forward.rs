//! Tile-order wave passes 1 and 2: window build and tile-major forward; see CONNECTED.md
//! §Tile-order waves.

use super::super::connected_anchor::{Frame, Trace};
use super::super::connected_config::Options;
use super::super::connected_deep::{self as deep, Batch, Gate};
use super::super::connected_state::State;
use super::super::connected_store::Store;
use super::super::connected_trace::Read;
use super::super::connected_walk::{self as walk, Walker, WaveRoute};
use super::super::execution::TrainingSource;
use super::super::shared::Prefix;
use super::super::tile::{Cache, Forward, Tile, Visit};
use super::super::connected_farsignal::gain::Shadow;
use anyhow::{ensure, Result};

/// One wave position's window, target byte and curriculum scale (pass 1).
pub(in crate::causal) struct Window {
    pub prefix: Prefix,
    pub target: u8,
    pub scale: f64,
    /// Task-gradient multiplier of this position (`core_mined`); 1.0 without mined anchors.
    pub weight: f32,
    /// Whether this position starts the stream (`[START]` window): deep rows stop here.
    pub start: bool,
}

/// Pass 1: every window under the wave-start shared weights, walking a cursor copy; tail groups
/// share their row build and one curriculum draw keyed by their first anchor.
pub(in crate::causal) fn build<S: TrainingSource>(
    state: &State,
    source: &S,
    options: &Options,
    length: u64,
) -> Result<Vec<Window>> {
    use super::super::connected_landmark::{curriculum_at, scaled, slice_with};
    let conv = super::super::connected_prefix_conv::weights(&state.prefix_conv);
    let mut cursor = state.cursor.clone();
    let mut windows = Vec::with_capacity(length as usize);
    let group = u64::from(options.tail_queries);
    while (windows.len() as u64) < length {
        let anchor = state.anchors + windows.len() as u64;
        let size = group.min(length - windows.len() as u64) as usize;
        let fraction = curriculum_at(state, anchor);
        let shared = if size > 1 {
            super::super::connected_tail::prefixes_at(
                state,
                source,
                cursor.clone(),
                size,
                fraction,
            )?
        } else {
            None
        };
        let mut shared = shared.map(Vec::into_iter);
        for member in 0..size {
            let full = source.pending_prefix(&cursor)?;
            let prefix = match shared.as_mut().and_then(Iterator::next) {
                Some(prefix) => prefix,
                None => {
                    // Alone (K = 1 or an epoch wrap): this position's own draw, as position order.
                    let draw = curriculum_at(state, anchor + member as u64);
                    state
                        .shared
                        .prefix_with_conv(&slice_with(draw, full.clone()).0, conv)?
                }
            };
            let (scale, _) = scaled(*options, prefix.bytes.len(), full.len());
            let target = source.anchor_target(&cursor)?.byte;
            windows.push(Window {
                prefix,
                target,
                scale,
                weight: source.anchor_weight(&cursor),
                start: cursor.completion_offset == 0,
            });
            source.advance_anchor(&mut cursor)?;
        }
    }
    Ok(windows)
}

/// Pass 2: along the route `walker` builds (the sweep path, or a walk decided from the previous
/// wave's inputs in `window`, which gathers this wave's), each tile read once and run for every
/// position; record reads all see the wave-start epoch and shared revision, trace reads the loaded tile's traces.
/// Returns the traces, under `memory_kind: trace` every position's per-depth trace reads, and
/// the route. Under `deep_rows`, tiles below the first also attend the batch's deep rows.
pub(in crate::causal) fn forward(
    state: &mut State,
    store: &mut Store,
    options: &Options,
    (revisions, mut walker, mut window): (&[u64], Walker, Option<&mut walk::Window>),
    (windows, rows): (&[Window], Option<(&Batch, &deep::Cache)>),
) -> Result<(Vec<Trace>, Vec<Vec<Read>>, WaveRoute, Option<Shadow>)> {
    use super::super::store_api::TileStore;
    let versions = store.versions()?;
    let mut inputs: Vec<Vec<f32>> = windows
        .iter()
        .map(|window| window.prefix.initial(state.geometry).to_vec())
        .collect();
    let tiles = state.topology.tiles();
    let mut frames: Vec<Vec<Frame>> = windows.iter().map(|_| Vec::with_capacity(tiles)).collect();
    let mut reads: Vec<Vec<Read>> = windows.iter().map(|_| Vec::new()).collect();
    let traced = !options.memory_kind.is_records();
    let width = state.geometry.width;
    let geometry = state.geometry;
    let samples = options.farsignal.filter(|_| rows.is_some()).map_or(0, |f| f.far_gain_samples);
    let mut shadow = Shadow::new(samples, &inputs);
    for depth in 0..tiles {
        let tile_id = walker.current();
        let previous: Vec<&[f32]> = match (depth, rows) {
            (1.., Some(_)) => frames.iter().map(|f| &f[depth - 1].output[..]).collect(),
            _ => Vec::new(),
        };
        let records = (!traced)
            .then(|| {
                let read = |input: &Vec<f32>| {
                    super::super::connected_reach::anchor_read(
                        state, input, tile_id, revisions, options,
                    )
                };
                inputs.iter().map(read).collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        let batch_visits = options.batch_visits;
        let (visits, action) = store.read(tile_id, |tile| {
            ensure!(tile.version == versions[tile_id], "anchor tile changed");
            let zero = Gate::new(width);
            let gate = Gate::of(tile, &zero, options.deep_source.is_next())?;
            let prepared = (inputs.iter().enumerate())
                .map(|(index, input)| {
                    let (history, read) = match &records {
                        Some(histories) => (histories[index].clone(), None),
                        None => {
                            let read = super::super::connected_trace::read_tile(tile, input)?;
                            (read.history.clone(), Some(read))
                        }
                    };
                    let deep = match rows.filter(|(_, held)| held.reads(depth)) {
                        Some((batch, held)) if !batch.sources[index].is_empty() => {
                            Some(batch.rows(held, &previous, (index, depth), gate))
                        }
                        _ => None,
                    };
                    Ok((history, read, deep))
                })
                .collect::<Result<Vec<_>>>()?;
            let deep: Vec<bool> = prepared.iter().map(|(_, _, rows)| rows.is_some()).collect();
            if let Some((batch, _)) = rows.filter(|(_, held)| held.reads(depth)) {
                (0..prepared.len()).for_each(|i| {
                    deep::observe_presence(batch.sources[i].len(), batch.age_sum(i, options.anchor_batch))
                });
            }
            let (mut histories, mut reads, mut deeps) = (Vec::new(), Vec::new(), Vec::new());
            for (history, read, rows) in prepared {
                histories.push(history);
                reads.push(read);
                deeps.push(rows);
            }
            let forwards = run(tile, batch_visits, (windows, &inputs, &histories), deeps)?;
            if let Some(shadow) = shadow.as_mut() {
                let memories: Vec<&[f32]> = windows.iter().map(|w| &w.prefix.memory[..]).collect();
                shadow.visit(tile, (&memories, &inputs, &histories), &deep, &forwards)?;
            }
            // Deep-row telemetry per position in cursor order, as the per-visit path fed it.
            for ((window, (_, cache)), deep) in windows.iter().zip(&forwards).zip(deep) {
                if deep {
                    let memory = &window.prefix.memory;
                    let mass = tile.deep_mass(cache, memory.len() / width);
                    let attended = super::super::tile::Tile::deep_rows(cache);
                    deep::observe_rows(attended, memory, width, mass);
                }
            }
            // Walks: this block's router inputs decide the next block's route.
            if let Some(window) = window.as_deref_mut() {
                window.observe_visits(geometry, depth, (&forwards, &histories))?;
            }
            let action = walker.advance(tile)?;
            let forwards = forwards.into_iter().zip(histories).zip(reads);
            let visits = forwards
                .map(|(((visit, cache), history), read)| (visit, cache, history, read))
                .collect::<Vec<_>>();
            Ok((visits, action))
        })?;
        let rows = frames
            .iter_mut()
            .zip(inputs.iter_mut())
            .zip(reads.iter_mut());
        for (((frames, input), reads), (visit, cache, history, read)) in rows.zip(visits) {
            if let Some(read) = read {
                super::super::connected_trace::observe_read(read.norm);
                super::super::connected_trace::observe_history(&read.history);
                reads.push(read);
            }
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
    let traces = frames.into_iter().zip(inputs);
    let traces = traces
        .map(|(frames, output)| Trace {
            frames,
            output,
            versions: versions.clone(),
            read: None,
        })
        .collect();
    Ok((traces, reads, walker.finish(), shadow))
}

/// One tile's forwards for every position: one batch, or one visit each (`batch_visits`).
fn run(
    tile: &Tile,
    batch_visits: bool,
    (windows, inputs, histories): (&[Window], &[Vec<f32>], &[Vec<f32>]),
    deeps: Vec<Option<super::super::attention::DeepRows>>,
) -> Result<Vec<(Forward, Cache)>> {
    let jobs = windows.iter().zip(inputs).zip(histories).zip(deeps);
    let batched = tile.batched(batch_visits);
    super::super::connected_phase_clock::count_pass(
        super::super::connected_phase_clock::FORWARD,
        batched,
    );
    if batched {
        let visits = jobs
            .map(|(((window, input), history), deep)| Visit {
                input,
                memory: &window.prefix.memory,
                deep: deep.unwrap_or_default(),
                history,
            })
            .collect();
        return tile.forward_batch(visits);
    }
    jobs.map(|(((window, input), history), deep)| {
        let memory = &window.prefix.memory;
        match deep {
            Some(rows) => tile.forward_deep(input, memory, rows, history),
            None => tile.forward_cached(input, memory, history),
        }
    })
    .collect()
}
