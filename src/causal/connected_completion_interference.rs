//! Read-only gradient-interference probe on a plain exact connected checkpoint: do tile
//! gradients from different contexts agree, and where do mined (far-lookup) gradients fall; see
//! CONNECTED.md §Interference probe.

use super::super::connected_anchor::Trace;
use super::super::connected_config::CreditMode;
use super::super::connected_state::State;
use super::super::connected_store::Store;
use super::super::connected_tile_wave::{build, forward, peak_activation, Window};
use super::super::connected_walk::Walker;
use super::super::core_config::Config;
use super::super::core_corpus::Corpus;
use super::super::core_mined::{Spec, Weights};
use super::super::geometry::Geometry;
use super::super::store_api::TileStore;
use super::super::tile::{Cache, Tile};
use super::super::tile_gradients::TileGradients;
use super::super::tuning;
use super::attention::scratch;
use anyhow::{ensure, Result};
use serde_json::{json, Value};
use std::path::Path;

#[path = "connected_interference_fold.rs"]
mod fold;
#[path = "connected_interference_stats.rs"]
mod stats;
pub(in super::super) use stats::table;
#[path = "connected_interference_waves.rs"]
mod waves;
use waves::{draw, Wave, WAVE};

/// The probe on the checkpoint named in a run config.
pub(in super::super) fn interference_path(
    config: &Path,
    checkpoint: &str,
    (waves, seed): (usize, u64),
    mined: &Path,
) -> Result<Value> {
    let config: Config = serde_json::from_slice(&std::fs::read(config)?)?;
    config.validate()?;
    interference(&config, checkpoint, (waves, seed), mined, config.geometry())
}

/// `interference_path` on a parsed config and explicit geometry; refuses any state change.
pub(super) fn interference(
    config: &Config,
    checkpoint: &str,
    (waves, seed): (usize, u64),
    mined: &Path,
    geometry: Geometry,
) -> Result<Value> {
    ensure!(
        waves >= 2 && waves % 2 == 0 && waves <= 4096,
        "interference probe waves must be an even number in 2..=4096"
    );
    super::probe::open_with(config, checkpoint, geometry, "interference probe", true)?
        .run(checkpoint, |state, store, corpus| {
            measure(state, store, corpus, (waves, seed), mined)
        })
}

/// Waves are drawn in pairs (a, b of different stories), even pairs at hashed starts and odd
/// pairs around mined offsets; each pair runs forward together and backward tile by tile.
fn measure(
    state: &State,
    store: &mut Store,
    corpus: &Corpus,
    (waves, seed): (usize, u64),
    index: &Path,
) -> Result<Value> {
    tuning::set_connected(&state.options);
    let mut probe = scratch(state, store)?;
    let options = probe.options;
    ensure!(
        options.credit_mode == CreditMode::AnchorExact && options.deep_rows == 0,
        "interference probe supports plain anchor_exact checkpoints only (no deep rows)"
    );
    let spec = Spec { path: index.to_path_buf(), weight: 1.0, normalise: false };
    let mined = Weights::load(&spec, corpus.train_sha256(), corpus.length())?;
    let tile_ids: Vec<usize> = probe.topology.path().iter().map(|step| step.tile).collect();
    let mut tally = stats::Tally::new(tile_ids.len());
    let (mut used, mut drawn) = (Vec::new(), Vec::new());
    for pair in 0..waves as u64 / 2 {
        let seeded = pair % 2 == 1;
        let a = draw(corpus, &mined, (seed, 2 * pair, seeded), &mut used)?;
        let b = draw(corpus, &mined, (seed, 2 * pair + 1, seeded), &mut used)?;
        let plan = fold::Plan::new(seed, pair, [&a.mined, &b.mined]);
        let mut batch = prepare(&mut probe, store, corpus, &[a.start, b.start])?;
        for depth in (0..tile_ids.len()).rev() {
            let (traces, windows) = (&batch.traces[..], &batch.windows[..]);
            store.read(tile_ids[depth], |tile| {
                fold::fold_tile(tile, depth, (traces, windows), &mut batch.upstream, (&plan, &mut tally))
            })?;
            batch.traces.iter_mut().for_each(|trace| trace.frames[depth].cache = Cache::released());
        }
        drawn.push((pair, seeded, a, b));
    }
    Ok(report(&tally, &tile_ids, (waves, seed), (index, &mined), &drawn))
}

/// A forward-walked batch: the windows, every position's trace and its readout adjoint.
pub(super) struct Batch {
    pub windows: Vec<Window>,
    pub traces: Vec<Trace>,
    pub upstream: Vec<Vec<f32>>,
}

/// Builds `WAVE` consecutive windows at each train offset in `starts` and runs them forward
/// together along the sweep path, as the trainer's wave does.
pub(super) fn prepare(
    probe: &mut State,
    store: &mut Store,
    corpus: &Corpus,
    starts: &[u64],
) -> Result<Batch> {
    let options = probe.options;
    let mut windows = Vec::new();
    for &start in starts {
        probe.cursor = corpus.cursor(start)?;
        windows.extend(build(probe, corpus, &options, WAVE as u64)?);
    }
    let revisions = store.revisions();
    let sweep = (revisions.as_slice(), Walker::new(probe.topology, None, None), None);
    let (traces, _, _) = forward(probe, store, &options, sweep, (&windows, None))?;
    ensure!(
        traces.iter().all(|trace| trace.frames.len() == probe.topology.tiles()),
        "interference probe expects every position to visit every path tile"
    );
    let upstream = (traces.iter().zip(&windows))
        .map(|(trace, window)| Ok(probe.shared.task(&trace.output, window.target)?.input_correction))
        .collect::<Result<Vec<_>>>()?;
    Ok(Batch { windows, traces, upstream })
}

/// One loaded tile's backward for every position, as the trainer's `frame_backward` runs it
/// (`backward_with_cache` into a fresh gradient, unweighted task adjoint): each position's
/// gradient goes to `each` and its input adjoint becomes the next tile's `upstream`.
pub(super) fn visit_tile(
    tile: &Tile,
    depth: usize,
    (traces, windows): (&[Trace], &[Window]),
    upstream: &mut [Vec<f32>],
    mut each: impl FnMut(usize, TileGradients) -> Result<()>,
) -> Result<()> {
    for (at, (trace, window)) in traces.iter().zip(windows).enumerate() {
        let frame = &trace.frames[depth];
        ensure!(
            frame.tile == tile.id && tile.version == frame.version,
            "interference probe frame is stale"
        );
        let mut gradient = TileGradients::zeros(tile.geometry, tile.topology, tile.id)?;
        let memory = &window.prefix.memory;
        let (next, _) = tile.backward_with_cache(
            &frame.cache,
            &frame.input,
            memory,
            &frame.history,
            &upstream[at],
            None,
            Some(&mut gradient),
            None,
        )?;
        upstream[at] = next;
        each(at, gradient)?;
    }
    Ok(())
}

/// The JSON report: the tally plus the drawn waves and the method notes.
fn report(
    tally: &stats::Tally,
    tile_ids: &[usize],
    (waves, seed): (usize, u64),
    (index, mined): (&Path, &Weights),
    drawn: &[(u64, bool, Wave, Wave)],
) -> Value {
    let side = |w: &Wave| {
        json!({"start": w.start, "story": w.story,
            "mined_positions": w.mined.iter().filter(|&&m| m).count()})
    };
    let list: Vec<Value> = drawn
        .iter()
        .map(|(pair, seeded, a, b)| {
            json!({"pair": pair, "mined_seeded": seeded, "a": side(a), "b": side(b)})
        })
        .collect();
    let mut body = tally.report(tile_ids);
    body["probe"] = json!("interference-v1");
    body["waves"] = json!(waves);
    body["seed"] = json!(seed);
    body["positions_per_wave"] = json!(WAVE);
    body["mined_index"] = json!({"path": index, "count": mined.count()});
    body["peak_tile_gradient_bytes"] = json!(peak_activation());
    body["wave_pairs"] = json!(list);
    body["notes"] = json!(NOTES);
    body
}

const NOTES: &str = "gradients are the trainer's per-position, per-tile anchor_exact tile gradients from the unweighted task adjoint (mined weights scale a gradient linearly, so norm ratios are raw), at the frozen checkpoint, on train text only; waves are drawn in pairs of different stories (even pairs at hashed starts, odd pairs around mined offsets), the first position at least 256 bytes into its story with no story end inside the wave; sign agreement counts coordinates nonzero in both sums; samples within a pair share forward state and are not fully independent; up to 3 mined gradients per wave are kept whole to test the negative-cosine rate against the same wave's ordinary sum";

#[cfg(test)]
#[path = "connected_interference_contracts.rs"]
mod contracts;
