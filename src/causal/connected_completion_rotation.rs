//! Read-only rotation probe on an exact connected checkpoint: how much of each sweep step is a
//! rotation plus scale; see CONNECTED.md §Rotation probe.

use super::super::connected_config::Options;
use super::super::connected_state::State;
use super::super::connected_store::Store;
use super::super::connected_sweep::path;
use super::super::connected_tile_wave::{build, forward};
use super::super::core_config::{Config, Data};
use super::super::core_corpus::Corpus;
use super::super::execution::TrainingSource;
use super::super::geometry::{Geometry, TILES};
use super::super::store_api::TileStore;
use super::super::{connected_checkpoint, tuning};
use super::{fingerprint, io};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::path::Path;

#[path = "connected_rotation_math.rs"]
mod math;
use math::Map;

#[path = "connected_rotation_mixes.rs"]
mod mixes;
use mixes::Mixes;

/// Positions per tile-major batch.
const BATCH: usize = 32;

/// Interior path steps a skip may replace (not the first or last).
const INTERIOR: std::ops::Range<usize> = 1..TILES - 1;

/// The probe on the checkpoint named in a run config.
pub(in super::super) fn rotation_path(
    config: &Path,
    checkpoint: &str,
    positions: usize,
    mixes: bool,
) -> Result<Value> {
    let config: Config = serde_json::from_slice(&std::fs::read(config)?)?;
    config.validate()?;
    rotation(&config, checkpoint, positions, mixes, Geometry::candidate())
}

/// `rotation_path` on a parsed config and explicit geometry; refuses any state change.
pub(super) fn rotation(
    config: &Config,
    checkpoint: &str,
    positions: usize,
    mixes: bool,
    geometry: Geometry,
) -> Result<Value> {
    ensure!(
        (4..=1 << 20).contains(&positions) && positions.is_multiple_of(2),
        "rotation probe positions must be even and in 4..=1048576"
    );
    let options = config
        .connected
        .context("rotation probe requires connected options")?;
    // Skip continuations run tiles without deep rows, so they would not match the trained path.
    ensure!(
        options.deep_rows == 0,
        "rotation probe refuses deep_rows checkpoints"
    );
    let Data::Corpus {
        root,
        manifest_sha256: manifest,
        window,
    } = &config.data
    else {
        anyhow::bail!("rotation probe requires a corpus checkpoint");
    };
    let mut scratch = io::Scratch::new()?;
    let source = io::checkpoint_path(&config.out, checkpoint)?;
    connected_checkpoint::check_tile_count(&source)?;
    let snapshot = scratch.path.join("checkpoints").join(checkpoint);
    let hash = io::snapshot(&source, &snapshot, geometry)?;
    tuning::install(config.knobs());
    let identity = config.identity()?;
    let loaded = connected_checkpoint::load(
        &snapshot,
        &scratch.path,
        geometry,
        &identity,
        options.workers,
    )?;
    let state = State::restore(&loaded.payloads, geometry, config.seed)?;
    ensure!(
        state.anchors == loaded.anchors && state.options.with_paging(&options) == options,
        "rotation probe state/options mismatch"
    );
    ensure!(
        &state.cursor.data.manifest_sha256 == manifest,
        "rotation probe corpus mismatch"
    );
    let corpus = Corpus::open(root, manifest, (*window).max(32))?;
    let mut store = loaded.store;
    let before = fingerprint(&state, &mut store)?;
    let mut report = measure(&state, &mut store, &corpus, (positions, mixes))?;
    ensure!(
        before == fingerprint(&state, &mut store)?
            && hash == io::checkpoint_hash(&snapshot, geometry)?,
        "rotation probe mutated loaded state or snapshot"
    );
    scratch.remove()?;
    report["checkpoint"] = json!(checkpoint);
    report["anchors"] = json!(state.anchors);
    Ok(report)
}

/// Every path step's input and output per position, the unskipped loss, and (report half)
/// per interior step the identity-skip and rotation-skip losses.
#[derive(Default)]
struct Samples {
    inputs: Vec<Vec<Vec<f32>>>,
    outputs: Vec<Vec<Vec<f32>>>,
    loss: f64,
    skipped: Vec<[f64; 2]>,
    /// Readout loss sums of the state after j path tiles, j = 0..=TILES (0: route entry).
    depth: Vec<f64>,
    count: usize,
}

/// Fits on the first half of `positions` training-stream positions, reports on the second.
fn measure(
    state: &State,
    store: &mut Store,
    corpus: &Corpus,
    (positions, mixes): (usize, bool),
) -> Result<Value> {
    tuning::set_connected(&state.options);
    // A scratch copy: memory reads update its counters, never the loaded state.
    let mut probe = State::restore(&state.payloads()?, state.geometry, state.seed)?;
    probe.attach_view(store.view)?;
    let width = state.geometry.width;
    let half = positions / 2;
    let fit = collect(&mut probe, store, corpus, half, (None, None))?;
    let skips: Vec<Map> = INTERIOR
        .map(|j| Map::rotation(&fit.inputs[j], &fit.outputs[j], width))
        .collect();
    let mut mixed = mixes.then(Mixes::new);
    let held = collect(&mut probe, store, corpus, half, (Some(&skips), mixed.as_mut()))?;
    let pairs: Vec<Value> = (0..TILES - 1)
        .map(|k| {
            let (x, y) = (&fit.outputs[k], &fit.outputs[k + 1]);
            let (test_x, test_y) = (&held.outputs[k], &held.outputs[k + 1]);
            json!({"step": k, "tile": path()[k].tile, "next_tile": path()[k + 1].tile,
                "identity": Map::identity(x, y, width).explained(test_x, test_y),
                "rotation_scale": Map::rotation(x, y, width).explained(test_x, test_y),
                "linear": Map::linear(x, y, width).explained(test_x, test_y)})
        })
        .collect();
    let count = held.count as f64;
    let skips: Vec<Value> = INTERIOR
        .zip(&held.skipped)
        .map(|(j, [identity, rotation])| {
            json!({"step": j, "tile": path()[j].tile, "identity_skip_loss": identity / count,
                "rotation_skip_loss": rotation / count})
        })
        .collect();
    let depth_curve: Vec<Value> = held
        .depth
        .iter()
        .enumerate()
        .map(|(tiles, sum)| json!({"tiles": tiles, "loss": sum / count}))
        .collect();
    let mean = |key: &str, values: &[Value]| {
        values.iter().filter_map(|v| v[key].as_f64()).sum::<f64>() / values.len() as f64
    };
    let mixes = mixed.map(|sums| sums.report(count, held.loss / count, &skips));
    let mut report = json!({
        "probe": "rotation-v1", "positions": positions, "fit_positions": half,
        "report_positions": held.count, "loss": held.loss / count,
        "pairs": pairs, "skips": skips,
        "depth_curve": depth_curve, "all_skipped_loss": held.depth[0] / count,
        "mean": {"identity": mean("identity", &pairs), "rotation_scale": mean("rotation_scale", &pairs),
            "linear": mean("linear", &pairs),
            "identity_skip_loss": mean("identity_skip_loss", &skips),
            "rotation_skip_loss": mean("rotation_skip_loss", &skips)},
    });
    if let Some(mixes) = mixes {
        report["mixes"] = mixes;
    }
    Ok(report)
}

/// `count` consecutive positions from the probe cursor in tile-major batches; with `skips`,
/// also each interior skip's continuation loss, and with `mixes` the W0 weight-mean losses.
fn collect(
    probe: &mut State,
    store: &mut Store,
    corpus: &Corpus,
    count: usize,
    (skips, mut mixes): (Option<&[Map]>, Option<&mut Mixes>),
) -> Result<Samples> {
    let options: Options = probe.options;
    let mut samples = Samples {
        inputs: vec![Vec::new(); TILES],
        outputs: vec![Vec::new(); TILES],
        skipped: vec![[0.0; 2]; INTERIOR.len()],
        depth: vec![0.0; TILES + 1],
        ..Samples::default()
    };
    while samples.count < count {
        let size = BATCH.min(count - samples.count);
        let windows = build(probe, corpus, &options, size as u64)?;
        let revisions = std::array::from_fn(|id| store.slots[id].meta.revision);
        let (traces, _) = forward(probe, store, &options, &revisions, (&windows, None))?;
        for (trace, window) in traces.iter().zip(&windows) {
            samples.loss += f64::from(probe.shared.task(&trace.output, window.target)?.loss);
            // Depth curve: the readout of the state after j tiles (frame j's input; j = TILES
            // is the final output, the same vector `loss` reads).
            let states = trace.frames.iter().map(|f| &f.input).chain([&trace.output]);
            for (sum, state) in samples.depth.iter_mut().zip(states) {
                *sum += f64::from(probe.shared.task(state, window.target)?.loss);
            }
            for (step, frame) in trace.frames.iter().enumerate() {
                samples.inputs[step].push(frame.input.clone());
                samples.outputs[step].push(frame.output.clone());
            }
        }
        if let Some(skips) = skips {
            continue_skips(
                probe,
                store,
                (&windows, &traces),
                skips,
                &mut samples.skipped,
            )?;
        }
        if let Some(mixes) = mixes.as_deref_mut() {
            mixes.add(probe, store, (&windows, &traces))?;
        }
        for _ in 0..size {
            corpus.advance_anchor(&mut probe.cursor)?;
        }
        probe.anchors += size as u64;
        samples.count += size;
    }
    Ok(samples)
}

/// For every interior step j and both replacements (identity, `skips[j]`), runs path steps
/// j+1.. tile-major from the replaced output, each step re-reading memory at the replaced state
/// (the frozen records or the tile's traces, as the unskipped pass read them); adds final losses.
fn continue_skips(
    probe: &mut State,
    store: &mut Store,
    (windows, traces): (
        &[super::super::connected_tile_wave::Window],
        &[super::super::connected_anchor::Trace],
    ),
    skips: &[Map],
    sums: &mut [[f64; 2]],
) -> Result<()> {
    // states[j - 1][variant][position]
    let mut states: Vec<[Vec<Vec<f32>>; 2]> = vec![[Vec::new(), Vec::new()]; INTERIOR.len()];
    for step in 2..TILES {
        let j = step - 1;
        let inputs = traces.iter().map(|trace| trace.frames[j].input.clone());
        states[j - 1][0] = inputs.clone().collect();
        states[j - 1][1] = inputs.map(|input| skips[j - 1].apply(&input)).collect();
        let revisions = std::array::from_fn(|id| store.slots[id].meta.revision);
        let options = probe.options;
        store.read(path()[step].tile, |tile| {
            for variants in &mut states[..j] {
                for variant in variants.iter_mut() {
                    for (index, state) in variant.iter_mut().enumerate() {
                        let memory = &windows[index].prefix.memory;
                        let history = if options.memory_kind.is_records() {
                            let read = super::super::connected_reach::anchor_read;
                            read(probe, state, tile.id, &revisions, &options)?
                        } else {
                            super::super::connected_trace::read_tile(tile, state)?.history
                        };
                        *state = tile.forward(state, memory, &history)?.output;
                    }
                }
            }
            Ok(())
        })?;
    }
    for (variants, sum) in states.iter().zip(sums.iter_mut()) {
        for (variant, total) in variants.iter().zip(sum.iter_mut()) {
            for (output, window) in variant.iter().zip(windows) {
                *total += f64::from(probe.shared.task(output, window.target)?.loss);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "connected_rotation_contracts.rs"]
mod contracts;
