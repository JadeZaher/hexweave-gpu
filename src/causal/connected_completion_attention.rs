//! Read-only attention reach probe on an exact connected checkpoint: where each head's softmax
//! mass sits by byte distance and whether the anchor loss's gradient reaches those rows; see
//! CONNECTED.md §Attention reach probe.

use super::super::connected_state::State;
use super::super::connected_store::Store;
use super::super::connected_tile_wave::{build, forward};
use super::super::connected_walk::Walker;
use super::super::core_config::Config;
use super::super::core_corpus::Corpus;
use super::super::geometry::Geometry;
use super::super::store_api::TileStore;
use super::super::tuning;
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::path::Path;

#[path = "connected_attention_bins.rs"]
mod bins;
pub(in super::super) use bins::table;
use bins::{row_bins, Head, LABELS};

/// Positions per tile-major batch.
const BATCH: usize = 32;
/// Softmax mass summed over all bins must be 1 up to f32 rounding.
const MASS_TOLERANCE: f64 = 1e-3;

/// The probe on the checkpoint named in a run config.
pub(in super::super) fn attention_path(
    config: &Path,
    checkpoint: &str,
    positions: usize,
) -> Result<Value> {
    let config: Config = serde_json::from_slice(&std::fs::read(config)?)?;
    config.validate()?;
    attention(&config, checkpoint, positions, config.geometry())
}

/// `attention_path` on a parsed config and explicit geometry; refuses any state change.
pub(super) fn attention(
    config: &Config,
    checkpoint: &str,
    positions: usize,
    geometry: Geometry,
) -> Result<Value> {
    ensure!(
        (1..=1 << 20).contains(&positions),
        "attention probe positions must be in 1..=1048576"
    );
    let options = config
        .connected
        .context("attention probe requires connected options")?;
    // Deep rows need the rolling cache and its batch; the probe attends window rows only.
    ensure!(
        options.deep_rows == 0,
        "attention probe refuses deep_rows checkpoints"
    );
    super::probe::open(config, checkpoint, geometry, "attention probe")?
        .run(checkpoint, |state, store, corpus| {
            measure(state, store, corpus, positions)
        })
}

/// Samples `positions` training-stream positions in batches of 32 consecutive ones (each batch
/// at a hashed offset with a full window behind it) and reports the reach per tile and head.
fn measure(state: &State, store: &mut Store, corpus: &Corpus, positions: usize) -> Result<Value> {
    tuning::set_connected(&state.options);
    // A scratch copy: memory reads update its counters, never the loaded state.
    let mut probe = State::restore(
        &state.payloads()?,
        state.geometry,
        state.topology,
        state.seed,
    )?;
    probe.attach_view(store.view)?;
    // Full windows, as evaluation sees them.
    probe.options.window_curriculum = false;
    ensure!(
        !probe.options.walks() && probe.options.deep_rows == 0,
        "attention probe follows the sweep path over window rows"
    );
    let (tiles, heads) = (probe.topology.tiles(), probe.geometry.heads);
    let mut reach = vec![vec![Head::default(); heads]; tiles];
    let (mut done, mut batch) = (0, 0u64);
    while done < positions {
        let size = BATCH.min(positions - done);
        probe.cursor = corpus.cursor(offset(&probe, corpus, batch, size))?;
        collect(&mut probe, store, corpus, size, &mut reach)?;
        (done, batch) = (done + size, batch + 1);
    }
    report(&probe, &reach, positions)
}

/// Train-stream target index of a batch: hashed, at least a window in (so the window is full).
fn offset(probe: &State, corpus: &Corpus, batch: u64, size: usize) -> u64 {
    let (length, window) = (corpus.length(), corpus.window as u64);
    let room = length.saturating_sub(window + size as u64);
    let draw = tuning::hash(probe.seed, &[batch, 0x5245_4143]);
    if room == 0 {
        draw % length
    } else {
        window + draw % room
    }
}

/// One batch tile-major: forward the sweep path, then walk it backward from the readout's
/// adjoint, adding each position's reach at every tile (the adjoint passes on as in training).
fn collect(
    probe: &mut State,
    store: &mut Store,
    corpus: &Corpus,
    size: usize,
    reach: &mut [Vec<Head>],
) -> Result<()> {
    let options = probe.options;
    let (tiles, heads, width) = (probe.topology.tiles(), probe.geometry.heads, probe.geometry.width);
    let windows = build(probe, corpus, &options, size as u64)?;
    let revisions = store.revisions();
    let walker = Walker::new(probe.topology, None, None);
    let sweep = (revisions.as_slice(), walker, None);
    let (traces, _, _) = forward(probe, store, &options, sweep, (&windows, None))?;
    ensure!(
        traces.iter().all(|trace| trace.frames.len() == tiles),
        "attention probe expects every position to visit every path tile"
    );
    let mut upstream = Vec::with_capacity(size);
    for (trace, window) in traces.iter().zip(&windows) {
        upstream.push(probe.shared.task(&trace.output, window.target)?.input_correction);
    }
    let bins: Vec<Vec<usize>> = windows
        .iter()
        .map(|window| {
            let prefix = &window.prefix;
            let spans = prefix.landmark_spans.as_deref();
            row_bins(prefix.bytes.len(), spans, prefix.memory.len() / width)
        })
        .collect();
    for depth in (0..tiles).rev() {
        let tile_id = traces[0].frames[depth].tile;
        store.read(tile_id, |tile| {
            for (index, trace) in traces.iter().enumerate() {
                let frame = &trace.frames[depth];
                ensure!(frame.tile == tile_id, "attention probe frame tile mismatch");
                let memory = &windows[index].prefix.memory;
                let visit = tile.attention_reach(&frame.cache, memory, &upstream[index])?;
                let rows = visit.rows;
                for (head, sums) in reach[depth].iter_mut().enumerate().take(heads) {
                    let slice = head * rows..(head + 1) * rows;
                    let (p, g) = (&visit.probabilities[slice.clone()], &visit.logit_adjoints[slice]);
                    sums.add(&bins[index], p, g);
                }
                upstream[index] = visit.input_adjoint;
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// The JSON report: per tile and head the bins, per-tile means and far summary, the mesh mean.
fn report(probe: &State, reach: &[Vec<Head>], positions: usize) -> Result<Value> {
    let path = probe.topology.path();
    let (mut mesh, mut tiles) = (Head::default(), Vec::new());
    for (step, heads) in reach.iter().enumerate() {
        let mut tile = Head::default();
        let mut per_head = Vec::new();
        for (head, sums) in heads.iter().enumerate() {
            ensure!(
                (sums.total_mass() - 1.0).abs() < MASS_TOLERANCE,
                "attention mass over the bins is not 1 at step {step} head {head}"
            );
            per_head.push(json!({"head": head, "bins": sums.bins(), "summary": sums.far()}));
            tile.merge(sums);
        }
        tiles.push(json!({"step": step, "tile": path[step].tile, "heads": per_head,
            "bins": tile.bins(), "summary": tile.far()}));
        mesh.merge(&tile);
    }
    Ok(json!({
        "probe": "attention-reach-v1", "positions": positions,
        "bin_labels": LABELS,
        "convention": "a row's distance is the bytes between its span end and the newest window byte (0 for the newest byte); log_spans rows are pooled spans, so rows per bin vary; uniform_share is the bin's mean share of rows",
        "gradient": "grad_norm: L2 norm of the anchor-exact training gradient of the next-byte cross-entropy with respect to the softmax logits (the exact adjoint the trainer passes down the sweep path), restricted to the bin's rows, mean over positions; grad_share: the bin's share of the squared norm",
        "notes": "history (trace memory) feeds pulse and FFN, not the softmax, so it holds no bin; the deep bin is empty because the probe refuses deep_rows checkpoints",
        "tiles": tiles, "mesh": {"bins": mesh.bins(), "summary": mesh.far()},
    }))
}

#[cfg(test)]
#[path = "connected_attention_contracts.rs"]
mod contracts;
