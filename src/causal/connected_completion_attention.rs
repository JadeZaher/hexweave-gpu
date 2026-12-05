//! Read-only attention reach probe on an exact connected checkpoint: where each head's softmax
//! mass sits by byte distance and whether the anchor loss's gradient reaches those rows; see
//! CONNECTED.md §Attention reach probe.

use super::super::connected_anchor::Frame;
use super::super::connected_config::CreditMode;
use super::super::connected_deep::{self as deep, Batch};
use super::super::connected_state::State;
use super::super::connected_store::Store;
use super::super::connected_tile_wave::{build, forward, Window};
use super::super::connected_walk::Walker;
use super::super::core_config::Config;
use super::super::core_corpus::Corpus;
use super::super::geometry::Geometry;
use super::super::store_api::TileStore;
use super::super::tile::{Reach, Tile};
use super::super::tuning;
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::path::Path;

#[path = "connected_attention_focus.rs"]
mod focus;
#[path = "connected_attention_bins.rs"]
mod bins;
pub(in super::super) use bins::table;
use bins::{bin_of, row_bins, Head, DEEP, LABELS};

/// Positions per tile-major batch.
const BATCH: usize = 32;
/// Softmax mass summed over all bins must be 1 up to f32 rounding.
const MASS_TOLERANCE: f64 = 1e-3;
/// Heads listed as the most selective.
const SELECTIVE: usize = 5;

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
    config
        .connected
        .context("attention probe requires connected options")?;
    super::probe::open(config, checkpoint, geometry, "attention probe")?
        .run(checkpoint, |state, store, corpus| {
            measure(state, store, corpus, positions)
        })
}

/// A scratch copy of the loaded state at full windows: memory reads update its counters only.
fn scratch(state: &State, store: &Store) -> Result<State> {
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
        !probe.options.walks(),
        "attention probe follows the sweep path (walk routes pick tiles per block)"
    );
    // Deep rows read this probe's own warmed cache, never the checkpoint's training stream.
    probe.deep = deep::fresh(&probe.options, probe.topology.tiles());
    Ok(probe)
}

/// Samples `positions` training-stream positions in batches of 32 consecutive ones (each batch
/// at a hashed offset with a full window behind it) and reports the reach per tile and head.
fn measure(state: &State, store: &mut Store, corpus: &Corpus, positions: usize) -> Result<Value> {
    tuning::set_connected(&state.options);
    let mut probe = scratch(state, store)?;
    let (tiles, heads) = (probe.topology.tiles(), probe.geometry.heads);
    let mut reach = vec![vec![Head::default(); heads]; tiles];
    // Far deep rows again, binned by their distance instead of the deep bin.
    let mut far = reach.clone();
    let (mut done, mut batch) = (0, 0u64);
    let warm = deep::reach_of(&probe.options);
    while done < positions {
        let size = BATCH.min(positions - done);
        let first = offset(&probe, corpus, batch, size)?;
        // Deep rows read earlier positions' outputs, so each batch is preceded by its reach.
        let lead = warm.min(first as usize);
        probe.cursor = corpus.cursor(first - lead as u64)?;
        collect(&mut probe, store, corpus, (lead, size), &mut |visit| {
            let rows = visit.reach.rows;
            let open = visit.far_bins.len();
            for (head, sums) in reach[visit.depth].iter_mut().enumerate() {
                let slice = head * rows..(head + 1) * rows;
                let (p, g) = (&visit.reach.probabilities[slice.clone()], &visit.reach.logit_adjoints[slice]);
                sums.add(visit.bins, p, g);
                far[visit.depth][head].add(visit.far_bins, &p[rows - open..], &g[rows - open..]);
            }
        })?;
        (done, batch) = (done + size, batch + 1);
    }
    report(&probe, (&reach, &far), positions)
}

/// Train-stream target index of a batch: hashed, at least a window in (so the window is full).
fn offset(probe: &State, corpus: &Corpus, batch: u64, size: usize) -> Result<u64> {
    let (length, window) = (corpus.length(), corpus.window as u64);
    let room = length.saturating_sub(window + size as u64);
    ensure!(room > 0, "attention probe needs a corpus longer than a window plus a batch");
    let draw = tuning::hash(probe.seed, &[batch, 0x5245_4143]);
    Ok(window + draw % room)
}

/// One visit of one position as `collect` walks it backward: the trainer-equivalent inputs and
/// the probe's reach (softmax weights, logit adjoints and the adjoint passed to the next tile).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct Visit<'a> {
    pub depth: usize,
    pub index: usize,
    pub tile: &'a Tile,
    pub frame: &'a Frame,
    pub memory: &'a [f32],
    pub upstream: &'a [f32],
    pub reach: &'a Reach,
    pub bins: &'a [usize],
    /// The distance bin of each open far deep row (empty for near deep rows or none open).
    pub far_bins: &'a [usize],
}

/// Each window's bytes and target, for oracle rows.
fn window_bytes(windows: &[Window]) -> Vec<&[u8]> {
    windows.iter().map(|w| &w.prefix.bytes[..]).collect()
}

fn targets(windows: &[Window]) -> Vec<u8> {
    windows.iter().map(|w| w.target).collect()
}

/// Forward-only warm-up of a final-state deep cache over the `lead` positions from the cursor,
/// in batches of at most `FINAL_MAX_BATCH`; leaves the cursor `lead` positions on.
fn warm_final(probe: &mut State, store: &mut Store, corpus: &Corpus, lead: usize) -> Result<()> {
    let options = probe.options;
    let (first, tiles) = (probe.cursor.supervised_targets, probe.topology.tiles());
    let mut held = probe.deep.take().context("final-state probe needs the deep cache")?;
    for at in (0..lead).step_by(deep::FINAL_MAX_BATCH) {
        let count = deep::FINAL_MAX_BATCH.min(lead - at);
        probe.cursor = corpus.cursor(first + at as u64)?;
        let windows = build(probe, corpus, &options, count as u64)?;
        let keys = (0..count as u64).map(|i| probe.anchors + at as u64 + i).collect();
        let starts = windows.iter().map(|window| window.start).collect();
        let lengths: Vec<usize> = windows.iter().map(|w| w.prefix.bytes.len()).collect();
        let (bytes, targets) = (window_bytes(&windows), targets(&windows));
        let seed_width = (probe.seed, probe.geometry.width);
        let batch = Batch::windowed(&held, keys, starts, &lengths)?
            .coded(&held, seed_width, (&bytes, Some(&targets)))?;
        let revisions = store.revisions();
        let sweep = (revisions.as_slice(), Walker::new(probe.topology, None, None), None);
        let rows = Some((&batch, &held));
        let (traces, _, _, _) = forward(probe, store, &options, sweep, (&windows, rows))?;
        let outputs: Vec<Vec<&[f32]>> = traces
            .iter()
            .map(|t| t.frames[..tiles].iter().map(|f| &f.output[..]).collect())
            .collect();
        batch.push(&mut held, &outputs)?;
    }
    probe.cursor = corpus.cursor(first + lead as u64)?;
    probe.deep = Some(held);
    Ok(())
}

/// One batch tile-major: `lead` warm-up positions (forward only, they fill the deep rows) then
/// `size` probed ones; forward the sweep path, then walk the probed positions backward from the
/// readout's adjoint, handing `observe` each one's visit at every tile (the adjoint passes on as
/// in training; rows of earlier positions get no credit from later ones).
fn collect(
    probe: &mut State,
    store: &mut Store,
    corpus: &Corpus,
    (mut lead, size): (usize, usize),
    observe: &mut impl FnMut(&Visit<'_>),
) -> Result<()> {
    let options = probe.options;
    let (tiles, width) = (probe.topology.tiles(), probe.geometry.width);
    // Final-state rows read only earlier batches, so the warm-up runs as small batches that fill
    // the cache one after another, as waves do.
    let mut key_base = probe.anchors;
    if options.deep_source.is_final() && lead > 0 {
        warm_final(probe, store, corpus, lead)?;
        (key_base, lead) = (key_base + lead as u64, 0);
    }
    let all = build(probe, corpus, &options, (lead + size) as u64)?;
    let held = probe.deep.take();
    let batch = held
        .as_ref()
        .map(|cache| {
            let keys = (0..(lead + size) as u64)
                .map(|i| key_base + i)
                .collect();
            let starts = all.iter().map(|window| window.start).collect();
            let lengths: Vec<usize> = all.iter().map(|window| window.prefix.bytes.len()).collect();
            let (bytes, targets) = (window_bytes(&all), targets(&all));
            let seed_width = (probe.seed, probe.geometry.width);
            Batch::windowed(cache, keys, starts, &lengths)?
                .coded(cache, seed_width, (&bytes, Some(&targets)))
        })
        .transpose()?;
    let revisions = store.revisions();
    let walker = Walker::new(probe.topology, None, None);
    let sweep = (revisions.as_slice(), walker, None);
    let rows = batch.as_ref().zip(held.as_ref());
    let (traces, _, _, _) = forward(probe, store, &options, sweep, (&all, rows))?;
    probe.deep = held;
    let (traces, windows) = (&traces[lead..], &all[lead..]);
    ensure!(
        traces.iter().all(|trace| trace.frames.len() == tiles),
        "attention probe expects every position to visit every path tile"
    );
    let mut upstream = Vec::with_capacity(size);
    for (trace, window) in traces.iter().zip(windows) {
        upstream.push(
            probe
                .shared
                .task(&trace.output, window.target)?
                .input_correction,
        );
    }
    let window_bins: Vec<Vec<usize>> = windows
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
                let reach = tile.attention_reach(&frame.cache, memory, &upstream[index])?;
                // Open deep rows follow the window rows, each in the deep bin.
                let open = reach.rows - memory.len() / width;
                let mut bins = window_bins[index].clone();
                bins.resize(bins.len() + open, DEEP);
                let far_bins: Vec<usize> = (0..open * usize::from(options.deep_far))
                    .map(|row| bin_of(deep::offset(true, row)))
                    .collect();
                let upstream_in = upstream[index].as_slice();
                let (bins, far_bins) = (&bins[..], &far_bins[..]);
                observe(&Visit {
                    depth,
                    index,
                    tile,
                    frame,
                    memory,
                    upstream: upstream_in,
                    reach: &reach,
                    bins,
                    far_bins,
                });
                upstream[index] = reach.input_adjoint;
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// The mesh's most selective heads (lowest mean effective rows): tile, head, eff_rows, max weight
/// and the distance bin that most often holds the largest weight; `tile_ids` is the path's.
fn selective(reach: &[Vec<Head>], tile_ids: &[usize]) -> Vec<Value> {
    let mut heads: Vec<(f64, usize, usize)> = Vec::new();
    for (step, tile) in reach.iter().enumerate() {
        for (head, sums) in tile.iter().enumerate() {
            heads.push((sums.focus().mean_effective(), step, head));
        }
    }
    heads.sort_by(|a, b| a.0.total_cmp(&b.0));
    heads
        .iter()
        .take(SELECTIVE)
        .map(|&(effective, step, head)| {
            let focus = reach[step][head].focus();
            json!({"step": step, "tile": tile_ids[step], "head": head, "eff_rows": effective,
                "max_weight": focus.mean_largest(), "modal_bin": LABELS[focus.modal_bin()]})
        })
        .collect()
}

/// The JSON report: per tile and head the bins, per-tile means and far summary, the mesh mean.
fn report(
    probe: &State,
    (reach, far): (&[Vec<Head>], &[Vec<Head>]),
    positions: usize,
) -> Result<Value> {
    let path = probe.topology.path();
    let (mut mesh, mut tiles) = (Head::default(), Vec::new());
    let (mut mesh_far, mut far_tiles) = (Head::default(), Vec::new());
    for (step, heads) in reach.iter().enumerate() {
        let mut tile = Head::default();
        let mut tile_far = Head::default();
        far[step].iter().for_each(|sums| tile_far.merge(sums));
        let mut per_head = Vec::new();
        for (head, sums) in heads.iter().enumerate() {
            ensure!(
                (sums.total_mass() - 1.0).abs() < MASS_TOLERANCE,
                "attention mass over the bins is not 1 at step {step} head {head}"
            );
            per_head.push(json!({"head": head, "bins": sums.bins(), "summary": sums.far(),
                "focus": sums.focus().json()}));
            tile.merge(sums);
        }
        tiles.push(json!({"step": step, "tile": path[step].tile, "heads": per_head,
            "bins": tile.bins(), "summary": tile.far(), "focus": tile.focus().json()}));
        mesh.merge(&tile);
        far_tiles.push(json!({"step": step, "tile": path[step].tile, "bins": tile_far.bins()}));
        mesh_far.merge(&tile_far);
    }
    let gradient = if probe.options.credit_mode == CreditMode::AnchorExact {
        "trainer anchor_exact adjoint"
    } else {
        "exact end-to-end gradient (not the trainer's local signal)"
    };
    let tile_ids: Vec<usize> = path.iter().map(|step| step.tile).collect();
    Ok(json!({
        "probe": "attention-reach-v2", "positions": positions,
        "bin_labels": LABELS,
        "convention": "a row's distance is the bytes between its span end and the newest window byte (0 for the newest byte); log_spans rows are pooled spans, so rows per bin vary; uniform_share is the bin's mean share of rows",
        "gradient": gradient,
        "gradient_columns": "grad_norm: L2 norm of the gradient of the next-byte cross-entropy with respect to the softmax logits, restricted to the bin's rows, mean over positions; grad_share: the bin's share of the squared norm",
        "focus_columns": "per position and head: eff_rows = exp(-sum p ln p), max_weight = largest single-row weight; mean and sd over positions (tile and mesh pool positions and heads); *_bin_share: share of samples whose largest-weight (largest-|logit adjoint|) row falls in each bin of bin_labels",
        "notes": "history (trace memory) feeds pulse and FFN, not the softmax, so it holds no bin; deep rows (deep_rows checkpoints; each batch is preceded by its cache reach in warm-up positions) share the deep bin, which is empty while a tile's gate is 0; the gradient reaches a deep row through its reading position's own adjoint only, with no credit from later positions",
        "deep_far": probe.options.deep_far,
        "far_deep_by_distance": "far deep rows only (deep_far): per tile and mesh, the same columns binned by the row's offset (rope distance); mass is absolute (the bins sum to the deep bin's mass), grad_share is the bin's share of the far rows' squared norm",
        "tiles": tiles, "mesh": {"bins": mesh.bins(), "summary": mesh.far(), "focus": mesh.focus().json()},
        "far_deep_tiles": far_tiles, "far_deep_mesh": mesh_far.bins(),
        "selective_heads": selective(reach, &tile_ids),
    }))
}

#[cfg(test)]
#[path = "connected_attention_contracts.rs"]
mod contracts;
#[cfg(test)]
#[path = "connected_attention_logit_contracts.rs"]
mod logit_contracts;
