//! Read-only teacher-forced scoring of paired continuations on an exact connected checkpoint;
//! see CONNECTED.md §Score probe.

use super::super::connected_eval::{
    replay::{score_fleet, Replay, Request},
    tile_major,
};
use super::super::connected_state::State;
use super::super::connected_store::Store;
use super::super::connected_tile_wave::MAX_WAVE_ACTIVATION_BYTES;
use super::super::core_config::{Config, Data};
use super::super::core_corpus::Corpus;
use super::super::data_contracts::Split;
use super::super::decoding::story_opening;
use super::super::generation::recent_window;
use super::super::geometry::Geometry;
use super::super::{connected_checkpoint, tuning};
use super::{fingerprint, io};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Deserialize)]
pub(super) struct Item {
    id: String,
    family: String,
    /// Story or encyclopedia style; read by the rubric, not by scoring.
    #[serde(default)]
    #[allow(dead_code)]
    register: String,
    context: String,
    good: String,
    bad: String,
}

/// A checkpoint snapshot loaded into owned scratch, with the hash its bytes must keep.
pub(super) struct Loaded {
    pub state: State,
    pub store: Store,
    pub snapshot: PathBuf,
    pub hash: String,
    pub window: usize,
    pub heldout: Vec<u8>,
}

/// The score probe on the checkpoint named in a run config and the JSONL pairs in `input`;
/// `preamble` replaces the fixed padding passage (CONNECTED.md §Score probe).
pub(in super::super) fn score_path(
    config: &Path,
    checkpoint: &str,
    input: &Path,
    preamble: Option<&Path>,
) -> Result<Value> {
    let config: Config = serde_json::from_slice(&std::fs::read(config)?)?;
    config.validate()?;
    let text = std::fs::read_to_string(input).context("cannot read the pairs file")?;
    let items = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<Result<Vec<Item>, _>>()
        .context("invalid pairs line")?;
    let preamble = preamble.map(std::fs::read).transpose()?;
    // HEXWEAVE_SCORE_EXACT=1 scores one continuation at a time (the reference the fleet must equal).
    let mode = match std::env::var_os("HEXWEAVE_SCORE_EXACT") {
        Some(_) => Mode::Exact,
        None => Mode::Fleet(MAX_WAVE_ACTIVATION_BYTES),
    };
    let geometry = config.geometry();
    score_with(&config, checkpoint, &items, (geometry, mode), preamble.as_deref())
}

/// How continuations are scored: in shared tile-major fleets bounded by the given held-activation
/// bytes (tile-order runs), or one at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Fleet(u64),
    Exact,
}

/// `score_with` in the default fleet mode.
#[cfg(test)]
pub(super) fn score(
    config: &Config,
    checkpoint: &str,
    items: &[Item],
    geometry: Geometry,
    preamble: Option<&[u8]>,
) -> Result<Value> {
    let mode = Mode::Fleet(MAX_WAVE_ACTIVATION_BYTES);
    score_with(config, checkpoint, items, (geometry, mode), preamble)
}

/// Scores every item's two continuations from the same context; refuses any state change.
pub(super) fn score_with(
    config: &Config,
    checkpoint: &str,
    items: &[Item],
    (geometry, mode): (Geometry, Mode),
    preamble: Option<&[u8]>,
) -> Result<Value> {
    ensure!(!items.is_empty(), "score probe needs at least one item");
    let mut scratch = io::Scratch::new()?;
    let mut loaded = open(config, checkpoint, geometry, &scratch.path)?;
    let before = fingerprint(&loaded.state, &mut loaded.store)?;
    let (rows, batching) = match mode {
        Mode::Fleet(bound) if tile_major(&loaded.state) => {
            fleet_rows(&mut loaded, items, preamble, bound)?
        }
        _ => {
            let mut rows = Vec::with_capacity(items.len());
            for item in items {
                rows.push(score_item(&mut loaded, item, preamble)?);
            }
            (rows, json!({"mode": "exact"}))
        }
    };
    ensure!(
        before == fingerprint(&loaded.state, &mut loaded.store)?
            && loaded.hash == io::checkpoint_hash(&loaded.snapshot, geometry, loaded.state.topology)?,
        "score probe mutated loaded state or snapshot"
    );
    let anchors = loaded.state.anchors;
    let mut batching = batching;
    batching["tile_reads"] = json!(loaded.store.stats().reads);
    drop(loaded);
    scratch.remove()?;
    Ok(report(checkpoint, anchors, rows, batching))
}

/// Snapshots, verifies and loads the checkpoint, as `complete` does.
pub(super) fn open(
    config: &Config,
    checkpoint: &str,
    geometry: Geometry,
    scratch: &Path,
) -> Result<Loaded> {
    let options = config
        .connected
        .context("score probe requires connected options")?;
    let Data::Corpus {
        root,
        manifest_sha256: manifest,
        window,
        ..
    } = &config.data
    else {
        anyhow::bail!("score probe requires a corpus checkpoint");
    };
    let window = *window;
    let source = io::checkpoint_path(&config.out, checkpoint)?;
    let topology = config.topology()?;
    connected_checkpoint::check_tile_count(&source, topology)?;
    let snapshot = scratch.join("checkpoints").join(checkpoint);
    let hash = io::snapshot(&source, &snapshot, geometry, topology)?;
    tuning::install(config.knobs());
    let identity = config.identity()?;
    let loaded = connected_checkpoint::load(
        &snapshot,
        scratch,
        geometry,
        topology,
        &identity,
        options.workers,
    )?;
    let state = State::restore(&loaded.payloads, geometry, topology, config.seed)?;
    ensure!(
        state.anchors == loaded.anchors
            && state.options.with_paging(&options) == options
            && loaded.store.precision == options.precision
            && state.cursor.data.schema == "byte-corpus-v1"
            && &state.cursor.data.manifest_sha256 == manifest
            && state.cursor.data.dataset_version == format!("window-{window}")
            && state.cursor.data.split == Split::Train,
        "score probe state/options/corpus mismatch"
    );
    let heldout = Corpus::open(root, manifest, window.max(32))?.heldout;
    Ok(Loaded {
        state,
        store: loaded.store,
        snapshot,
        hash,
        window,
        heldout,
    })
}

/// Refuses an item with an empty part or a context that fills the window.
fn check(item: &Item, window: usize) -> Result<()> {
    ensure!(
        !item.context.is_empty() && !item.good.is_empty() && !item.bad.is_empty(),
        "score item {} has an empty part",
        item.id
    );
    ensure!(
        item.context.len() < window,
        "score item {} context fills the window",
        item.id
    );
    Ok(())
}

/// Bits of forced `nats`: their f64 sum over ln 2.
fn bits(nats: &[f32]) -> f64 {
    nats.iter().map(|&nat| f64::from(nat)).sum::<f64>() / std::f64::consts::LN_2
}

/// The report row of one item from the bits of its two continuations.
fn row(item: &Item, (good, bad): (f64, f64)) -> Value {
    json!({"id": item.id, "family": item.family,
        "bits_good": good, "bits_bad": bad,
        "bytes_good": item.good.len(), "bytes_bad": item.bad.len(),
        "correct": good < bad})
}

/// Both continuations of one item, each scored from its own fresh replay of the same context.
fn score_item(loaded: &mut Loaded, item: &Item, preamble: Option<&[u8]>) -> Result<Value> {
    check(item, loaded.window)?;
    let opening = opening(&loaded.heldout, loaded.window, preamble, item.context.as_bytes())?;
    let (state, window) = (&loaded.state, loaded.window);
    let mut scored = [0.0; 2];
    for (slot, text) in [&item.good, &item.bad].into_iter().enumerate() {
        let nats = forced_nats(state, &mut loaded.store, &opening, text.as_bytes(), window)?;
        scored[slot] = bits(&nats);
    }
    Ok(row(item, (scored[0], scored[1])))
}

/// Every item scored in shared tile-major fleets (CONNECTED.md section Score probe): rows equal
/// `score_item`, plus the batching facts of the run.
fn fleet_rows(
    loaded: &mut Loaded,
    items: &[Item],
    preamble: Option<&[u8]>,
    bound: u64,
) -> Result<(Vec<Value>, Value)> {
    let mut openings = Vec::with_capacity(items.len());
    for item in items {
        check(item, loaded.window)?;
        openings.push(opening(&loaded.heldout, loaded.window, preamble, item.context.as_bytes())?);
    }
    let requests: Vec<Request<'_>> = (items.iter().zip(&openings))
        .flat_map(|(item, opening)| {
            [&item.good, &item.bad].map(|text| Request {
                opening,
                continuation: text.as_bytes(),
            })
        })
        .collect();
    let (nats, stats) = score_fleet(&loaded.state, &mut loaded.store, loaded.window, &requests, bound)?;
    let rows = items
        .iter()
        .zip(nats.chunks(2))
        .map(|(item, pair)| row(item, (bits(&pair[0]), bits(&pair[1]))))
        .collect();
    let batching = json!({"mode": "fleet", "passes": stats.passes, "lanes_peak": stats.lanes_peak,
        "peak_activation_bytes": stats.peak_bytes, "estimate_bytes": stats.estimate_bytes,
        "bound_bytes": stats.bound_bytes, "over_bound_lanes": stats.over_bound_lanes});
    Ok((rows, batching))
}

/// The window before the continuation: as `complete` builds it (fixed held-out passage, then the
/// context as prompt), or with a `preamble` the newest `window` bytes of preamble + context and
/// no fixed passage at all.
pub(super) fn opening(
    heldout: &[u8],
    window: usize,
    preamble: Option<&[u8]>,
    context: &[u8],
) -> Result<Vec<u8>> {
    let Some(preamble) = preamble else {
        return story_opening(heldout, window, 0, 1, context);
    };
    let text = [preamble, context].concat();
    Ok(text[text.len().saturating_sub(window)..].to_vec())
}

/// Nats of each `continuation` byte forced after `opening`, observing as generation and
/// evaluation do (batches of `anchor_batch` positions under tile-major evaluation).
pub(super) fn forced_nats(
    state: &State,
    store: &mut Store,
    opening: &[u8],
    continuation: &[u8],
    window: usize,
) -> Result<Vec<f32>> {
    let mut replay = Replay::new(state, store)?;
    let text = [opening, continuation].concat();
    let end = opening.len();
    // As `generate`: the true opening is observed from two bytes before its end.
    let start = end.saturating_sub(2).max(1);
    let first = replay
        .observed_from(start, recent_window(&text[..start], window).len())
        .max(1);
    let batch = if tile_major(state) {
        state.options.anchor_batch as usize
    } else {
        1
    };
    let positions: Vec<usize> = (first..text.len()).collect();
    let mut losses = Vec::with_capacity(continuation.len());
    for chunk in positions.chunks(batch) {
        let values = if batch == 1 {
            let t = chunk[0];
            vec![replay.score_at(recent_window(&text[..t], window), text[t], t as u64, 0)?]
        } else {
            let items: Vec<(Vec<u8>, u8, u64)> = chunk
                .iter()
                .map(|&t| (recent_window(&text[..t], window).to_vec(), text[t], t as u64))
                .collect();
            replay.score_batch(&items)?
        };
        losses.extend(chunk.iter().zip(values).filter(|(&t, _)| t >= end).map(|(_, v)| v));
    }
    Ok(losses)
}

/// The probe report: items, per-family and overall counts.
fn report(checkpoint: &str, anchors: u64, rows: Vec<Value>, batching: Value) -> Value {
    let mut families: BTreeMap<String, [u64; 2]> = BTreeMap::new();
    for row in &rows {
        let counts = families
            .entry(row["family"].as_str().unwrap_or_default().to_string())
            .or_default();
        counts[0] += 1;
        counts[1] += u64::from(row["correct"] == true);
    }
    let tally = |n: u64, correct: u64| json!({"n": n, "correct": correct});
    let overall = families.values().fold([0, 0], |a, c| [a[0] + c[0], a[1] + c[1]]);
    let families: BTreeMap<_, _> = families
        .into_iter()
        .map(|(name, c)| (name, tally(c[0], c[1])))
        .collect();
    json!({"probe": "score-v1", "checkpoint": checkpoint, "anchors": anchors,
        "items": rows, "families": families, "overall": tally(overall[0], overall[1]),
        "batching": batching})
}

#[cfg(test)]
#[path = "connected_score_contracts.rs"]
mod contracts;
