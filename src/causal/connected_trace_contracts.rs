//! Trace memory: delta-rule recall, the unit read bound, evaluation isolation, exact resume and
//! admission.

use super::super::connected_bias_contracts::corpus;
use super::super::connected_checkpoint as checkpoint;
use super::super::connected_config::Options;
use super::super::connected_eval::replay::Replay;
use super::super::connected_state::State;
use super::super::connected_storage_contracts::fresh;
use super::super::connected_store::{Store, TileMeta};
use super::super::connected_tile_wave::WaveOrder;
use super::super::connected_wave::unit_in;
use super::super::core_config::Config;
use super::super::core_corpus::{window_before, Corpus};
use super::super::geometry::{Geometry, TILES};
use super::super::store_api::TileStore;
use super::super::tuning::{self, Knobs};
use super::*;
use crate::causal::geometry::Topology;
use serde_json::{json, Value};
use std::path::Path;

/// Deterministic values in [-1, 1) (xorshift64).
fn noise(seed: u64, length: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..length)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

fn cosine(left: &[f32], right: &[f32]) -> f32 {
    let dot: f32 = left.iter().zip(right).map(|(a, b)| a * b).sum();
    dot / (rms(left) * rms(right) * left.len() as f32)
}

#[test]
fn delta_rule_recalls_stored_pairs_and_rewrites_nothing_already_stored() {
    let width = 16;
    let mut matrix = vec![0.0f32; width * width];
    let pairs: Vec<(Vec<f32>, Vec<f32>)> = (0..4)
        .map(|i| {
            let mut key = vec![0.0; width];
            key[3 * i + 1] = 1.0;
            (key, noise(i as u64 + 1, width))
        })
        .collect();
    for (key, value) in &pairs {
        delta_write(&mut matrix, key, value, 1.0);
    }
    for (key, value) in &pairs {
        assert!(cosine(&multiply(&matrix, key), value) > 0.99);
    }
    // A Hebbian sum would add `v q^T` again; the delta rule writes only the unpredicted part.
    let before = matrix.clone();
    delta_write(&mut matrix, &pairs[2].0, &pairs[2].1, 1.0);
    let change = matrix
        .iter()
        .zip(&before)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(change < 1e-6, "{change}");
}

#[test]
fn reads_keep_the_tile_unit_bound_after_adversarial_writes() -> Result<()> {
    let width = Geometry::fixture().width;
    let mut traces = Traces::new(width);
    traces.gates = [GATE_LIMIT; COUNT];
    // Values that follow the key (input -> 1e6 x input) push every trace toward its cap.
    for step in 0..2000u64 {
        let input = noise(step, width);
        let large: Vec<f32> = input.iter().map(|x| x * 1e6).collect();
        traces.write(&input, &large, Some(&large), 8)?;
    }
    let read = traces.read(&noise(99_999, width))?;
    let squared: f64 = read.history.iter().map(|v| f64::from(*v).powi(2)).sum();
    // The clip is active (non-vacuous) and the result meets `tile.rs`' 1.000002 refusal.
    assert!(
        read.norm > 1.0 && squared <= 1.000002,
        "{} {squared}",
        read.norm
    );
    for matrix in &traces.matrices {
        assert!(rms(matrix) <= rms_cap(width) * (1.0 + 1e-5));
    }
    traces.validate(width)
}

/// FP32 tile-order sweep waves of 8 with trace memory, or record memory for `records`.
fn options(records: bool) -> Result<Options> {
    let kind = if records { "records" } else { "trace" };
    Ok(serde_json::from_value(json!({
        "precision":"fp32","lanes":2,"workers":2,"credit_mode":"anchor_exact",
        "route_training":"sweep","wave_order":"tile","anchor_batch":8,"tail_queries":8,
        "memory_lag":8,"prefix_conv":true,"rope":true,"log_spans":true,"memory_kind":kind,
    }))?)
}

fn knobs() -> tuning::Scoped {
    tuning::scoped(Knobs {
        connected: true,
        connected_fp32: true,
        ..Knobs::core(0.003, 7)
    })
}

fn text_corpus(root: &Path) -> Result<Corpus> {
    let text: Vec<u8> = b"the cat sat on the mat. a dog ran by; "
        .iter()
        .cycle()
        .take(512)
        .copied()
        .collect();
    corpus(&root.join("corpus"), &text)
}

/// A fresh state and capped store under `options`, trained for `waves` tile-order waves.
fn arm(root: &Path, corpus: &Corpus, options: Options, waves: usize) -> Result<(State, Store)> {
    let mut state = State::new(
        Geometry::fixture(),
        Topology::built(),
        7,
        corpus.cursor(0)?,
        &options,
    )?;
    let mut store = Store::new_precision(
        &root.join("tiles"),
        Geometry::fixture(),
        Topology::built(),
        7,
        2,
        options.precision,
    )?;
    store.set_paging(options.resident(), 0)?;
    train(&mut state, &mut store, corpus, waves)?;
    Ok((state, store))
}

fn train(state: &mut State, store: &mut Store, corpus: &Corpus, waves: usize) -> Result<()> {
    let options = state.options;
    for _ in 0..waves {
        unit_in(
            state,
            store,
            corpus,
            (options, WaveOrder::Tile),
            0.003,
            false,
        )?;
    }
    Ok(())
}

/// Every tile's durable metadata and stored traces.
fn stored(store: &mut Store) -> Result<(Vec<TileMeta>, Vec<Option<Traces>>)> {
    store.flush()?;
    let meta = store.slots.iter().map(|slot| slot.meta.clone()).collect();
    let traces = (0..TILES).map(|id| store.read(id, |tile| Ok(tile.traces.as_deref().cloned())));
    Ok((meta, traces.collect::<Result<_>>()?))
}

#[test]
fn evaluation_writes_only_its_overlay() -> Result<()> {
    let _guard = knobs();
    let out = fresh("trace-eval-overlay")?;
    let corpus = text_corpus(&out)?;
    let (state, mut store) = arm(&out, &corpus, options(false)?, 2)?;
    let before = stored(&mut store)?;
    assert!(
        before.1.iter().all(Option::is_some),
        "training wrote every tile's traces"
    );
    // The pulse-path history adjoint reached the gates.
    let initial = Traces::new(Geometry::fixture().width).gates;
    let moved = before
        .1
        .iter()
        .flatten()
        .any(|traces| traces.gates != initial);
    assert!(moved, "gates never moved");
    let text = b"a dog ran by the mat; the cat sat. a dog".to_vec();
    let items: Vec<(Vec<u8>, u8, u64)> = (1..17)
        .map(|t| (window_before(&text, t, corpus.window), text[t], t as u64))
        .collect();
    let mut replay = Replay::new(&state, &mut store)?;
    replay.score_at(&items[0].0, items[0].1, items[0].2, 0)?;
    replay.score_batch(&items[1..9])?;
    let overlay = replay.overlay().expect("trace replay holds an overlay");
    let moved = (0..TILES).any(|id| Some(overlay.traces(id)) != before.1[id].as_ref());
    assert!(moved, "scoring must update the overlay");
    drop(replay);
    assert_eq!(stored(&mut store)?, before);
    Ok(())
}

/// The on-disk magic of tile 0's bundle.
fn magic(store: &mut Store) -> Result<Vec<u8>> {
    store.flush()?;
    Ok(std::fs::read(&store.slots[0].path)?[..8].to_vec())
}

#[test]
fn trace_memory_resumes_exactly_and_record_checkpoints_still_load() -> Result<()> {
    let _guard = knobs();
    let out = fresh("trace-resume")?;
    let corpus = text_corpus(&out)?;
    let (straight, mut straight_store) = arm(&out.join("straight"), &corpus, options(false)?, 2)?;
    for (name, records, expected) in [
        ("trace", false, b"HWCONN03"),
        ("records", true, b"HWCONN02"),
    ] {
        let run = out.join(name);
        let (first, mut first_store) = arm(&run, &corpus, options(records)?, 1)?;
        assert_eq!(magic(&mut first_store)?, expected.to_vec());
        checkpoint::save(&run, &mut first_store, "identity", 8, &first.payloads()?)?;
        drop((first, first_store));
        // A records-mode run refuses a trace bundle (and loads a record bundle).
        let mut refusing =
            checkpoint::resume(&run, Geometry::fixture(), Topology::built(), "identity", 2)?
                .unwrap();
        refusing.store.refuse_traces = true;
        assert_eq!(refusing.store.read(0, |_| Ok(())).is_err(), !records);
        drop(refusing);
        let loaded =
            checkpoint::resume(&run, Geometry::fixture(), Topology::built(), "identity", 2)?
                .unwrap();
        let mut resumed =
            State::restore(&loaded.payloads, Geometry::fixture(), Topology::built(), 7)?;
        let mut store = loaded.store;
        store.set_paging(2, 0)?;
        train(&mut resumed, &mut store, &corpus, 1)?;
        if !records {
            assert_eq!(resumed.payloads()?, straight.payloads()?);
            assert_eq!(stored(&mut store)?, stored(&mut straight_store)?);
        }
    }
    Ok(())
}

#[test]
fn trace_memory_admission() -> Result<()> {
    let base = json!({"schema":1,"out":"work/core-runs/connected-trace-test",
        "data":{"kind":"corpus","root":"work/corpora/test","manifest_sha256":"test","window":32},
        "seed":7,"rate":0.003,"anchors":512,"wall_seconds":60,"checkpoint_every":512,
        "eval_every":512,"eval_cases":1,"resume":false,"tiles":TILES,
        "connected":{"credit_mode":"anchor_exact","route_training":"sweep","wave_order":"tile",
            "workers":2,"anchor_batch":8,"memory_lag":8,"memory_kind":"trace"}});
    // (changed connected keys, admitted under trace, admitted under records): each trace
    // refusal is shown against the same options with record memory.
    for (connected, trace, records) in [
        (json!({}), true, true),
        (
            json!({"wave_order":"position","anchor_batch":1,"memory_lag":1}),
            false,
            true,
        ),
        (json!({"slice_mode":"windowed"}), false, true),
        (json!({"history":false}), false, true),
        // Lanes are already refused by sweep routes and waves; trace refuses them too.
        (json!({"credit_mode":"lanes"}), false, false),
    ] {
        for (kind, admitted) in [("trace", trace), ("records", records)] {
            let mut changed: Value = base.clone();
            for (key, value) in connected.as_object().into_iter().flatten() {
                changed["connected"][key] = value.clone();
            }
            changed["connected"]["memory_kind"] = json!(kind);
            let config: Config = serde_json::from_value(changed)?;
            assert_eq!(config.validate().is_ok(), admitted, "{kind} {connected}");
        }
    }
    Ok(())
}
