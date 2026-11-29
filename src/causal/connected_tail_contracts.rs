//! Tail-query admission, prefix exactness against a fresh build, and exact resume.

use super::super::connected_bias_contracts::corpus;
use super::super::connected_checkpoint as checkpoint;
use super::super::connected_state::State;
use super::super::connected_storage_contracts::fresh;
use super::super::connected_store::Store;
use super::super::connected_wave::step;
use super::super::core_config::Config;
use super::super::core_corpus::Corpus;
use super::super::geometry::{Geometry, TILES};
use super::super::tuning::{self, Knobs};
use super::*;
use crate::causal::geometry::Topology;
use serde_json::{json, Value};
use std::path::Path;

/// FP32 anchor-exact waves of `batch` with K = 4 over causal-conv rows, log spans and the window
/// curriculum.
fn options(batch: u32) -> Result<Options> {
    Ok(serde_json::from_value(json!({
        "precision":"fp32","lanes":2,"workers":2,"visits":4,"credit_mode":"anchor_exact",
        "anchor_batch":batch,"tail_queries":4,"prefix_conv":true,"rope":true,"log_spans":true,
        "window_curriculum":true,
    }))?)
}

/// A 512-byte corpus with a `window`-byte window (the fixture routes at most 8 rows).
fn arm(root: &Path, window: usize) -> Result<(Corpus, State, Store)> {
    let text: Vec<u8> = b"the cat sat on the mat. a dog ran by; "
        .iter()
        .cycle()
        .take(512)
        .copied()
        .collect();
    let mut corpus = corpus(&root.join("corpus"), &text)?;
    corpus.window = window;
    let options = options(8)?;
    let state = State::new(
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
        options.workers,
        options.precision,
    )?;
    store.set_paging(options.resident(), 0)?;
    Ok((corpus, state, store))
}

fn knobs() -> tuning::Scoped {
    tuning::scoped(Knobs {
        connected: true,
        connected_fp32: true,
        ..Knobs::core(0.003, 7)
    })
}

#[test]
fn each_tail_prefix_equals_a_fresh_build_at_its_position() -> Result<()> {
    let _guard = knobs();
    let (corpus, mut state, _store) = arm(&fresh("tail-prefix")?, 200)?;
    tuning::set_connected(&state.options);
    // A 200-byte window: curriculum slicing and span pooling both act (no routing here).
    // Nonzero conv taps, so a leading row reused with the wrong lags would differ.
    let conv = state.prefix_conv.as_mut().expect("conv");
    conv.weights
        .iter_mut()
        .enumerate()
        .for_each(|(i, w)| *w = 0.05 * (i % 7) as f32 - 0.12);
    // START regime, sliding full windows, and a group crossing the epoch wrap.
    for (position, shared) in [(4u64, true), (296, true), (509, false)] {
        state.cursor = corpus.cursor(position)?;
        state.anchors = position;
        let built = super::prefixes(&state, &corpus, 4)?;
        assert_eq!(built.is_some(), shared, "{position}");
        let fraction = super::curriculum(&state);
        for (query, prefix) in built.into_iter().flatten().enumerate() {
            let full = corpus.pending_prefix(&corpus.cursor(position + query as u64)?)?;
            let (bytes, _) = super::slice_with(fraction, full);
            let conv = super::weights(&state.prefix_conv);
            let expected = state.shared.prefix_with_conv(&bytes, conv)?;
            let view = |p: &Prefix| {
                let spans = p.landmark_spans.clone();
                (p.bytes.clone(), p.memory.clone(), p.inverse.clone(), spans)
            };
            assert_eq!(view(&prefix), view(&expected), "{position} {query}");
            assert_eq!(prefix.shared_version, expected.shared_version);
        }
    }
    Ok(())
}

#[test]
fn tail_waves_resume_exactly_at_a_wave_boundary() -> Result<()> {
    let _guard = knobs();
    let out = fresh("tail-resume")?;
    let (corpus, mut straight, mut straight_store) = arm(&out.join("straight"), 8)?;
    let options = straight.options;
    for _ in 0..2 {
        step(
            &mut straight,
            &mut straight_store,
            &corpus,
            options,
            0.003,
            false,
        )?;
    }
    assert_eq!(straight.anchors, 16);
    let run = out.join("run");
    let (_, mut first, mut first_store) = arm(&run, 8)?;
    step(&mut first, &mut first_store, &corpus, options, 0.003, false)?;
    checkpoint::save(&run, &mut first_store, "identity", 8, &first.payloads()?)?;
    drop((first, first_store));
    let loaded =
        checkpoint::resume(&run, Geometry::fixture(), Topology::built(), "identity", 2)?.unwrap();
    let mut resumed = State::restore(&loaded.payloads, Geometry::fixture(), Topology::built(), 7)?;
    let mut store = loaded.store;
    store.set_paging(2, 0)?;
    step(&mut resumed, &mut store, &corpus, options, 0.003, false)?;
    assert_eq!(resumed.payloads()?, straight.payloads()?);
    Ok(())
}

#[test]
fn tail_query_admission() -> Result<()> {
    let base = json!({"schema":1,"out":"work/core-runs/connected-tail-test",
        "data":{"kind":"corpus","root":"work/corpora/test","manifest_sha256":"test","window":32},
        "seed":7,"rate":0.003,"anchors":16,"wall_seconds":60,"checkpoint_every":16,
        "eval_every":16,"eval_cases":1,"resume":false,"tiles":TILES,
        "connected":{"credit_mode":"anchor_exact","anchor_batch":8}});
    let config = |connected: Value| -> Result<Config> {
        let mut changed = base.clone();
        for (key, value) in connected.as_object().into_iter().flatten() {
            changed["connected"][key] = value.clone();
        }
        Ok(serde_json::from_value(changed)?)
    };
    let identity = config(json!({}))?.identity()?;
    assert_eq!(config(json!({"tail_queries":1}))?.identity()?, identity);
    assert!(config(json!({"tail_queries":4}))?.validate().is_ok());
    // Rows only this rule refuses (replay, restart.replay and context_rows already fall to the
    // anchor-batch rules).
    for refused in [
        json!({"tail_queries":0}),
        json!({"tail_queries":17}),
        json!({"tail_queries":3}),
        json!({"tail_queries":2,"anchor_batch":1}),
        json!({"tail_queries":4,"shared":{"sections":1,"wave":8}}),
    ] {
        assert!(config(refused.clone())?.validate().is_err(), "{refused}");
    }
    Ok(())
}
