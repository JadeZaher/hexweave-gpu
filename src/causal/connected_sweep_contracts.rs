//! Sweep routes: admission refusals and the training and evaluation flow on the fixture.

use super::connected_bias_contracts::corpus;
use super::connected_config::Options;
use super::connected_eval::replay::frozen_forward;
use super::connected_state::State;
use super::connected_storage_contracts::fresh;
use super::connected_store::Store;
use super::connected_sweep::path;
use super::connected_wave;
use super::execution::TrainingSource;
use super::geometry::{Geometry, TILES};
use super::tuning::{self, Knobs};
use crate::causal::geometry::Topology;
use anyhow::Result;
use serde_json::{json, Value};

/// Anchor-exact sweep options merged with `extra` keys.
fn sweep(extra: Value) -> Result<Options> {
    let mut base = json!({"precision":"fp32","lanes":2,"workers":2,"credit_mode":"anchor_exact",
        "route_training":"sweep","anchor_batch":2});
    base.as_object_mut()
        .expect("object")
        .extend(extra.as_object().expect("object").clone());
    Ok(serde_json::from_value(base)?)
}

#[test]
fn sweep_admission_requires_exact_credit_and_refuses_policy_features() -> Result<()> {
    assert!(sweep(json!({"tail_queries":1}))?.validate().is_ok());
    for (key, value) in [
        ("credit_mode", json!("lanes")),
        ("credit_mode", json!("hybrid")),
        ("visit_norm", json!(false)),
        ("route_explore", json!(0.25)),
        ("balance", json!({"strength":0.5})),
        ("replay", json!({"capacity":8,"per_anchor":1})),
        ("restart", json!({"floor":0.1,"threshold":0.5,"replay":1})),
        ("shared", json!({"wave":2})),
        ("tail_queries", json!(2)),
    ] {
        // Unparsable option bodies are refused as well; the point is that none is admitted.
        let admitted = sweep(json!({ key: value })).is_ok_and(|options| options.validate().is_ok());
        assert!(!admitted, "{key} {value}");
    }
    Ok(())
}

#[test]
fn sweep_waves_train_every_tile_without_route_steps_and_eval_follows_the_path() -> Result<()> {
    let _guard = tuning::scoped(Knobs {
        connected: true,
        connected_fp32: true,
        ..Knobs::core(0.003, 7)
    });
    let out = fresh("sweep")?;
    let text: Vec<u8> = b"the cat sat on the mat. "
        .iter()
        .cycle()
        .take(512)
        .copied()
        .collect();
    let corpus = corpus(&out.join("corpus"), &text)?;
    let options = sweep(json!({"visits":1}))?;
    let geometry = Geometry::fixture();
    let mut state = State::new(geometry, Topology::built(), 7, corpus.cursor(0)?, &options)?;
    let mut store = Store::new_precision(
        &out.join("tiles"),
        geometry,
        Topology::built(),
        7,
        2,
        options.precision,
    )?;
    store.set_paging(options.resident(), 0)?;
    for _ in 0..2 {
        connected_wave::step(&mut state, &mut store, &corpus, options, 0.003, false)?;
    }
    assert_eq!(state.anchors, 4);
    // Every anchor visits every tile once; boundaries commit each tile once and no route step.
    assert_eq!(state.counters.local_visits, vec![4; TILES]);
    assert_eq!(state.counters.anchor_visits, vec![4; TILES]);
    assert_eq!(state.counters.route_updates, 0);
    assert!(store.slots.iter().all(|slot| slot.meta.revision == 2));
    let prefix = state
        .shared
        .prefix(&corpus.pending_prefix(&state.cursor)?)?;
    let trace = frozen_forward(&state, &mut store, false, &prefix, None)?;
    let visited: Vec<usize> = trace.frames.iter().map(|frame| frame.tile).collect();
    let expected: Vec<usize> = path().iter().map(|step| step.tile).collect();
    assert_eq!(visited, expected);
    Ok(())
}
