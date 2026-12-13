//! D5 contracts: sign-rule parity, threshold evidence, reversal shrink and a train/resume flow.

use super::super::connected_config::{CreditMode, Options};
use super::super::connected_route::RouteTraining;
use super::super::connected_state::State;
use super::super::connected_step;
use super::super::connected_store::Store;
use super::super::core_corpus::Corpus;
use super::super::geometry::{Geometry, VOCAB};
use super::super::scratch_dir::ScratchDir;
use super::super::shared::Shared;
use super::super::storage_paths::digest;
use super::super::tuning::{self, Knobs};
use super::*;
use crate::causal::geometry::Topology;
use serde_json::json;

/// Mixed-sign, mixed-magnitude gradient with exact zeros, varying per `step`.
fn fixture_gradient(len: usize, step: usize) -> Vec<f32> {
    (0..len)
        .map(|k| match (k + step) % 5 {
            0 => 0.0,
            _ => ((k * 7 + step * 13) % 11) as f32 * 0.01 - 0.05,
        })
        .collect()
}

#[test]
fn sign_control_reproduces_the_pinned_sign_rule_on_summed_gradients() -> Result<()> {
    // Parity holds only for the SUMMED per-coordinate gradient g_k = Σ_b g_{k,b}: the pinned
    // rule steps on sign(Σ_b g_{k,b}), which differs from Σ_b sign(g_{k,b}) (e.g. +0.3 and
    // -0.1 sum positive but their signs cancel), so feeding per-byte terms would diverge.
    let geometry = Geometry::fixture();
    let (mut pinned, mut stepped) = (Shared::new(geometry, 7)?, Shared::new(geometry, 7)?);
    let control = EvidenceOptions::sign_control();
    control.validate()?;
    let mut evidence = Evidence::fresh(pinned.embedding.len(), &control);
    let mut moved = 0;
    for step in 0..6 {
        let gradient = fixture_gradient(pinned.embedding.len(), step);
        let expected = pinned.apply(&gradient)?;
        let metrics = evidence.apply(
            &mut stepped,
            &gradient,
            Weights::UNIT,
            &control,
            step as u64,
        )?;
        assert_eq!(metrics.transitions, expected, "step {step}");
        assert_eq!(
            (stepped.packed(), stepped.version),
            (pinned.packed(), pinned.version)
        );
        moved += expected;
    }
    assert!(moved > 0, "the fixture must move trits");
    Ok(())
}

/// Integrating evidence without decay, sign drive and unit weights at threshold `theta`.
fn integrating(theta: f32) -> EvidenceOptions {
    EvidenceOptions {
        theta,
        reset_each_step: false,
        ..EvidenceOptions::sign_control()
    }
}

#[test]
fn threshold_three_needs_consistent_evidence() -> Result<()> {
    let geometry = Geometry::fixture();
    let mut shared = Shared::new(geometry, 7)?;
    let initial = shared.packed().to_vec();
    let (len, options) = (shared.embedding.len(), integrating(3.0));
    let mut evidence = Evidence::fresh(len, &options);
    for step in 0..12u64 {
        let value = if step % 2 == 0 { 1.0 } else { -1.0 };
        let metrics = evidence.apply(
            &mut shared,
            &vec![value; len],
            Weights::UNIT,
            &options,
            step,
        )?;
        assert_eq!(metrics.transitions, 0, "alternating evidence must not flip");
    }
    assert_eq!(shared.packed(), initial.as_slice());
    // Consistent positive gradients (drive -1) cross |c| >= 3 on exactly the third anchor.
    let mut evidence = Evidence::fresh(len, &options);
    let movable = (0..len)
        .filter(|&k| shared.embedding.value(k).is_ok_and(|v| v > -1))
        .count();
    for step in 0..3u64 {
        let metrics =
            evidence.apply(&mut shared, &vec![1.0; len], Weights::UNIT, &options, step)?;
        assert_eq!(metrics.transitions, if step == 2 { movable } else { 0 });
    }
    assert!(movable > 0 && evidence.counters.iter().all(|c| *c == 0.0));
    Ok(())
}

#[test]
fn reversals_within_the_window_shrink_the_drive_but_keep_it_monotone() -> Result<()> {
    let mut shared = Shared::new(Geometry::fixture(), 7)?;
    let options = EvidenceOptions {
        curve: Curve::Knots,
        knots: Knots::try_from(vec![[1.0, 1.0], [2.0, 1.5]])?,
        reversal_penalty: 0.5,
        loss_credit_delay: 4,
        ..EvidenceOptions::sign_control()
    };
    options.validate()?;
    let len = shared.embedding.len();
    let mut evidence = Evidence::fresh(len, &options);
    for step in 0..4u64 {
        let value = if step % 2 == 0 { 1.0 } else { -1.0 };
        evidence.apply(
            &mut shared,
            &vec![value; len],
            Weights::UNIT,
            &options,
            step,
        )?;
    }
    // |s| = 1 lands in segment 0. Anchor 1 reverses every step (r = 1): slope 1 -> 0.5, once per
    // anchor however many coordinates; the halved drive then stays below θ, so nothing moves.
    assert_eq!(evidence.slopes, vec![0.5, 0.5]);
    let (low, high) = (
        options.drive(&evidence.slopes, 0.5).0,
        options.drive(&evidence.slopes, 3.0).0,
    );
    assert!(0.0 < low && low < high && options.drive(&evidence.slopes, -3.0).0 == -high);
    Ok(())
}

/// Twenty bytes of train and held-out text, as the contextual-row fixture uses.
fn corpus(path: &std::path::Path) -> Result<Corpus> {
    const TEXT: &[u8] = b"the cat sat. a dog.\x03";
    let entry = json!({"bytes":TEXT.len(),"sha256":digest(TEXT)});
    let manifest = serde_json::to_vec(&json!({"schema":1,"kind":"byte-corpus",
        "files":{"train.txt":entry,"heldout.txt":entry}}))?;
    std::fs::write(path.join("train.txt"), TEXT)?;
    std::fs::write(path.join("heldout.txt"), TEXT)?;
    std::fs::write(path.join("manifest.json"), &manifest)?;
    let mut corpus = Corpus::open(path, &digest(&manifest), 32)?;
    corpus.window = Geometry::fixture().context;
    Ok(corpus)
}

#[test]
fn evidence_training_round_trips_its_counters_and_refuses_mismatched_state() -> Result<()> {
    let _guard = tuning::scoped(Knobs {
        connected: true,
        ..Knobs::core(0.003, 7)
    });
    let evidence = EvidenceOptions {
        use_trust_rho: false,
        theta: 2.0,
        ..EvidenceOptions::default()
    };
    let options = Options {
        lanes: 2,
        workers: 2,
        visits: 2,
        credit_mode: CreditMode::AnchorExact,
        route_training: RouteTraining::Greedy,
        embedding_update: EmbeddingUpdate::Evidence,
        embedding_evidence: Some(evidence),
        ..Options::default()
    };
    options.validate()?;
    let path = ScratchDir::new("connected-evidence")?;
    let corpus = corpus(&path)?;
    let geometry = Geometry::fixture();
    let mut state = State::new(geometry, Topology::built(), 7, corpus.cursor(0)?, &options)?;
    let mut store = Store::new(&path.join("tiles"), geometry, Topology::built(), 7, 2)?;
    for _ in 0..12 {
        connected_step::step(&mut state, &mut store, &corpus, options, 0.003, false)?;
    }
    // The instrument sees exactly the rule's transitions; (Σa)²/Σa² lies in 1..=records read.
    assert!(state.trits.transitions > 0);
    assert_eq!(
        state.trits.transitions,
        state.counters.embedding_transitions
    );
    let reach = state.reach.report(&Default::default(), 1);
    let effective = reach["effective_records_mean"].as_f64().unwrap_or(0.0);
    let capacity = options.memory_capacity as f64;
    assert!((1.0..=capacity).contains(&effective), "{effective}");
    let payloads = state.payloads()?;
    let resumed = State::restore(&payloads, geometry, Topology::built(), 7)?;
    assert_eq!(resumed.evidence, state.evidence);
    assert_eq!(resumed.shared.packed(), state.shared.packed());
    // A schema bump, a dropped record, or sign options over a present record are all refused.
    let record: serde_json::Value = serde_json::from_slice(&payloads["connected.json"])?;
    let mut bumped = record.clone();
    bumped["evidence"]["schema"] = json!(2);
    let mut dropped = record.clone();
    dropped.as_object_mut().map(|o| o.remove("evidence"));
    let mut signed = record;
    for key in ["embedding_update", "embedding_evidence"] {
        signed["options"].as_object_mut().map(|o| o.remove(key));
    }
    for changed in [bumped, dropped, signed] {
        let mut altered = payloads.clone();
        altered.insert("connected.json".into(), serde_json::to_vec(&changed)?);
        assert!(State::restore(&altered, geometry, Topology::built(), 7).is_err());
    }
    assert_eq!(
        state.evidence.map(|e| e.counters.len()),
        Some(geometry.width * VOCAB)
    );
    Ok(())
}

#[test]
fn admission_refuses_invalid_evidence_combinations() {
    let evidence = |patch: serde_json::Value| -> bool {
        let mut value = json!({"embedding_update": "evidence", "embedding_evidence": {}});
        value["embedding_evidence"] = patch;
        serde_json::from_value::<Options>(value).is_ok_and(|o| o.validate().is_ok())
    };
    assert!(evidence(json!({})));
    for patch in [
        json!({"theta": 0.0}),
        json!({"theta": -1.0}),
        json!({"knots": [[1.0, 1.0], [0.5, 2.0]]}),
        json!({"knots": [[1.0, 1.0], [2.0, 0.5]]}),
        json!({"decay_base": 0.5}),
        json!({"curve": "sign", "reversal_penalty": 0.2}),
    ] {
        assert!(!evidence(patch.clone()), "{patch}");
    }
    let stray = json!({"embedding_evidence": {}});
    assert!(serde_json::from_value::<Options>(stray).is_ok_and(|o| o.validate().is_err()));
    let default = serde_json::to_value(Options::default()).unwrap_or_default();
    assert!(
        default.get("embedding_update").is_none() && default.get("embedding_evidence").is_none()
    );
}
