//! exp/farsignal `pointer_aux_until`: refusals, identity, and the aux weight switching off by anchor count.

use super::super::connected_farsignal::telemetry;
use super::super::connected_store::Store;
use super::super::geometry::TILES;
use super::super::store_api::TileStore;
use super::contracts::train;
use super::farsignal_contracts::{farsignal, run};
use super::far_contracts::far_knobs;
use super::*;
use serde_json::{json, Value};

/// Handed pointer with every row at gate 1, optionally annealed at `until` anchors.
fn scaffold(until: u64) -> Value {
    let mut settings = json!({"deep_gate": "open", "pointer_n": 4, "pointer_rows": "add", "pointer_aux": 0.3});
    if until > 0 {
        settings["pointer_aux_until"] = json!(until);
    }
    settings
}

/// Every tile's version, packed weights and FP32 view bits (the packed form hides small steps).
type Fingerprint = Vec<(u64, [Vec<u8>; 11], Vec<Vec<u32>>)>;

fn weights(store: &mut Store) -> Result<Fingerprint> {
    let mut tiles = Vec::new();
    for id in 0..TILES {
        store.read(id, |tile| {
            let view = tile.weights.iter().flat_map(|w| &w.matrices);
            let bits = view.map(|m| m.iter().map(|v| v.to_bits()).collect()).collect();
            Ok(tiles.push((tile.version, tile.packed().map(<[u8]>::to_vec), bits)))
        })?;
    }
    Ok(tiles)
}

/// Trains 60 waves (draining nothing), then 12 more; returns the weights and both interval reports.
fn two_intervals(settings: Value, name: &str) -> Result<(u64, Fingerprint, [Value; 2])> {
    let _ = telemetry::report();
    let (mut state, mut store, corpus, _out) = run(&farsignal(settings)?, name, 60)?;
    let before = telemetry::report();
    let anchors = state.anchors;
    train(&mut state, &mut store, &corpus, 12)?;
    Ok((anchors, weights(&mut store)?, [before, telemetry::report()]))
}

#[test]
fn the_anneal_key_is_validated_and_stays_out_of_the_default_identity() -> Result<()> {
    let refused = [
        ("without pointer_aux", json!({"deep_gate": "open", "pointer_n": 4, "pointer_rows": "add", "pointer_aux_until": 64})),
        ("without deep_gate open", json!({"pointer_n": 4, "pointer_rows": "add", "pointer_aux": 0.3, "pointer_aux_until": 64})),
        ("with pointer_gate open", json!({"pointer_n": 4, "pointer_rows": "add", "pointer_gate": "open", "pointer_aux": 0.3, "pointer_aux_until": 64})),
        ("without a pointer", json!({"deep_gate": "open", "pointer_aux_until": 64})),
    ];
    for (name, bad) in refused {
        assert!(farsignal(bad).and_then(|o| o.validate()).is_err(), "{name}");
    }
    let (plain, annealed) = (farsignal(scaffold(0))?, farsignal(scaffold(64))?);
    assert!(plain.validate().is_ok() && annealed.validate().is_ok() && plain != annealed);
    assert!(serde_json::to_value(&plain)?["farsignal"].get("pointer_aux_until").is_none());
    assert_eq!(serde_json::to_value(&annealed)?["farsignal"]["pointer_aux_until"], 64);
    Ok(())
}

#[test]
fn the_anneal_changes_nothing_before_its_boundary_and_removes_only_the_aux_after_it() -> Result<()> {
    let _guard = far_knobs(true);
    let (anchors, plain, [_, plain_after]) = two_intervals(scaffold(0), "farsignal-until-none")?;
    let per_wave = anchors / 60;
    assert!(per_wave > 0 && anchors % 60 == 0, "uniform waves expected, {anchors} anchors");
    // Beyond the run length: bit-identical to no limit, and the weight stays at lambda.
    let (_, late, [_, late_after]) = two_intervals(scaffold(10_000 * per_wave), "farsignal-until-late")?;
    assert!(plain == late, "an unreached boundary must train like no limit");
    assert_eq!(plain_after["aux_weight_effective"], late_after["aux_weight_effective"]);
    let lambda = f64::from(0.3f32);
    assert_eq!(plain_after["aux_weight_effective"].as_f64(), Some(lambda), "{plain_after}");
    assert!(plain_after["aux_over_main_key"].as_f64().is_some_and(|r| r > 0.0), "{plain_after}");
    // Boundary at wave 60: the first 60 waves still carry lambda, the next 12 carry none.
    let (_, cut, [cut_before, cut_after]) = two_intervals(scaffold(60 * per_wave), "farsignal-until-cut")?;
    assert_eq!(cut_before["aux_weight_effective"].as_f64(), Some(lambda), "{cut_before}");
    assert_eq!(cut_after["aux_weight_effective"].as_f64(), Some(0.0), "{cut_after}");
    assert_eq!(cut_after["aux_over_main_key"].as_f64().unwrap_or(0.0), 0.0, "{cut_after}");
    assert_eq!(cut_after["aux_over_main_query"].as_f64().unwrap_or(0.0), 0.0, "{cut_after}");
    assert!(cut_after["pointed_effective_mass"].as_f64().is_some(), "telemetry keeps reporting the pointed row");
    assert!(plain != cut, "removing the aux must change the weights");
    Ok(())
}
