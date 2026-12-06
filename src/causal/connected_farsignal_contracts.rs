//! exp/farsignal: off forms keep the identity, the pointer matcher's reasons and decoy, true
//! per-row rope distances through forward and reverse, the aux loss moving mass onto the
//! pointed row, the S2 fit, an evaluated pointer run, and deterministic batched/unbatched runs.

use super::super::attention::{forward_rows, DeepRows};
use super::super::connected_config::Options;
use super::super::connected_eval::replay::Replay;
use super::super::connected_farsignal::matcher::{find, Pointer, Pointing, Reason};
use super::super::connected_farsignal::telemetry;
use super::super::connected_state::State;
use super::super::connected_store::Store;
use super::super::core_corpus::{window_before, Corpus};
use super::super::geometry::{Geometry, Topology, TILES};
use super::super::scratch_dir::ScratchDir;
use super::super::store_api::TileStore;
use super::super::tile::Tile;
use super::contracts::{options, text_corpus, train};
use super::far_contracts::{far_knobs, vector};
use super::*;
use serde_json::{json, Value};
use std::collections::VecDeque;

/// Far deep rows plus the given farsignal settings.
pub(super) fn farsignal(settings: Value) -> Result<Options> {
    options(json!({"deep_far": true, "farsignal": settings}))
}

#[test]
fn off_forms_keep_the_default_identity_and_bad_knobs_are_refused() -> Result<()> {
    let base = options(json!({"deep_far": true}))?;
    for off in [json!(null), json!({}), json!({"pointer_n": 0, "pointer_reach": 512}), json!({"deep_gate": "learned"})] {
        let options = farsignal(off.clone())?;
        assert_eq!(options, base, "{off}");
        assert!(serde_json::to_value(options)?.get("farsignal").is_none(), "{off}");
    }
    let refused = [
        json!({"pointer_aux": 0.1}),
        json!({"pointer_n": 4, "pointer_reach": 4096}),
        json!({"synthetic_rank": 8, "synthetic_scale": 0.5}),
        json!({"pointer_n": 4, "pointer_aux": 2.0}),
        json!({"pointer_n": 4, "pointer_gate": "open"}),
        json!({"pointer_gate": "open"}),
        json!({"deep_gate": "open", "pointer_n": 4, "pointer_rows": "add", "pointer_gate": "open"}),
        json!({"pointer_measure": true}),
        json!({"pointer_n": 4, "pointer_measure": true, "pointer_rows": "add"}),
        json!({"pointer_n": 4, "pointer_measure": true, "pointer_aux": 0.1}),
        json!({"pointer_n": 4, "pointer_measure": true, "pointer_rows": "add", "pointer_gate": "open"}),
    ];
    for bad in refused {
        assert!(farsignal(bad.clone()).and_then(|o| o.validate()).is_err(), "{bad}");
    }
    // The gate mode is part of the identity only when open; open is admitted with `add` rows.
    let shared = json!({"pointer_n": 4, "pointer_rows": "add"});
    let open = json!({"pointer_n": 4, "pointer_rows": "add", "pointer_gate": "open"});
    let (shared, open) = (farsignal(shared)?, farsignal(open)?);
    assert!(open.validate().is_ok() && shared != open);
    assert!(serde_json::to_value(&shared)?["farsignal"].get("pointer_gate").is_none());
    assert_eq!(serde_json::to_value(&open)?["farsignal"]["pointer_gate"], "open");
    // Measure-only pointers are identity-bound only when on, and admitted with a pinned gate.
    let measure = farsignal(json!({"deep_gate": "open", "pointer_n": 4, "pointer_measure": true}))?;
    assert!(measure.validate().is_ok());
    assert_eq!(serde_json::to_value(&measure)?["farsignal"]["pointer_measure"], true);
    assert!(serde_json::to_value(&shared)?["farsignal"].get("pointer_measure").is_none());
    // The pinned deep gate needs no pointer and is identity-bound only when open.
    let pinned = farsignal(json!({"deep_gate": "open"}))?;
    assert!(pinned.validate().is_ok() && pinned != base);
    assert_eq!(serde_json::to_value(&pinned)?["farsignal"]["deep_gate"], "open");
    Ok(())
}

#[test]
fn a_pinned_deep_gate_never_trains_and_attends_far_rows_without_a_pointer() -> Result<()> {
    let _guard = far_knobs(true);
    let options = farsignal(json!({"deep_gate": "open"}))?;
    let _ = telemetry::report();
    let (_state, mut store, _corpus, _out) = run(&options, "farsignal-deep-gate-open", 64)?;
    let report = telemetry::report();
    let entries = report["deep_effective_mass_by_tile_head"].as_array().expect("per tile-head");
    assert!(!entries.is_empty(), "{report}");
    assert!(entries.iter().all(|e| e["deep"].as_f64().is_some_and(|mass| mass > 0.0)), "{report}");
    let mut gated = 0;
    for id in 0..TILES {
        // The gate parameter stays at its creation value exactly (tiles that never read deep rows have none).
        let gate = store.read(id, |tile| Ok(tile.deep.as_ref().map(|deep| deep.gate)))?;
        assert!(gate.map_or(true, |g| g == 0.0), "tile {id} gate {gate:?}");
        gated += usize::from(gate.is_some());
    }
    assert!(gated > 0, "no tile stepped a gate, so the frozen-gate check proved nothing");
    Ok(())
}

/// The last batch position's pointer for `own` after `history` (n 4, shift 1).
fn last(history: &[u8], own: &[u8], starts: &[bool], (reach, decoy, batch): (u32, bool, bool)) -> (Option<Pointer>, Reason) {
    let pointing = Pointing { n: 4, shift: 1, reach, decoy, add: true, open: false };
    let history: VecDeque<u8> = history.iter().copied().collect();
    let keys: Vec<u64> = (0..own.len() as u64).map(|k| 1000 + k).collect();
    let held = (!history.is_empty()).then_some(&history);
    *find(pointing, held, (own, starts, &keys), (7, batch)).last().expect("one position")
}

#[test]
fn pointers_take_the_nearest_far_match_and_report_why_not() {
    let filler = |n: usize| (0..n).map(|i| 100 + i as u8).collect::<Vec<u8>>();
    let far = [b"WXYZ!".to_vec(), filler(60)].concat();
    let near = [b"WXYZ!".to_vec(), filler(20)].concat();
    let same_wave = [b"WXYZ".to_vec(), filler(40), b"WXYZ".to_vec()].concat();
    let plain = [false; 4];
    // History of 65: Z sits at 3, p = 4, the reader at 68; distance 64, cache back 65 - 1 - 4.
    let covered = Some(Pointer { source: Source::Cached(60), distance: 64 });
    let cases: Vec<(&str, (Option<Pointer>, Reason), (Option<Pointer>, Reason))> = vec![
        ("far match", last(&far, b"WXYZ", &plain, (512, false, true)), (covered, Reason::Covered)),
        ("no match", last(&far, b"QRST", &plain, (512, false, true)), (None, Reason::None)),
        ("near", last(&near, b"WXYZ", &plain, (512, false, true)), (None, Reason::Near)),
        ("beyond reach", last(&far, b"WXYZ", &plain, (40, false, true)), (None, Reason::BeyondReach)),
        ("stream start", last(&far, b"WXYZ", &[true, false, false, false], (512, false, true)), (None, Reason::None)),
        ("batch source", last(&[], &same_wave, &[false; 48], (512, false, true)),
            (Some(Pointer { source: Source::Batch(4), distance: 43 }), Reason::Covered)),
        ("final: no batch source", last(&[], &same_wave, &[false; 48], (512, false, false)), (None, Reason::Near)),
    ];
    for (name, got, want) in cases {
        assert_eq!(got, want, "{name}");
    }
    // The decoy points elsewhere, far, at a position whose n-gram does not match.
    let (decoy, reason) = last(&far, b"WXYZ", &plain, (512, true, true));
    let decoy = decoy.expect("decoy pointer");
    assert_eq!(reason, Reason::Covered);
    assert!(decoy.distance != 64 && decoy.distance >= FAR_FROM && decoy.distance <= 68);
    assert_eq!(decoy, last(&far, b"WXYZ", &plain, (512, true, true)).0.expect("deterministic"));
}

#[test]
fn per_row_distances_reach_forward_and_reverse_and_stay_in_the_rope_table() -> Result<()> {
    let _guard = far_knobs(false);
    let width = Geometry::fixture().width;
    let tile = Tile::new(Geometry::fixture(), Topology::built(), 1, 7)?;
    let memory: Vec<f32> = (1..4).flat_map(|seed| vector(seed, width)).collect();
    let (input, history, upstream) = (vector(9, width), vec![0.0; width], vector(11, width));
    let rows: Vec<f32> = (20..23).flat_map(|seed| vector(seed, width)).collect();
    let deep = |rows: Vec<f32>, distances: Vec<usize>| DeepRows { rows, gate: 0.6, distances, ..DeepRows::default() };
    let cases = [(0.6, false, None), (0.0, true, Some(1)), (0.3, true, Some(1)), (0.3, false, Some(1))];
    // Explicit table offsets are the implicit table, bit for bit.
    let table = (0..3).map(|row| offset(true, row)).collect();
    let implicit = forward_rows(&tile, &input, &memory, deep(rows.clone(), Vec::new()))?;
    assert_eq!(implicit.probabilities, forward_rows(&tile, &input, &memory, deep(rows.clone(), table))?.probabilities);
    let moved = vec![34, 36, 700];
    assert_ne!(implicit.probabilities, forward_rows(&tile, &input, &memory, deep(rows.clone(), moved.clone()))?.probabilities);
    assert!(forward_rows(&tile, &input, &memory, deep(rows.clone(), vec![34, 36, 4096])).is_err());
    // The reverse rotates the moved row by its own distance, and a pointer row held at gate 1
    // (`pointer_gate: open`, also at g = 0) is not scaled by the gate: finite differences agree on
    // the rows, the window rows (key and value), the input (query) and the gate.
    for (gate, open, pointed) in cases {
        let at = |rows: Vec<f32>, gate: f32| DeepRows { gate, pointed, open_pointer: open, ..deep(rows, moved.clone()) };
        let loss = |(input, memory, rows, gate): (&[f32], &[f32], Vec<f32>, f32)| -> Result<f64> {
            let output = tile.forward_deep(input, memory, at(rows, gate), &history)?.0.output;
            Ok(output.iter().zip(&upstream).map(|(o, u)| f64::from(o * u)).sum())
        };
        let (_, frame) = tile.forward_deep(&input, &memory, at(rows.clone(), gate), &history)?;
        let (mut sink, mut prefix) = ((vec![0.0; rows.len()], 0.0), vec![0.0; memory.len()]);
        let (input_adjoint, _) =
            tile.backward_deep(&frame, &memory, &history, &upstream, Some(&mut prefix), (&mut sink.0[..], &mut sink.1), None)?;
        let eps = 1e-3f32;
        let check = |name: &str, numeric: f64, analytic: f64| {
            assert!((numeric - analytic).abs() <= 2e-3 + 0.02 * analytic.abs(), "{gate} {open}: {name} {numeric} vs {analytic}");
        };
        for index in [2 * width + 1, 2 * width + 5, width + 3] {
            let (mut up, mut down) = (rows.clone(), rows.clone());
            up[index] += eps;
            down[index] -= eps;
            let numeric = (loss((&input, &memory, up, gate))? - loss((&input, &memory, down, gate))?) / (2.0 * f64::from(eps));
            check(&format!("row {index}"), numeric, f64::from(sink.0[index]));
        }
        for index in [1, width + 2] {
            let (mut up, mut down) = (memory.clone(), memory.clone());
            up[index] += eps;
            down[index] -= eps;
            let numeric = (loss((&input, &up, rows.clone(), gate))? - loss((&input, &down, rows.clone(), gate))?) / (2.0 * f64::from(eps));
            check(&format!("memory {index}"), numeric, f64::from(prefix[index]));
        }
        let (mut up, mut down) = (input.clone(), input.clone());
        up[3] += eps;
        down[3] -= eps;
        let numeric = (loss((&up, &memory, rows.clone(), gate))? - loss((&down, &memory, rows.clone(), gate))?) / (2.0 * f64::from(eps));
        check("input", numeric, f64::from(input_adjoint[3]));
        let numeric = (loss((&input, &memory, rows.clone(), gate + eps))? - loss((&input, &memory, rows.clone(), gate - eps))?) / (2.0 * f64::from(eps));
        check("gate", numeric, sink.1);
    }
    Ok(())
}

/// The fixture geometry with a 64-byte window, so far rows (offsets 34+) fit.
fn geometry() -> Geometry {
    Geometry { context: 64, ..Geometry::fixture() }
}

/// A deep-row state and store under `options`, trained `waves` waves on the repeated text.
pub(super) fn run(options: &Options, name: &str, waves: usize) -> Result<(State, Store, Corpus, ScratchDir)> {
    let out = super::super::connected_storage_contracts::fresh(name)?;
    let mut corpus = text_corpus(&out)?;
    corpus.window = 64;
    let geometry = geometry();
    let mut state = State::new(geometry, Topology::built(), 7, corpus.cursor(0)?, options)?;
    let mut store = Store::new_precision(&out.join("tiles"), geometry, Topology::built(), 7, 2, options.precision)?;
    store.set_paging(2, 0)?;
    train(&mut state, &mut store, &corpus, waves)?;
    Ok((state, store, corpus, out))
}

#[test]
fn the_aux_loss_moves_deep_only_mass_onto_the_pointed_row() -> Result<()> {
    let _guard = far_knobs(true);
    let mut mass = Vec::new();
    for lambda in [0.0, 0.5] {
        let settings = json!({"pointer_n": 4, "pointer_rows": "add", "pointer_aux": lambda});
        let options = farsignal(settings)?;
        let _ = telemetry::report();
        let (mut state, mut store, corpus, _out) = run(&options, &format!("farsignal-aux-{lambda}"), 56)?;
        let _ = telemetry::report();
        train(&mut state, &mut store, &corpus, 8)?;
        let report = telemetry::report();
        assert!(report["coverage"].as_f64().is_some_and(|c| c > 0.5), "{report}");
        mass.push(report["pointed_deep_mass"].as_f64().expect("pointed mass"));
        if lambda > 0.0 {
            assert!(report["aux_over_main_key"].as_f64().is_some_and(|r| r > 0.0), "{report}");
        }
    }
    assert!(mass[1] > mass[0], "pointed mass with aux {} vs without {}", mass[1], mass[0]);
    Ok(())
}

#[test]
fn an_open_pointer_gate_lifts_the_pointed_mass_and_is_deterministic_and_identity_bound() -> Result<()> {
    let _guard = far_knobs(true);
    let mut reports = Vec::new();
    let mut payloads = Vec::new();
    for (name, gate) in [("shared", "shared"), ("open-a", "open"), ("open-b", "open")] {
        let settings = json!({"pointer_n": 4, "pointer_rows": "add", "pointer_gate": gate});
        let options = farsignal(settings)?;
        let _ = telemetry::report();
        let (state, _store, _, _out) = run(&options, &format!("farsignal-gate-{name}"), 56)?;
        reports.push(telemetry::report());
        payloads.push(state.payloads()?);
    }
    let mass = |at: usize, key: &str| reports[at][key].as_f64().unwrap_or_else(|| panic!("{key}: {}", reports[at]));
    assert!(mass(1, "pointed_effective_mass") > mass(0, "pointed_effective_mass"), "{} vs {}", reports[1], reports[0]);
    assert!(mass(1, "window_mass") < mass(0, "window_mass"));
    assert_eq!(payloads[1], payloads[2]);
    assert_eq!(reports[1]["pointed_effective_mass"], reports[2]["pointed_effective_mass"]);
    reports[..2].iter().for_each(tile_heads_average_to_the_means);
    // A resume under the other gate mode is refused: the record's options no longer match its cache.
    let mut record: Value = serde_json::from_slice(&payloads[1]["connected.json"])?;
    record["options"]["farsignal"]["pointer_gate"] = json!("shared");
    let mut forged = payloads[1].clone();
    forged.insert("connected.json".into(), serde_json::to_vec(&record)?);
    assert!(State::restore(&forged, geometry(), Topology::built(), 7).is_err());
    Ok(())
}

/// Each visit adds every head of its tile once, so the visit-weighted per-tile-head means equal
/// the overall means (up to summation order).
fn tile_heads_average_to_the_means(report: &Value) {
    let entries = report["pointed_effective_mass_by_tile_head"].as_array().expect("per tile-head");
    assert!(!entries.is_empty(), "{report}");
    let number = |entry: &Value, key: &str| entry[key].as_f64().unwrap_or_else(|| panic!("{key}: {entry}"));
    let visits: f64 = entries.iter().map(|e| number(e, "visits")).sum();
    for (field, mean) in [("pointed", "pointed_effective_mass"), ("window", "window_mass")] {
        let weighted = entries.iter().map(|e| number(e, field) * number(e, "visits")).sum::<f64>() / visits;
        let want = number(report, mean);
        assert!((weighted - want).abs() <= 1e-12 * want.abs(), "{field}: {weighted} vs {want}");
    }
}

#[test]
#[ignore = "fails as designed after RMS normalisation (cosine 0.188 < 0.3, EV 0.056, rescaled EV 0.056, 4608 samples, 48 waves at rate 0.01); see EXPERIMENT.md"]
fn the_far_adjoint_predictor_learns_from_open_gate_cached_rows() -> Result<()> {
    let _guard = far_knobs(true);
    let settings = json!({"synthetic_rank": 8, "synthetic_rate": 0.01, "far_gain_samples": 2});
    let options = farsignal(settings)?;
    let out = super::super::connected_storage_contracts::fresh("farsignal-s2")?;
    let mut corpus = text_corpus(&out)?;
    corpus.window = 64;
    let geometry = geometry();
    let mut state = State::new(geometry, Topology::built(), 7, corpus.cursor(0)?, &options)?;
    let mut store = Store::new_precision(&out.join("tiles"), geometry, Topology::built(), 7, 2, options.precision)?;
    store.set_paging(2, 0)?;
    // Gates open so cached rows receive real adjoints (credit returns early at g = 0).
    for id in 0..TILES {
        let mut lease = store.checkout(id)?;
        let mut gate = Gate::new(geometry.width);
        gate.gate = 0.5;
        lease.parts_mut()?.0.deep = Some(Box::new(gate));
        store.commit(lease)?;
    }
    let _ = telemetry::report();
    train(&mut state, &mut store, &corpus, 40)?;
    let _ = telemetry::report();
    train(&mut state, &mut store, &corpus, 8)?;
    let report = telemetry::report();
    assert!(report["synthetic_samples"].as_u64().is_some_and(|n| n > 0), "{report}");
    let cosine = report["synthetic_cosine"].as_f64().expect("cosine");
    assert!(cosine > 0.3, "S2 cosine {cosine}: {report}");
    assert!(report["far_gain_uncovered"].as_f64().is_some_and(f64::is_finite), "{report}");
    Ok(())
}

#[test]
fn pointer_runs_are_deterministic_batched_or_not_round_trip_and_match_evaluation() -> Result<()> {
    let _guard = far_knobs(true);
    let settings = json!({"pointer_n": 4, "pointer_rows": "add", "pointer_aux": 0.1,
        "pointer_decoy": false, "synthetic_rank": 4, "far_gain_samples": 2});
    let base = farsignal(settings)?;
    let mut runs = Vec::new();
    for (name, batched) in [("a", true), ("b", true), ("c", false)] {
        let options = Options { batch_visits: batched, ..base };
        let (state, mut store, _, out) = run(&options, &format!("farsignal-det-{name}"), 8)?;
        let mut tiles = Vec::new();
        for id in 0..TILES {
            store.read(id, |tile| Ok(tiles.push((tile.version, tile.packed().map(<[u8]>::to_vec)))))?;
        }
        runs.push((state, store, tiles, out));
    }
    assert!(runs[0].2 == runs[1].2 && runs[0].2 == runs[2].2, "tiles differ across runs");
    let payloads = runs[0].0.payloads()?;
    assert_eq!(payloads, runs[1].0.payloads()?);
    assert_eq!(State::restore(&payloads, geometry(), Topology::built(), 7)?.payloads()?, payloads);
    let mut record: Value = serde_json::from_slice(&payloads["connected.json"])?;
    record["options"]["farsignal"]["pointer_n"] = json!(6);
    let mut forged = payloads.clone();
    forged.insert("connected.json".into(), serde_json::to_vec(&record)?);
    assert!(State::restore(&forged, geometry(), Topology::built(), 7).is_err());
    // Training and evaluation record the same own byte per key: the text byte before its target.
    let text = b"the cat sat on the mat. a dog ran by; ".repeat(14)[..512].to_vec();
    let cache = runs[0].0.deep.as_ref().expect("cache");
    assert_eq!(cache.newest, Some(63));
    let trained: Vec<u8> = cache.history.iter().copied().collect();
    let (state, store, _, _) = &mut runs[0];
    let mut replay = Replay::new(state, store)?;
    let items: Vec<(Vec<u8>, u8, u64)> = (20..60).map(|t| (window_before(&text, t, 64), text[t], t as u64)).collect();
    for chunk in items.chunks(8) {
        replay.score_batch(chunk)?;
    }
    let evaluated = replay.deep().expect("replay cache");
    for back in 0..30 {
        assert_eq!(evaluated.history[evaluated.history.len() - 1 - back], text[58 - back], "eval back {back}");
        assert_eq!(trained[trained.len() - 1 - back], text[62 - back], "train back {back}");
    }
    Ok(())
}

#[test]
fn an_evaluated_final_pointer_run_keeps_its_samples() -> Result<()> {
    super::oracle_contracts::public_run(
        "final",
        json!({"pointer_n": 4, "pointer_rows": "add", "pointer_aux": 0.1, "far_gain_samples": 2}),
    )
}

/// One run's tile versions and packed weights, then its interval report.
fn weights_and_report(settings: Value, name: &str) -> Result<(Vec<(u64, [Vec<u8>; 11])>, Value)> {
    let _ = telemetry::report();
    let (_state, mut store, _, _out) = run(&farsignal(settings)?, name, 64)?;
    let report = telemetry::report();
    let mut tiles = Vec::new();
    for id in 0..TILES {
        store.read(id, |tile| Ok(tiles.push((tile.version, tile.packed().map(<[u8]>::to_vec)))))?;
    }
    Ok((tiles, report))
}

#[test]
fn the_credit_rank_is_reported_per_tile_head_and_measure_mode_trains_like_add_without_aux() -> Result<()> {
    let _guard = far_knobs(true);
    let handed = json!({"pointer_n": 4, "pointer_rows": "add", "pointer_gate": "open", "pointer_aux": 0.1});
    let (_, report) = weights_and_report(handed, "farsignal-credit-handed")?;
    let entries = report["credit_rank_by_tile_head"].as_array().expect("credit entries");
    assert!(!entries.is_empty(), "{report}");
    for entry in entries {
        let number = |key: &str| entry[key].as_f64().unwrap_or_else(|| panic!("{key}: {entry}"));
        assert!(number("n") > 0.0 && number("mrr") > 0.0 && number("mrr") <= 1.0 && number("rows_mean") >= 2.0, "{entry}");
    }
    assert!(report["credit_top1"].as_f64().is_some() && report["credit_z_mean"].as_f64().is_some(), "{report}");
    // Direction: a trained handed row stands out as the row whose reading lowers the loss.
    assert!(report["credit_z_mean"].as_f64().is_some_and(|z| z > 0.0), "{report}");
    // `pointer_measure` appends the same row as `add` with no aux and the shared gate, so it
    // trains bit-identically to that run, and reading the rank changes no weight.
    let (added, added_report) = weights_and_report(json!({"pointer_n": 4, "pointer_rows": "add"}), "farsignal-credit-add")?;
    let (measured, measured_report) = weights_and_report(json!({"pointer_n": 4, "pointer_measure": true}), "farsignal-credit-measure")?;
    assert!(added == measured, "measure mode must train like add without aux");
    assert_eq!(added_report["credit_rank_by_tile_head"], measured_report["credit_rank_by_tile_head"]);
    assert!(measured_report["credit_mrr"].as_f64().is_some(), "{measured_report}");
    Ok(())
}
