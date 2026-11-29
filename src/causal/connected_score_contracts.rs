//! Score probe contracts: forced bits equal the evaluation scorer's, scoring is read-only and
//! repeatable; see CONNECTED.md §Score probe.

use super::super::contracts::{fixture, fixture_with};
use super::super::super::connected_config::Options;
use super::super::super::connected_eval::evaluation_nats;
use super::*;

fn items() -> Vec<Item> {
    let item = |id: &str, family: &str, good: &str, bad: &str| Item {
        id: id.into(),
        family: family.into(),
        register: String::new(),
        context: "Hi".into(),
        good: good.into(),
        bad: bad.into(),
    };
    vec![
        item("a", "one", " ab", " cd"),
        item("b", "one", " abc", " cba"),
        item("c", "two", " ba", " bb"),
    ]
}

#[test]
fn forced_nats_equal_the_evaluation_scorer_in_every_memory_and_wave_order() -> Result<()> {
    let _guard = tuning::scoped(tuning::Knobs::core(0.003, 7));
    let fp32 = |extra: Value| -> Result<Options> {
        let mut base = json!({"precision":"fp32","lanes":2,"workers":2,"credit_mode":"anchor_exact",
            "route_training":"sweep","wave_order":"tile","anchor_batch":4,"memory_lag":4});
        base.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        Ok(serde_json::from_value(base)?)
    };
    let cases = [
        ("position order, records", fixture()?),
        ("tile order, records", fixture_with(fp32(json!({}))?)?),
        ("tile order, trace", fixture_with(fp32(json!({"memory_kind":"trace"}))?)?),
    ];
    // An opening of window + 4 bytes so evaluation's `[START]` window rule never applies.
    let (opening, continuation) = (b"story \x03abcd".as_slice(), b"efghi".as_slice());
    for (label, case) in cases {
        let scratch = io::Scratch::new()?;
        let mut loaded = open(&case.config, &case.name, Geometry::fixture(), &scratch.path)?;
        let nats = forced_nats(&loaded.state, &mut loaded.store, opening, continuation, loaded.window)?;
        assert_eq!(nats.len(), continuation.len(), "{label}");
        let bytes = [opening, continuation].concat();
        let reference = evaluation_nats(
            &loaded.state,
            &mut loaded.store,
            &bytes,
            opening.len(),
            loaded.window,
        )?;
        let sum: f64 = nats.iter().map(|&nat| f64::from(nat)).sum();
        assert_eq!(sum, reference, "{label}: forced sum is the evaluation nll_sum");
    }
    Ok(())
}

/// Items of unequal context and continuation lengths, so units differ and some span several batches.
fn varied_items() -> Vec<Item> {
    let item = |id: &str, context: &str, good: &str, bad: &str| Item {
        id: id.into(),
        family: "mixed".into(),
        register: String::new(),
        context: context.into(),
        good: good.into(),
        bad: bad.into(),
    };
    vec![
        item("a", "Hi", " ab", " cd"),
        item("b", "a dog", " ran by the mat", " the by mat ran"),
        item("c", "the", " cat sat.", " on"),
        item("d", "x", " abcdefghijk", " kjihgfedcba"),
    ]
}

#[test]
fn fleet_scoring_equals_one_continuation_at_a_time_bit_for_bit() -> Result<()> {
    let _guard = tuning::scoped(tuning::Knobs::core(0.003, 7));
    let fp32 = |extra: Value| -> Result<Options> {
        let mut base = json!({"precision":"fp32","lanes":2,"workers":2,"credit_mode":"anchor_exact",
            "route_training":"sweep","wave_order":"tile","anchor_batch":4,"memory_lag":4});
        base.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        Ok(serde_json::from_value(base)?)
    };
    let walk = json!({"route_training":"walk","walk_visits":4,"route_horizon":2,"route_kappa":1.5,
        "prefix_conv":true,"rope":true,"log_spans":true});
    let deep = json!({"deep_rows":4,"history":false,"prefix_conv":true,"rope":true,"log_spans":true});
    let cases = [
        ("position order keeps the exact path", fixture()?),
        ("tile order, records", fixture_with(fp32(json!({}))?)?),
        ("tile order, records, memory evicting at 8", fixture_with(fp32(json!({"memory_capacity":8}))?)?),
        ("tile order, trace memory", fixture_with(fp32(json!({"memory_kind":"trace"}))?)?),
        ("tile order, walk route", fixture_with(fp32(walk)?)?),
        ("tile order, deep rows", fixture_with(fp32(deep)?)?),
    ];
    let forward = varied_items();
    let reversed: Vec<Item> = forward.iter().rev().cloned().collect();
    for (order, items) in [("forward", &forward), ("reversed", &reversed)] {
        for preamble in [None, Some(b"abc defg".as_slice())] {
            for (label, case) in &cases {
                let label = format!("{label}, {order} requests");
                let run = |mode| score_with(&case.config, &case.name, items, (Geometry::fixture(), mode), preamble);
                let exact = run(Mode::Exact)?;
                // One lane per pass (the bound admits a single continuation) and every lane at once.
                let (single, all) = (run(Mode::Fleet(1))?, run(Mode::Fleet(u64::MAX))?);
                assert_eq!(single["items"], exact["items"], "{label}: one lane per pass");
                assert_eq!(all["items"], exact["items"], "{label}: all lanes in one wave");
                let (reads, shared) = (&single["batching"]["tile_reads"], &all["batching"]["tile_reads"]);
                if label.starts_with("position") {
                    assert_eq!(all["batching"]["mode"], "exact", "{label}");
                    continue;
                }
                assert_eq!(all["batching"]["lanes_peak"], 2 * items.len(), "{label}");
                assert_eq!(single["batching"]["lanes_peak"], 1, "{label}");
                assert!(shared.as_u64() < reads.as_u64(), "{label}: shared passes read fewer tiles");
                // The memory rule: with several lanes held at once, observed bytes stay within the estimate.
                let (peak, estimate) = (&all["batching"]["peak_activation_bytes"], &all["batching"]["estimate_bytes"]);
                assert!(peak.as_u64() <= estimate.as_u64(), "{label}: peak {peak} within estimate {estimate}");
                // Bound 1 admits every lane alone and reports each as over the bound.
                assert_eq!(single["batching"]["over_bound_lanes"], 2 * items.len(), "{label}");
                assert_eq!(all["batching"]["over_bound_lanes"], 0, "{label}");
            }
        }
        if order == "forward" {
            continue;
        }
        // Request order changes nothing about an item's own bits.
        let rows = |items: &[Item]| score_with(&cases[1].1.config, &cases[1].1.name, items, (Geometry::fixture(), Mode::Fleet(u64::MAX)), None);
        let (mut back, front) = (rows(&reversed)?["items"].as_array().cloned().unwrap(), rows(&forward)?["items"].clone());
        back.reverse();
        assert_eq!(serde_json::Value::Array(back), front, "reversed order gives each item the same bits");
    }
    Ok(())
}

#[test]
fn scoring_is_read_only_repeatable_and_tallies_families() -> Result<()> {
    let _guard = tuning::scoped(tuning::Knobs::core(0.003, 7));
    let case = fixture()?;
    let scratch = io::Scratch::new()?;
    let mut loaded = open(&case.config, &case.name, Geometry::fixture(), &scratch.path)?;
    let meta = |store: &Store| store.slots.iter().map(|slot| slot.meta.clone()).collect::<Vec<_>>();
    let (tiles, payloads) = (meta(&loaded.store), loaded.state.payloads()?);
    for item in items() {
        score_item(&mut loaded, &item, None)?;
    }
    loaded.store.flush()?;
    assert_eq!(meta(&loaded.store), tiles, "tile metadata");
    assert_eq!(loaded.state.payloads()?, payloads, "state payloads");
    drop(loaded);
    let first = score(&case.config, &case.name, &items(), Geometry::fixture(), None)?;
    let second = score(&case.config, &case.name, &items(), Geometry::fixture(), None)?;
    assert_eq!(first, second, "two calls give identical output");
    assert_eq!(first["probe"], "score-v1");
    assert_eq!(first["overall"]["n"], 3);
    assert_eq!(first["families"]["one"]["n"], 2);
    assert_eq!(first["items"][1]["bytes_good"], 4);
    let preamble = Some(b"abc defg".as_slice());
    let framed = score(&case.config, &case.name, &items(), Geometry::fixture(), preamble)?;
    assert_eq!(framed["overall"]["n"], 3);
    assert_eq!(
        framed,
        score(&case.config, &case.name, &items(), Geometry::fixture(), preamble)?
    );
    Ok(())
}

#[test]
fn a_preamble_replaces_the_fixed_passage_and_keeps_the_newest_window_bytes() -> Result<()> {
    let heldout = b"held out storytail";
    let fixed = opening(heldout, 8, None, b"Hi")?;
    assert_eq!(fixed, b"storyHi", "the fixed passage fills the window before the context");
    let framed = opening(heldout, 8, Some(b"abcdefghij"), b"Hi")?;
    assert_eq!(framed, b"efghijHi", "newest window bytes of preamble + context");
    assert_eq!(opening(heldout, 8, Some(b"ab"), b"Hi")?, b"abHi", "a short preamble is not padded");
    Ok(())
}
