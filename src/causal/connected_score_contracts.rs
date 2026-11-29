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
