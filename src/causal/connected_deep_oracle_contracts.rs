//! Oracle deep rows: the byte-index convention (no byte at or after the reader's target),
//! identical rows from training and evaluation, and a real oracle run's checkpoint round trip.

use super::super::connected_eval::replay::Replay;
use super::super::connected_state::State;
use super::super::connected_store::Store;
use super::super::core_corpus::window_before;
use super::super::generation::recent_window;
use super::super::geometry::{Geometry, Topology};
use super::contracts::{options, text_corpus, train};
use super::far_contracts::far_knobs;
use super::oracle::code;
use super::*;
use serde_json::json;

const SEED: u64 = 7;
const WIDTH: usize = 16;

/// The row of the source position whose target is `text[t]`, as training builds it.
fn row(text: &[u8], t: usize, n: usize) -> Vec<f32> {
    code(SEED, WIDTH, n, &window_before(text, t, 64), text[t])
}

#[test]
fn oracle_rows_use_only_bytes_up_to_their_source_target_and_agree_across_windows() {
    let text = b"the cat sat on the mat. a dog ran by; a bird sang on a wire; ".repeat(4);
    let n = 6;
    // Training windows lead with [START] at a story start, evaluation windows may not: equal.
    for t in [0, 3, 6, 7, 40, 100, 200] {
        let training = row(&text, t, n);
        let evaluation = code(SEED, WIDTH, n, recent_window(&text[..t], 64), text[t]);
        assert_eq!(training, evaluation, "position {t}");
    }
    // Reader at target 150 reads far offsets 34 and 36: sources with targets 116 and 114. The row
    // of source q depends on text[q - 6..=q] and on nothing else, so nothing at or after the
    // reader's target (and nothing after q's own target) can reach it.
    let reader = 150;
    for offset in [34, 36, 38, 40] {
        let q = reader - offset;
        let base = row(&text, q, n);
        for (index, changes) in [
            (q + 1, false),
            (reader, false),
            (text.len() - 1, false),
            (q - n - 1, false),
            (q, true),
            (q - 1, true),
            (q - n, true),
        ] {
            let mut other = text.clone();
            other[index] = other[index].wrapping_add(1).max(3);
            assert_eq!(row(&other, q, n) != base, changes, "offset {offset} byte {index}");
        }
    }
}

#[test]
fn oracle_run_builds_the_same_rows_in_training_and_evaluation_and_round_trips() -> Result<()> {
    let _guard = far_knobs(true);
    let geometry = Geometry {
        context: 64,
        ..Geometry::fixture()
    };
    let out = super::super::connected_storage_contracts::fresh("deep-oracle-run")?;
    let mut corpus = text_corpus(&out)?;
    corpus.window = 64;
    let text = b"the cat sat on the mat. a dog ran by; ".repeat(14)[..512].to_vec();
    let change = json!({"deep_rows": 4, "deep_far": true, "deep_source": "oracle",
        "deep_rows_credit": false});
    let options = options(change)?;
    options.validate()?;
    let mut state = State::new(geometry, Topology::built(), SEED, corpus.cursor(0)?, &options)?;
    let tiles = out.join("tiles");
    let mut store = Store::new_precision(&tiles, geometry, Topology::built(), SEED, 2, options.precision)?;
    store.set_paging(2, 0)?;
    train(&mut state, &mut store, &corpus, 8)?;
    let width = geometry.width;
    let expect = |t: usize| code(SEED, width, 6, &window_before(&text, t, 64), text[t]);
    // Training cache: the last 40 positions (keys 24..=63), each the oracle row of its target.
    let cache = state.deep.as_ref().expect("deep cache");
    assert_eq!((cache.len(), cache.newest), (40, Some(63)));
    for back in 0..40 {
        assert_eq!(cache.output(0, back), &expect(63 - back)[..], "training back {back}");
    }
    // Evaluation replay of the same positions builds the same rows.
    let mut replay = Replay::new(&state, &mut store)?;
    for chunk in (20..60).collect::<Vec<usize>>().chunks(8) {
        let items: Vec<(Vec<u8>, u8, u64)> = chunk
            .iter()
            .map(|t| (window_before(&text, *t, 64), text[*t], *t as u64))
            .collect();
        replay.score_batch(&items)?;
    }
    let evaluated = replay.deep().expect("replay cache");
    assert_eq!(evaluated.newest, Some(59));
    for back in 0..40 {
        assert_eq!(evaluated.output(0, back), &expect(59 - back)[..], "evaluation back {back}");
    }
    // A checkpoint round trip, and refusal when the options say another source.
    let payloads = state.payloads()?;
    assert_eq!(State::restore(&payloads, geometry, Topology::built(), SEED)?.payloads()?, payloads);
    let mut record: serde_json::Value = serde_json::from_slice(&payloads["connected.json"])?;
    record["options"]["deep_source"] = json!("final");
    let mut forged = payloads.clone();
    forged.insert("connected.json".into(), serde_json::to_vec(&record)?);
    assert!(State::restore(&forged, geometry, Topology::built(), SEED).is_err());
    Ok(())
}
