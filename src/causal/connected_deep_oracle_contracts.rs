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
    for source in ["oracle", "final_next"] {
        public_run(source, serde_json::Value::Null)?;
    }
    Ok(())
}

/// `hexweave train` on a tiny corpus: initial evaluation, two waves each followed by a
/// checkpoint and an evaluation, and the final evaluation. Evaluation's story samples are free
/// generation, which every source (oracle and next-byte by late fill) produces.
pub(super) fn public_run(source: &str, farsignal: serde_json::Value) -> Result<()> {
    use super::super::core_config::Config;
    use super::super::geometry::TILES;
    use super::super::storage_paths::digest;
    let scratch = super::super::connected_storage_contracts::fresh("deep-source-run")?;
    let (train_text, window) = (b"the cat sat on the mat. a dog ran by; ".repeat(14)[..512].to_vec(), 64);
    // A held-out story boundary (END = 3) a full window deep, so non-oracle samples could run.
    let heldout = [b"a small story about a cat on a mat, and a dog that ran by it. ".repeat(2), vec![3]].concat();
    let entry = |bytes: &[u8]| json!({"bytes": bytes.len(), "sha256": digest(bytes)});
    let manifest = serde_json::to_vec(&json!({"schema":1,"kind":"byte-corpus",
        "files":{"train.txt":entry(&train_text),"heldout.txt":entry(&heldout)}}))?;
    let data = scratch.join("corpus");
    std::fs::create_dir_all(&data)?;
    std::fs::write(data.join("train.txt"), &train_text)?;
    std::fs::write(data.join("heldout.txt"), &heldout)?;
    std::fs::write(data.join("manifest.json"), &manifest)?;
    let out = std::path::PathBuf::from(format!("work/core-runs/oracle-run-test-{source}"));
    let _ = std::fs::remove_dir_all(&out);
    let mut config: Config = serde_json::from_value(json!({"schema":1,"out":out,
        "data":{"kind":"corpus","root":data,"manifest_sha256":digest(&manifest),"window":window},
        "seed":7,"rate":0.003,"anchors":16,"wall_seconds":120,"checkpoint_every":8,
        "eval_every":8,"eval_cases":1,"resume":false,"tiles":TILES,
        "connected":{"precision":"fp32","lanes":2,"workers":2,"credit_mode":"anchor_exact",
            "route_training":"sweep","wave_order":"tile","anchor_batch":8,"memory_lag":8,
            "history":false,"prefix_conv":true,"rope":true,"log_spans":true,"deep_rows":4,
            "deep_far":true,"deep_source":source,"deep_rows_credit":false,"farsignal":farsignal}}))?;
    config.geometry = Some(Geometry { context: window, ..Geometry::fixture() }.into());
    let report = super::super::connected_train::run(&config);
    let _ = std::fs::remove_dir_all(&out);
    let report = report?;
    assert_eq!((report["terminal"].as_str(), report["anchors"].as_u64()), (Some("completed"), Some(16)));
    let eval = &report["eval"];
    assert!(eval["requested_samples"].as_u64().is_some_and(|n| n > 0), "{source}: {eval}");
    assert!(eval["samples"].as_array().is_some_and(|s| !s.is_empty()), "{source}: {eval}");
    assert_eq!(eval["samples_refused_by_deep_source"].as_bool(), Some(false), "{source}");
    assert!(eval["dev_bits_per_byte"].as_f64().is_some_and(f64::is_finite), "{source}: dev scoring ran");
    Ok(())
}

#[test]
fn final_next_rows_hold_the_state_plus_the_embedding_of_the_byte_that_followed_it() -> Result<()> {
    use super::super::geometry::TILES;
    let _guard = far_knobs(false);
    let width = Geometry::fixture().width;
    let text = b"the cat sat on the mat. a dog ran by; a bird sang on a wire; ".repeat(4);
    // Source q's cached state came from the window ending at text[q - 1]; its row adds the
    // embedding of text[q], the byte that followed. Readers at targets 40 and 100 read offsets
    // 34, 36, ...: sources at least 34 back, so no byte at or after the reader's target.
    for reader in [40usize, 100] {
        let outputs: Vec<Vec<f32>> = (0..reader)
            .map(|p| (0..width).map(|c| (p * 31 + c) as f32 / 50.0).collect())
            .collect();
        let mut cache = Cache::sourced(4, (true, true), TILES);
        cache.next = true;
        for (key, state) in outputs.iter().enumerate() {
            let per_depth = std::iter::repeat_n(&state[..], TILES);
            cache.push_next(key as u64, key == 0, per_depth, Some(text[key]))?;
        }
        let mut gate = Gate::with_table(width);
        gate.gate = 0.5;
        gate.kind = (0..width).map(|c| c as f32 / 100.0).collect();
        gate.table = (0..256 * width).map(|i| ((i * 7) % 13) as f32 / 13.0).collect();
        let batch = Batch::windowed(&cache, vec![reader as u64], vec![false], &[500])?;
        let rows = batch.rows(&cache, &[], (0, 5), &gate).rows;
        assert_eq!(rows.len(), 4 * width);
        for (row, offset) in [34usize, 36, 38, 40].iter().enumerate() {
            let source = reader - offset;
            assert!(source + 34 <= reader, "the source target precedes the reader's by 34 or more");
            let byte = usize::from(text[source]);
            for c in 0..width {
                let want = outputs[source][c] + gate.kind[c] + gate.table[byte * width + c];
                assert_eq!(rows[row * width + c], want, "reader {reader} offset {offset} column {c}");
            }
        }
    }
    Ok(())
}

#[test]
fn an_unfilled_position_refuses_its_byte_and_a_following_push_until_filled() -> Result<()> {
    use super::super::geometry::TILES;
    let width = Geometry::fixture().width;
    for oracle in [false, true] {
        let mut cache = Cache::sourced(4, (true, true), TILES);
        (cache.next, cache.oracle) = (!oracle, if oracle { 6 } else { 0 });
        // Generation pushes an oracle row's context part; the fill adds the byte entry.
        let row = super::oracle::context_code(SEED, width, 6, b"the cat");
        let push = |cache: &mut Cache, key: u64, byte| cache.push_next(key, key == 0, std::iter::once(&row[..]), byte);
        push(&mut cache, 0, Some(b'a'))?;
        push(&mut cache, 1, None)?;
        assert!(cache.is_unfilled() && push(&mut cache, 2, None).is_err(), "oracle {oracle}: aging push refused");
        if !oracle {
            assert!(cache.byte(0).is_err() && cache.byte(1)? == b'a');
        }
        cache.fill(3, b'z', SEED);
        assert!(cache.is_unfilled(), "a non-following key does not fill");
        cache.fill(2, b'z', SEED);
        push(&mut cache, 2, Some(b'b'))?;
        match oracle {
            false => assert_eq!(cache.byte(1)?, b'z'),
            true => assert_eq!(cache.output(0, 1), &code(SEED, width, 6, b"the cat", b'z')[..], "split add is bitwise"),
        }
    }
    Ok(())
}

/// Scores `text[first..end]`, then runs `n` positions from key `text.len()`: greedy generation
/// (`forced` None) or teacher-forced; each position's bytes and logits, and the final cache.
fn continue_text(
    (state, store): (&State, &mut Store),
    text: &[u8],
    (first, end, n): (usize, usize, usize),
    forced: Option<&[u8]>,
) -> Result<(Vec<u8>, Vec<Vec<f32>>, Cache)> {
    let mut replay = Replay::new(state, store)?;
    for t in first..end {
        replay.score_at(recent_window(&text[..t], 64), text[t], t as u64, 0)?;
    }
    let (mut text, mut bytes, mut logits) = (text.to_vec(), Vec::new(), Vec::new());
    for at in 0..n {
        let target = forced.map(|f| f[at]);
        let row = replay.forward_logits(recent_window(&text, 64), text.len() as u64, target)?;
        let next = target.map_or_else(|| super::super::generation::lowest_maximum(&row).map(|b| b as u8), Ok)?;
        bytes.push(next);
        logits.push(row);
        text.push(next);
    }
    Ok((bytes, logits, replay.deep().expect("deep cache").clone()))
}

#[test]
fn generating_with_late_fill_equals_teacher_forcing_the_generated_bytes() -> Result<()> {
    let _guard = far_knobs(true);
    let geometry = Geometry { context: 64, ..Geometry::fixture() };
    let pointer = json!({"pointer_n": 4, "pointer_rows": "add", "pointer_gate": "open"});
    // (source, farsignal, gap): a gap leaves the last two prompt positions unscored, so the
    // first generated key does not follow the cache, which clears.
    for (source, farsignal, gap) in [("final_next", json!(null), 0), ("oracle", json!(null), 0), ("final_next", pointer, 2)] {
        let out = super::super::connected_storage_contracts::fresh(&format!("deep-generate-{source}-{gap}"))?;
        let mut corpus = text_corpus(&out)?;
        corpus.window = 64;
        let change = json!({"deep_rows": 4, "deep_far": true, "deep_source": source, "deep_rows_credit": false, "farsignal": farsignal});
        let options = options(change)?;
        options.validate()?;
        let state = State::new(geometry, Topology::built(), SEED, corpus.cursor(0)?, &options)?;
        let mut store = Store::new_precision(&out.join("tiles"), geometry, Topology::built(), SEED, 2, options.precision)?;
        store.set_paging(2, 0)?;
        // Open gates (and a non-zero byte table) so far rows reach the logits.
        for id in 0..super::super::geometry::TILES {
            let mut gate = if source == "final_next" { Gate::with_table(geometry.width) } else { Gate::new(geometry.width) };
            gate.gate = 0.5;
            gate.table.iter_mut().enumerate().for_each(|(i, v)| *v = ((i * 7) % 13) as f32 / 13.0);
            let mut lease = store.checkout(id)?;
            lease.parts_mut()?.0.deep = Some(Box::new(gate));
            store.commit(lease)?;
        }
        // `generate`'s prompt: END-led and 40 bytes past the cache reach, so `observed_from` > 1.
        let reach = Replay::new(&state, &mut store)?.deep().expect("deep cache").reach();
        let prompt = &b"the cat sat on the mat. a dog ran by; ".repeat(reach / 38 + 3)[..reach + 40];
        let text = [&[super::super::core_corpus::END][..], prompt].concat();
        let start = text.len() - 2;
        let first = Replay::new(&state, &mut store)?.observed_from(start, recent_window(&text[..start], 64).len()).max(1);
        assert!(first > 1, "{source}: the cache starts mid-text (first {first}, start {start})");
        let span = (first, text.len() - gap, 48);
        let (generated, logits, mut cache) = continue_text((&state, &mut store), &text, span, None)?;
        let (forced, forced_logits, forced_cache) = continue_text((&state, &mut store), &text, span, Some(&generated))?;
        assert_eq!(forced, generated);
        for (at, (a, b)) in logits.iter().zip(&forced_logits).enumerate() {
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "{source} gap {gap}: logits at {at}");
        }
        // Only the newest byte is late; filling it makes the caches equal field for field.
        assert!(cache.is_unfilled());
        cache.fill(cache.newest.expect("newest") + 1, *generated.last().expect("generated"), SEED);
        assert_eq!(cache, forced_cache, "{source} gap {gap}");
        if gap == 0 {
            let decode = super::super::connected_decode::Options { generated_feedback: false, trace_bytes: 1, ..Default::default() };
            let started = std::time::Instant::now();
            let timeout = std::time::Duration::from_secs(120);
            let prompt = std::str::from_utf8(prompt)?;
            let public = super::super::connected_eval::generate_frozen_with_options(&state, &mut store, &[], prompt, 64, 48, started, timeout, decode)?;
            let raw: Vec<u8> = serde_json::from_value(public["raw_bytes"].clone())?;
            assert_eq!(raw[..], generated[..raw.len()], "{source}: the public generate path agrees");
        }
    }
    Ok(())
}
