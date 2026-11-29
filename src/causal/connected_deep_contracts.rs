//! Deep rows: exact adjoints, rope alignment, identical rows across training, evaluation and
//! completion, exact resume and admission. Off-equivalence (`deep_rows: 0`) is the unchanged
//! bitwise identity test in `connected_tile_wave_contracts`.

use super::super::attention::{distance, forward_rows};
use super::super::connected_bias_contracts::corpus;
use super::super::connected_checkpoint as checkpoint;
use super::super::connected_eval::replay::Replay;
use super::super::connected_state::State;
use super::super::connected_storage_contracts::fresh;
use super::super::connected_store::{Store, TileMeta};
use super::super::connected_sweep::path;
use super::super::connected_tile_wave::{estimate_bytes, WaveOrder};
use super::super::connected_wave::unit_in;
use super::super::core_corpus::{window_before, Corpus};
use super::super::geometry::Geometry;
use super::super::store_api::TileStore;
use super::super::tile::Tile;
use super::super::tuning::{self, Knobs};
use super::*;
use serde_json::{json, Value};
use std::path::Path;

const ROWS: u64 = 4;

/// Connected knobs with rope; `fp32` is the FP32 view training uses (tile-level tests run the
/// ternary tiles directly).
fn knobs_with(fp32: bool) -> tuning::Scoped {
    tuning::scoped(Knobs {
        connected: true,
        connected_fp32: fp32,
        rope: true,
        ..Knobs::core(0.003, 7)
    })
}

fn knobs() -> tuning::Scoped {
    knobs_with(true)
}

/// FP32 tile-order sweep waves of 8 with R = 4 deep rows over log-span rope windows.
fn options(changes: Value) -> Result<Options> {
    let mut base = json!({"precision":"fp32","lanes":2,"workers":2,
        "credit_mode":"anchor_exact","route_training":"sweep","wave_order":"tile",
        "anchor_batch":8,"memory_lag":8,"history":false,"prefix_conv":true,"rope":true,"log_spans":true,
        "deep_rows":ROWS});
    for (key, value) in changes.as_object().into_iter().flatten() {
        base[key] = value.clone();
    }
    Ok(serde_json::from_value(base)?)
}

/// A fresh deep-row state and capped store trained for `waves` tile-order waves.
fn arm(root: &Path, corpus: &Corpus, waves: usize) -> Result<(State, Store)> {
    let options = options(json!({}))?;
    let mut state = State::new(Geometry::fixture(), 7, corpus.cursor(0)?, &options)?;
    let mut store = Store::new_precision(
        &root.join("tiles"),
        Geometry::fixture(),
        7,
        2,
        options.precision,
    )?;
    store.set_paging(2, 0)?;
    train(&mut state, &mut store, corpus, waves)?;
    Ok((state, store))
}

fn train(state: &mut State, store: &mut Store, corpus: &Corpus, waves: usize) -> Result<()> {
    let order = (state.options, WaveOrder::Tile);
    (0..waves).try_for_each(|_| unit_in(state, store, corpus, order, 0.003, false).map(drop))
}

fn text_corpus(root: &Path) -> Result<Corpus> {
    let text = b"the cat sat on the mat. a dog ran by; ".repeat(14);
    corpus(&root.join("corpus"), &text[..512])
}

fn tiles(store: &mut Store) -> Result<Vec<TileMeta>> {
    store.flush()?;
    Ok(store.slots.iter().map(|slot| slot.meta.clone()).collect())
}

/// A deterministic vector in [-1, 1).
fn vector(seed: u64, width: usize) -> Vec<f32> {
    (0..width as u64)
        .map(|i| ((seed * 31 + i * 17) % 13) as f32 / 6.5 - 1.0)
        .collect()
}

fn close(analytic: f64, numeric: f64, what: &str) {
    let tolerance = 2e-3 + 2e-2 * numeric.abs().max(analytic.abs());
    assert!(
        (analytic - numeric).abs() <= tolerance,
        "{what}: {analytic} vs {numeric}"
    );
}

#[test]
fn deep_row_adjoints_match_finite_differences_and_detach_without_credit() -> Result<()> {
    let _guard = knobs_with(false);
    let width = Geometry::fixture().width;
    let tile = Tile::new(Geometry::fixture(), 1, 7)?;
    let memory: Vec<f32> = (1..4).flat_map(|seed| vector(seed, width)).collect();
    let (input, history, upstream) = (vector(9, width), vec![0.0; width], vector(11, width));
    let outputs = [vector(5, width), vector(6, width)];
    let mut gate = Gate::new(width);
    gate.gate = 0.5;
    gate.kind = vector(7, width).iter().map(|v| 0.1 * v).collect();
    // Position 1 at depth 1 reads position 0's depth-0 output (a same-wave source).
    let cache = Cache::new(2);
    let batch = Batch::new(&cache, vec![0, 1], vec![false, false])?;
    assert_eq!(batch.sources[1], vec![Source::Batch(0)]);
    let loss = |earlier: &[f32], gate: &Gate| -> Result<f64> {
        let rows = batch.rows(&cache, &[earlier, &outputs[1]], (1, 1), gate);
        let output = tile.forward_deep(&input, &memory, rows, &history)?.0.output;
        Ok(output
            .iter()
            .zip(&upstream)
            .map(|(o, u)| f64::from(o * u))
            .sum())
    };
    let previous = [&outputs[0][..], &outputs[1][..]];
    let rows = batch.rows(&cache, &previous, (1, 1), &gate);
    let (_, frame) = tile.forward_deep(&input, &memory, rows.clone(), &history)?;
    let eps = 1e-3f32;
    for credit_on in [true, false] {
        let mut sink = vec![0.0; rows.len()];
        tile.backward_deep(&frame, &memory, &history, &upstream, None, &mut sink, None)?;
        let mut credit = Credit::new(width);
        credit.add(&batch, &cache, &previous, (1, 1), &gate, &sink, credit_on);
        let gradient = credit.gradient[0];
        let mut adjoints = vec![vec![0.0f32; width]; 2];
        credit.settle(&mut adjoints, |a| a)?;
        if !credit_on {
            // Detached: exactly nothing reaches the earlier position; the gate still trains.
            assert!(adjoints.iter().flatten().all(|a| *a == 0.0));
            assert!(gradient != 0.0);
            continue;
        }
        let shifted = |delta: f32| Gate {
            gate: gate.gate + delta,
            ..gate.clone()
        };
        let numeric = (loss(&outputs[0], &shifted(eps))? - loss(&outputs[0], &shifted(-eps))?)
            / f64::from(2.0 * eps);
        close(gradient, numeric, "dL/dgate");
        for c in 0..width {
            let moved = |delta: f32| {
                let mut earlier = outputs[0].clone();
                earlier[c] += delta;
                loss(&earlier, &gate)
            };
            let numeric = (moved(eps)? - moved(-eps)?) / f64::from(2.0 * eps);
            close(f64::from(adjoints[0][c]), numeric, "dL/d earlier output");
        }
        assert!(adjoints[1].iter().all(|a| *a == 0.0));
    }
    Ok(())
}

#[test]
fn deep_rows_keep_window_logits_and_take_their_byte_rope_distance() -> Result<()> {
    let _guard = knobs_with(false);
    let (width, heads) = (Geometry::fixture().width, Geometry::fixture().heads);
    let tile = Tile::new(Geometry::fixture(), 2, 7)?;
    let shallow = 5;
    let memory: Vec<f32> = (1..=shallow as u64)
        .flat_map(|seed| vector(seed, width))
        .collect();
    let input = vector(9, width);
    let plain = forward_rows(&tile, &input, &memory, Vec::new())?.probabilities;
    // Gate 0: zero deep rows. Every window row's logit (log-probability ratio) is unchanged.
    let zero = forward_rows(&tile, &input, &memory, vec![0.0; 2 * width])?.probabilities;
    for head in 0..heads {
        let (p, z) = (&plain[head * shallow..], &zero[head * (shallow + 2)..]);
        for row in 1..shallow {
            let (before, after) = ((p[row] / p[0]).ln(), (z[row] / z[0]).ln());
            assert!((before - after).abs() < 1e-5, "head {head} row {row}");
        }
    }
    // Deep row j (position t-j) copies window row t-j: same row and distance, same score.
    let deep: Vec<f32> = (1..=2)
        .flat_map(|j| memory[(shallow - 1 - j) * width..(shallow - j) * width].to_vec())
        .collect();
    let mixed = forward_rows(&tile, &input, &memory, deep)?.probabilities;
    for head in 0..heads {
        let p = &mixed[head * (shallow + 2)..(head + 1) * (shallow + 2)];
        for j in 1..=2 {
            assert_eq!(distance(shallow, shallow - 1 - j), j);
            assert_eq!(distance(shallow, shallow + j - 1), j);
            assert_eq!(
                p[shallow + j - 1],
                p[shallow - 1 - j],
                "head {head} deep row {j}"
            );
        }
    }
    Ok(())
}

/// Each position's deep-row keys, newest first, when `keys` are scored in `chunks`.
fn resolved(chunk: usize, keys: std::ops::Range<u64>, start: u64) -> Result<Vec<Vec<u64>>> {
    let mut cache = Cache::new(ROWS as usize);
    let mut seen = Vec::new();
    let keys: Vec<u64> = keys.collect();
    for part in keys.chunks(chunk) {
        let starts = part.iter().map(|key| *key == start).collect();
        let batch = Batch::new(&cache, part.to_vec(), starts)?;
        for sources in &batch.sources {
            let key = |source: &Source| match source {
                Source::Batch(position) => part[*position],
                Source::Cached(back) => part[0] - 1 - *back as u64,
            };
            seen.push(sources.iter().map(key).collect());
        }
        let rows: Vec<Vec<f32>> = part.iter().map(|key| vec![*key as f32; 2]).collect();
        let outputs: Vec<Vec<&[f32]>> = rows.iter().map(|row| vec![&row[..]; TILES - 1]).collect();
        batch.push(&mut cache, &outputs);
    }
    Ok(seen)
}

#[test]
fn training_evaluation_and_completion_see_the_same_deep_rows() -> Result<()> {
    // Waves of 8 (training), batches of 5 (evaluation), single positions (completion); the
    // stream starts at key 2, so nothing before it is ever a row.
    let waves = resolved(8, 2..30, 2)?;
    assert_eq!(resolved(5, 2..30, 2)?, waves);
    assert_eq!(resolved(1, 2..30, 2)?, waves);
    for (offset, keys) in waves.iter().enumerate() {
        let t = offset as u64 + 2;
        let expected: Vec<u64> = (1..=ROWS.min(offset as u64)).map(|j| t - j).collect();
        assert_eq!(keys, &expected, "position {t}");
    }
    // End to end: a trained deep checkpoint scores identically in batches and one at a time.
    let _guard = knobs();
    let out = fresh("deep-rows-eval")?;
    let corpus = text_corpus(&out)?;
    let (state, mut store) = arm(&out, &corpus, 2)?;
    let cache = state.deep.as_ref().expect("deep cache");
    assert_eq!((cache.len(), cache.newest), (ROWS as usize, Some(15)));
    let text = b"a dog ran by the mat; the cat sat. a dog".to_vec();
    let items: Vec<(Vec<u8>, u8, u64)> = (1..17)
        .map(|t| (window_before(&text, t, corpus.window), text[t], t as u64))
        .collect();
    let mut single = Replay::new(&state, &mut store)?;
    let one = items
        .iter()
        .map(|(bytes, target, key)| single.score_at(bytes, *target, *key, 0))
        .collect::<Result<Vec<_>>>()?;
    drop(single);
    let mut batched = Replay::new(&state, &mut store)?;
    let mut many = Vec::new();
    for chunk in items.chunks(8) {
        many.extend(batched.score_batch(chunk)?);
    }
    assert_eq!(many, one);
    Ok(())
}

#[test]
fn deep_rows_resume_bitwise_at_a_wave_end_with_gates_in_the_tile_bundle() -> Result<()> {
    let _guard = knobs();
    let out = fresh("deep-rows-resume")?;
    let corpus = text_corpus(&out)?;
    let (straight, mut straight_store) = arm(&out.join("straight"), &corpus, 2)?;
    let run = out.join("run");
    let (first, mut first_store) = arm(&run, &corpus, 1)?;
    // Depth 0 reads no deep rows and keeps its format; deeper tiles carry a gate.
    let magic = |store: &mut Store, depth: usize| -> Result<Vec<u8>> {
        Ok(std::fs::read(&store.slots[path()[depth].tile].path)?[..8].to_vec())
    };
    first_store.flush()?;
    assert_eq!(magic(&mut first_store, 0)?, b"HWCONN02".to_vec());
    assert_eq!(magic(&mut first_store, 1)?, b"HWCONN04".to_vec());
    checkpoint::save(&run, &mut first_store, "identity", 8, &first.payloads()?)?;
    drop((first, first_store));
    let mut refusing = checkpoint::resume(&run, Geometry::fixture(), "identity", 2)?.unwrap();
    refusing.store.refuse_deep = true;
    assert!(refusing.store.read(path()[1].tile, |_| Ok(())).is_err());
    drop(refusing);
    let loaded = checkpoint::resume(&run, Geometry::fixture(), "identity", 2)?.unwrap();
    let mut resumed = State::restore(&loaded.payloads, Geometry::fixture(), 7)?;
    let mut store = loaded.store;
    store.set_paging(2, 0)?;
    train(&mut resumed, &mut store, &corpus, 1)?;
    assert_eq!(resumed.payloads()?, straight.payloads()?);
    assert_eq!(tiles(&mut store)?, tiles(&mut straight_store)?);
    Ok(())
}

#[test]
fn deep_rows_admission() -> Result<()> {
    // Off is the default and leaves the serialized identity untouched.
    let off = serde_json::to_value(options(json!({"deep_rows":0}))?)?;
    assert!(off.get("deep_rows").is_none() && off.get("deep_rows_credit").is_none());
    // (changed keys, admitted)
    for (changes, admitted) in [
        (json!({}), true),
        (json!({"deep_rows":32,"deep_rows_credit":false}), true),
        (json!({"memory_kind":"trace","history":true}), true),
        (json!({"deep_rows":33}), false),
        (json!({"deep_rows":0,"deep_rows_credit":false}), false),
        (json!({"wave_order":"position"}), false),
        (json!({"log_spans":false}), false),
        (json!({"rope":false}), false),
        (json!({"context_rows":true}), false),
    ] {
        let shown = changes.to_string();
        let valid = options(changes).and_then(|options| options.validate());
        assert_eq!(valid.is_ok(), admitted, "{shown}");
    }
    // The activation estimate counts the deep rows, their probabilities and the cache.
    let geometry = Geometry::candidate();
    let without = estimate_bytes(&options(json!({"deep_rows":0}))?, geometry, 1023);
    assert!(estimate_bytes(&options(json!({"deep_rows":32}))?, geometry, 1023) > without);
    Ok(())
}
