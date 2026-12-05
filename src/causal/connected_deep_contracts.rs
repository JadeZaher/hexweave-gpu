//! Deep rows: exact adjoints, rope alignment, identical rows across training, evaluation and
//! completion, exact resume and admission. Off-equivalence (`deep_rows: 0`) is the unchanged
//! bitwise identity test in `connected_tile_wave_contracts`.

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
use super::super::tuning::{self, Knobs};
use super::*;
use crate::causal::geometry::Topology;
use crate::causal::geometry::TILES;
use serde_json::{json, Value};
use std::path::Path;

const ROWS: u64 = 4;

/// Connected knobs with rope; `fp32` is the FP32 view training uses (tile-level tests run the
/// ternary tiles directly).
pub(super) fn knobs_with(fp32: bool) -> tuning::Scoped {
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
pub(super) fn options(changes: Value) -> Result<Options> {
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
    let mut state = State::new(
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
        2,
        options.precision,
    )?;
    store.set_paging(2, 0)?;
    train(&mut state, &mut store, corpus, waves)?;
    Ok((state, store))
}

pub(super) fn train(
    state: &mut State,
    store: &mut Store,
    corpus: &Corpus,
    waves: usize,
) -> Result<()> {
    let order = (state.options, WaveOrder::Tile);
    (0..waves).try_for_each(|_| unit_in(state, store, corpus, order, 0.003, false).map(drop))
}

pub(super) fn text_corpus(root: &Path) -> Result<Corpus> {
    let text = b"the cat sat on the mat. a dog ran by; ".repeat(14);
    corpus(&root.join("corpus"), &text[..512])
}

fn tiles(store: &mut Store) -> Result<Vec<TileMeta>> {
    store.flush()?;
    Ok(store.slots.iter().map(|slot| slot.meta.clone()).collect())
}

#[test]
fn a_closed_gate_wave_equals_deep_rows_off_bitwise() -> Result<()> {
    let _guard = knobs();
    let out = fresh("deep-rows-off")?;
    let corpus = text_corpus(&out)?;
    // One wave: every gate is 0 for its whole forward (gates step after their tile's backward).
    let mut runs = Vec::new();
    for rows in [0, ROWS] {
        let options = options(json!({"deep_rows": rows}))?;
        let mut state = State::new(
            Geometry::fixture(),
            Topology::built(),
            7,
            corpus.cursor(0)?,
            &options,
        )?;
        let root = out.join(format!("r{rows}"));
        let mut store = Store::new_precision(
            &root.join("tiles"),
            Geometry::fixture(),
            Topology::built(),
            7,
            2,
            options.precision,
        )?;
        store.set_paging(2, 0)?;
        let order = (options, WaveOrder::Tile);
        let loss = unit_in(&mut state, &mut store, &corpus, order, 0.003, false)?;
        let mut matrices = Vec::new();
        for id in 0..TILES {
            store.read(id, |tile| {
                let packed = tile.packed().map(<[u8]>::to_vec);
                matrices.push((tile.version, packed));
                Ok(())
            })?;
        }
        runs.push((
            loss.to_bits(),
            matrices,
            state.payloads()?["shared.bin"].clone(),
        ));
    }
    assert!(runs[0] == runs[1]);
    Ok(())
}

#[test]
fn evaluation_warms_the_deep_cache_before_the_first_scored_byte() -> Result<()> {
    let _guard = knobs();
    let out = fresh("deep-rows-warm")?;
    let corpus = text_corpus(&out)?;
    let (state, mut store) = arm(&out, &corpus, 1)?;
    let text = b"a dog ran by the mat; the cat sat. a dog".to_vec();
    let first = 12;
    let mut replay = Replay::new(&state, &mut store)?;
    // As `connected_eval_probe::observed_from`: two observed positions before the first.
    let length = window_before(&text, first - 2, corpus.window).len();
    let start = replay.observed_from(first - 2, length);
    assert_eq!(start, first - ROWS as usize);
    for t in start..first {
        replay.score_at(
            &window_before(&text, t, corpus.window),
            text[t],
            t as u64,
            0,
        )?;
    }
    let cache = replay.deep().expect("replay deep cache");
    assert_eq!(
        (cache.len(), cache.newest),
        (ROWS as usize, Some(first as u64 - 1))
    );
    Ok(())
}

/// Each position's deep-row keys, newest first, when `keys` are scored in `chunks`.
fn resolved(chunk: usize, keys: std::ops::Range<u64>, start: u64) -> Result<Vec<Vec<u64>>> {
    let mut cache = Cache::new(ROWS as usize, crate::causal::geometry::TILES);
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
        batch.push(&mut cache, &outputs)?;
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
    assert_eq!(magic(&mut first_store, 1)?, b"HWCONN05".to_vec());
    checkpoint::save(&run, &mut first_store, "identity", 8, &first.payloads()?)?;
    drop((first, first_store));
    let mut refusing =
        checkpoint::resume(&run, Geometry::fixture(), Topology::built(), "identity", 2)?.unwrap();
    refusing.store.refuse_deep = true;
    assert!(refusing.store.read(path()[1].tile, |_| Ok(())).is_err());
    drop(refusing);
    let loaded =
        checkpoint::resume(&run, Geometry::fixture(), Topology::built(), "identity", 2)?.unwrap();
    let mut resumed = State::restore(&loaded.payloads, Geometry::fixture(), Topology::built(), 7)?;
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
        // Far rows: the cache (reach 471 at R = 48), not the window, bounds R; credit stays exact.
        (json!({"deep_rows":32,"deep_far":true}), true),
        (json!({"deep_rows":48,"deep_far":true,"deep_rows_credit":false}), true),
        (json!({"deep_rows":48,"deep_far":true,"window_curriculum":true}), true),
        (json!({"deep_rows":49,"deep_far":true}), false),
        (json!({"deep_rows":0,"deep_far":true}), false),
        // Final-state rows: far, detached, waves of at most 34, R up to the window's 83 spans.
        (json!({"deep_rows":83,"deep_far":true,"deep_source":"final","deep_rows_credit":false}), true),
        (json!({"deep_rows":84,"deep_far":true,"deep_source":"final","deep_rows_credit":false}), false),
        (json!({"deep_far":true,"deep_source":"final"}), false),
        (json!({"deep_source":"final","deep_rows_credit":false}), false),
        (json!({"deep_far":true,"deep_source":"final","deep_rows_credit":false,"anchor_batch":35}), false),
        (json!({"deep_rows":0,"deep_source":"final"}), false),
        // Oracle rows (diagnostic): as final, plus a 1..=16 context and no credit.
        (json!({"deep_far":true,"deep_source":"oracle","deep_rows_credit":false}), true),
        (json!({"deep_far":true,"deep_source":"oracle","deep_rows_credit":false,"deep_oracle_bytes":16}), true),
        (json!({"deep_far":true,"deep_source":"oracle","deep_rows_credit":false,"deep_oracle_bytes":17}), false),
        (json!({"deep_far":true,"deep_source":"oracle","deep_rows_credit":false,"deep_oracle_bytes":0}), false),
        (json!({"deep_far":true,"deep_source":"oracle"}), false),
        (json!({"deep_far":true,"deep_source":"final","deep_rows_credit":false,"deep_oracle_bytes":5}), false),
        (json!({"deep_source":"oracle","deep_rows_credit":false}), false),
        // Final state plus the followed byte's embedding: as final.
        (json!({"deep_far":true,"deep_source":"final_next","deep_rows_credit":false}), true),
        (json!({"deep_far":true,"deep_source":"final_next"}), false),
        (json!({"deep_far":true,"deep_source":"final_next","deep_rows_credit":false,"anchor_batch":35}), false),
        (json!({"deep_far":true,"deep_source":"final_next","deep_rows_credit":false,"deep_oracle_bytes":4}), false),
        (json!({"deep_far":true,"wave_order":"position"}), false),
        (json!({"deep_far":true,"log_spans":false}), false),
        (json!({"deep_rows":0,"deep_rows_credit":false}), false),
        (json!({"wave_order":"position"}), false),
        (json!({"log_spans":false}), false),
        (json!({"rope":false}), false),
        (json!({"context_rows":true}), false),
        (
            json!({"restart":{"floor":0.1,"threshold":0.5,"replay":4}}),
            false,
        ),
    ] {
        let shown = changes.to_string();
        let valid = options(changes).and_then(|options| options.validate());
        assert_eq!(valid.is_ok(), admitted, "{shown}");
    }
    // Far is its own run identity (absent when off), and a refusal says what to change.
    let far = serde_json::to_value(options(json!({"deep_far":true}))?)?;
    assert_eq!((far["deep_far"].as_bool(), off.get("deep_far")), (Some(true), None));
    let refusal = options(json!({"deep_rows":49,"deep_far":true}))?.validate().unwrap_err();
    assert!(refusal.to_string().contains("1..=48 with deep_far"), "{refusal}");
    assert!(options(json!({"deep_rows":0,"deep_far":true}))?.validate().is_err());
    let refusal = options(json!({"deep_far":true,"deep_source":"final"}))?.validate().unwrap_err();
    assert!(refusal.to_string().contains("deep_rows_credit false"), "{refusal}");
    assert_eq!(off.get("deep_source"), None);
    let near_cache = serde_json::to_value(Cache::new(4, TILES))?;
    assert_eq!(near_cache.get("far"), None);
    // The activation estimate counts the deep rows, their probabilities and the cache.
    let geometry = Geometry::candidate();
    let without = estimate_bytes(
        &options(json!({"deep_rows":0}))?,
        geometry,
        Topology::built(),
        1023,
    );
    let near = estimate_bytes(&options(json!({"deep_rows":32}))?, geometry, Topology::built(), 1023);
    assert!(near > without);
    // Far retains 183 positions per path depth instead of 32: the estimate counts it.
    let far = options(json!({"deep_rows":32,"deep_far":true}))?;
    assert!(estimate_bytes(&far, geometry, Topology::built(), 1023) > near);
    Ok(())
}
