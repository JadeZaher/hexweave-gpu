//! Tile-order waves: bitwise equality with position order, the residency cap, admission
//! refusals and exact resume at a wave end.

use super::super::connected_bias_contracts::corpus;
use super::super::connected_checkpoint as checkpoint;
use super::super::connected_storage_contracts::fresh;
use super::super::connected_wave::unit_in;
use super::super::core_config::Config;
use super::super::core_corpus::Corpus;
use super::super::geometry::{Geometry, Topology};
use super::super::tuning::{self, Knobs};
use super::*;
use crate::causal::geometry::TILES;
use serde_json::{json, Value};
use std::path::Path;

/// FP32 sweep waves of 8 in tile order with K = 8 (shared steps deferred in either order),
/// memory history off, conv rows with log spans, and a Lambert restart block.
fn options() -> Result<Options> {
    options_for(true, 0)
}

/// `options` with the batched-visit path on or off and `deep_rows` rows.
fn options_for(batch_visits: bool, deep_rows: u32) -> Result<Options> {
    Ok(serde_json::from_value(json!({
        "batch_visits":batch_visits,"deep_rows":deep_rows,
        "precision":"fp32","lanes":2,"workers":2,"credit_mode":"anchor_exact",
        "route_training":"sweep","wave_order":"tile","anchor_batch":8,"tail_queries":8,
        "memory_lag":8,"history":false,"prefix_conv":true,"rope":true,"log_spans":true,
        "restart":{"floor":0.1,"threshold":0.5,"signal":"tile","law":"lambert"},
    }))?)
}

fn knobs() -> tuning::Scoped {
    tuning::scoped(Knobs {
        connected: true,
        connected_fp32: true,
        ..Knobs::core(0.003, 7)
    })
}

/// A fresh state and capped store (resident = workers = 2) over `corpus`.
fn arm(root: &Path, corpus: &Corpus) -> Result<(State, Store)> {
    arm_shape(root, corpus, Geometry::fixture())
}

/// `arm` at an explicit tile shape.
fn arm_shape(root: &Path, corpus: &Corpus, geometry: Geometry) -> Result<(State, Store)> {
    arm_with(root, corpus, geometry, options()?)
}

/// `arm_shape` under explicit options.
fn arm_with(
    root: &Path,
    corpus: &Corpus,
    geometry: Geometry,
    options: Options,
) -> Result<(State, Store)> {
    arm_at(root, corpus, (geometry, Topology::built()), options)
}

/// `arm_with` at an explicit tile count.
fn arm_at(
    root: &Path,
    corpus: &Corpus,
    (geometry, topology): (Geometry, &'static Topology),
    options: Options,
) -> Result<(State, Store)> {
    let state = State::new(geometry, topology, 7, corpus.cursor(0)?, &options)?;
    let mut store = Store::new_precision(
        &root.join("tiles"),
        geometry,
        topology,
        7,
        options.workers,
        options.precision,
    )?;
    store.set_paging(options.resident(), 0)?;
    Ok((state, store))
}

/// Runs `waves` waves in `order`; returns each wave's mean loss.
fn train(
    state: &mut State,
    store: &mut Store,
    corpus: &Corpus,
    order: WaveOrder,
    waves: usize,
) -> Result<Vec<f32>> {
    let options = state.options;
    (0..waves)
        .map(|_| unit_in(state, store, corpus, (options, order), 0.003, false))
        .collect()
}

/// Durable tile metadata (content hash, version, optimizer steps, revision) after a flush.
fn tiles(store: &mut Store) -> Result<Vec<super::super::connected_store::TileMeta>> {
    store.flush()?;
    Ok(store.slots.iter().map(|slot| slot.meta.clone()).collect())
}

fn text_corpus(root: &Path) -> Result<Corpus> {
    let text: Vec<u8> = b"the cat sat on the mat. a dog ran by; "
        .iter()
        .cycle()
        .take(512)
        .copied()
        .collect();
    corpus(&root.join("corpus"), &text)
}

#[test]
fn tile_order_equals_position_order_bitwise_within_the_residency_cap() -> Result<()> {
    let _guard = knobs();
    let out = fresh("tile-wave-identity")?;
    let corpus = text_corpus(&out)?;
    let (mut tile, mut tile_store) = arm(&out.join("tile"), &corpus)?;
    let (mut position, mut position_store) = arm(&out.join("position"), &corpus)?;
    let tile_losses = train(&mut tile, &mut tile_store, &corpus, WaveOrder::Tile, 2)?;
    let position_losses = train(
        &mut position,
        &mut position_store,
        &corpus,
        WaveOrder::Position,
        2,
    )?;
    // Mean losses, then every tile's bytes/revision and the whole training state (shared
    // weights, counters, memory records, predictor, restart signals, cursor).
    assert_eq!(tile_losses, position_losses);
    assert_eq!(tiles(&mut tile_store)?, tiles(&mut position_store)?);
    assert_eq!(tile.payloads()?, position.payloads()?);
    assert_eq!(tile.counters.waves.tiles_stepped, 2 * TILES as u64);
    assert!(tile_store.stats().peak_resident <= tile.options.workers);
    // Every position held its window and all frames at once; the measure saw them.
    assert!(peak_activation() > 0);
    Ok(())
}

#[test]
fn tile_order_waves_resume_exactly_at_a_wave_end() -> Result<()> {
    let _guard = knobs();
    let out = fresh("tile-wave-resume")?;
    let corpus = text_corpus(&out)?;
    let (mut straight, mut straight_store) = arm(&out.join("straight"), &corpus)?;
    train(
        &mut straight,
        &mut straight_store,
        &corpus,
        WaveOrder::Tile,
        2,
    )?;
    let run = out.join("run");
    let (mut first, mut first_store) = arm(&run, &corpus)?;
    train(&mut first, &mut first_store, &corpus, WaveOrder::Tile, 1)?;
    checkpoint::save(&run, &mut first_store, "identity", 8, &first.payloads()?)?;
    drop((first, first_store));
    let topology = Topology::built();
    let loaded = checkpoint::resume(&run, Geometry::fixture(), topology, "identity", 2)?.unwrap();
    let mut resumed = State::restore(&loaded.payloads, Geometry::fixture(), topology, 7)?;
    let mut store = loaded.store;
    store.set_paging(2, 0)?;
    train(&mut resumed, &mut store, &corpus, WaveOrder::Tile, 1)?;
    assert_eq!(resumed.payloads()?, straight.payloads()?);
    assert_eq!(tiles(&mut store)?, tiles(&mut straight_store)?);
    Ok(())
}

#[test]
fn tile_order_admission() -> Result<()> {
    let base = json!({"schema":1,"out":"work/core-runs/connected-tile-wave-test",
        "data":{"kind":"corpus","root":"work/corpora/test","manifest_sha256":"test","window":32},
        "seed":7,"rate":0.003,"anchors":512,"wall_seconds":60,"checkpoint_every":512,
        "eval_every":512,"eval_cases":1,"resume":false,"tiles":TILES,
        "connected":{"credit_mode":"anchor_exact","route_training":"sweep","wave_order":"tile",
            "workers":2,"anchor_batch":8,"memory_lag":8}});
    let config = |connected: Value, window: u64| -> Result<Config> {
        let mut changed = base.clone();
        for (key, value) in connected.as_object().into_iter().flatten() {
            changed["connected"][key] = value.clone();
        }
        changed["data"]["window"] = json!(window);
        Ok(serde_json::from_value(changed)?)
    };
    // (connected keys, corpus window, admitted)
    for (connected, window, admitted) in [
        (json!({}), 32, true),
        (json!({"tail_queries":8}), 32, true),
        (json!({"anchor_batch":256,"memory_lag":256}), 32, true),
        (json!({"anchor_batch":32,"memory_lag":32}), 1023, true),
        (json!({"route_training":"greedy"}), 32, false),
        (json!({"memory_lag":4}), 32, false),
        (json!({"resident_tiles":3}), 32, false),
        (json!({"anchor_batch":512,"memory_lag":512}), 1023, false),
        (
            json!({"wave_order":"position","anchor_batch":256}),
            32,
            false,
        ),
        (json!({"wave_order":"position","memory_lag":65}), 32, false),
        (json!({"wave_passes":7}), 32, true),
        (json!({"wave_passes":8}), 32, false),
        (json!({"wave_passes":8,"anchor_batch":16,"memory_lag":16}), 32, true),
        (json!({"wave_passes":2,"memory_kind":"trace"}), 32, false),
        (json!({"wave_passes":2,"memory_lag":2}), 32, false),
        (json!({"wave_passes":0}), 32, false),
        (json!({"wave_passes":9}), 32, false),
        (json!({"wave_order":"position"}), 32, true),
        (json!({"wave_order":"position","wave_passes":2}), 32, false),
    ] {
        let shown = format!("{connected} {window}");
        assert_eq!(
            config(connected, window)?.validate().is_ok(),
            admitted,
            "{shown}"
        );
    }
    Ok(())
}

#[test]
fn repeated_wave_passes_lower_the_wave_loss_and_default_identity_is_unchanged() -> Result<()> {
    // Absent `wave_passes` is one pass and never enters the serialized options identity.
    let default = serde_json::to_value(options()?)?;
    assert!(default.get("wave_passes").is_none());
    let mut explicit = default.clone();
    explicit["wave_passes"] = json!(1);
    assert_eq!(
        serde_json::to_value(serde_json::from_value::<Options>(explicit)?)?,
        default
    );
    let _guard = knobs();
    let out = fresh("tile-wave-passes")?;
    let corpus = text_corpus(&out)?;
    let mut repeated = options()?;
    repeated.wave_passes = 2;
    let (mut state, mut store) = arm_with(&out, &corpus, Geometry::fixture(), repeated)?;
    train(&mut state, &mut store, &corpus, WaveOrder::Tile, 1)?;
    // Pass 2 reads the tiles pass 1 stepped, on the same windows and targets.
    let (first, last) = last_wave();
    assert!(last < first, "last pass {last} not below first {first}");
    // Two passes step every tile twice; the saved state validates its K-times counters.
    assert_eq!(state.counters.local_updates, 2 * TILES as u64);
    state.validate()?;
    Ok(())
}

#[test]
fn tile_major_evaluation_equals_position_major_with_bounded_checkouts() -> Result<()> {
    use super::super::connected_eval::replay::Replay;
    use super::super::core_corpus::window_before;
    let _guard = knobs();
    let out = fresh("tile-wave-eval")?;
    let corpus = text_corpus(&out)?;
    let (mut state, mut store) = arm(&out.join("tiles"), &corpus)?;
    train(&mut state, &mut store, &corpus, WaveOrder::Tile, 1)?;
    let text = b"a dog ran by the mat; the cat sat. a dog".to_vec();
    let items: Vec<(Vec<u8>, u8, u64)> = (1..17)
        .map(|t| (window_before(&text, t, corpus.window), text[t], t as u64))
        .collect();
    let mut single = Replay::new(&state, &mut store)?;
    let expected = items
        .iter()
        .map(|(bytes, target, key)| single.score_at(bytes, *target, *key, 0))
        .collect::<Result<Vec<_>>>()?;
    drop(single);
    let checkouts = |store: &Store| {
        let stats = store.stats();
        stats.cache_hits + stats.cache_misses
    };
    let mut batched = Replay::new(&state, &mut store)?;
    let mut losses = Vec::new();
    for chunk in items.chunks(8) {
        let before = checkouts(batched.store());
        losses.extend(batched.score_batch(chunk)?);
        // One forward and one observe read per path tile, whatever the batch size.
        assert_eq!(checkouts(batched.store()) - before, 2 * TILES as u64);
    }
    assert_eq!(losses, expected);
    Ok(())
}

#[test]
fn candidate_tile_wave_flushes_each_tile_queue_once() -> Result<()> {
    // Runs only where a CUDA device initializes; elsewhere it returns early (no GPU, no queue).
    super::super::gpu_live::reset_session(false);
    let flushes = || super::super::gpu_live::stats()["wave_gpu_flushes"].as_u64();
    let Some(before) = flushes() else {
        eprintln!("skipped: no CUDA device");
        return Ok(());
    };
    let _guard = knobs();
    let out = fresh("tile-wave-gpu")?;
    let corpus = text_corpus(&out)?;
    let options: Options = serde_json::from_value(json!({
        "precision":"fp32","lanes":2,"workers":2,"credit_mode":"anchor_exact",
        "route_training":"sweep","wave_order":"tile","anchor_batch":4,"memory_lag":4,
        "history":false,
    }))?;
    let geometry = Geometry::candidate();
    let topology = Topology::built();
    let mut state = State::new(geometry, topology, 7, corpus.cursor(0)?, &options)?;
    let mut store = Store::new_precision(
        &out.join("tiles"),
        geometry,
        topology,
        7,
        2,
        options.precision,
    )?;
    store.set_paging(options.resident(), 0)?;
    // `flush_wave_tile` also refuses a queue whose job count differs from the tile's N visits.
    train(&mut state, &mut store, &corpus, WaveOrder::Tile, 1)?;
    assert_eq!(flushes(), Some(before + TILES as u64));
    Ok(())
}

/// `text_corpus` with held-out text of two stories (a boundary a full window deep), as
/// evaluation and generation need.
fn story_corpus(root: &Path) -> Result<Corpus> {
    use super::super::storage_paths::digest;
    let story = b"the cat sat on the mat while a dog ran by. ".repeat(6);
    let heldout = [&story[..], &[0x03], &story[..]].concat();
    let train = b"the cat sat on the mat. a dog ran by; ".repeat(14);
    let entry = |bytes: &[u8]| json!({"bytes":bytes.len(),"sha256":digest(bytes)});
    let manifest = serde_json::to_vec(&json!({"schema":1,"kind":"byte-corpus",
        "files":{"train.txt":entry(&train),"heldout.txt":entry(&heldout)}}))?;
    let root = root.join("story-corpus");
    std::fs::create_dir_all(&root)?;
    std::fs::write(root.join("train.txt"), &train)?;
    std::fs::write(root.join("heldout.txt"), &heldout)?;
    std::fs::write(root.join("manifest.json"), &manifest)?;
    Corpus::open(&root, &digest(&manifest), 32)
}

/// Each phase of a flow on its own: the thread's peak is cleared, `run` executes, and the measured
/// held bytes must be nonzero and within the shape's estimate, the store within its resident cap.
fn phase(
    name: &str,
    (options, geometry, window): (&Options, Geometry, usize),
    store: &mut Store,
    run: impl FnOnce(&mut Store) -> Result<()>,
) -> Result<()> {
    reset_peak_activation();
    run(store)?;
    // The estimate at the store's own tile count.
    let estimate = estimate_bytes(options, geometry, store.topology, window);
    let held = peak_activation();
    let shape = (geometry.width, options.batch_visits, options.deep_rows);
    println!("{name} {shape:?}: held {held} estimate {estimate}");
    assert!(
        held > 0 && held <= estimate,
        "{name} {shape:?}: held {held} estimate {estimate}"
    );
    let (resident, cap) = (store.stats().peak_resident, options.workers);
    assert!(resident <= cap, "{name}: resident {resident} cap {cap}");
    Ok(())
}

/// Non-candidate shapes on the host path in one flow: train, checkpoint, resume (bitwise), score,
/// evaluate and generate, each phase inside the dials (CONNECTED.md §Geometry settings). Width 18
/// is off the 8-lane SIMD width and under the 32 coordinates the FFN slice signature reads.
#[test]
fn non_candidate_shapes_flow_through_every_phase_inside_the_dials() -> Result<()> {
    use super::super::connected_eval::{evaluate, replay::Replay};
    use super::super::connected_eval_config::Options as EvalOptions;
    use super::super::core_corpus::window_before;
    let _guard = knobs();
    // (batched visits, deep rows): both backward paths, and the deep-row cache path.
    for ((width, ffn, heads), (batch, deep)) in [(18, 54, 3), (32, 96, 4), (64, 192, 4)]
        .into_iter()
        .flat_map(|shape| [(true, 0), (false, 0), (true, 4)].map(|mode| (shape, mode)))
    {
        let geometry = Geometry {
            width,
            ffn,
            heads,
            context: 16,
        };
        geometry.validate()?;
        let out = fresh(&format!("tile-wave-shape-{width}-{batch}-{deep}"))?;
        let mut corpus = story_corpus(&out)?;
        corpus.window = geometry.context;
        let wave_options = options_for(batch, deep)?;
        let shape = (&wave_options, geometry, corpus.window);
        let (mut straight, mut straight_store) =
            arm_with(&out.join("straight"), &corpus, geometry, wave_options)?;
        phase("train", shape, &mut straight_store, |store| {
            train(&mut straight, store, &corpus, WaveOrder::Tile, 2).map(drop)
        })?;

        let run = out.join("run");
        let (mut first, mut first_store) = arm_with(&run, &corpus, geometry, wave_options)?;
        let workers = first.options.workers;
        phase("checkpoint", shape, &mut first_store, |store| {
            train(&mut first, store, &corpus, WaveOrder::Tile, 1)?;
            checkpoint::save(&run, store, "identity", 8, &first.payloads()?)?;
            Ok(())
        })?;
        drop((first, first_store));
        let topology = Topology::built();
        let loaded = checkpoint::resume(&run, geometry, topology, "identity", workers)?.unwrap();
        let mut resumed = State::restore(&loaded.payloads, geometry, topology, 7)?;
        // Paging and batching are not checkpointed state; the resuming options supply them.
        resumed.options = resumed.options.with_paging(&wave_options);
        let mut store = loaded.store;
        store.set_paging(workers, 0)?;
        phase("resume", shape, &mut store, |store| {
            train(&mut resumed, store, &corpus, WaveOrder::Tile, 1).map(drop)
        })?;
        assert_eq!(
            resumed.payloads()?,
            straight.payloads()?,
            "{width} {batch} {deep}"
        );
        assert_eq!(
            tiles(&mut store)?,
            tiles(&mut straight_store)?,
            "{width} {batch} {deep}"
        );

        let text = b"a dog ran by the mat; the cat sat. a dog".to_vec();
        let items: Vec<(Vec<u8>, u8, u64)> = (1..9)
            .map(|t| (window_before(&text, t, corpus.window), text[t], t as u64))
            .collect();
        phase("score", shape, &mut store, |store| {
            let mut replay = Replay::new(&resumed, store)?;
            for loss in replay.score_batch(&items)? {
                assert!(loss.is_finite() && loss > 0.0, "{width} {loss}");
            }
            Ok(())
        })?;
        phase("evaluate and generate", shape, &mut store, |store| {
            let report = evaluate(
                &resumed,
                store,
                &corpus,
                1,
                &out,
                1,
                EvalOptions::default(),
                false,
            )?;
            assert!(
                report["dev_bits_per_byte"]
                    .as_f64()
                    .is_some_and(f64::is_finite),
                "{width} {batch} {deep}"
            );
            assert_eq!(
                report["samples"].as_array().map(Vec::len),
                Some(1),
                "{width} {batch} {deep}"
            );
            Ok(())
        })?;
    }
    Ok(())
}

#[path = "connected_tile_count_contracts.rs"]
mod tile_count;
