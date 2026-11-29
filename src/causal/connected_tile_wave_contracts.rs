//! Tile-order waves: bitwise equality with position order, the residency cap, admission
//! refusals and exact resume at a wave end.

use super::super::connected_bias_contracts::corpus;
use super::super::connected_checkpoint as checkpoint;
use super::super::connected_storage_contracts::fresh;
use super::super::connected_wave::unit_in;
use super::super::core_config::Config;
use super::super::core_corpus::Corpus;
use super::super::geometry::Geometry;
use super::super::tuning::{self, Knobs};
use super::*;
use serde_json::{json, Value};
use std::path::Path;

/// FP32 sweep waves of 8 in tile order with K = 8 (shared steps deferred in either order),
/// memory history off, conv rows with log spans, and a Lambert restart block.
fn options() -> Result<Options> {
    Ok(serde_json::from_value(json!({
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
    let options = options()?;
    let state = State::new(geometry, 7, corpus.cursor(0)?, &options)?;
    let mut store = Store::new_precision(
        &root.join("tiles"),
        geometry,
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
    let loaded = checkpoint::resume(&run, Geometry::fixture(), "identity", 2)?.unwrap();
    let mut resumed = State::restore(&loaded.payloads, Geometry::fixture(), 7)?;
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
    let mut state = State::new(geometry, 7, corpus.cursor(0)?, &options)?;
    let mut store = Store::new_precision(&out.join("tiles"), geometry, 7, 2, options.precision)?;
    store.set_paging(options.resident(), 0)?;
    // `flush_wave_tile` also refuses a queue whose job count differs from the tile's N visits.
    train(&mut state, &mut store, &corpus, WaveOrder::Tile, 1)?;
    assert_eq!(flushes(), Some(before + TILES as u64));
    Ok(())
}

/// Non-candidate shapes on the host path: the dials hold (resident tiles, held activations),
/// evaluation scores, and a resume at a wave end is bitwise (CONNECTED.md §Geometry settings).
#[test]
fn non_candidate_shapes_hold_the_dials_evaluate_and_resume_bitwise() -> Result<()> {
    use super::super::connected_eval::replay::Replay;
    use super::super::core_corpus::window_before;
    let _guard = knobs();
    for (width, ffn, heads) in [(32, 96, 4), (64, 192, 4)] {
        let geometry = Geometry {
            width,
            ffn,
            heads,
            context: 16,
        };
        geometry.validate()?;
        let out = fresh(&format!("tile-wave-shape-{width}"))?;
        let mut corpus = text_corpus(&out)?;
        corpus.window = geometry.context;
        let (mut straight, mut straight_store) =
            arm_shape(&out.join("straight"), &corpus, geometry)?;
        train(
            &mut straight,
            &mut straight_store,
            &corpus,
            WaveOrder::Tile,
            2,
        )?;
        let workers = straight.options.workers;
        assert!(straight_store.stats().peak_resident <= workers, "{width}");
        let estimate = estimate_bytes(&straight.options, geometry, corpus.window);
        let held = peak_activation();
        assert!(held > 0 && held <= estimate, "{width}: held {held} estimate {estimate}");

        let run = out.join("run");
        let (mut first, mut first_store) = arm_shape(&run, &corpus, geometry)?;
        train(&mut first, &mut first_store, &corpus, WaveOrder::Tile, 1)?;
        checkpoint::save(&run, &mut first_store, "identity", 8, &first.payloads()?)?;
        drop((first, first_store));
        let loaded = checkpoint::resume(&run, geometry, "identity", workers)?.unwrap();
        let mut resumed = State::restore(&loaded.payloads, geometry, 7)?;
        let mut store = loaded.store;
        store.set_paging(workers, 0)?;
        train(&mut resumed, &mut store, &corpus, WaveOrder::Tile, 1)?;
        assert_eq!(resumed.payloads()?, straight.payloads()?, "{width}");
        assert_eq!(tiles(&mut store)?, tiles(&mut straight_store)?, "{width}");

        let text = b"a dog ran by the mat; the cat sat. a dog".to_vec();
        {
            let mut replay = Replay::new(&resumed, &mut store)?;
            for t in 1..5 {
                let bytes = window_before(&text, t, corpus.window);
                let loss = replay.score_at(&bytes, text[t], t as u64, 0)?;
                assert!(loss.is_finite() && loss > 0.0, "{width} {loss}");
            }
        }
        assert!(store.stats().peak_resident <= workers, "{width}");
    }
    Ok(())
}
