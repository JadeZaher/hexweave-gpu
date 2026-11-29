//! Rotation probe: Procrustes recovers a known rotation and scale; the probe is read-only.

use super::*;
use mixes::{FAR, FAR_STARTS, NEAR_KEYS};

/// Deterministic values in [-1, 1) (xorshift64).
fn noise(seed: u64, length: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..length)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// A random orthogonal matrix (Gram-Schmidt of noise rows), row-major.
fn orthogonal(width: usize) -> Vec<Vec<f64>> {
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for i in 0..width {
        let mut row: Vec<f64> = noise(100 + i as u64, width)
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        for done in &rows {
            let dot: f64 = row.iter().zip(done).map(|(a, b)| a * b).sum();
            row.iter_mut().zip(done).for_each(|(a, b)| *a -= dot * b);
        }
        let length = row.iter().map(|v| v * v).sum::<f64>().sqrt();
        rows.push(row.iter().map(|v| v / length).collect());
    }
    rows
}

#[test]
fn procrustes_recovers_a_known_rotation_and_scale() {
    let width = Geometry::fixture().width;
    let rotation = orthogonal(width);
    let pairs = |seed: u64| -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let x: Vec<Vec<f32>> = (0..64).map(|i| noise(seed + i, width)).collect();
        let y = x
            .iter()
            .map(|row| {
                (0..width)
                    .map(|j| {
                        (2.5 * (0..width)
                            .map(|i| f64::from(row[i]) * rotation[i][j])
                            .sum::<f64>()) as f32
                    })
                    .collect()
            })
            .collect();
        (x, y)
    };
    let (x, y) = pairs(1_000);
    let (test_x, test_y) = pairs(9_000);
    let fitted = Map::rotation(&x, &y, width);
    assert!(fitted.explained(&test_x, &test_y) > 0.999);
    // A pure rotation is not the identity: the baseline explains little.
    assert!(Map::identity(&x, &y, width).explained(&test_x, &test_y) < 0.5);
}

/// A fixture store after one training unit, with its state, corpus and scratch directory guard.
fn trained(name: &str) -> Result<(State, Store, Corpus, impl Sized)> {
    use super::super::super::connected_bias_contracts::corpus;
    use super::super::super::connected_storage_contracts::fresh;
    let out = fresh(name)?;
    let text: Vec<u8> = b"the cat sat on the mat. "
        .iter()
        .cycle()
        .take(256)
        .copied()
        .collect();
    let corpus = corpus(&out.join("corpus"), &text)?;
    let options: Options = serde_json::from_value(json!({"precision":"fp32","lanes":2,
        "workers":2,"credit_mode":"anchor_exact","route_training":"sweep","wave_order":"tile",
        "anchor_batch":8,"memory_lag":8}))?;
    let mut state = State::new(Geometry::fixture(), 7, corpus.cursor(0)?, &options)?;
    let precision = options.precision;
    let mut store = Store::new_precision(&out.join("tiles"), Geometry::fixture(), 7, 2, precision)?;
    store.set_paging(2, 0)?;
    let unit = (options, options.wave_order);
    let wave = super::super::super::connected_wave::unit_in;
    wave(&mut state, &mut store, &corpus, unit, 0.003, false)?;
    store.flush()?;
    Ok((state, store, corpus, out))
}

fn fp32_knobs() -> tuning::Scoped {
    tuning::scoped(tuning::Knobs {
        connected: true,
        connected_fp32: true,
        ..tuning::Knobs::core(0.003, 7)
    })
}

#[test]
fn rotation_probe_leaves_the_store_unchanged_and_reports_every_step() -> Result<()> {
    let _guard = fp32_knobs();
    let (state, mut store, corpus, _scratch) = trained("rotation-probe")?;
    let meta = |store: &Store| {
        store
            .slots
            .iter()
            .map(|slot| slot.meta.clone())
            .collect::<Vec<_>>()
    };
    let (before, payloads) = (meta(&store), state.payloads()?);
    let report = measure(&state, &mut store, &corpus, (8, false))?;
    assert_eq!(report["pairs"].as_array().map(Vec::len), Some(TILES - 1));
    assert_eq!(report["skips"].as_array().map(Vec::len), Some(TILES - 2));
    let curve = report["depth_curve"].as_array().expect("depth curve");
    assert_eq!(
        curve.last().map(|entry| &entry["loss"]),
        Some(&report["loss"])
    );
    // `--mixes` adds one block, leaves every other byte of the report and the store alone.
    let mut with = measure(&state, &mut store, &corpus, (8, true))?;
    let block = with
        .as_object_mut()
        .and_then(|o| o.remove("mixes"))
        .expect("mixes block");
    assert_eq!(
        serde_json::to_string(&with)?,
        serde_json::to_string(&report)?
    );
    assert!(report.get("mixes").is_none());
    let far = FAR_STARTS.iter().filter(|j| **j + FAR < TILES).count();
    assert_eq!(block["pairs"].as_array().map(Vec::len), Some(TILES - 1));
    assert_eq!(block["far_pairs"].as_array().map(Vec::len), Some(far));
    for row in block["pairs"].as_array().expect("pairs") {
        assert!(NEAR_KEYS
            .iter()
            .all(|key| row[*key].as_f64().is_some_and(f64::is_finite)));
    }
    store.flush()?;
    assert_eq!(meta(&store), before);
    assert_eq!(state.payloads()?, payloads);
    Ok(())
}

#[test]
fn mixing_a_tile_with_itself_changes_nothing() -> Result<()> {
    let _guard = fp32_knobs();
    let (state, mut store, corpus, _scratch) = trained("rotation-mixes")?;
    tuning::set_connected(&state.options);
    let mut probe = State::restore(&state.payloads()?, state.geometry, state.seed)?;
    probe.attach_view(store.view)?;
    let options = probe.options;
    let windows = build(&mut probe, &corpus, &options, 4)?;
    let revisions = std::array::from_fn(|id| store.slots[id].meta.revision);
    let (traces, _) = forward(
        &mut probe,
        &mut store,
        &options,
        &revisions,
        (&windows, None),
    )?;
    let mut unreplaced = 0.0;
    for (trace, window) in traces.iter().zip(&windows) {
        unreplaced += f64::from(probe.shared.task(&trace.output, window.target)?.loss);
    }
    let pass = mixes::Pass {
        windows: &windows,
        traces: &traces,
        revisions,
    };
    let j = 2;
    let mut tiles = mixes::Tiles::load(&mut store, path()[j].tile, path()[j + 1].tile)?;
    // A tile mixed with itself is itself, bit for bit.
    let own = mixes::Tiles::mixed(tiles.a.clone(), tiles.a.clone())?;
    let weights =
        |tile: &super::super::super::tile::Tile| tile.weights.as_ref().map(|w| w.matrices.clone());
    assert_eq!(weights(&own.mean_a), weights(&tiles.a));
    assert_ne!(weights(&tiles.mean_a), weights(&tiles.a));
    // So with each step's own tile as its mean, mean_both is the unreplaced pass and A twice is
    // the mean twice.
    tiles.mean_a = tiles.a.clone();
    tiles.mean_b = tiles.b.clone();
    let near = mixes::near_losses(&mut probe, &mut store, &pass, &tiles, j)?;
    assert_eq!(near[4], unreplaced);
    assert_eq!(near[2], near[1]);
    Ok(())
}
