//! Rotation probe: Procrustes recovers a known rotation and scale; the probe is read-only.

use super::*;
use crate::causal::geometry::Topology;
use crate::causal::geometry::TILES;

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

#[test]
fn rotation_probe_leaves_the_store_unchanged_and_reports_every_step() -> Result<()> {
    use super::super::super::connected_bias_contracts::corpus;
    use super::super::super::connected_storage_contracts::fresh;
    let _guard = tuning::scoped(tuning::Knobs {
        connected: true,
        connected_fp32: true,
        ..tuning::Knobs::core(0.003, 7)
    });
    let out = fresh("rotation-probe")?;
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
    let mut state = State::new(
        Geometry::fixture(),
        Topology::built(),
        7,
        corpus.cursor(0)?,
        &options,
    )?;
    let mut store = Store::new_precision(
        &out.join("tiles"),
        Geometry::fixture(),
        Topology::built(),
        7,
        2,
        options.precision,
    )?;
    store.set_paging(2, 0)?;
    super::super::super::connected_wave::unit_in(
        &mut state,
        &mut store,
        &corpus,
        (options, options.wave_order),
        0.003,
        false,
    )?;
    store.flush()?;
    let meta = |store: &Store| {
        store
            .slots
            .iter()
            .map(|slot| slot.meta.clone())
            .collect::<Vec<_>>()
    };
    let (before, payloads) = (meta(&store), state.payloads()?);
    let report = measure(&state, &mut store, &corpus, 8)?;
    assert_eq!(report["pairs"].as_array().map(Vec::len), Some(TILES - 1));
    assert_eq!(report["skips"].as_array().map(Vec::len), Some(TILES - 2));
    let curve = report["depth_curve"].as_array().expect("depth curve");
    assert_eq!(
        curve.last().map(|entry| &entry["loss"]),
        Some(&report["loss"])
    );
    store.flush()?;
    assert_eq!(meta(&store), before);
    assert_eq!(state.payloads()?, payloads);
    Ok(())
}
