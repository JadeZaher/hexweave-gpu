//! The aux loss's K and Q gradient against central finite differences of `-lambda mean_h log q_ptr`.

use super::super::attention::{forward_rows, DeepRows};
use super::super::connected_farsignal::aux;
use super::super::connected_precision::{self as precision, View};
use super::super::connected_precision_contracts::explicit;
use super::super::tile::Tile;
use super::super::tile_gradients::{TileGradients, K, Q};
use super::super::tuning::{self, Knobs};
use super::far_contracts::vector;
use anyhow::Result;

/// `-lambda mean_h ln q_ptr` of the deep-only softmax at the tile's current weights.
fn aux_loss(tile: &Tile, (input, memory): (&[f32], &[f32]), deep: &DeepRows, lambda: f64) -> Result<f64> {
    let cache = forward_rows(tile, input, memory, deep.clone())?;
    let (d, h) = (tile.geometry.width, tile.geometry.heads);
    let rows = cache.deep.len() / d;
    let pointed = deep.pointed.expect("pointed row");
    let mean: f64 = (0..h)
        .map(|head| {
            let weights = &cache.deep_weights[head * rows..(head + 1) * rows];
            -(f64::from(weights[pointed]) / weights.iter().map(|w| f64::from(*w)).sum::<f64>()).ln()
        })
        .sum::<f64>()
        / h as f64;
    Ok(lambda * mean)
}

#[test]
fn the_aux_key_and_query_gradients_equal_central_finite_differences() -> Result<()> {
    let lambda = 0.7;
    for rope in [false, true] {
        let _guard = tuning::scoped(Knobs { connected: true, connected_fp32: true, rope, ..Knobs::core(0.003, 7) });
        let (_, mut tile, mut latents) = explicit(41)?;
        let width = tile.geometry.width;
        let memory: Vec<f32> = (1..4).flat_map(|seed| vector(seed, width)).collect();
        let input = vector(9, width);
        let rows: Vec<f32> = (20..24).flat_map(|seed| vector(seed, width)).collect();
        let deep = DeepRows { rows, gate: 0.5, distances: vec![34, 40, 90, 150], pointed: Some(2), open_pointer: false };
        let cache = forward_rows(&tile, &input, &memory, deep.clone())?;
        let mut gradients = TileGradients::zeros(tile.geometry, tile.topology, tile.id)?;
        aux::backward(&tile, &cache, lambda as f32, &mut gradients)?.expect("a pointed row");
        let inputs = (input.as_slice(), memory.as_slice());
        let (epsilon, mut moved) = (1e-2f32, 0.0f64);
        for (matrix, at) in [(K, 3), (K, 41), (K, 130), (K, 200), (Q, 5), (Q, 77), (Q, 150), (Q, 233)] {
            let mut slopes = [0.0; 2];
            for (slot, sign) in [1.0f32, -1.0].into_iter().enumerate() {
                let original = latents[matrix].1.weights[at];
                latents[matrix].1.weights[at] = original + sign * epsilon;
                precision::attach_tile(&mut tile, &latents, View::Fp32)?;
                slopes[slot] = aux_loss(&tile, inputs, &deep, lambda)?;
                latents[matrix].1.weights[at] = original;
            }
            precision::attach_tile(&mut tile, &latents, View::Fp32)?;
            let numeric = (slopes[0] - slopes[1]) / (2.0 * f64::from(epsilon));
            let analytic = f64::from(gradients.values[matrix][at]);
            assert!(
                (numeric - analytic).abs() <= 3e-4 + 0.05 * analytic.abs(),
                "rope {rope} matrix {matrix} element {at}: finite difference {numeric} vs analytic {analytic}"
            );
            moved += numeric.abs();
        }
        assert!(moved > 1e-3, "rope {rope}: the checked coordinates must carry gradient ({moved})");
    }
    Ok(())
}
