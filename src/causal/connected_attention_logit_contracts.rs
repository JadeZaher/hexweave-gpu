//! `logit_adjoints` against central finite differences of the attention loss in each softmax logit.

use crate::causal::attention::{self, weighted_sum};
use crate::causal::attention_reverse::logit_adjoints;
use crate::causal::geometry::{Geometry, Topology};
use crate::causal::tile::Tile;
use crate::causal::tile_gradients::{O, V};
use crate::causal::{norm, tuning};
use anyhow::Result;

/// `mix * upstream . O(attended)` with every head's weights replaced by `probabilities`.
fn loss(tile: &Tile, memory: &[f32], probabilities: &[f32], upstream: &[f32]) -> Result<f64> {
    let (d, h) = (tile.geometry.width, tile.geometry.heads);
    let (k, scale) = (d / h, (d as f32).sqrt().recip());
    let rows = memory.len() / d;
    let mut attended = vec![0.0; d];
    for head in 0..h {
        let mut summary = vec![0.0; d];
        weighted_sum(&mut summary, memory, &probabilities[head * rows..(head + 1) * rows]);
        let mut value = tile.project_rows(V, head * k, k, &summary)?;
        norm::scale_in_place(&mut value, scale)?;
        attended[head * k..(head + 1) * k].copy_from_slice(&value);
    }
    let output = tile.project(O, &attended, scale)?;
    let mix = f64::from(tuning::current().attention_mix);
    Ok(mix * output.iter().zip(upstream).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>())
}

/// `probabilities` with logit `row` of `head` raised by `delta` (softmax of `ln p + delta e_row`).
fn nudged(probabilities: &[f32], head: usize, rows: usize, row: usize, delta: f64) -> Vec<f32> {
    let mut out = probabilities.to_vec();
    let slice = &mut out[head * rows..(head + 1) * rows];
    let mut weights: Vec<f64> = slice.iter().map(|p| f64::from(*p)).collect();
    weights[row] *= delta.exp();
    let total: f64 = weights.iter().sum();
    for (p, weight) in slice.iter_mut().zip(weights) {
        *p = (weight / total) as f32;
    }
    out
}

#[test]
fn logit_adjoints_equal_the_loss_derivative_in_each_pre_softmax_logit() -> Result<()> {
    let _guard = tuning::scoped(tuning::Knobs::core(0.003, 7));
    let geometry = Geometry::fixture();
    let tile = Tile::new(geometry, Topology::built(), 3, 119)?;
    let rows = 5;
    let input: Vec<f32> = (0..geometry.width).map(|i| 0.2 + (i as f32 * 0.51).sin()).collect();
    let memory: Vec<f32> = (0..rows * geometry.width).map(|i| (i as f32 * 0.71 + 0.19).cos()).collect();
    let upstream: Vec<f32> = (0..geometry.width).map(|i| 0.3 * (i as f32 + 0.3).cos()).collect();
    let cache = attention::forward(&tile, &input, &memory)?;
    let adjoints = logit_adjoints(&tile, &memory, &cache, &upstream)?;
    assert_eq!(adjoints.len(), geometry.heads * rows);
    let epsilon = 0.01;
    let mut checked = 0.0f64;
    for head in 0..geometry.heads {
        for row in 0..rows {
            let plus = nudged(&cache.probabilities, head, rows, row, epsilon);
            let minus = nudged(&cache.probabilities, head, rows, row, -epsilon);
            let slope = (loss(&tile, &memory, &plus, &upstream)?
                - loss(&tile, &memory, &minus, &upstream)?)
                / (2.0 * epsilon);
            let actual = f64::from(adjoints[head * rows + row]);
            assert!(
                (actual - slope).abs() <= 1e-5 + 0.01 * slope.abs(),
                "head {head} row {row}: adjoint {actual} versus finite difference {slope}"
            );
            checked += slope.abs();
        }
    }
    assert!(checked > 1e-4, "the finite differences must not all vanish");
    Ok(())
}
