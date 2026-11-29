//! Sinusoidal absolute positions and Rotary Positional Embeddings (RoPE; Su et al. 2021,
//! https://arxiv.org/abs/2104.09864) for factored single-query attention.

use anyhow::{ensure, Result};
use std::sync::OnceLock;

const MAX_DIST: usize = 4096;

/// Rotary/sinusoidal table for `width`, built once per width (one slot per even width up to the
/// geometry's `MAX_WIDTH`), so any admitted shape works and the lookup stays lock-free.
fn rope_table(width: usize) -> &'static [(f32, f32)] {
    const SLOTS: usize = super::geometry::MAX_WIDTH / 2 + 1;
    static TABLES: [OnceLock<Vec<(f32, f32)>>; SLOTS] = [const { OnceLock::new() }; SLOTS];
    assert!(
        width % 2 == 0 && width / 2 < SLOTS,
        "unsupported RoPE width {width}"
    );
    TABLES[width / 2].get_or_init(|| {
        let half = width / 2;
        let inv: Vec<f64> = (0..half)
            .map(|j| 10000_f64.powf(-2.0 * j as f64 / width as f64))
            .collect();
        let mut table = Vec::with_capacity(MAX_DIST * half);
        for dist in 0..MAX_DIST {
            let d = dist as f64;
            for &freq in &inv {
                let (s, c) = (d * freq).sin_cos();
                table.push((s as f32, c as f32));
            }
        }
        table
    })
}

/// Adds absolute sinusoidal position encoding unless RoPE is active in `tuning::current()`.
pub(super) fn add(position: usize, embedding: &mut [f32]) -> Result<()> {
    if super::tuning::current().rope {
        return super::norm::finite(embedding);
    }
    ensure!(
        embedding.len() % 2 == 0
            && embedding.len() <= super::geometry::MAX_WIDTH
            && position < MAX_DIST,
        "invalid sinusoidal position shape"
    );
    let width = embedding.len();
    let half = width / 2;
    let row = &rope_table(width)[position * half..(position + 1) * half];
    for (j, &(sin, cos)) in row.iter().enumerate() {
        embedding[2 * j] += sin;
        embedding[2 * j + 1] += cos;
    }
    super::norm::finite(embedding)
}

/// Computes `dot(row, R(+distance) * score_vector)` in 2D rotary pairs `(2j, 2j+1)`.
pub(super) fn rope_dot(row: &[f32], score_vector: &[f32], distance: usize) -> f32 {
    let width = row.len();
    debug_assert_eq!(width % 2, 0);
    let half = width / 2;
    let pairs = &rope_table(width)[distance * half..(distance + 1) * half];
    let mut sum = 0.0f32;
    for (j, &(sin, cos)) in pairs.iter().enumerate() {
        let (s0, s1) = (score_vector[2 * j], score_vector[2 * j + 1]);
        sum += row[2 * j] * (s0 * cos - s1 * sin) + row[2 * j + 1] * (s0 * sin + s1 * cos);
    }
    sum
}

/// Accumulates `scale * R(signed_distance) * vec` into `out` in 2D rotary pairs `(2j, 2j+1)`.
pub(super) fn rope_add_scaled(out: &mut [f32], vec: &[f32], scale: f32, signed_distance: isize) {
    let width = out.len();
    debug_assert_eq!(width % 2, 0);
    let half = width / 2;
    let dist = signed_distance.unsigned_abs();
    let sign = if signed_distance < 0 { -1.0f32 } else { 1.0f32 };
    let pairs = &rope_table(width)[dist * half..(dist + 1) * half];
    for (j, &(sin, cos)) in pairs.iter().enumerate() {
        let s = sign * sin;
        let (v0, v1) = (vec[2 * j], vec[2 * j + 1]);
        out[2 * j] += scale * (v0 * cos - v1 * s);
        out[2 * j + 1] += scale * (v0 * s + v1 * cos);
    }
}

#[cfg(test)]
mod tests {
    use crate::causal::attention;
    use crate::causal::geometry::{Geometry, Topology};
    use crate::causal::tile::Tile;
    use crate::causal::tuning::{self, Knobs};

    #[test]
    fn rope_attention_gradients_match_finite_differences() {
        let _guard = tuning::scoped(Knobs {
            rope: true,
            attention_mix: 1.0,
            ..Knobs::PINNED
        });
        let geometry = Geometry::fixture();
        let d = geometry.width;
        let tile = Tile::new(geometry, Topology::built(), 0, 7).unwrap();
        let input: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.19).sin()).collect();
        let mut memory: Vec<f32> = (0..5 * d)
            .map(|i| ((i as f32) * 0.13 + 0.2).cos())
            .collect();
        let upstream: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.23 - 0.1).sin()).collect();

        let cache = attention::forward(&tile, &input, &memory).unwrap();
        let mut prefix_adj = vec![0.0f32; memory.len()];
        let input_adj = attention::backward(
            &tile,
            &memory,
            &cache,
            &upstream,
            Some(&mut prefix_adj),
            None,
        )
        .unwrap();

        let objective = |inp: &[f32], mem: &[f32]| -> f64 {
            let c = attention::forward(&tile, inp, mem).unwrap();
            c.output
                .iter()
                .zip(&upstream)
                .map(|(o, u)| f64::from(*o) * f64::from(*u))
                .sum()
        };
        let eps = 1e-3f32;
        for idx in [0, 5, d + 3, 2 * d + 7, 4 * d + 1] {
            let orig = memory[idx];
            memory[idx] = orig + eps;
            let plus = objective(&input, &memory);
            memory[idx] = orig - eps;
            let minus = objective(&input, &memory);
            memory[idx] = orig;
            let fd = (plus - minus) / (2.0 * f64::from(eps));
            assert!(
                (fd - f64::from(prefix_adj[idx])).abs() < 2e-2,
                "rope prefix grad mismatch at {idx}: analytic={} fd={fd}",
                prefix_adj[idx]
            );
        }
        let mut inp = input.clone();
        for idx in [0, 4, d - 1] {
            let orig = inp[idx];
            inp[idx] = orig + eps;
            let plus = objective(&inp, &memory);
            inp[idx] = orig - eps;
            let minus = objective(&inp, &memory);
            inp[idx] = orig;
            let fd = (plus - minus) / (2.0 * f64::from(eps));
            let expected = fd + f64::from(upstream[idx]);
            assert!(
                (expected - f64::from(input_adj[idx])).abs() < 2e-2,
                "rope input grad mismatch at {idx}: analytic={} fd={expected}",
                input_adj[idx]
            );
        }
    }
}
