//! The predictor's row sums and Adam step, restructured for speed with each element's
//! arithmetic unchanged (bitwise equal to the reference loops); see CONNECTED.md §Predictor
//! kernels.

use super::Betas;

/// Rows per pass of `row_sums`: independent add chains that hide the f64 add latency.
const ROWS: usize = 8;

/// `sum_j f64(w[r][j]) * f64(x[j])` per row `r` in column order (the `f64: Sum` fold), several
/// rows interleaved so their chains overlap.
pub(super) fn row_sums(weights: &[f32], features: &[f32]) -> Vec<f64> {
    let f = features.len();
    let seed: f64 = std::iter::empty::<f64>().sum();
    let mut sums = Vec::with_capacity(weights.len() / f);
    let mut blocks = weights.chunks_exact(f * ROWS);
    for block in &mut blocks {
        let rows: [&[f32]; ROWS] = std::array::from_fn(|r| &block[r * f..(r + 1) * f]);
        let mut acc = [seed; ROWS];
        for (j, &x) in features.iter().enumerate() {
            let x = f64::from(x);
            for (sum, row) in acc.iter_mut().zip(&rows) {
                *sum += f64::from(row[j]) * x;
            }
        }
        sums.extend(acc);
    }
    for row in blocks.remainder().chunks_exact(f) {
        let products = row
            .iter()
            .zip(features)
            .map(|(w, x)| f64::from(*w) * f64::from(*x));
        sums.push(products.sum::<f64>());
    }
    sums
}

/// One Adam step over row-major `weights` (`f` columns) with interleaved `[m, v]` moments:
/// `g = upstream[row] * features[col] * scale`, per element exactly as the flat loop did.
pub(super) fn adam(
    (weights, moments): (&mut [f32], &mut [f32]),
    (upstream, features): (&[f64], &[f32]),
    (scale, rate, b1, b2): (f64, f64, f64, f64),
    betas: Betas,
) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected at runtime.
        unsafe {
            adam_avx2(
                (weights, moments),
                (upstream, features),
                (scale, rate, b1, b2),
                betas,
            )
        };
        return;
    }
    adam_rows(
        (weights, moments),
        (upstream, features),
        (scale, rate, b1, b2),
        betas,
    );
}

/// `adam_rows` compiled for AVX2 so the per-column loop vectorizes; IEEE mul, add, div and
/// sqrt are correctly rounded per lane, so results are unchanged.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn adam_avx2(
    (weights, moments): (&mut [f32], &mut [f32]),
    (upstream, features): (&[f64], &[f32]),
    (scale, rate, b1, b2): (f64, f64, f64, f64),
    betas: Betas,
) {
    adam_rows(
        (weights, moments),
        (upstream, features),
        (scale, rate, b1, b2),
        betas,
    );
}

#[inline(always)]
fn adam_rows(
    (weights, moments): (&mut [f32], &mut [f32]),
    (upstream, features): (&[f64], &[f32]),
    (scale, rate, b1, b2): (f64, f64, f64, f64),
    betas: Betas,
) {
    let f = features.len();
    let (decay1, decay2) = (betas.first, betas.second);
    let (gain1, gain2) = (Betas::complement(decay1), Betas::complement(decay2));
    let rows = weights
        .chunks_exact_mut(f)
        .zip(moments.chunks_exact_mut(2 * f));
    for ((row, pairs), &up) in rows.zip(upstream) {
        for ((weight, pair), &x) in row.iter_mut().zip(pairs.chunks_exact_mut(2)).zip(features) {
            let g = up * f64::from(x) * scale;
            let m = decay1 * f64::from(pair[0]) + gain1 * g;
            let v = decay2 * f64::from(pair[1]) + gain2 * g * g;
            pair[0] = m as f32;
            pair[1] = v as f32;
            *weight = (f64::from(*weight) - rate * (m / b1) / ((v / b2).sqrt() + 1e-8)) as f32;
        }
    }
}

#[cfg(test)]
mod contracts {
    use super::*;

    fn values(seed: u64, count: usize) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..count)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                if i % 13 == 5 {
                    -0.0
                } else {
                    (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
                }
            })
            .collect()
    }

    #[test]
    fn predictor_kernels_equal_the_flat_reference_loops_bitwise() {
        // (rows, features): a whole number of 8-row blocks, a remainder, the fixture shape.
        for (rows, f) in [(16, 66), (13, 66), (3, 7)] {
            let weights = values(1, rows * f);
            let features = values(2, f);
            let reference: Vec<u64> = (weights.chunks_exact(f))
                .map(|row| {
                    let sum: f64 = row
                        .iter()
                        .zip(&features)
                        .map(|(w, x)| f64::from(*w) * f64::from(*x))
                        .sum();
                    sum.to_bits()
                })
                .collect();
            let got: Vec<u64> = row_sums(&weights, &features)
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(got, reference, "row sums {rows}x{f}");
            let upstream: Vec<f64> = values(3, rows)
                .iter()
                .map(|v| f64::from(*v) * 0.3)
                .collect();
            let moments: Vec<f32> = values(4, 2 * rows * f)
                .iter()
                .map(|v| v.abs() * 0.01)
                .collect();
            let knobs = (0.07, 0.002, 0.3, 0.02);
            let (mut w0, mut m0) = (weights.clone(), moments.clone());
            for (index, weight) in w0.iter_mut().enumerate() {
                let g = upstream[index / f] * f64::from(features[index % f]) * knobs.0;
                let m = 0.9 * f64::from(m0[2 * index]) + 0.1 * g;
                let v = 0.999 * f64::from(m0[2 * index + 1]) + 0.001 * g * g;
                m0[2 * index] = m as f32;
                m0[2 * index + 1] = v as f32;
                *weight = (f64::from(*weight)
                    - knobs.1 * (m / knobs.2) / ((v / knobs.3).sqrt() + 1e-8))
                    as f32;
            }
            let (mut w1, mut m1) = (weights.clone(), moments.clone());
            adam(
                (&mut w1, &mut m1),
                (&upstream, &features),
                knobs,
                Betas::DEFAULT,
            );
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                (bits(&w1), bits(&m1)),
                (bits(&w0), bits(&m0)),
                "adam {rows}x{f}"
            );
        }
    }
}
