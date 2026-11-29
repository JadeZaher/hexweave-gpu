//! Position-lane products: one AVX2 lane per position, each lane repeating the scalar order of
//! `weights::rows_product` / `rows_transpose` bit for bit; see CONNECTED.md §Batched visits.

use super::norm;
use super::tile::Tile;
use anyhow::{ensure, Result};

const LANES: usize = 8;

/// Columns per transpose block: N outputs' blocks stay in L1 while each weight row is reused.
const BLOCK: usize = 64;

/// Whether the AVX2 lane kernels run (the `connected_simd` runtime detection).
pub(super) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::ternary::kernel_name().is_ok_and(|k| k == "avx2")
            && std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// `rows_product(weights, cols, start, count, x)` for every `x`, bitwise; `simd` picks lanes.
pub(super) fn product(
    weights: &[f32],
    (cols, start, count): (usize, usize, usize),
    inputs: &[&[f32]],
    simd: bool,
) -> Result<Vec<Vec<f32>>> {
    ensure!(
        cols > 0
            && inputs.iter().all(|x| x.len() == cols)
            && (start + count) * cols <= weights.len(),
        "float product shape"
    );
    let block = &weights[start * cols..(start + count) * cols];
    let mut outputs = Vec::with_capacity(inputs.len());
    for group in inputs.chunks(LANES) {
        #[cfg(target_arch = "x86_64")]
        if simd {
            outputs.extend(unsafe { product_avx2(block, cols, count, group) });
            continue;
        }
        let _ = simd;
        outputs.extend(group.iter().map(|x| scalar_product(block, cols, x)));
    }
    outputs.iter().try_for_each(|output| norm::finite(output))?;
    Ok(outputs)
}

/// The reference order: per row an iterator sum of `weight * value` (as `rows_product`).
fn scalar_product(block: &[f32], cols: usize, x: &[f32]) -> Vec<f32> {
    block
        .chunks_exact(cols)
        .map(|row| {
            row.iter()
                .zip(x)
                .map(|(weight, value)| weight * value)
                .sum()
        })
        .collect()
}

/// The fold seed `f32: Sum` starts from (+0.0 or -0.0 by toolchain), taken from std itself.
fn sum_seed() -> f32 {
    std::iter::empty::<f32>().sum()
}

/// Up to 8 positions as lanes over a transposed input; four rows per pass give four
/// independent add chains. Each lane computes `acc = acc + w * x` per column in column order,
/// mul and add separately rounded, so it equals `scalar_product` exactly; padded lanes are
/// zero and discarded.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn product_avx2(
    block: &[f32],
    cols: usize,
    count: usize,
    group: &[&[f32]],
) -> Vec<Vec<f32>> {
    use std::arch::x86_64::{
        __m256, _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };
    let mut columns = vec![0.0f32; cols * LANES];
    for (lane, x) in group.iter().enumerate() {
        for (j, &value) in x.iter().enumerate() {
            columns[j * LANES + lane] = value;
        }
    }
    let seed = _mm256_set1_ps(sum_seed());
    let mut lanes = vec![0.0f32; count * LANES];
    let column = |j: usize| columns.as_ptr().add(j * LANES);
    let mut row = 0;
    while row + 4 <= count {
        let rows: [&[f32]; 4] = std::array::from_fn(|i| &block[(row + i) * cols..][..cols]);
        let mut acc: [__m256; 4] = [seed; 4];
        for j in 0..cols {
            let x = _mm256_loadu_ps(column(j));
            for (sum, weights) in acc.iter_mut().zip(&rows) {
                let weight = _mm256_set1_ps(*weights.get_unchecked(j));
                *sum = _mm256_add_ps(*sum, _mm256_mul_ps(weight, x));
            }
        }
        for (i, sum) in acc.iter().enumerate() {
            _mm256_storeu_ps(lanes.as_mut_ptr().add((row + i) * LANES), *sum);
        }
        row += 4;
    }
    for row in row..count {
        let mut sum = seed;
        for (j, &weight) in block[row * cols..][..cols].iter().enumerate() {
            let x = _mm256_loadu_ps(column(j));
            sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_set1_ps(weight), x));
        }
        _mm256_storeu_ps(lanes.as_mut_ptr().add(row * LANES), sum);
    }
    (0..group.len())
        .map(|lane| (0..count).map(|row| lanes[row * LANES + lane]).collect())
        .collect()
}

/// `rows_transpose(weights, cols, start, count, v)` for every `v`, bitwise: each output
/// element still adds `weight * value` over rows in row order; lanes run across columns.
pub(super) fn transpose(
    weights: &[f32],
    (cols, start, count): (usize, usize, usize),
    inputs: &[&[f32]],
    simd: bool,
) -> Result<Vec<Vec<f32>>> {
    ensure!(
        inputs.iter().all(|v| v.len() == count) && (start + count) * cols <= weights.len(),
        "float transpose shape"
    );
    let block = &weights[start * cols..(start + count) * cols];
    let mut outputs = vec![vec![0.0f32; cols]; inputs.len()];
    for first in (0..cols).step_by(BLOCK) {
        let last = (first + BLOCK).min(cols);
        for (row, weights) in block.chunks_exact(cols).enumerate() {
            for (output, input) in outputs.iter_mut().zip(inputs) {
                axpy(
                    &mut output[first..last],
                    &weights[first..last],
                    input[row],
                    simd,
                );
            }
        }
    }
    outputs.iter().try_for_each(|output| norm::finite(output))?;
    Ok(outputs)
}

/// `out[c] += weight[c] * value` (mul, then add).
fn axpy(out: &mut [f32], weights: &[f32], value: f32, simd: bool) {
    #[cfg(target_arch = "x86_64")]
    if simd {
        unsafe { axpy_avx2(out, weights, value) };
        return;
    }
    let _ = simd;
    for (sum, weight) in out.iter_mut().zip(weights) {
        *sum += weight * value;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn axpy_avx2(out: &mut [f32], weights: &[f32], value: f32) {
    use std::arch::x86_64::_mm256_storeu_ps;
    use std::arch::x86_64::{_mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps};
    let factor = _mm256_set1_ps(value);
    let mut outs = out.chunks_exact_mut(LANES);
    let mut rows = weights.chunks_exact(LANES);
    for (sum, weight) in (&mut outs).zip(&mut rows) {
        let product = _mm256_mul_ps(_mm256_loadu_ps(weight.as_ptr()), factor);
        let next = _mm256_add_ps(_mm256_loadu_ps(sum.as_ptr()), product);
        _mm256_storeu_ps(sum.as_mut_ptr(), next);
    }
    for (sum, weight) in outs.into_remainder().iter_mut().zip(rows.remainder()) {
        *sum += weight * value;
    }
}

impl Tile {
    /// `project(index, x, scale)` for every input: lanes over the explicit weight view, else
    /// one `project` per input.
    pub(super) fn project_batch(
        &self,
        index: usize,
        inputs: &[&[f32]],
        scales: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        let shape = (self.matrices[index].cols(), 0, self.matrices[index].rows());
        match super::connected_precision::matrix(&self.weights, index, self.version)? {
            Some(weights) => scaled(product(weights, shape, inputs, available())?, scales),
            None => (inputs.iter().zip(scales))
                .map(|(x, &scale)| self.project(index, x, scale))
                .collect(),
        }
    }

    /// `transpose(index, v, scale)` for every input.
    pub(super) fn transpose_batch(
        &self,
        index: usize,
        inputs: &[&[f32]],
        scales: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        let shape = (self.matrices[index].cols(), 0, self.matrices[index].rows());
        match super::connected_precision::matrix(&self.weights, index, self.version)? {
            Some(weights) => scaled(transpose(weights, shape, inputs, available())?, scales),
            None => (inputs.iter().zip(scales))
                .map(|(v, &scale)| self.transpose(index, v, scale))
                .collect(),
        }
    }

    /// `project_rows(index, start, count, x)` for every input.
    pub(super) fn project_rows_batch(
        &self,
        index: usize,
        (start, count): (usize, usize),
        inputs: &[&[f32]],
    ) -> Result<Vec<Vec<f32>>> {
        let shape = (self.matrices[index].cols(), start, count);
        match super::connected_precision::matrix(&self.weights, index, self.version)? {
            Some(weights) => product(weights, shape, inputs, available()),
            None => (inputs.iter())
                .map(|x| self.project_rows(index, start, count, x))
                .collect(),
        }
    }

    /// `transpose_rows(index, start, count, v)` for every input.
    pub(super) fn transpose_rows_batch(
        &self,
        index: usize,
        (start, count): (usize, usize),
        inputs: &[&[f32]],
    ) -> Result<Vec<Vec<f32>>> {
        let shape = (self.matrices[index].cols(), start, count);
        match super::connected_precision::matrix(&self.weights, index, self.version)? {
            Some(weights) => transpose(weights, shape, inputs, available()),
            None => (inputs.iter())
                .map(|v| self.transpose_rows(index, start, count, v))
                .collect(),
        }
    }
}

/// Each output times its own scale, as `norm::scale_in_place` after a single product.
fn scaled(mut outputs: Vec<Vec<f32>>, scales: &[f32]) -> Result<Vec<Vec<f32>>> {
    ensure!(outputs.len() == scales.len(), "batched scale count");
    for (output, &scale) in outputs.iter_mut().zip(scales) {
        norm::scale_in_place(output, scale)?;
    }
    Ok(outputs)
}

#[cfg(test)]
#[path = "position_lanes_contracts.rs"]
mod contracts;
