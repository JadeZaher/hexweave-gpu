//! AVX2 bit-exact vector kernels and AVX2+FMA3 batched tile-queue kernels; see AGENTS.md.

use super::norm;
use anyhow::{ensure, Result};

/// Report runtime AVX2 + FMA3 support on x86_64.
pub(super) fn fma_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::ternary::kernel_name().is_ok_and(|k| k == "avx2")
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub(super) fn scale(values: &mut [f32], factor: f32) -> Result<()> {
    ensure!(factor.is_finite() && factor >= 0.0, "invalid update scale");
    norm::finite(values)?;
    #[cfg(target_arch = "x86_64")]
    if crate::ternary::kernel_name()? == "avx2" {
        unsafe { avx2(values, factor) };
        return norm::finite(values);
    }
    scalar(values, factor);
    norm::finite(values)
}

pub(super) fn scalar(values: &mut [f32], factor: f32) {
    for value in values {
        *value *= factor;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn avx2(values: &mut [f32], factor: f32) {
    use std::arch::x86_64::{_mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps};
    let factor_vec = _mm256_set1_ps(factor);
    let mut chunks = values.chunks_exact_mut(8);
    for chunk in &mut chunks {
        let input = _mm256_loadu_ps(chunk.as_ptr());
        _mm256_storeu_ps(chunk.as_mut_ptr(), _mm256_mul_ps(input, factor_vec));
    }
    scalar(chunks.into_remainder(), factor);
}

/// Bit-exact AVX2 vector addition (`destination[i] += source[i]`).
pub(super) fn add_slice(destination: &mut [f32], source: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::ternary::kernel_name().is_ok_and(|k| k == "avx2") {
        unsafe { add_avx2(destination, source) };
        return;
    }
    for (out, &val) in destination.iter_mut().zip(source) {
        *out += val;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_avx2(destination: &mut [f32], source: &[f32]) {
    use std::arch::x86_64::{_mm256_add_ps, _mm256_loadu_ps, _mm256_storeu_ps};
    let mut dst_chunks = destination.chunks_exact_mut(8);
    let mut src_chunks = source.chunks_exact(8);
    for (d, s) in (&mut dst_chunks).zip(&mut src_chunks) {
        let sum = _mm256_add_ps(_mm256_loadu_ps(d.as_ptr()), _mm256_loadu_ps(s.as_ptr()));
        _mm256_storeu_ps(d.as_mut_ptr(), sum);
    }
    for (out, &val) in dst_chunks
        .into_remainder()
        .iter_mut()
        .zip(src_chunks.remainder())
    {
        *out += val;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn axpy_avx2(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };
    let sv = _mm256_set1_ps(scale);
    let (mut d_chunks, mut s_chunks) = (dst.chunks_exact_mut(8), src.chunks_exact(8));
    for (d, s) in (&mut d_chunks).zip(&mut s_chunks) {
        let prod = _mm256_mul_ps(_mm256_loadu_ps(s.as_ptr()), sv);
        _mm256_storeu_ps(
            d.as_mut_ptr(),
            _mm256_add_ps(_mm256_loadu_ps(d.as_ptr()), prod),
        );
    }
    for (d, &s) in d_chunks
        .into_remainder()
        .iter_mut()
        .zip(s_chunks.remainder())
    {
        *d += s * scale;
    }
}

/// Bit-exact AVX2 row-transpose accumulation (`output[c] += sum_r input[r] * weights[(start+r)*cols + c]`).
pub(super) fn rows_transpose(
    weights: &[f32],
    cols: usize,
    start: usize,
    count: usize,
    input: &[f32],
) -> Vec<f32> {
    let mut output = vec![0.0; cols];
    let slice = &input[..count.min(input.len())];
    #[cfg(target_arch = "x86_64")]
    if crate::ternary::kernel_name().is_ok_and(|k| k == "avx2") && cols >= 8 {
        for (offset, &value) in slice.iter().enumerate() {
            let row = &weights[(start + offset) * cols..(start + offset + 1) * cols];
            unsafe { axpy_avx2(&mut output, row, value) };
        }
        return output;
    }
    for (offset, &value) in slice.iter().enumerate() {
        let row = &weights[(start + offset) * cols..(start + offset + 1) * cols];
        for (sum, &weight) in output.iter_mut().zip(row) {
            *sum += weight * value;
        }
    }
    output
}

/// Bit-exact AVX2 outer-product accumulation (`output[r, c] += (left[r] * scale) * right[c]`).
pub(super) fn add_outer(output: &mut [f32], left: &[f32], right: &[f32], scale: f32) {
    #[cfg(target_arch = "x86_64")]
    if crate::ternary::kernel_name().is_ok_and(|k| k == "avx2") && right.len() >= 8 {
        for (row, &l) in output.chunks_exact_mut(right.len()).zip(left) {
            unsafe { axpy_avx2(row, right, l * scale) };
        }
        return;
    }
    for (row, &l) in output.chunks_exact_mut(right.len()).zip(left) {
        let scaled = l * scale;
        for (value, &r) in row.iter_mut().zip(right) {
            *value += scaled * r;
        }
    }
}

/// High-throughput AVX2+FMA3 batched matrix-vector product for stacked tile queues (`[B, rows] = scale * X * W^T`).
pub(super) fn batched_matvec_fma(
    weights: &[f32],
    rows: usize,
    cols: usize,
    batch_inputs: &[f32],
    batch: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0; batch * rows];
    #[cfg(target_arch = "x86_64")]
    if fma_available() && cols >= 8 {
        unsafe {
            for b in 0..batch {
                let x = &batch_inputs[b * cols..(b + 1) * cols];
                let y = &mut out[b * rows..(b + 1) * rows];
                for (r, slot) in y.iter_mut().enumerate() {
                    *slot = dot_fma(&weights[r * cols..(r + 1) * cols], x) * scale;
                }
            }
        }
        return out;
    }
    for b in 0..batch {
        let x = &batch_inputs[b * cols..(b + 1) * cols];
        for r in 0..rows {
            let sum: f32 = weights[r * cols..(r + 1) * cols]
                .iter()
                .zip(x)
                .map(|(w, v)| w * v)
                .sum();
            out[b * rows + r] = sum * scale;
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_setzero_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps,
    };
    let mut acc = _mm256_setzero_ps();
    let mut a_chunks = a.chunks_exact(8);
    let mut b_chunks = b.chunks_exact(8);
    for (ac, bc) in (&mut a_chunks).zip(&mut b_chunks) {
        acc = _mm256_fmadd_ps(
            _mm256_loadu_ps(ac.as_ptr()),
            _mm256_loadu_ps(bc.as_ptr()),
            acc,
        );
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehl_ps(sum128, sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_shuffle_ps(sums, sums, 1);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    for (&av, &bv) in a_chunks.remainder().iter().zip(b_chunks.remainder()) {
        total = av.mul_add(bv, total);
    }
    total
}

/// Candidate-width (`len >= 128`) AVX2+FMA3 dot product in `connected_fp32` mode; bit-exact scalar otherwise.
pub(super) fn dot_candidate(left: &[f32], right: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if left.len() >= 128
        && left.len() == right.len()
        && super::tuning::current().connected_fp32
        && fma_available()
    {
        return unsafe { dot_fma(left, right) };
    }
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

/// Bit-exact AVX2 prefix-row adjoint accumulation (`row[j] = (row[j] + score * k[j]) + prob * v[j]`).
pub(super) fn add_prefix(
    prefix: &mut [f32],
    scores: &[f32],
    probabilities: &[f32],
    key: &[f32],
    value: &[f32],
) {
    #[cfg(target_arch = "x86_64")]
    if crate::ternary::kernel_name().is_ok_and(|k| k == "avx2") && key.len() >= 8 {
        unsafe { add_prefix_avx2(prefix, scores, probabilities, key, value) };
        return;
    }
    for ((row, &score), &probability) in prefix
        .chunks_exact_mut(key.len())
        .zip(scores)
        .zip(probabilities)
    {
        for ((out, &k), &v) in row.iter_mut().zip(key).zip(value) {
            *out += score * k;
            *out += probability * v;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_prefix_avx2(
    prefix: &mut [f32],
    scores: &[f32],
    probabilities: &[f32],
    key: &[f32],
    value: &[f32],
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };
    for ((row, &score), &probability) in prefix
        .chunks_exact_mut(key.len())
        .zip(scores)
        .zip(probabilities)
    {
        let (sv, pv) = (_mm256_set1_ps(score), _mm256_set1_ps(probability));
        let mut r_chunks = row.chunks_exact_mut(8);
        let (mut k_chunks, mut v_chunks) = (key.chunks_exact(8), value.chunks_exact(8));
        for ((r, k), v) in (&mut r_chunks).zip(&mut k_chunks).zip(&mut v_chunks) {
            let step1 = _mm256_add_ps(
                _mm256_loadu_ps(r.as_ptr()),
                _mm256_mul_ps(sv, _mm256_loadu_ps(k.as_ptr())),
            );
            let step2 = _mm256_add_ps(step1, _mm256_mul_ps(pv, _mm256_loadu_ps(v.as_ptr())));
            _mm256_storeu_ps(r.as_mut_ptr(), step2);
        }
        for ((out, &k), &v) in r_chunks
            .into_remainder()
            .iter_mut()
            .zip(k_chunks.remainder())
            .zip(v_chunks.remainder())
        {
            *out += score * k;
            *out += probability * v;
        }
    }
}
