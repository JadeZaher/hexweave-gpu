//! Block-32 MXFP4 (E2M1 + E8M0) quantization, Walsh-Hadamard transform, and stochastic rounding.
//! Follows OCP Microscaling Formats (MX) Specification v1.0 (https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf).

use anyhow::{ensure, Result};

pub(super) const BLOCK_SIZE: usize = 32;
const ZERO_EXP: i8 = i8::MIN;
const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Compute the shared E8M0 power-of-two exponent and scale for a slice.
pub(super) fn block_scale(values: &[f32]) -> (i8, f32) {
    let max_abs = values.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    if max_abs == 0.0 {
        return (ZERO_EXP, 0.0);
    }
    let exp = (max_abs / 6.0).log2().ceil().clamp(-126.0, 127.0) as i8;
    (exp, 2.0f32.powi(i32::from(exp)))
}

/// Nearest E2M1 magnitude index for a non-negative normalized value.
fn nearest_e2m1_index(norm_abs: f32) -> usize {
    let mut best_idx = 0;
    let mut best_err = f32::INFINITY;
    for (idx, &level) in E2M1_MAGNITUDES.iter().enumerate() {
        let err = (norm_abs - level).abs();
        if err <= best_err {
            best_err = err;
            best_idx = idx;
        }
    }
    best_idx
}

/// Symmetric block-32 E2M1 quantization with shared E8M0 scale, returning FP32-dequantized values.
pub(super) fn quantize_block32(values: &[f32]) -> Result<Vec<f32>> {
    super::norm::finite(values)?;
    ensure!(!values.is_empty(), "empty MXFP4 input");
    let mut out = Vec::with_capacity(values.len());
    for chunk in values.chunks(BLOCK_SIZE) {
        let (exp, scale) = block_scale(chunk);
        if exp == ZERO_EXP {
            out.extend(std::iter::repeat_n(0.0, chunk.len()));
            continue;
        }
        for &v in chunk {
            let idx = nearest_e2m1_index(v.abs() / scale);
            let mag = E2M1_MAGNITUDES[idx] * scale;
            out.push(if v < 0.0 && idx > 0 { -mag } else { mag });
        }
    }
    super::norm::finite(&out)?;
    Ok(out)
}

/// Pack values into 2 nibbles/byte plus 1 E8M0 exponent per 32-element block (~4.25 bits/weight).
pub(super) fn pack_block32(values: &[f32]) -> Result<(Vec<u8>, Vec<i8>)> {
    super::norm::finite(values)?;
    ensure!(!values.is_empty(), "empty MXFP4 input");
    let mut packed = vec![0u8; values.len().div_ceil(2)];
    let mut exponents = Vec::with_capacity(values.len().div_ceil(BLOCK_SIZE));
    for (block_idx, chunk) in values.chunks(BLOCK_SIZE).enumerate() {
        let (exp, scale) = block_scale(chunk);
        exponents.push(exp);
        if exp == ZERO_EXP {
            continue;
        }
        let base = block_idx * BLOCK_SIZE;
        for (offset, &v) in chunk.iter().enumerate() {
            let idx = nearest_e2m1_index(v.abs() / scale);
            let sign = u8::from(v < 0.0 && idx > 0);
            let nibble = (sign << 3) | (idx as u8 & 0x07);
            let pos = base + offset;
            if pos % 2 == 0 {
                packed[pos / 2] |= nibble;
            } else {
                packed[pos / 2] |= nibble << 4;
            }
        }
    }
    Ok((packed, exponents))
}

/// Unpack block-32 MXFP4 nibbles and E8M0 exponents back to FP32, bit-exact with `quantize_block32`.
pub(super) fn unpack_block32(packed: &[u8], exponents: &[i8], len: usize) -> Result<Vec<f32>> {
    ensure!(len > 0, "empty MXFP4 unpack length");
    ensure!(
        packed.len() == len.div_ceil(2),
        "packed MXFP4 byte length mismatch"
    );
    ensure!(
        exponents.len() == len.div_ceil(BLOCK_SIZE),
        "MXFP4 exponent block count mismatch"
    );
    let mut out = Vec::with_capacity(len);
    for pos in 0..len {
        let exp = exponents[pos / BLOCK_SIZE];
        if exp == ZERO_EXP {
            out.push(0.0);
            continue;
        }
        let scale = 2.0f32.powi(i32::from(exp));
        let byte = packed[pos / 2];
        let nibble = if pos % 2 == 0 { byte & 0x0f } else { byte >> 4 };
        let idx = usize::from(nibble & 0x07);
        let mag = E2M1_MAGNITUDES[idx] * scale;
        out.push(if (nibble & 0x08) != 0 && idx > 0 { -mag } else { mag });
    }
    Ok(out)
}

/// In-place normalized 7-stage Fast Walsh-Hadamard Transform for `len == 128` (`H(H(x)) == x`).
pub(super) fn hadamard_128(v: &mut [f32]) -> Result<()> {
    ensure!(v.len() == 128, "hadamard_128 requires length 128");
    super::norm::finite(v)?;
    let mut step = 1;
    while step < 128 {
        for base in (0..128).step_by(step * 2) {
            for offset in 0..step {
                let a = v[base + offset];
                let b = v[base + offset + step];
                v[base + offset] = a + b;
                v[base + offset + step] = a - b;
            }
        }
        step *= 2;
    }
    let norm = 128.0f32.sqrt().recip();
    for x in v.iter_mut() {
        *x *= norm;
    }
    Ok(())
}

/// Unbiased stochastic rounding between adjacent E2M1 levels using a uniform `u32` draw.
pub(super) fn stochastic_round_e2m1(val: f32, scale: f32, rng_u32: u32) -> f32 {
    if !val.is_finite() || !scale.is_finite() || scale <= 0.0 {
        return 0.0;
    }
    let sign = if val < 0.0 { -1.0 } else { 1.0 };
    let mag = val.abs() / scale;
    if mag >= 6.0 {
        return sign * 6.0 * scale;
    }
    let mut idx = 0;
    while idx + 1 < E2M1_MAGNITUDES.len() && E2M1_MAGNITUDES[idx + 1] < mag {
        idx += 1;
    }
    let lo = E2M1_MAGNITUDES[idx];
    let hi = E2M1_MAGNITUDES[idx + 1];
    let prob = (mag - lo) / (hi - lo);
    let u = (f64::from(rng_u32) / (f64::from(u32::MAX) + 1.0)) as f32;
    let chosen = if u < prob { hi } else { lo };
    if chosen == 0.0 { 0.0 } else { sign * chosen * scale }
}

/// Deterministic SplitMix64 step returning a uniform `u32` draw.
fn splitmix64_u32(state: &mut u64) -> u32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 32) as u32
}

/// Block-32 MXFP4 forward quantization with 128-dim Walsh-Hadamard outlier spreading (RTN).
pub(super) fn quantize_block32_hadamard(values: &[f32], _seed: u64) -> Result<Vec<f32>> {
    Ok(quantize_and_pack_hadamard(values)?.0)
}

/// Quantize with 128-dim Hadamard + RTN and pack the rotated E2M1 nibbles in one pass (no double-quant).
pub(super) fn quantize_and_pack_hadamard(
    values: &[f32],
) -> Result<(Vec<f32>, Vec<u8>, Vec<i8>)> {
    if values.len() % 128 != 0 {
        let (packed, exps) = pack_block32(values)?;
        let deq = unpack_block32(&packed, &exps, values.len())?;
        return Ok((deq, packed, exps));
    }
    super::norm::finite(values)?;
    ensure!(!values.is_empty(), "empty MXFP4 input");
    let mut out = Vec::with_capacity(values.len());
    let mut packed = Vec::with_capacity(values.len() / 2);
    let mut exps = Vec::with_capacity(values.len() / BLOCK_SIZE);
    for chunk in values.chunks_exact(128) {
        let mut buf = [0.0f32; 128];
        buf.copy_from_slice(chunk);
        hadamard_128(&mut buf)?;
        let (c_packed, c_exps) = pack_block32(&buf)?;
        let c_deq = unpack_block32(&c_packed, &c_exps, 128)?;
        packed.extend_from_slice(&c_packed);
        exps.extend_from_slice(&c_exps);
        buf.copy_from_slice(&c_deq);
        hadamard_128(&mut buf)?;
        out.extend_from_slice(&buf);
    }
    super::norm::finite(&out)?;
    Ok((out, packed, exps))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_matches_quantize_block32() -> Result<()> {
        let mut input = Vec::with_capacity(96);
        for i in 0..32 {
            input.push((i as f32 - 16.0) * 0.25);
        }
        input.extend(std::iter::repeat_n(0.0f32, 32));
        for i in 0..32 {
            input.push((i as f32 - 10.5) * 1.3);
        }
        let dequant = quantize_block32(&input)?;
        let (packed, exps) = pack_block32(&input)?;
        assert_eq!(packed.len(), 48);
        assert_eq!(exps.len(), 3);
        let unpacked = unpack_block32(&packed, &exps, input.len())?;
        for (a, b) in dequant.iter().zip(&unpacked) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        Ok(())
    }

    #[test]
    fn hadamard_128_is_self_inverse() -> Result<()> {
        let orig: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.37).sin()).collect();
        let mut work = orig.clone();
        hadamard_128(&mut work)?;
        hadamard_128(&mut work)?;
        let max_err = orig
            .iter()
            .zip(&work)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "max_err={max_err}");
        Ok(())
    }

    #[test]
    fn stochastic_round_e2m1_is_unbiased() {
        let val = -2.35f32;
        let scale = 1.0f32;
        let samples = 20_000usize;
        let mut state = 0x1234_5678u32;
        let mut sum = 0.0f64;
        for _ in 0..samples {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            sum += f64::from(stochastic_round_e2m1(val, scale, state));
        }
        let mean = (sum / samples as f64) as f32;
        assert!((mean - val).abs() < 0.02, "mean={mean}, val={val}");
    }

    #[test]
    fn hadamard_reduces_outlier_quantization_error() -> Result<()> {
        let mut input: Vec<f32> = (0..128)
            .map(|i| ((i as f32) * 0.41).sin())
            .collect();
        input[0] = 17.0;
        input[64] = -17.0;
        let mse = |q: &[f32]| -> f64 {
            input
                .iter()
                .zip(q)
                .map(|(&a, &b)| f64::from(a - b).powi(2))
                .sum::<f64>()
                / input.len() as f64
        };
        let vanilla_mse = mse(&quantize_block32(&input)?);
        let hadamard_mse = mse(&quantize_block32_hadamard(&input, 0x4D58_4650_3400_0001)?);
        assert!(
            hadamard_mse < vanilla_mse,
            "expected hadamard_mse ({hadamard_mse}) < vanilla_mse ({vanilla_mse})"
        );
        let (packed, exps) = pack_block32(&input)?;
        let ratio = (input.len() * 4) as f64 / (packed.len() + exps.len()) as f64;
        assert!((ratio - (512.0 / 68.0)).abs() < 1e-6, "ratio={ratio}");
        Ok(())
    }
}
