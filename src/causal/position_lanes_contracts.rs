//! Position-lane kernels: bitwise equal to `rows_product` / `rows_transpose` on random inputs,
//! across lane tails and with the scalar fallback.

use super::super::weights::{rows_product, rows_transpose};
use super::{available, product, transpose};
use anyhow::Result;

/// Deterministic values in [-2, 2) with exact zeros and negative zeros mixed in (sum seeds).
fn values(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|index| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            match index % 11 {
                3 => 0.0,
                7 => -0.0,
                _ => (state >> 40) as f32 / (1u64 << 22) as f32 - 2.0,
            }
        })
        .collect()
}

fn bits(outputs: &[Vec<f32>]) -> Vec<Vec<u32>> {
    outputs
        .iter()
        .map(|output| output.iter().map(|v| v.to_bits()).collect())
        .collect()
}

#[test]
fn lane_products_equal_the_scalar_reference_bitwise() -> Result<()> {
    // (rows, cols, start, count, positions): lane tails, a 4-row remainder and a row window.
    let cases = [
        (16, 16, 0, 16, 1),
        (48, 16, 0, 48, 7),
        (16, 48, 0, 16, 8),
        (19, 32, 3, 13, 13),
        (128, 128, 32, 32, 32),
        (6, 5, 1, 5, 9),
    ];
    let modes: &[bool] = if available() {
        &[false, true]
    } else {
        &[false]
    };
    for (seed, &(rows, cols, start, count, positions)) in cases.iter().enumerate() {
        let weights = values(seed as u64, rows * cols);
        // One all-negative-zero input: every product term is a signed zero.
        let mut inputs: Vec<Vec<f32>> = (0..positions)
            .map(|p| values(100 + (seed * 64 + p) as u64, cols))
            .collect();
        inputs[0] = vec![-0.0; cols];
        let refs: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
        let expected = (refs.iter())
            .map(|x| rows_product(&weights, cols, start, count, x))
            .collect::<Result<Vec<_>>>()?;
        let adjoints: Vec<Vec<f32>> = (0..positions)
            .map(|p| values(900 + (seed * 64 + p) as u64, count))
            .collect();
        let adjoint_refs: Vec<&[f32]> = adjoints.iter().map(Vec::as_slice).collect();
        let transposed = (adjoint_refs.iter())
            .map(|v| rows_transpose(&weights, cols, start, count, v))
            .collect::<Result<Vec<_>>>()?;
        for &simd in modes {
            let shown = format!("rows {rows} cols {cols} start {start} n {positions} simd {simd}");
            let got = product(&weights, (cols, start, count), &refs, simd)?;
            assert_eq!(bits(&got), bits(&expected), "product {shown}");
            let got = transpose(&weights, (cols, start, count), &adjoint_refs, simd)?;
            assert_eq!(bits(&got), bits(&transposed), "transpose {shown}");
        }
    }
    Ok(())
}
