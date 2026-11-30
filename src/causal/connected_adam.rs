//! Explicit Adam proposals, before whole-update gain and norm limiting; see AGENTS.md.

use super::norm;
use super::tuning::Latent;
use crate::ternary::TernaryMatrix;
use anyhow::{ensure, Context, Result};

pub(super) fn fresh(matrix: &TernaryMatrix, start: usize, length: usize) -> Result<Latent> {
    ensure!(
        start
            .checked_add(length)
            .is_some_and(|end| end <= matrix.len()),
        "invalid latent region"
    );
    Ok(Latent {
        weights: (start..start + length)
            .map(|i| matrix.value(i).map(f32::from))
            .collect::<Result<_>>()?,
        moments: vec![0.0; 2 * length],
        step: 0,
    })
}

pub(super) fn validate(latent: &Latent, length: usize) -> Result<()> {
    norm::vector(&latent.weights, length)?;
    norm::vector(&latent.moments, 2 * length)?;
    ensure!(
        norm::odd_nonnegative(&latent.moments),
        "negative Adam second moment"
    );
    Ok(())
}

/// Adam uses separate clocks for local P rows and policy P rows; https://arxiv.org/abs/1412.6980.
pub(super) fn propose(
    latent: &mut Latent,
    gradient: &[f32],
    rate: f64,
) -> Result<(Vec<f32>, usize)> {
    ensure!(
        rate.is_finite() && rate > 0.0 && rate <= 1.0,
        "invalid connected update rate"
    );
    ensure!(
        gradient.len() <= latent.weights.len(),
        "gradient exceeds latent region"
    );
    validate(latent, latent.weights.len())?;
    norm::finite(gradient)?;
    latent.step = latent.step.checked_add(1).context("Adam step overflow")?;
    let exponent = latent.step.min(1_048_576) as i32;
    let (b1, b2) = (1.0 - 0.9f64.powi(exponent), 1.0 - 0.999f64.powi(exponent));
    let mut delta = vec![0.0f32; gradient.len()];
    let opposed = moments_step(&mut latent.moments, gradient, &mut delta, (rate, b1, b2));
    norm::finite(&delta)?;
    validate(latent, latent.weights.len())?;
    Ok((delta, opposed))
}

/// Adam's moment update and step per coefficient; AVX2 copy when available (IEEE mul, add, div
/// and sqrt round per lane, so it is bit-identical to the scalar loop). Returns opposed count.
fn moments_step(
    moments: &mut [f32],
    gradient: &[f32],
    delta: &mut [f32],
    knobs: (f64, f64, f64),
) -> usize {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected at runtime.
        return unsafe { moments_step_avx2(moments, gradient, delta, knobs) };
    }
    moments_rows(moments, gradient, delta, knobs)
}

/// `moments_rows` compiled for AVX2 so the loop vectorizes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn moments_step_avx2(
    moments: &mut [f32],
    gradient: &[f32],
    delta: &mut [f32],
    knobs: (f64, f64, f64),
) -> usize {
    moments_rows(moments, gradient, delta, knobs)
}

#[inline(always)]
fn moments_rows(
    moments: &mut [f32],
    gradient: &[f32],
    delta: &mut [f32],
    (rate, b1, b2): (f64, f64, f64),
) -> usize {
    debug_assert!(moments.len() >= 2 * gradient.len() && delta.len() >= gradient.len());
    let mut opposed = 0;
    let pairs = moments
        .chunks_exact_mut(2)
        .zip(gradient)
        .zip(delta.iter_mut());
    for ((pair, gradient), out) in pairs {
        let g = f64::from(*gradient);
        let m = 0.9 * f64::from(pair[0]) + 0.1 * g;
        let v = 0.999 * f64::from(pair[1]) + 0.001 * g * g;
        pair[0] = m as f32;
        pair[1] = v as f32;
        let update = (-rate * (m / b1) / ((v / b2).sqrt() + 1e-8)) as f32;
        opposed += usize::from(f64::from(update) * g > 0.0);
        *out = update;
    }
    opposed
}

pub(super) fn trit(value: f32) -> i8 {
    if value > 0.5 {
        1
    } else if value < -0.5 {
        -1
    } else {
        0
    }
}
