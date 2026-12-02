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

/// Adam's moment decay rates `(beta1, beta2)`; see `src/causal/AGENTS.md` §Adam moments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::causal) struct Betas {
    pub first: f64,
    pub second: f64,
    /// Multiplier on every Adam step: 1, or the `adam_rate_match` factor for `first`.
    pub rate_scale: f64,
}

impl Betas {
    /// Kingma and Ba's defaults, the values hard-coded before they became run settings.
    pub const DEFAULT: Self = Self {
        first: 0.9,
        second: 0.999,
        rate_scale: 1.0,
    };

    /// Betas with the rate-match step multiplier when `matched` (`adam_rate_match`).
    pub fn new(first: f64, second: f64, matched: bool) -> Self {
        let rate_scale = if matched {
            Self::rate_match_factor(first)
        } else {
            1.0
        };
        Self {
            first,
            second,
            rate_scale,
        }
    }

    /// `sqrt(r(beta1) / r(0.9))` with `r(b) = (1 + b) / (1 - b)`: the steady-state RMS Adam step
    /// on zero-mean noise grows like `sqrt((1 - b) / (1 + b))`, so this holds it at the beta1 =
    /// 0.9 value. The same `r` on both sides makes the factor exactly 1.0 at 0.9.
    pub fn rate_match_factor(first: f64) -> f64 {
        let ratio = |b: f64| (1.0 + b) / Self::complement(b);
        (ratio(first) / ratio(Self::DEFAULT.first)).sqrt()
    }

    /// `1 - beta` rounded to 12 decimals, so the defaults give exactly the old literals 0.1 and
    /// 0.001 (`1.0 - 0.9` is 0.09999999999999998) and default runs stay bit-identical.
    pub fn complement(beta: f64) -> f64 {
        ((1.0 - beta) * 1e12).round() / 1e12
    }

    /// Bias corrections `(1 - beta1^t, 1 - beta2^t)` after `step` updates.
    pub fn corrections(self, step: u64) -> (f64, f64) {
        let exponent = step.min(1_048_576) as i32;
        (
            1.0 - self.first.powi(exponent),
            1.0 - self.second.powi(exponent),
        )
    }
}

/// Serde skip: the default first-moment rate stays out of options identity and serialization.
pub(super) fn is_default_beta1(value: &f64) -> bool {
    *value == Betas::DEFAULT.first
}

/// Serde skip: the default second-moment rate stays out of options identity and serialization.
pub(super) fn is_default_beta2(value: &f64) -> bool {
    *value == Betas::DEFAULT.second
}

/// Admission of `connected.adam_beta1` in 0..=0.9999 and `adam_beta2` in 0.9..=0.99999.
pub(super) fn validate_betas(options: &super::connected_config::Options) -> Result<()> {
    ensure!(
        (0.0..=0.9999).contains(&options.adam_beta1)
            && (0.9..=0.99999).contains(&options.adam_beta2),
        "connected adam_beta1 must be in 0..=0.9999 and adam_beta2 in 0.9..=0.99999"
    );
    Ok(())
}

/// Adam uses separate clocks for local P rows and policy P rows; https://arxiv.org/abs/1412.6980.
pub(super) fn propose(
    latent: &mut Latent,
    gradient: &[f32],
    rate: f64,
    betas: Betas,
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
    let (b1, b2) = betas.corrections(latent.step);
    let mut delta = vec![0.0f32; gradient.len()];
    let opposed = moments_step(
        &mut latent.moments,
        gradient,
        &mut delta,
        (rate * betas.rate_scale, b1, b2),
        betas,
    );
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
    betas: Betas,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected at runtime.
        return unsafe { moments_step_avx2(moments, gradient, delta, knobs, betas) };
    }
    moments_rows(moments, gradient, delta, knobs, betas)
}

/// `moments_rows` compiled for AVX2 so the loop vectorizes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn moments_step_avx2(
    moments: &mut [f32],
    gradient: &[f32],
    delta: &mut [f32],
    knobs: (f64, f64, f64),
    betas: Betas,
) -> usize {
    moments_rows(moments, gradient, delta, knobs, betas)
}

#[inline(always)]
fn moments_rows(
    moments: &mut [f32],
    gradient: &[f32],
    delta: &mut [f32],
    (rate, b1, b2): (f64, f64, f64),
    betas: Betas,
) -> usize {
    let (decay1, decay2) = (betas.first, betas.second);
    let (gain1, gain2) = (Betas::complement(decay1), Betas::complement(decay2));
    debug_assert!(moments.len() >= 2 * gradient.len() && delta.len() >= gradient.len());
    let mut opposed = 0;
    let pairs = moments
        .chunks_exact_mut(2)
        .zip(gradient)
        .zip(delta.iter_mut());
    for ((pair, gradient), out) in pairs {
        let g = f64::from(*gradient);
        let m = decay1 * f64::from(pair[0]) + gain1 * g;
        let v = decay2 * f64::from(pair[1]) + gain2 * g * g;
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

#[cfg(test)]
mod contracts {
    use super::*;

    #[test]
    fn non_default_betas_follow_the_hand_computed_two_step_update() {
        // Gradients 2 then 1 at rate 0.1; expectations worked by hand from m, v and the corrections.
        for (betas, expected) in [
            ((0.5, 0.9), [-0.0999999995, -0.0856912777]),
            ((0.0, 0.99), [-0.0999999995, -0.0633411140]),
        ] {
            let betas = Betas::new(betas.0, betas.1, false);
            let mut latent = Latent {
                weights: vec![0.0],
                moments: vec![0.0; 2],
                step: 0,
            };
            for (step, gradient) in [2.0f32, 1.0].into_iter().enumerate() {
                let (delta, _) = propose(&mut latent, &[gradient], 0.1, betas).unwrap();
                let error = (f64::from(delta[0]) - expected[step]).abs();
                assert!(error < 1e-6, "{betas:?} step {step}: {}", delta[0]);
            }
        }
    }

    #[test]
    fn simd_and_scalar_paths_agree_bitwise_for_non_default_betas() {
        let gradient: Vec<f32> = (0..37).map(|i| (i as f32 * 0.37).sin()).collect();
        let moments: Vec<f32> = (0..74)
            .map(|i| ((i as f32 * 0.11).cos()).abs() * 0.05)
            .collect();
        for (first, second) in [(0.9, 0.999), (0.5, 0.9), (0.0, 0.99), (0.9999, 0.99999)] {
            let betas = Betas::new(first, second, false);
            let knobs = (0.01, 1.0 - 0.7f64.powi(3), 1.0 - 0.9f64.powi(3));
            let (mut a, mut b) = (moments.clone(), moments.clone());
            let (mut delta_a, mut delta_b) = (vec![0.0; 37], vec![0.0; 37]);
            let opposed_a = moments_step(&mut a, &gradient, &mut delta_a, knobs, betas);
            let opposed_b = moments_rows(&mut b, &gradient, &mut delta_b, knobs, betas);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                (bits(&a), bits(&delta_a), opposed_a),
                (bits(&b), bits(&delta_b), opposed_b),
                "{betas:?}"
            );
        }
    }

    #[test]
    fn default_complements_equal_the_former_literals() {
        assert_eq!(Betas::complement(0.9), 0.1);
        assert_eq!(Betas::complement(0.999), 0.001);
    }
}

#[cfg(test)]
mod rate_match_contracts {
    use super::*;

    #[test]
    fn rate_match_factor_is_one_at_default_and_the_documented_value_at_099() {
        assert_eq!(Betas::rate_match_factor(0.9), 1.0);
        assert_eq!(Betas::new(0.9, 0.999, true), Betas::DEFAULT);
        let documented = ((1.99f64 / 0.01) / (1.9 / 0.1)).sqrt();
        assert!((Betas::rate_match_factor(0.99) - documented).abs() < 1e-12);
        assert!((documented - 3.2363).abs() < 1e-3);
        assert_eq!(Betas::new(0.99, 0.999, false).rate_scale, 1.0);
    }
}
