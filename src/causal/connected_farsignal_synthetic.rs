//! Measure-only far-adjoint predictor (exp/farsignal S2): a low-rank `M(o) = U V^T o` per
//! producer depth fitted to the real adjoints cached deep rows receive (synthetic gradients,
//! Jaderberg et al. 2017, arXiv:1608.05343); never injected in v1. See AGENTS.md §Far signal.

use super::super::connected_config::Options;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

/// One producer depth's factors `U` then `V` (width x rank, row-major) and their Adam moments.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::causal) struct Predictor {
    weights: Vec<f32>,
    /// First moments then second moments, each the length of `weights`.
    moments: Vec<f32>,
    step: u64,
    /// Running per-element RMS of the real adjoints (the regression target's unit; 0 until the
    /// first wave with samples has stepped).
    #[serde(default)]
    adjoint_rms: f64,
}

/// The run's predictors (checkpointed in the deep-row cache only when `synthetic_rank > 0`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::causal) struct Synthetic {
    rank: usize,
    width: usize,
    predictors: Vec<Predictor>,
}

/// One wave's fit: per depth the MSE gradient sum under the wave-start (frozen) predictor.
pub(in crate::causal) struct Fit {
    sums: Vec<Vec<f64>>,
    counts: Vec<u64>,
    /// Per depth the wave's raw adjoint energy and element count (the next running RMS).
    energy: Vec<f64>,
    elements: Vec<u64>,
}

impl Synthetic {
    /// `depths` predictors with `U = 0` and a seeded uniform `V` (so `M o` starts at exactly 0
    /// yet `U` receives gradient), or None when `synthetic_rank` is 0.
    pub fn fresh(options: &Options, (width, depths, seed): (usize, usize, u64)) -> Option<Self> {
        let rank = usize::from(super::of(options)?.synthetic_rank);
        (rank > 0).then(|| Self {
            rank,
            width,
            predictors: (0..depths as u64)
                .map(|depth| {
                    let bound = (width as f64).sqrt().recip();
                    let entry = |e: u64| {
                        let draw = super::super::tuning::hash(seed, &[0x5332, depth, e]) >> 11;
                        ((draw as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * bound) as f32
                    };
                    let size = width * rank;
                    let weights = (0..2 * size as u64)
                        .map(|e| if e < size as u64 { 0.0 } else { entry(e) })
                        .collect();
                    Predictor { weights, moments: vec![0.0; 4 * size], step: 0, adjoint_rms: 0.0 }
                })
                .collect(),
        })
    }

    /// `M o` of producer `depth` and the rank vector `V^T o`.
    fn predict(&self, depth: usize, output: &[f32]) -> (Vec<f64>, Vec<f64>) {
        let (w, r) = (self.width, self.rank);
        let (u, v) = self.predictors[depth].weights.split_at(w * r);
        let z: Vec<f64> = (0..r)
            .map(|j| (0..w).map(|i| f64::from(v[i * r + j]) * f64::from(output[i])).sum())
            .collect();
        let y = (0..w)
            .map(|i| (0..r).map(|j| f64::from(u[i * r + j]) * z[j]).sum())
            .collect();
        (y, z)
    }

    /// An empty fit for this wave.
    pub fn fit(&self) -> Fit {
        let size = 2 * self.width * self.rank;
        Fit {
            sums: vec![vec![0.0; size]; self.predictors.len()],
            counts: vec![0; self.predictors.len()],
            energy: vec![0.0; self.predictors.len()],
            elements: vec![0; self.predictors.len()],
        }
    }

    /// Scores one `(o, a)` pair with the frozen predictor (out of sample: it has not stepped on
    /// this wave) against the adjoint in units of the running adjoint RMS (far-row adjoints are
    /// ~1e-4 while Adam steps are ~rate, so raw units make explained variance a scale artefact),
    /// logs the error, and adds its MSE gradient to `fit`. Before the first RMS exists the pair
    /// only feeds the RMS.
    pub fn observe(&self, fit: &mut Fit, depth: usize, (output, adjoint): (&[f32], &[f32])) {
        let (w, r) = (self.width, self.rank);
        fit.energy[depth] += adjoint.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>();
        fit.elements[depth] += w as u64;
        let scale = self.predictors[depth].adjoint_rms;
        if scale <= 0.0 {
            return;
        }
        let target: Vec<f64> = adjoint.iter().map(|a| f64::from(*a) / scale).collect();
        let (y, z) = self.predict(depth, output);
        let error: Vec<f64> = y.iter().zip(&target).map(|(y, a)| y - a).collect();
        let energy: f64 = target.iter().map(|a| a * a).sum();
        let (norm_y, dot) = (
            y.iter().map(|v| v * v).sum::<f64>().sqrt(),
            y.iter().zip(&target).map(|(y, a)| y * a).sum::<f64>(),
        );
        let cosine = if norm_y > 0.0 && energy > 0.0 { dot / (norm_y * energy.sqrt()) } else { 0.0 };
        let squared = error.iter().map(|e| e * e).sum();
        super::telemetry::observe_synthetic([squared, energy, cosine, dot, norm_y * norm_y], 1);
        let u = &self.predictors[depth].weights[..w * r];
        // dL/dU = e z^T; dL/dV = o (U^T e)^T for L = |U V^T o - a|^2 / 2.
        let back: Vec<f64> = (0..r)
            .map(|j| (0..w).map(|i| f64::from(u[i * r + j]) * error[i]).sum())
            .collect();
        let sums = &mut fit.sums[depth];
        for i in 0..w {
            for j in 0..r {
                sums[i * r + j] += error[i] * z[j];
                sums[w * r + i * r + j] += f64::from(output[i]) * back[j];
            }
        }
        fit.counts[depth] += 1;
    }

    /// One Adam step (Kingma & Ba 2014, arXiv:1412.6980) of each depth with samples, on the
    /// mean gradient, after the whole wave's backward.
    pub fn step(&mut self, fit: Fit, rate: f64) {
        let (decay1, decay2) = (0.9f64, 0.999f64);
        let wave = fit.energy.iter().zip(&fit.elements);
        let units = self.predictors.iter_mut().zip(fit.sums).zip(fit.counts).zip(wave);
        for (((predictor, sums), count), (energy, elements)) in units {
            if *elements > 0 {
                // Running RMS of the raw adjoint: the first wave sets it, later waves blend 10%.
                let wave_square = energy / *elements as f64;
                let square = if predictor.adjoint_rms > 0.0 {
                    0.9 * predictor.adjoint_rms.powi(2) + 0.1 * wave_square
                } else {
                    wave_square
                };
                predictor.adjoint_rms = square.sqrt();
            }
            if count == 0 {
                continue;
            }
            predictor.step += 1;
            let (size, step) = (predictor.weights.len(), predictor.step as i32);
            for (index, sum) in sums.iter().enumerate() {
                let gradient = sum / count as f64;
                let m = decay1 * f64::from(predictor.moments[index]) + (1.0 - decay1) * gradient;
                let v = decay2 * f64::from(predictor.moments[size + index]) + (1.0 - decay2) * gradient * gradient;
                predictor.moments[index] = m as f32;
                predictor.moments[size + index] = v as f32;
                let corrected = (m / (1.0 - decay1.powi(step))) / ((v / (1.0 - decay2.powi(step))).sqrt() + 1e-8);
                predictor.weights[index] = (f64::from(predictor.weights[index]) - rate * corrected) as f32;
            }
        }
    }
}

/// The predictor index of a reader at path `depth`: the producer depth, or 0 for final states.
pub(in crate::causal) fn producer(last: bool, depth: usize) -> usize {
    if last {
        0
    } else {
        depth.saturating_sub(1)
    }
}

/// Checkpoint check: present exactly when `synthetic_rank` is, with one finite predictor per
/// cached depth of the run's width and rank.
pub(in crate::causal) fn validate(
    synthetic: Option<&Synthetic>,
    options: &Options,
    (width, depths): (usize, usize),
) -> Result<()> {
    let rank = super::of(options).map_or(0, |f| usize::from(f.synthetic_rank));
    let Some(synthetic) = synthetic else {
        ensure!(rank == 0, "farsignal synthetic predictor missing");
        return Ok(());
    };
    let size = 2 * width * rank;
    ensure!(
        synthetic.rank == rank
            && synthetic.width == width
            && synthetic.predictors.len() == depths
            && synthetic.predictors.iter().all(|p| {
                p.weights.len() == size
                    && p.moments.len() == 2 * size
                    && p.weights.iter().chain(&p.moments).all(|v| v.is_finite())
                    && p.moments[size..].iter().all(|v| *v >= 0.0)
                    && p.adjoint_rms.is_finite()
                    && p.adjoint_rms >= 0.0
            }),
        "farsignal synthetic predictor does not match the options"
    );
    Ok(())
}

/// Scores and fits one reading tile's cached-row samples `(position, source, adjoint)` at path
/// `depth` against the outputs the cache holds (reading position ascending, rows newest first).
pub(in crate::causal) fn absorb(
    cache: &super::super::connected_deep::Cache,
    depth: usize,
    samples: Vec<(usize, super::super::connected_deep::Source, Vec<f32>)>,
    fit: &mut Fit,
) {
    let Some(synthetic) = cache.synthetic.as_ref() else { return };
    let index = producer(cache.is_last(), depth);
    for (_, source, adjoint) in samples {
        let output = super::super::connected_deep::Batch::output(cache, &[], depth.saturating_sub(1), source);
        synthetic.observe(fit, index, (output, &adjoint));
    }
}
