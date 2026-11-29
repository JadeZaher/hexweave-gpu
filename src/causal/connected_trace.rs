//! Per-tile trace memory: delta-rule fast-weight matrices with graded retention (Schlag, Irie,
//! Schmidhuber 2021, arXiv:2102.11174); see CONNECTED.md §Trace memory.

use super::norm;
use anyhow::{ensure, Result};

#[path = "connected_trace_admit.rs"]
mod admit;
pub(super) use admit::{validate, MemoryKind};

#[path = "connected_trace_telemetry.rs"]
mod telemetry;
pub(super) use telemetry::{history_report, observe_history, observe_read, observe_tile, report};

#[path = "connected_trace_overlay.rs"]
mod overlay;
pub(super) use overlay::Overlay;

#[path = "connected_trace_wave.rs"]
mod wave;
pub(super) use wave::{read_tile, train, Writes};

#[path = "connected_trace_gates.rs"]
mod gates;

/// Content-trace half-lives in waves of `anchor_batch` anchors; credit traces use the first
/// `CREDIT` of them.
pub(super) const WAVE_MULTIPLES: [u64; 4] = [1, 16, 256, 4096];

/// Credit traces (fast rates only: a correction map goes stale as the tile moves).
const CREDIT: usize = 2;

/// Traces per tile: content then credit.
pub(super) const COUNT: usize = WAVE_MULTIPLES.len() + CREDIT;

/// Starting gates: 0.3 for the fast content and the credit traces, 0.1 for slow content.
const INITIAL_GATES: [f32; COUNT] = [0.3, 0.3, 0.1, 0.1, 0.3, 0.3];

/// Gates stay in `[-GATE_LIMIT, GATE_LIMIT]`.
pub(super) const GATE_LIMIT: f32 = 1.0;

/// Half-life in anchors of trace `k` under waves of `wave` anchors.
pub(super) fn half_life(k: usize, wave: u32) -> u64 {
    u64::from(wave.max(1)) * WAVE_MULTIPLES[k % WAVE_MULTIPLES.len()]
}

/// The write rate of trace `k`: `1 - 2^(-1/half_life)`.
pub(super) fn rate(k: usize, wave: u32) -> f32 {
    (1.0 - 0.5f64.powf((half_life(k, wave) as f64).recip())) as f32
}

/// Trace RMS cap: `width` unit associations, `1/sqrt(width)`.
pub(super) fn rms_cap(width: usize) -> f32 {
    (width as f32).sqrt().recip()
}

/// A tile's traces; one shared key mean and one value mean per family, all at the fastest
/// rate and seeded by their first observation; gates and their Adam moments
/// `[m; COUNT] ++ [v; COUNT]`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Traces {
    pub width: usize,
    pub matrices: Vec<Vec<f32>>,
    pub key_mean: Vec<f32>,
    pub content_mean: Vec<f32>,
    pub credit_mean: Vec<f32>,
    /// Whether the key and content means, and the credit mean, have been seeded.
    pub seeded: [bool; 2],
    pub gates: [f32; COUNT],
    pub moments: [f32; 2 * COUNT],
    pub gate_step: u64,
}

/// One read: the clipped history, every `T_k q`, and the pre-clip norm.
#[derive(Clone, Debug)]
pub(super) struct Read {
    pub history: Vec<f32>,
    pub parts: Vec<Vec<f32>>,
    pub norm: f32,
}

impl Traces {
    /// Zero traces, unseeded means, gates at `INITIAL_GATES`.
    pub fn new(width: usize) -> Self {
        Self {
            width,
            matrices: vec![vec![0.0; width * width]; COUNT],
            key_mean: vec![0.0; width],
            content_mean: vec![0.0; width],
            credit_mean: vec![0.0; width],
            seeded: [false; 2],
            gates: INITIAL_GATES,
            moments: [0.0; 2 * COUNT],
            gate_step: 0,
        }
    }

    /// Shape, finiteness, gate range and RMS cap.
    pub fn validate(&self, width: usize) -> Result<()> {
        let cap = rms_cap(width) * (1.0 + 1e-4);
        ensure!(
            self.width == width && self.matrices.len() == COUNT,
            "connected trace shape mismatch"
        );
        for matrix in &self.matrices {
            norm::vector(matrix, width * width)?;
            ensure!(rms(matrix) <= cap, "connected trace exceeds RMS cap");
        }
        for mean in [&self.key_mean, &self.content_mean, &self.credit_mean] {
            norm::vector(mean, width)?;
        }
        norm::finite(&self.moments)?;
        ensure!(
            self.gates
                .iter()
                .all(|g| g.is_finite() && g.abs() <= GATE_LIMIT),
            "connected trace gate out of range"
        );
        Ok(())
    }

    /// `history = unit_clip(sum_k g_k T_k q)`, q the input centred by the shared key mean and
    /// unit-normalised; each part predicts a deviation from its family's mean value.
    pub fn read(&self, input: &[f32]) -> Result<Read> {
        norm::vector(input, self.width)?;
        let key = centred_unit(input, &self.key_mean);
        let mut sum = vec![0.0f32; self.width];
        let mut parts = Vec::with_capacity(COUNT);
        for (matrix, gate) in self.matrices.iter().zip(self.gates) {
            let part = multiply(matrix, &key);
            for (total, value) in sum.iter_mut().zip(&part) {
                *total += gate * value;
            }
            parts.push(part);
        }
        let norm = super::connected_signal::length(&sum) as f32;
        Ok(Read {
            history: norm::unit_clip(&sum)?,
            parts,
            norm,
        })
    }

    /// One visit's write under waves of `wave` anchors: content traces map the key to the unit
    /// output, credit traces (only with a `correction`) to the correction. The first write only
    /// seeds the key and content means; the first correction only seeds the credit mean.
    pub fn write(
        &mut self,
        input: &[f32],
        output: &[f32],
        correction: Option<&[f32]>,
        wave: u32,
    ) -> Result<()> {
        norm::vector(input, self.width)?;
        norm::vector(output, self.width)?;
        let length = super::connected_signal::length(output).max(1e-12) as f32;
        let content: Vec<f32> = output.iter().map(|v| v / length).collect();
        let (cap, fast) = (rms_cap(self.width), rate(0, wave));
        let first = !self.seeded[0];
        let key = centred_unit(input, &self.key_mean);
        let content_traces = WAVE_MULTIPLES.len();
        let families = [
            (0, Some(&content[..]), 0..content_traces),
            (1, correction, content_traces..COUNT),
        ];
        for (family, value, traces) in families {
            let Some(value) = value else { continue };
            let mean = if family == 0 {
                &mut self.content_mean
            } else {
                &mut self.credit_mean
            };
            if !self.seeded[family] {
                mean.copy_from_slice(value);
                self.seeded[family] = true;
                continue;
            }
            let centred: Vec<f32> = value.iter().zip(mean.iter()).map(|(v, m)| v - m).collect();
            for k in traces {
                delta_write(&mut self.matrices[k], &key, &centred, rate(k, wave));
                cap_rms(&mut self.matrices[k], cap);
            }
            mean.iter_mut()
                .zip(value)
                .for_each(|(m, v)| *m += fast * (v - *m));
        }
        if first {
            self.key_mean.copy_from_slice(input);
        } else {
            let pairs = self.key_mean.iter_mut().zip(input);
            pairs.for_each(|(m, x)| *m += fast * (x - *m));
        }
        self.matrices
            .iter()
            .try_for_each(|matrix| norm::finite(matrix))
    }
}

/// Scales `matrix` down to RMS `cap` when above it.
fn cap_rms(matrix: &mut [f32], cap: f32) {
    let current = rms(matrix);
    if current > cap {
        let scale = cap / current;
        matrix.iter_mut().for_each(|v| *v *= scale);
    }
}

/// Delta rule `T <- T + rate (v - T q) q^T`: writes only what `T` does not already predict.
pub(super) fn delta_write(matrix: &mut [f32], key: &[f32], value: &[f32], rate: f32) {
    let width = key.len();
    let predicted = multiply(matrix, key);
    for (row, (v, p)) in matrix
        .chunks_exact_mut(width)
        .zip(value.iter().zip(predicted))
    {
        let error = rate * (v - p);
        for (entry, q) in row.iter_mut().zip(key) {
            *entry += error * q;
        }
    }
}

/// Row-major `matrix x vector`, f64 accumulation.
pub(super) fn multiply(matrix: &[f32], vector: &[f32]) -> Vec<f32> {
    let rows = matrix.chunks_exact(vector.len());
    rows.map(|row| {
        row.iter()
            .zip(vector)
            .map(|(a, b)| f64::from(a * b))
            .sum::<f64>() as f32
    })
    .collect()
}

/// `(x - mean) / |x - mean|`, zero when `x` sits on its mean.
fn centred_unit(input: &[f32], mean: &[f32]) -> Vec<f32> {
    let centred: Vec<f32> = input.iter().zip(mean).map(|(x, m)| x - m).collect();
    let length = super::connected_signal::length(&centred) as f32;
    if length < 1e-6 {
        return vec![0.0; input.len()];
    }
    centred.iter().map(|v| v / length).collect()
}

/// Root mean square of `values`.
pub(super) fn rms(values: &[f32]) -> f32 {
    let sum: f64 = values.iter().map(|v| f64::from(*v).powi(2)).sum();
    (sum / values.len().max(1) as f64).sqrt() as f32
}

/// Serialized byte length of a tile's traces at `width`.
pub(super) fn bytes(width: usize) -> usize {
    16 + (COUNT * width * width + 3 * width) * 4 + 8 + 3 * COUNT * 4 + 8
}

#[cfg(test)]
#[path = "connected_trace_contracts.rs"]
mod contracts;
