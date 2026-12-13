//! Tied byte embeddings, immutable prefix rows and next-byte readout; see STUDY.md.

use super::geometry::{Geometry, EVIDENCE_RULE, VOCAB};
use super::tile_gradients::add_outer;
use super::{norm, positions};
use crate::ternary::{Evidence, TernaryMatrix};
use anyhow::{ensure, Context, Result};

pub(super) struct Shared {
    pub geometry: Geometry,
    pub embedding: TernaryMatrix,
    pub version: u64,
    pub weights: Option<super::connected_precision::Weights>,
    /// Learned FP32 per-byte logit bias (VOCAB entries); None outside the connected protocol.
    pub bias: Option<Vec<f32>>,
}

pub(super) struct Prefix {
    pub bytes: Vec<u8>,
    /// Row-major byte-plus-position features; tiles read these without updating them.
    pub memory: Vec<f32>,
    pub inverse: Vec<f32>,
    pub shared_version: u64,
    /// Row-major detached states added to the rows (zero where none), kept for the gate gradient.
    pub gated_states: Option<Vec<f32>>,
    /// Depthwise causal conv weights (`LAGS * width`) used to build this prefix, if enabled.
    pub conv_weights: Option<Vec<f32>>,
    /// Byte spans `(start, end)` for each row when word-boundary landmark pooling is active.
    pub landmark_spans: Option<Vec<(usize, usize)>>,
}

pub(super) struct Readout {
    pub normalized: norm::Rms,
    pub logits: Vec<f32>,
}

pub(super) struct Task {
    pub loss: f32,
    pub input_correction: Vec<f32>,
    pub embedding_gradient: Vec<f32>,
    /// Softmax minus one-hot (the logit gradient) when a readout bias is present.
    pub bias_gradient: Option<Vec<f32>>,
    /// RMS of the routed output before readout normalization (1 / inverse).
    pub output_rms: f32,
}

impl Readout {
    pub fn loss(&self, target: u8) -> Result<f32> {
        norm::vector(&self.logits, VOCAB)?;
        let maximum = self
            .logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = self.logits.iter().map(|v| (v - maximum).exp()).sum();
        let loss = maximum + sum.ln() - self.logits[usize::from(target)];
        ensure!(loss.is_finite(), "nonfinite causal loss");
        Ok(loss)
    }
}

impl Prefix {
    /// The current routed state starts at the last visible byte's embedding row.
    pub fn initial(&self, geometry: Geometry) -> &[f32] {
        &self.memory[self.memory.len() - geometry.width..]
    }
}

impl Shared {
    pub fn new(geometry: Geometry, seed: u64) -> Result<Self> {
        geometry.validate()?;
        Ok(Self {
            geometry,
            weights: None,
            embedding: TernaryMatrix::new(geometry.width, VOCAB, seed)?,
            version: 0,
            bias: None,
        })
    }

    pub fn from_packed(
        geometry: Geometry,
        version: u64,
        packed: &[u8],
        rule: &str,
    ) -> Result<Self> {
        geometry.validate()?;
        ensure!(rule == EVIDENCE_RULE, "shared evidence encoding mismatch");
        Ok(Self {
            geometry,
            weights: None,
            version,
            embedding: TernaryMatrix::from_packed(geometry.width, VOCAB, packed)?,
            bias: None,
        })
    }

    pub fn packed(&self) -> &[u8] {
        self.embedding.packed_bytes()
    }

    /// Rebuild all visible embedding rows for this anchor, including overlapping positions.
    pub fn prefix(&self, bytes: &[u8]) -> Result<Prefix> {
        self.prefix_with(bytes, None, |_, _| None)
    }

    /// Rebuild all visible embedding rows with an optional depthwise causal short conv over the
    /// preceding `LAGS` byte embeddings before RMS normalization.
    pub fn prefix_with_conv(&self, bytes: &[u8], conv: Option<&[f32]>) -> Result<Prefix> {
        match conv {
            Some(weights) => super::connected_prefix_conv::build_prefix(self, bytes, weights),
            None => self.prefix(bytes),
        }
    }

    /// `prefix`, row i adding `gate * extra(i, raw row)` (a detached constant; unscaled when `gate`
    /// is None) before normalization.
    pub fn prefix_with<'a>(
        &self,
        bytes: &[u8],
        gate: Option<f32>,
        mut extra: impl FnMut(usize, &[f32]) -> Option<&'a [f32]>,
    ) -> Result<Prefix> {
        ensure!(
            (1..=self.geometry.context).contains(&bytes.len()),
            "invalid visible prefix length"
        );
        let mut memory = Vec::with_capacity(bytes.len() * self.geometry.width);
        let mut inverse = Vec::with_capacity(bytes.len());
        for (position, &byte) in bytes.iter().enumerate() {
            let mut column = self.embedding_column(usize::from(byte))?;
            positions::add(position, &mut column)?;
            // Contextual rows (CONNECTED.md): E's gradient through `norm::backward` stays exact.
            if let Some(state) = extra(position, &column) {
                match gate {
                    None => norm::add(&mut column, state)?,
                    Some(scale) => {
                        let scaled: Vec<f32> = state.iter().map(|v| scale * v).collect();
                        norm::add(&mut column, &scaled)?;
                    }
                }
            }
            let row = norm::rms(&column)?;
            memory.extend(row.values);
            inverse.push(row.inverse);
        }
        Ok(Prefix {
            bytes: bytes.to_vec(),
            memory,
            inverse,
            shared_version: self.version,
            gated_states: None,
            conv_weights: None,
            landmark_spans: None,
        })
    }

    /// RMS-normalized column `E[:, byte]` with no position: the connected predictor's label feature.
    pub fn target_feature(&self, byte: u8) -> Result<Vec<f32>> {
        Ok(norm::rms(&self.embedding_column(usize::from(byte))?)?.values)
    }

    /// Every readout path (training, replay, decoding, quantized views) adds the FP32 bias here.
    pub fn readout(&self, output: &[f32]) -> Result<Readout> {
        norm::vector(output, self.geometry.width)?;
        let normalized = norm::rms(output)?;
        let mut logits = self.embedding_transpose(&normalized.values, self.logit_scale())?;
        if let Some(bias) = &self.bias {
            norm::add(&mut logits, bias)?;
        }
        Ok(Readout { normalized, logits })
    }

    /// Tied readout scale 1/(sqrt(d)*temperature); dividing by the pinned 1.0 is exact.
    fn logit_scale(&self) -> f32 {
        (self.geometry.width as f32).sqrt().recip() / super::tuning::current().temperature
    }

    /// Differentiate next-byte loss into the routed state and tied readout matrix E.
    pub fn task(&self, output: &[f32], target: u8) -> Result<Task> {
        let readout = self.readout(output)?;
        let loss = readout.loss(target)?;
        let mut delta = readout.logits;
        norm::softmax(&mut delta)?;
        delta[usize::from(target)] -= 1.0;
        let scale = self.logit_scale();
        let input = self.embedding_project(&delta, scale)?;
        let input_correction = norm::backward(
            &readout.normalized.values,
            readout.normalized.inverse,
            &input,
        )?;
        let mut embedding_gradient = vec![0.0; self.embedding.len()];
        add_outer(
            &mut embedding_gradient,
            &readout.normalized.values,
            &delta,
            scale,
        )?;
        Ok(Task {
            loss,
            input_correction,
            embedding_gradient,
            bias_gradient: self.bias.is_some().then_some(delta),
            output_rms: readout.normalized.inverse.recip(),
        })
    }

    pub fn add_prefix_gradient(
        &self,
        prefix: &Prefix,
        prefix_adjoint: &[f32],
        gradient: &mut [f32],
    ) -> Result<()> {
        let _ = self.add_prefix_gradient_with_conv(prefix, prefix_adjoint, gradient)?;
        Ok(())
    }

    /// The prefix's E (and conv) gradient given every embedding column (`columns[byte]`).
    pub fn add_prefix_gradient_with_table(
        &self,
        prefix: &Prefix,
        prefix_adjoint: &[f32],
        gradient: &mut [f32],
        columns: &[Vec<f32>],
    ) -> Result<Option<Vec<f32>>> {
        self.add_prefix_gradient_scaled(prefix, prefix_adjoint, gradient, columns, 0.0)
    }

    /// `add_prefix_gradient_with_table` with each pooled byte's share `w^(gamma-1)` (exact `1/w` at 0).
    pub fn add_prefix_gradient_scaled(
        &self,
        prefix: &Prefix,
        prefix_adjoint: &[f32],
        gradient: &mut [f32],
        columns: &[Vec<f32>],
        gamma: f32,
    ) -> Result<Option<Vec<f32>>> {
        let d = self.geometry.width;
        ensure!(
            prefix.shared_version == self.version,
            "frozen prefix E version mismatch"
        );
        let max_bytes = prefix
            .landmark_spans
            .as_ref()
            .map_or(self.geometry.context, |_| {
                super::connected_landmark::MAX_LANDMARK_BYTES
            });
        ensure!(
            (1..=max_bytes).contains(&prefix.bytes.len()),
            "invalid prefix state length"
        );
        let rows = prefix
            .landmark_spans
            .as_ref()
            .map_or(prefix.bytes.len(), Vec::len);
        norm::vector(&prefix.memory, rows * d)?;
        norm::vector(&prefix.inverse, rows)?;
        norm::vector(prefix_adjoint, prefix.memory.len())?;
        norm::vector(gradient, self.embedding.len())?;
        let mut conv_grad = match &prefix.conv_weights {
            Some(weights) => {
                let lags = super::connected_prefix_conv::offsets_for_len(weights.len(), d)?;
                norm::vector(weights, lags.len() * d)?;
                Some(vec![0.0f32; lags.len() * d])
            }
            None => None,
        };
        let spans = prefix.landmark_spans.as_deref();
        for r in 0..rows {
            let (start, end) = spans.map_or((r, r + 1), |s| s[r]);
            let mut row = norm::backward(
                &prefix.memory[r * d..(r + 1) * d],
                prefix.inverse[r],
                &prefix_adjoint[r * d..(r + 1) * d],
            )?;
            if end - start > 1 {
                let width = (end - start) as f32;
                let share = if gamma == 0.0 {
                    width.recip()
                } else {
                    width.powf(gamma - 1.0)
                };
                row.iter_mut().for_each(|v| *v *= share);
            }
            super::connected_prefix_conv::accumulate_span(
                self,
                prefix,
                start,
                end,
                &row,
                gradient,
                (conv_grad.as_deref_mut(), columns),
            )?;
        }
        norm::finite(gradient)?;
        if let Some(cgrad) = &conv_grad {
            norm::finite(cgrad)?;
        }
        Ok(conv_grad)
    }

    pub fn apply(&mut self, gradient: &[f32]) -> Result<usize> {
        norm::vector(gradient, self.embedding.len())?;
        let next = self
            .version
            .checked_add(1)
            .context("shared version overflow")?;
        let transitions = self.embedding.apply_gradient(
            &mut Evidence::new(self.embedding.len())?,
            gradient,
            1,
        )?;
        if transitions > 0 {
            self.version = next;
        }
        Ok(transitions)
    }
}
