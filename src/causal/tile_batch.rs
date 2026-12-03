//! A loaded tile's forward for N positions at once, bitwise equal to N `cache` visits; see
//! CONNECTED.md §Batched visits.

use super::super::attention_batch;
use super::super::connected_phase_clock::{tile_lap, ATTN_FWD, FFN_FWD, NORM_ROUTE, PULSE_FWD};
use super::super::ffn::{self, curve};
use super::super::tile_gradients::{A, DOWN, G, P, U};
use super::super::{norm, pulse};
use super::{Cache, Forward, Tile};
use anyhow::{ensure, Result};
use std::time::Instant;

/// One position's visit: input, window rows, deep rows (newest first) with their mass gate,
/// and history.
pub(in crate::causal) struct Visit<'a> {
    pub input: &'a [f32],
    pub memory: &'a [f32],
    pub deep: super::super::attention::DeepRows,
    pub history: &'a [f32],
}

/// One position's backward: its cache, window rows, upstream and adjoint sinks.
pub(in crate::causal) struct Reverse<'a> {
    pub cache: &'a Cache,
    pub memory: &'a [f32],
    pub upstream: &'a [f32],
    pub prefix: Option<&'a mut [f32]>,
    pub deep: Option<super::super::attention_reverse::DeepSink<'a>>,
}

pub(super) fn refs(values: &[Vec<f32>]) -> Vec<&[f32]> {
    values.iter().map(Vec::as_slice).collect()
}

impl Tile {
    /// The shape, finiteness and history-bound checks of one visit's inputs.
    pub(super) fn check_visit(
        &self,
        input: &[f32],
        memory: &[f32],
        deep: &[f32],
        history: &[f32],
    ) -> Result<()> {
        let d = self.geometry.width;
        norm::vector(input, d)?;
        norm::vector(history, d)?;
        ensure!(
            !memory.is_empty()
                && memory.len().is_multiple_of(d)
                && memory.len() / d <= self.geometry.context,
            "invalid immutable prefix shape"
        );
        norm::finite(memory)?;
        ensure!(
            history.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() <= 1.000002,
            "history exceeds unit correction bound"
        );
        norm::finite(deep)?;
        ensure!(deep.len().is_multiple_of(d), "invalid deep row shape");
        Ok(())
    }

    /// Whether this tile's visits run batched under `batch_visits`: an explicit weight view and
    /// host attention and FFN; claims the host path from a live GPU as refused visits would.
    pub(in crate::causal) fn batched(&self, batch_visits: bool) -> bool {
        batch_visits && self.weights.is_some() && super::super::gpu_live::host_batch(self)
    }

    /// `forward_cached` / `forward_deep` for every visit, in order.
    pub(in crate::causal) fn forward_batch(
        &self,
        visits: Vec<Visit<'_>>,
    ) -> Result<Vec<(Forward, Cache)>> {
        let clock = Instant::now();
        for visit in &visits {
            self.check_visit(visit.input, visit.memory, &visit.deep.rows, visit.history)?;
        }
        let inputs: Vec<&[f32]> = visits.iter().map(|visit| visit.input).collect();
        let memories: Vec<&[f32]> = visits.iter().map(|visit| visit.memory).collect();
        let histories: Vec<&[f32]> = visits.iter().map(|visit| visit.history).collect();
        let deeps = visits.into_iter().map(|visit| visit.deep).collect();
        let clock = tile_lap(NORM_ROUTE, clock);
        let attention = attention_batch::forward(self, &inputs, &memories, deeps)?;
        let clock = tile_lap(ATTN_FWD, clock);
        let knobs = super::super::tuning::current();
        let residuals: Vec<Vec<f32>> = (inputs.iter().zip(&attention))
            .map(|(input, attention)| {
                (input.iter().zip(&attention.output))
                    .map(|(x, o)| x + knobs.attention_mix * o)
                    .collect()
            })
            .collect();
        let normalized = (residuals.iter())
            .map(|u| norm::rms(u))
            .collect::<Result<Vec<_>>>()?;
        let clock = tile_lap(NORM_ROUTE, clock);
        let pulses = self.pulse_batch(&normalized, &histories)?;
        let clock = tile_lap(PULSE_FWD, clock);
        let ffns = self.ffn_batch(&normalized, &pulses, (&inputs, &memories, &histories))?;
        let clock = tile_lap(FFN_FWD, clock);
        let d = self.geometry.width;
        let parts = attention.into_iter().zip(normalized).zip(ffns).zip(pulses);
        let visits = parts
            .zip(residuals)
            .map(|((((attention, normalized), ffn), pulse), u)| {
                let output: Vec<_> = (u.iter().enumerate())
                    .map(|(j, u)| u + 0.25 * (pulse.gain(j) * ffn.output[j] + pulse.shift(j, d)))
                    .collect();
                norm::finite(&output)?;
                let output_norm = if knobs.connected && knobs.visit_norm {
                    Some(norm::rms(&output)?)
                } else {
                    None
                };
                let cache = Cache {
                    attention,
                    normalized,
                    ffn,
                    pulse,
                    output,
                    output_norm,
                };
                Ok((Self::visit(&cache), cache))
            });
        let visits = visits.collect::<Result<Vec<_>>>();
        tile_lap(NORM_ROUTE, clock);
        visits
    }

    /// `pulse::forward` for every position.
    fn pulse_batch(
        &self,
        normalized: &[norm::Rms],
        histories: &[&[f32]],
    ) -> Result<Vec<pulse::Cache>> {
        let (d, n) = (self.geometry.width, normalized.len());
        let features: Vec<Vec<f32>> = (normalized.iter().zip(histories))
            .map(|(rms, history)| rms.values.iter().chain(*history).copied().collect())
            .collect();
        let context = vec![(2.0 * d as f32).sqrt().recip(); n];
        let mut latents = self.project_batch(U, &refs(&features), &context)?;
        for value in latents.iter_mut().flatten() {
            *value = value.tanh();
        }
        let heads = self.project_batch(P, &refs(&latents), &vec![(d as f32).sqrt().recip(); n])?;
        Ok((features.into_iter().zip(latents).zip(heads))
            .map(|((features, latent), heads)| pulse::Cache {
                features,
                latent,
                heads,
            })
            .collect())
    }

    /// The host branch of `ffn::forward_visit` for every position.
    fn ffn_batch(
        &self,
        normalized: &[norm::Rms],
        pulses: &[pulse::Cache],
        (inputs, memories, histories): (&[&[f32]], &[&[f32]], &[&[f32]]),
    ) -> Result<Vec<ffn::Cache>> {
        let (d, m, n) = (self.geometry.width, self.geometry.ffn, normalized.len());
        let scale = vec![(d as f32).sqrt().recip(); n];
        let rows: Vec<&[f32]> = normalized.iter().map(|rms| rms.values.as_slice()).collect();
        let mut gates = self.project_batch(G, &rows, &scale)?;
        let preactivations = self.project_batch(A, &rows, &scale)?;
        let mut parts = Vec::with_capacity(n);
        for (p, (gate, preactivation)) in gates.iter_mut().zip(preactivations).enumerate() {
            for value in gate.iter_mut() {
                *value = if *value >= 0.0 {
                    1.0 / (1.0 + (-*value).exp())
                } else {
                    let e = value.exp();
                    e / (1.0 + e)
                };
            }
            let controls = pulses[p].curve_controls();
            let mut curved = Vec::with_capacity(m);
            for (j, &z) in preactivation.iter().enumerate() {
                curved.push(curve(self, j, z, &controls)?.0);
            }
            let visit_seed = ffn::seed(self.id, d, inputs[p], memories[p], histories[p]);
            let (mask, down_scale) = ffn::slice_mask(m, self.id, visit_seed);
            let product: Vec<_> = (gate.iter().zip(&curved).zip(&mask))
                .map(|((g, c), w)| g * c * w)
                .collect();
            parts.push((preactivation, curved, product, controls, mask, down_scale));
        }
        let products: Vec<&[f32]> = parts.iter().map(|part| part.2.as_slice()).collect();
        let scales: Vec<f32> = parts.iter().map(|part| part.5).collect();
        let outputs = self.project_batch(DOWN, &products, &scales)?;
        let parts = gates.into_iter().zip(parts).zip(outputs);
        Ok(parts
            .map(
                |((gate, (preactivation, curved, product, controls, mask, down_scale)), output)| {
                    ffn::Cache {
                        gate,
                        preactivation,
                        curved,
                        product,
                        output,
                        controls,
                        mask,
                        down_scale,
                    }
                },
            )
            .collect())
    }
}
