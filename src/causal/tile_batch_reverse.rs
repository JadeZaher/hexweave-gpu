//! A loaded tile's backward for N positions at once with direct gradient accumulation, bitwise
//! equal to N `backward_rows` visits summed in order; see CONNECTED.md §Batched visits.

use super::super::attention_batch::{self, Sinks};
use super::super::connected_phase_clock::{self as clock, tile_lap};
use super::super::ffn::{curve, interpolation};
use super::super::norm;
use super::super::tile_gradients::{accumulate_outer, TileGradients, A, CURVE, DOWN, G, P, U};
use super::batch::{refs, Reverse};
use super::{Cache, Tile};
use anyhow::Result;
use std::time::Instant;

impl Tile {
    /// `backward_rows` without policy for every position; weight terms add straight into `sum`
    /// in position order. Returns each position's input and history adjoints.
    pub(in crate::causal) fn backward_batch(
        &self,
        mut jobs: Vec<Reverse<'_>>,
        mut sum: Option<&mut TileGradients>,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        let started = Instant::now();
        let d = self.geometry.width;
        for job in &jobs {
            norm::vector(job.upstream, d)?;
            if let Some(prefix) = job.prefix.as_deref() {
                norm::vector(prefix, job.memory.len())?;
            }
        }
        let caches: Vec<&Cache> = jobs.iter().map(|job| job.cache).collect();
        let raws = (jobs.iter())
            .map(|job| Ok(job.cache.raw_adjoint(job.upstream)?.into_owned()))
            .collect::<Result<Vec<_>>>()?;
        let ffn_adjoints: Vec<Vec<f32>> = (raws.iter().zip(&caches))
            .map(|(raw, cache)| {
                (raw.iter().enumerate())
                    .map(|(j, b)| 0.25 * cache.pulse.gain(j) * b)
                    .collect()
            })
            .collect();
        let started = tile_lap(clock::NORM_ROUTE, started);
        let (mut normalized, curves) =
            self.ffn_backward_batch(&caches, &ffn_adjoints, sum.as_deref_mut())?;
        let started = tile_lap(clock::FFN_BWD, started);
        let pulses = self.pulse_backward_batch(&caches, &raws, &curves, sum.as_deref_mut())?;
        let started = tile_lap(clock::PULSE_BWD, started);
        let mut histories = Vec::with_capacity(jobs.len());
        let mut adjoints = Vec::with_capacity(jobs.len());
        for (((normalized, mut pulse), cache), raw) in
            normalized.iter_mut().zip(pulses).zip(&caches).zip(&raws)
        {
            histories.push(pulse.split_off(d));
            norm::add(normalized, &pulse)?;
            let rms = &cache.normalized;
            let mut adjoint = norm::backward(&rms.values, rms.inverse, normalized)?;
            norm::add(&mut adjoint, raw)?;
            adjoints.push(adjoint);
        }
        let started = tile_lap(clock::NORM_ROUTE, started);
        let memories: Vec<&[f32]> = jobs.iter().map(|job| job.memory).collect();
        let attention: Vec<_> = caches.iter().map(|cache| &cache.attention).collect();
        let mut sinks: Vec<Sinks<'_>> = (jobs.iter_mut())
            .map(|job| (job.prefix.take(), job.deep.take()))
            .collect();
        let context = (memories.as_slice(), attention.as_slice());
        let results = attention_batch::backward(self, context, &adjoints, &mut sinks, sum)?;
        tile_lap(clock::ATTN_BWD, started);
        Ok(results.into_iter().zip(histories).collect())
    }

    /// `ffn::backward` for every position: normalized-state adjoints and curve-control adjoints.
    fn ffn_backward_batch(
        &self,
        caches: &[&Cache],
        upstreams: &[Vec<f32>],
        mut sum: Option<&mut TileGradients>,
    ) -> Result<(Vec<Vec<f32>>, Vec<[f32; 3]>)> {
        let (d, m, n) = (self.geometry.width, self.geometry.ffn, caches.len());
        let scale = (d as f32).sqrt().recip();
        let down_scales: Vec<f32> = caches.iter().map(|cache| cache.ffn.down_scale).collect();
        let products = self.transpose_batch(DOWN, &refs(upstreams), &down_scales)?;
        let (mut gates, mut preactivations) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut controls = Vec::with_capacity(n);
        for ((product_adjoint, cache), upstream) in products.iter().zip(caches).zip(upstreams) {
            let (ffn, normalized) = (&cache.ffn, &cache.normalized.values);
            let mut gate_adjoint = vec![0.0; m];
            let mut preactivation_adjoint = vec![0.0; m];
            let mut control_adjoint = [0.0; 3];
            for j in 0..m {
                let masked_adjoint = product_adjoint[j] * ffn.mask[j];
                gate_adjoint[j] =
                    masked_adjoint * ffn.curved[j] * ffn.gate[j] * (1.0 - ffn.gate[j]);
                let curve_adjoint = masked_adjoint * ffn.gate[j];
                preactivation_adjoint[j] =
                    curve_adjoint * curve(self, j, ffn.preactivation[j], &ffn.controls)?.1;
                let (segment, fraction, _) = interpolation(ffn.preactivation[j]);
                control_adjoint[segment] += curve_adjoint * (1.0 - fraction);
                control_adjoint[segment + 1] += curve_adjoint * fraction;
                if let Some(sum) = sum.as_deref_mut() {
                    sum.values[CURVE][segment * m + j] += curve_adjoint * (1.0 - fraction) * 0.25;
                    sum.values[CURVE][(segment + 1) * m + j] += curve_adjoint * fraction * 0.25;
                }
            }
            let queued = sum.is_some()
                && super::super::gpu_live::try_queue_backward(
                    self,
                    normalized,
                    &ffn.product,
                    ffn.down_scale,
                    upstream,
                    &gate_adjoint,
                    &preactivation_adjoint,
                    scale,
                )?;
            if let (false, Some(sum)) = (queued, sum.as_deref_mut()) {
                accumulate_outer(
                    &mut sum.values[DOWN],
                    upstream,
                    &ffn.product,
                    ffn.down_scale,
                )?;
                accumulate_outer(&mut sum.values[G], &gate_adjoint, normalized, scale)?;
                accumulate_outer(
                    &mut sum.values[A],
                    &preactivation_adjoint,
                    normalized,
                    scale,
                )?;
            }
            gates.push(gate_adjoint);
            preactivations.push(preactivation_adjoint);
            controls.push(control_adjoint);
        }
        let scales = vec![scale; n];
        let mut results = self.transpose_batch(G, &refs(&gates), &scales)?;
        let extras = self.transpose_batch(A, &refs(&preactivations), &scales)?;
        for (result, extra) in results.iter_mut().zip(&extras) {
            norm::add(result, extra)?;
        }
        Ok((results, controls))
    }

    /// `pulse::backward` for every position: state-then-history adjoints of the pulse features.
    fn pulse_backward_batch(
        &self,
        caches: &[&Cache],
        upstreams: &[Vec<f32>],
        curves: &[[f32; 3]],
        mut sum: Option<&mut TileGradients>,
    ) -> Result<Vec<Vec<f32>>> {
        let (d, n) = (self.geometry.width, caches.len());
        let connected = super::super::tuning::current().connected;
        let mut heads = Vec::with_capacity(n);
        for ((cache, upstream), curve_adjoint) in caches.iter().zip(upstreams).zip(curves) {
            let (pulse, ffn) = (&cache.pulse, &cache.ffn.output);
            let mut heads_adjoint = vec![0.0; pulse.heads.len()];
            for j in 0..d {
                heads_adjoint[j] =
                    0.25 * ffn[j] * upstream[j] * 0.125 * (1.0 - pulse.heads[j].tanh().powi(2));
                heads_adjoint[d + j] =
                    0.25 * upstream[j] * 0.125 * (1.0 - pulse.heads[d + j].tanh().powi(2));
            }
            if connected {
                for k in 0..3 {
                    heads_adjoint[k] +=
                        curve_adjoint[k] * 0.125 * (1.0 - pulse.heads[k].tanh().powi(2));
                }
            }
            heads.push(heads_adjoint);
        }
        let scale = (d as f32).sqrt().recip();
        if let Some(sum) = sum.as_deref_mut() {
            for (heads_adjoint, cache) in heads.iter().zip(caches) {
                accumulate_outer(
                    &mut sum.values[P],
                    heads_adjoint,
                    &cache.pulse.latent,
                    scale,
                )?;
            }
        }
        let mut latents = self.transpose_batch(P, &refs(&heads), &vec![scale; n])?;
        for (latent_adjoint, cache) in latents.iter_mut().zip(caches) {
            for (value, &latent) in latent_adjoint.iter_mut().zip(&cache.pulse.latent) {
                *value *= 1.0 - latent * latent;
            }
        }
        let context_scale = (2.0 * d as f32).sqrt().recip();
        if let Some(sum) = sum {
            for (latent_adjoint, cache) in latents.iter().zip(caches) {
                let features = &cache.pulse.features;
                accumulate_outer(&mut sum.values[U], latent_adjoint, features, context_scale)?;
            }
        }
        self.transpose_batch(U, &refs(&latents), &vec![context_scale; n])
    }
}
