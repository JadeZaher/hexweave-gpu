//! A visit's two-phase adjoint with window-row and deep-row sinks; see STUDY.md.

use super::super::connected_phase_clock::{self as clock, tile_lap};
use super::{attention, ffn, norm, pulse, routing, Cache, Tile, TileGradients};
use anyhow::{ensure, Result};
use std::time::Instant;

impl Tile {
    /// `backward_with_cache` with window-row and deep-row adjoint sinks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn backward_rows(
        &self,
        cache: &Cache,
        memory: &[f32],
        history: &[f32],
        upstream: &[f32],
        (prefix_adjoint, deep_adjoint): (
            Option<&mut [f32]>,
            Option<super::super::attention_reverse::DeepSink<'_>>,
        ),
        mut gradients: Option<&mut TileGradients>,
        policy: Option<(usize, f32)>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let started = Instant::now();
        norm::vector(upstream, self.geometry.width)?;
        if let Some(prefix) = prefix_adjoint.as_deref() {
            norm::vector(prefix, memory.len())?;
        }
        if let Some(gradient) = gradients.as_deref() {
            gradient.validate(self.geometry, self.topology, self.id)?;
        }
        let started = tile_lap(clock::GRAD_OBJECT, started);
        ensure!(
            policy.is_none() || gradients.is_some(),
            "policy needs a parameter sink"
        );
        // Below, `upstream` is the raw-output adjoint: post-visit normalization comes first.
        let raw = cache.raw_adjoint(upstream)?;
        let upstream: &[f32] = &raw;
        let ffn_adjoint: Vec<_> = upstream
            .iter()
            .enumerate()
            .map(|(j, b)| 0.25 * cache.pulse.gain(j) * b)
            .collect();
        let started = tile_lap(clock::NORM_ROUTE, started);
        let (mut normalized_adjoint, curve_adjoint) = ffn::backward(
            self,
            &cache.normalized.values,
            &cache.ffn,
            &ffn_adjoint,
            gradients.as_deref_mut(),
        )?;
        let started = tile_lap(clock::FFN_BWD, started);
        let mut pulse_adjoint = pulse::backward(
            self,
            &cache.pulse,
            &cache.ffn.output,
            upstream,
            &curve_adjoint,
            gradients.as_deref_mut(),
        )?;
        let started = tile_lap(clock::PULSE_BWD, started);
        let history_adjoint = pulse_adjoint.split_off(self.geometry.width);
        norm::add(&mut normalized_adjoint, &pulse_adjoint)?;
        let mut attention_adjoint = norm::backward(
            &cache.normalized.values,
            cache.normalized.inverse,
            &normalized_adjoint,
        )?;
        norm::add(&mut attention_adjoint, upstream)?;
        let result = attention::backward_rows(
            self,
            memory,
            &cache.attention,
            &attention_adjoint,
            (prefix_adjoint, deep_adjoint),
            gradients.as_deref_mut(),
        )?;
        // Route credit is detached: it changes parameters, not the returned input correction.
        if let (Some((selected, advantage)), Some(gradient)) = (policy, gradients.as_deref_mut()) {
            routing::policy(
                self,
                cache.visible(),
                &cache.pulse.heads,
                &cache.pulse.latent,
                history,
                selected,
                advantage,
                gradient,
            )?;
        }
        let started = tile_lap(clock::ATTN_BWD, started);
        if let Some(gradient) = gradients {
            gradient.validate(self.geometry, self.topology, self.id)?;
        }
        tile_lap(clock::GRAD_OBJECT, started);
        Ok((result, history_adjoint))
    }
}
