//! A visit that also attends deep rows (earlier positions' previous-tile outputs); see
//! CONNECTED.md §Deep rows.

use super::{Cache, Forward, Tile, TileGradients};
use anyhow::Result;

impl Tile {
    /// `forward_cached` attending `deep` rows (newest first) after the window rows, their
    /// softmax weights scaled by the mass `gate` (exactly `forward_cached` at gate 0).
    pub(in crate::causal) fn forward_deep(
        &self,
        input: &[f32],
        memory: &[f32],
        deep: impl Into<super::super::attention::DeepRows>,
        history: &[f32],
    ) -> Result<(Forward, Cache)> {
        let cache = self.cache(input, memory, deep.into(), history)?;
        Ok((Self::visit(&cache), cache))
    }

    /// `backward_with_cache` that also adds the deep rows' adjoints into `deep_adjoint` and the
    /// mass gate's gradient into `gate_gradient`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::causal) fn backward_deep(
        &self,
        cache: &Cache,
        memory: &[f32],
        history: &[f32],
        upstream: &[f32],
        prefix_adjoint: Option<&mut [f32]>,
        (deep_adjoint, gate_gradient): (&mut [f32], &mut f64),
        gradients: Option<&mut TileGradients>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let sink = super::super::attention_reverse::DeepSink {
            rows: deep_adjoint,
            gate: gate_gradient,
        };
        let sinks = (prefix_adjoint, Some(sink));
        self.backward_rows(cache, memory, history, upstream, sinks, gradients, None)
    }

    /// The deep rows this visit attended (empty without deep rows).
    pub(in crate::causal) fn deep_rows(cache: &Cache) -> &[f32] {
        &cache.attention.deep
    }

    /// The visit's attention cache (exp/farsignal auxiliary loss).
    pub(in crate::causal) fn attention_cache(cache: &Cache) -> &super::super::attention::Cache {
        &cache.attention
    }

    /// Each open deep row's attention probability, averaged over heads (empty at gate 0).
    pub(in crate::causal) fn deep_weights(&self, cache: &Cache, shallow: usize) -> Vec<f32> {
        let probabilities = &cache.attention.probabilities;
        let heads = self.geometry.heads.max(1);
        debug_assert!(probabilities.len() % heads == 0, "probabilities are heads x rows");
        let length = probabilities.len() / heads;
        (shallow..length)
            .map(|row| (0..heads).map(|h| probabilities[h * length + row]).sum::<f32>() / heads as f32)
            .collect()
    }

    /// Share of the attention probability mass on the deep rows, averaged over heads.
    pub(in crate::causal) fn deep_mass(&self, cache: &Cache, shallow: usize) -> f64 {
        let probabilities = &cache.attention.probabilities;
        let heads = self.geometry.heads;
        let length = probabilities.len() / heads.max(1);
        if length == shallow {
            return 0.0;
        }
        let deep: f64 = (0..heads)
            .flat_map(|head| &probabilities[head * length + shallow..(head + 1) * length])
            .map(|p| f64::from(*p))
            .sum();
        deep / heads as f64
    }
}
