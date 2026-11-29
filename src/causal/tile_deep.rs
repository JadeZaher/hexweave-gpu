//! A visit that also attends deep rows (earlier positions' previous-tile outputs); see
//! CONNECTED.md §Deep rows.

use super::{Cache, Forward, Tile, TileGradients};
use anyhow::Result;

impl Tile {
    /// `forward_cached` attending `deep` rows (newest first) after the window rows.
    pub(in crate::causal) fn forward_deep(
        &self,
        input: &[f32],
        memory: &[f32],
        deep: Vec<f32>,
        history: &[f32],
    ) -> Result<(Forward, Cache)> {
        let cache = self.cache(input, memory, deep, history)?;
        Ok((Self::visit(&cache), cache))
    }

    /// `backward_with_cache` that also adds the deep rows' adjoints into `deep_adjoint`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::causal) fn backward_deep(
        &self,
        cache: &Cache,
        memory: &[f32],
        history: &[f32],
        upstream: &[f32],
        prefix_adjoint: Option<&mut [f32]>,
        deep_adjoint: &mut [f32],
        gradients: Option<&mut TileGradients>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let sinks = (prefix_adjoint, Some(deep_adjoint));
        self.backward_rows(cache, memory, history, upstream, sinks, gradients, None)
    }

    /// The deep rows this visit attended (empty without deep rows).
    pub(in crate::causal) fn deep_rows(cache: &Cache) -> &[f32] {
        &cache.attention.deep
    }

    /// Share of the attention probability mass on the deep rows, averaged over heads.
    pub(in crate::causal) fn deep_mass(&self, cache: &Cache, shallow: usize) -> f64 {
        let probabilities = &cache.attention.probabilities;
        let heads = self.geometry.heads;
        let length = probabilities.len() / heads.max(1);
        let deep: f64 = (0..heads)
            .flat_map(|head| &probabilities[head * length + shallow..(head + 1) * length])
            .map(|p| f64::from(*p))
            .sum();
        deep / heads as f64
    }
}
