//! One routed attention/FFN/modulation block and its two-phase adjoint; see STUDY.md.

use super::connected_phase_clock::{tile_lap, ATTN_FWD, FFN_FWD, NORM_ROUTE, PULSE_FWD};
use super::geometry::{Geometry, Topology, EVIDENCE_RULE, MATRIX_COUNT};
use super::tile_gradients::TileGradients;
use super::{attention, ffn, norm, pulse, routing};
use crate::ternary::{Evidence, TernaryMatrix};
use anyhow::{ensure, Context, Result};
pub(super) use cache::Cache;

#[path = "tile_cache.rs"]
mod cache;

#[path = "tile_deep.rs"]
mod deep;

#[path = "tile_reverse.rs"]
mod reverse;
pub(super) use reverse::Reach;

#[path = "tile_batch.rs"]
mod batch;
pub(super) use batch::{Reverse, Visit};

#[path = "tile_batch_reverse.rs"]
mod batch_reverse;

#[derive(Clone)]
pub(super) struct Tile {
    pub geometry: Geometry,
    /// The run's mesh; the tile's route count comes from it.
    pub topology: &'static Topology,
    pub id: usize,
    pub version: u64,
    pub weights: Option<super::connected_precision::Weights>,
    pub matrices: [TernaryMatrix; MATRIX_COUNT],
    /// Trace memory (`memory_kind: trace`), FP32 and outside any precision view.
    pub traces: Option<Box<super::connected_trace::Traces>>,
    /// Deep-row gate and type vector (`connected.deep_rows`), FP32 and outside any precision view.
    pub deep: Option<Box<super::connected_deep::Gate>>,
}

pub(super) struct Forward {
    /// Next state; RMS 1 under connected `visit_norm` (post-visit normalization), raw otherwise.
    pub output: Vec<f32>,
    /// RMS of the raw output before post-visit normalization (`1/inverse` when normalized).
    pub raw_rms: f32,
    #[allow(dead_code)]
    pub latent: Vec<f32>,
    pub heads: Vec<f32>,
    /// Fraction of FFN preactivations beyond the outer knots (|z| > 2) on this forward.
    pub knot_overflow: f32,
}

impl Tile {
    pub fn new(
        geometry: Geometry,
        topology: &'static Topology,
        id: usize,
        seed: u64,
    ) -> Result<Self> {
        geometry.validate()?;
        let shapes = geometry.shapes(topology, id)?;
        let base = seed
            .wrapping_add(16)
            .wrapping_add((id as u64).wrapping_mul(16));
        let mut matrices = Vec::with_capacity(MATRIX_COUNT);
        for (offset, (rows, cols)) in shapes.into_iter().enumerate() {
            matrices.push(TernaryMatrix::new(
                rows,
                cols,
                base.wrapping_add(offset as u64),
            )?);
        }
        Ok(Self {
            geometry,
            topology,
            weights: None,
            id,
            version: 0,
            matrices: matrices
                .try_into()
                .map_err(|_| anyhow::anyhow!("tile matrix count"))?,
            traces: None,
            deep: None,
        })
    }

    pub fn from_packed(
        geometry: Geometry,
        topology: &'static Topology,
        id: usize,
        version: u64,
        packed: &[Vec<u8>],
        evidence_rule: &str,
    ) -> Result<Self> {
        geometry.validate()?;
        ensure!(
            packed.len() == MATRIX_COUNT && evidence_rule == EVIDENCE_RULE,
            "tile state schema mismatch"
        );
        let mut matrices = Vec::with_capacity(MATRIX_COUNT);
        for ((rows, cols), bytes) in geometry.shapes(topology, id)?.into_iter().zip(packed) {
            matrices.push(TernaryMatrix::from_packed(rows, cols, bytes)?);
        }
        Ok(Self {
            geometry,
            topology,
            weights: None,
            id,
            version,
            matrices: matrices
                .try_into()
                .map_err(|_| anyhow::anyhow!("tile matrix count"))?,
            traces: None,
            deep: None,
        })
    }

    /// Legal route actions of this tile: one per mesh neighbour plus halt.
    pub fn routes(&self) -> Result<usize> {
        self.topology.routes(self.id)
    }

    /// This tile's matrix shapes.
    pub fn shapes(&self) -> Result<[(usize, usize); MATRIX_COUNT]> {
        self.geometry.shapes(self.topology, self.id)
    }

    pub fn packed(&self) -> [&[u8]; MATRIX_COUNT] {
        std::array::from_fn(|index| self.matrices[index].packed_bytes())
    }

    /// Return the next state and routing features, discarding the internal activation cache.
    pub fn forward(&self, input: &[f32], memory: &[f32], history: &[f32]) -> Result<Forward> {
        Ok(self.forward_cached(input, memory, history)?.0)
    }

    /// Return both the next state and the activation cache so backward can skip recomputation.
    pub(super) fn forward_cached(
        &self,
        input: &[f32],
        memory: &[f32],
        history: &[f32],
    ) -> Result<(Forward, Cache)> {
        let cache = self.cache(input, memory, Default::default(), history)?;
        Ok((Self::visit(&cache), cache))
    }

    /// The visible result of a cached visit.
    fn visit(cache: &Cache) -> Forward {
        Forward {
            knot_overflow: cache.ffn.knot_overflow(),
            raw_rms: cache.raw_rms(),
            output: cache
                .output_norm
                .as_ref()
                .map_or_else(|| cache.output.clone(), |rms| rms.values.clone()),
            latent: cache.pulse.latent.clone(),
            heads: cache.pulse.heads.clone(),
        }
    }

    pub fn route(
        &self,
        forward: &Forward,
        history: &[f32],
        random: &mut Option<u64>,
    ) -> Result<usize> {
        routing::choose(&self.route_probabilities(forward, history)?, random)
    }

    /// The route policy over neighbour-then-halt actions, halt removed under `no_halt`.
    pub fn route_probabilities(&self, forward: &Forward, history: &[f32]) -> Result<Vec<f32>> {
        let mut probabilities =
            routing::probabilities(self, &forward.output, &forward.heads, history)?;
        if super::tuning::current().no_halt {
            let halt = probabilities.len() - 1;
            probabilities[halt] = 0.0;
            let total: f32 = probabilities.iter().sum();
            probabilities.iter_mut().for_each(|p| *p /= total);
        }
        Ok(probabilities)
    }

    /// Replay one frozen frame; prefix and parameter sinks select the anchor phase.
    #[allow(clippy::too_many_arguments)]
    pub fn backward(
        &self,
        input: &[f32],
        memory: &[f32],
        history: &[f32],
        upstream: &[f32],
        prefix_adjoint: Option<&mut [f32]>,
        gradients: Option<&mut TileGradients>,
        policy: Option<(usize, f32)>,
    ) -> Result<Vec<f32>> {
        let cache = self.cache(input, memory, Default::default(), history)?;
        Ok(self
            .backward_with_cache(
                &cache,
                input,
                memory,
                history,
                upstream,
                prefix_adjoint,
                gradients,
                policy,
            )?
            .0)
    }

    /// Differentiate one frozen frame reusing its saved `Cache`; returns the input adjoint and
    /// the pulse-path history adjoint (router and slice hash give the history no credit).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn backward_with_cache(
        &self,
        cache: &Cache,
        _input: &[f32],
        memory: &[f32],
        history: &[f32],
        upstream: &[f32],
        prefix_adjoint: Option<&mut [f32]>,
        gradients: Option<&mut TileGradients>,
        policy: Option<(usize, f32)>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let sinks = (prefix_adjoint, None);
        self.backward_rows(cache, memory, history, upstream, sinks, gradients, policy)
    }

    pub fn apply(&mut self, gradients: &TileGradients) -> Result<[usize; MATRIX_COUNT]> {
        gradients.validate(self.geometry, self.topology, self.id)?;
        let next = self
            .version
            .checked_add(1)
            .context("tile version overflow")?;
        let knobs = super::tuning::current();
        let mut transitions = [0; MATRIX_COUNT];
        for (index, (matrix, gradient)) in
            self.matrices.iter_mut().zip(&gradients.values).enumerate()
        {
            transitions[index] = match knobs.rate(index) {
                Some(rate) => super::tuning::update(
                    &knobs,
                    rate,
                    (self.id, index),
                    self.topology.tiles(),
                    matrix,
                    gradient,
                )?,
                None => matrix.apply_gradient(&mut Evidence::new(matrix.len())?, gradient, 1)?,
            };
        }
        // Versions track packed-trit changes; latent Adam can advance without a version bump.
        if transitions.iter().any(|&count| count > 0) {
            self.version = next;
        }
        Ok(transitions)
    }

    /// Attention, gated FFN, gain/shift, then post-visit RMS normalization (connected `visit_norm`).
    /// `deep` rows (newest first) are attended after the window; the FFN slice hash sees only
    /// the window (CONNECTED.md §Deep rows).
    fn cache(
        &self,
        input: &[f32],
        memory: &[f32],
        deep: super::attention::DeepRows,
        history: &[f32],
    ) -> Result<Cache> {
        let clock = std::time::Instant::now();
        let d = self.geometry.width;
        self.check_visit(input, memory, &deep.rows, history)?;
        let clock = tile_lap(NORM_ROUTE, clock);
        let attention = attention::forward_rows(self, input, memory, deep)?;
        let clock = tile_lap(ATTN_FWD, clock);
        let knobs = super::tuning::current();
        let u: Vec<_> = input
            .iter()
            .zip(&attention.output)
            .map(|(x, o)| x + knobs.attention_mix * o)
            .collect();
        let normalized = norm::rms(&u)?;
        let clock = tile_lap(NORM_ROUTE, clock);
        let pulse = pulse::forward(self, &normalized.values, history)?;
        let clock = tile_lap(PULSE_FWD, clock);
        let ffn = ffn::forward_visit(
            self,
            &normalized.values,
            pulse.curve_controls(),
            input,
            memory,
            history,
        )?;
        let clock = tile_lap(FFN_FWD, clock);
        let output: Vec<_> = u
            .iter()
            .enumerate()
            .map(|(j, u)| u + 0.25 * (pulse.gain(j) * ffn.output[j] + pulse.shift(j, d)))
            .collect();
        norm::finite(&output)?;
        let output_norm = if knobs.connected && knobs.visit_norm {
            Some(norm::rms(&output)?)
        } else {
            None
        };
        tile_lap(NORM_ROUTE, clock);
        Ok(Cache {
            attention,
            normalized,
            ffn,
            pulse,
            output,
            output_norm,
        })
    }
}
