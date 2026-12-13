//! Persistent per-coordinate evidence counters and the D5 trit step; see CONNECTED.md §D5.

use super::super::connected_state::State;
use super::super::connected_update::UpdateMetrics;
use super::super::shared::Shared;
use super::{sign, EvidenceOptions};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

/// Evidence record schema; a load of any other value is refused.
const SCHEMA: u32 = 1;

/// σ_g² EMA weight after the first observation.
const SIGMA_RATE: f64 = 0.01;

/// Smallest learned slope as a fraction of its configured slope (keeps f_θ strictly monotone).
const SLOPE_FLOOR: f32 = 0.05;

/// Checkpointed D5 state for every coordinate of E.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::causal) struct Evidence {
    schema: u32,
    /// c_k.
    pub counters: Vec<f32>,
    /// Anchors since coordinate k last stepped (saturating).
    pub ages: Vec<u32>,
    /// Running mean square of g (σ_g²) and the anchors folded into it.
    pub sigma_square: f64,
    pub observations: u64,
    /// Learned segment slopes of f_θ (the knots), shrunk by the reversal penalty.
    pub slopes: Vec<f32>,
    /// Anchor, direction and curve segment of each coordinate's last step (direction 0: none).
    last_anchor: Vec<u64>,
    last_sign: Vec<i8>,
    last_segment: Vec<u8>,
}

/// Per-anchor ρ (trust) and G (Lambert gain) multipliers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::causal) struct Weights {
    pub rho: f32,
    pub gain: f32,
}

impl Weights {
    pub const UNIT: Self = Self {
        rho: 1.0,
        gain: 1.0,
    };
}

impl Evidence {
    pub fn fresh(len: usize, options: &EvidenceOptions) -> Self {
        Self {
            schema: SCHEMA,
            counters: vec![0.0; len],
            ages: vec![0; len],
            sigma_square: 0.0,
            observations: 0,
            slopes: options.knots.slopes(),
            last_anchor: vec![0; len],
            last_sign: vec![0; len],
            last_segment: vec![0; len],
        }
    }

    /// Refuses another schema, coordinate count or knot count.
    pub fn check(&self, len: usize, options: &EvidenceOptions) -> Result<()> {
        ensure!(
            self.schema == SCHEMA,
            "embedding evidence schema {} is not {SCHEMA}; refusing to load",
            self.schema
        );
        ensure!(
            [
                self.counters.len(),
                self.ages.len(),
                self.last_anchor.len(),
                self.last_sign.len(),
                self.last_segment.len()
            ]
            .iter()
            .all(|&n| n == len)
                && self.slopes.len() == options.knots.points().len(),
            "embedding evidence shape mismatch"
        );
        ensure!(
            self.counters.iter().all(|c| c.is_finite())
                && self.slopes.iter().all(|s| s.is_finite() && *s > 0.0)
                && self.sigma_square.is_finite()
                && self.sigma_square >= 0.0
                && self.last_sign.iter().all(|s| (-1..=1).contains(s))
                && self
                    .last_segment
                    .iter()
                    .all(|&s| usize::from(s) < self.slopes.len()),
            "embedding evidence values invalid"
        );
        Ok(())
    }

    /// One anchor of the D5 rule on the per-coordinate `gradient` (see CONNECTED.md §D5).
    pub fn apply(
        &mut self,
        shared: &mut Shared,
        gradient: &[f32],
        weights: Weights,
        options: &EvidenceOptions,
        anchor: u64,
    ) -> Result<UpdateMetrics> {
        super::super::norm::vector(gradient, shared.embedding.len())?;
        ensure!(
            self.counters.len() == gradient.len(),
            "evidence length mismatch"
        );
        let sigma = self.observe_scale(gradient);
        let mut outcomes = vec![[0u32; 2]; self.slopes.len()];
        let (mut crossings, mut transitions) = (0usize, 0usize);
        for (k, &g) in gradient.iter().enumerate() {
            let signal = if sigma > 0.0 {
                weights.rho * (-g) / sigma
            } else {
                0.0
            };
            let (drive, segment) = options.drive(&self.slopes, signal);
            let counter = &mut self.counters[k];
            if options.reset_each_step {
                *counter = 0.0;
            } else if options.decay_base > 0.0 {
                *counter *= 1.0 - 1.0 / (options.decay_base + self.ages[k] as f32);
            }
            *counter += weights.gain * drive;
            if counter.abs() < options.theta {
                self.ages[k] = self.ages[k].saturating_add(1);
                continue;
            }
            let direction = sign(*counter) as i8;
            *counter = 0.0;
            self.ages[k] = 0;
            crossings += 1;
            let before = shared.embedding.value(k)?;
            transitions += usize::from(
                shared
                    .embedding
                    .replace(k, (before + direction).clamp(-1, 1))?,
            );
            if let Some((segment, reversed)) = self.outcome(k, direction, anchor, options) {
                outcomes[segment][usize::from(reversed)] += 1;
            }
            (self.last_anchor[k], self.last_sign[k]) = (anchor, direction);
            self.last_segment[k] = u8::try_from(segment)?;
        }
        if options.reversal_penalty > 0.0 {
            self.credit_slopes(&outcomes, options);
        }
        if transitions > 0 {
            shared.version = shared
                .version
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("shared version overflow"))?;
        }
        let nonzero = (0..shared.embedding.len())
            .filter(|&k| shared.embedding.value(k).is_ok_and(|v| v != 0))
            .count();
        Ok(UpdateMetrics {
            transitions,
            base_norm: (crossings as f64).sqrt(),
            applied_norm: (transitions as f64).sqrt(),
            gain: weights.gain,
            opposed_momentum: 0,
            max_rms: (nonzero as f64 / gradient.len() as f64).sqrt(),
            weight_norm: (nonzero as f64).sqrt(),
        })
    }

    /// Folds this anchor's mean square into σ_g² and returns σ_g.
    fn observe_scale(&mut self, gradient: &[f32]) -> f32 {
        let mean_square =
            gradient.iter().map(|g| f64::from(*g).powi(2)).sum::<f64>() / gradient.len() as f64;
        self.sigma_square = if self.observations == 0 {
            mean_square
        } else {
            (1.0 - SIGMA_RATE) * self.sigma_square + SIGMA_RATE * mean_square
        };
        self.observations += 1;
        self.sigma_square.sqrt() as f32
    }

    /// The segment of k's previous step and whether this step reverses it within T.
    fn outcome(
        &self,
        k: usize,
        direction: i8,
        anchor: u64,
        options: &EvidenceOptions,
    ) -> Option<(usize, bool)> {
        let last = self.last_sign[k];
        let window = u64::from(options.loss_credit_delay);
        (last != 0).then(|| {
            let recent = anchor.saturating_sub(self.last_anchor[k]) <= window;
            (
                usize::from(self.last_segment[k]),
                last == -direction && recent,
            )
        })
    }

    /// Reversal penalty per anchor: with reversed fraction r of a segment's judged steps,
    /// `slope *= 1 - p*r` (floored), then relax toward the configured slope by `p*(1-r)`.
    fn credit_slopes(&mut self, outcomes: &[[u32; 2]], options: &EvidenceOptions) {
        let penalty = options.reversal_penalty;
        let initial = options.knots.slopes();
        for ((slope, &[kept, reversed]), start) in self.slopes.iter_mut().zip(outcomes).zip(initial)
        {
            let judged = kept + reversed;
            if judged == 0 {
                continue;
            }
            let ratio = reversed as f32 / judged as f32;
            *slope = (*slope * (1.0 - penalty * ratio)).max(SLOPE_FLOOR * start);
            *slope += penalty * (1.0 - ratio) * (start - *slope);
        }
    }
}

/// ρ and G for an anchor that visited `tiles` (None: every tile, as a tile-order wave does).
pub(in crate::causal) fn signal_weights(
    state: &State,
    tiles: Option<&[usize]>,
    options: &EvidenceOptions,
) -> Weights {
    let all: Vec<usize>;
    let tiles = match tiles {
        Some(tiles) if !tiles.is_empty() => tiles,
        Some(_) => return Weights::UNIT,
        None => {
            all = (0..state.topology.tiles()).collect();
            &all
        }
    };
    let mean = |value: &dyn Fn(usize) -> f64| {
        (tiles.iter().map(|&t| value(t)).sum::<f64>() / tiles.len() as f64) as f32
    };
    Weights {
        rho: if options.use_trust_rho {
            mean(&|t| state.predictor.trust(t))
        } else {
            1.0
        },
        gain: if options.use_lambert_gain {
            mean(&|t| f64::from(state.gains[t].value(state.epoch, &state.options)))
        } else {
            1.0
        },
    }
}
