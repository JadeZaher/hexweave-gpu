//! Evidence-stepped embedding update (FLOWER-SPEC D5): options, knot curve and admission; see
//! CONNECTED.md §Evidence-stepped embedding (D5).

use super::connected_config::Options;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

#[path = "connected_evidence_rule.rs"]
mod rule;
#[cfg(test)]
pub(super) use rule::Weights;
pub(super) use rule::{signal_weights, Evidence};

#[cfg(test)]
#[path = "connected_evidence_contracts.rs"]
mod tests;

/// Most knots a curve may carry (the origin is implicit).
pub(super) const MAX_KNOTS: usize = 8;

/// How E steps on each anchor: the unchanged path (`sign`, the default) or D5 evidence.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum EmbeddingUpdate {
    #[default]
    Sign,
    Evidence,
}

impl EmbeddingUpdate {
    pub const fn is_sign(&self) -> bool {
        matches!(self, Self::Sign)
    }
}

/// Drive curve f_θ: the parity `sign` or the monotone odd piecewise-linear knot map.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Curve {
    Sign,
    #[default]
    Knots,
}

/// Positive-half knots `(x, y)` of an odd piecewise-linear map through the origin.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Vec<[f32; 2]>", into = "Vec<[f32; 2]>")]
pub(super) struct Knots {
    len: usize,
    points: [[f32; 2]; MAX_KNOTS],
}

impl Knots {
    /// The identity map f(x) = x.
    pub const IDENTITY: Self = Self {
        len: 1,
        points: [[1.0, 1.0]; MAX_KNOTS],
    };

    pub fn points(&self) -> &[[f32; 2]] {
        &self.points[..self.len]
    }

    /// Slope of each segment `[x_{j-1}, x_j]` from the origin; the last extends to infinity.
    pub fn slopes(&self) -> Vec<f32> {
        let mut previous = [0.0f32, 0.0];
        self.points()
            .iter()
            .map(|point| {
                let slope = (point[1] - previous[1]) / (point[0] - previous[0]);
                previous = *point;
                slope
            })
            .collect()
    }
}

impl TryFrom<Vec<[f32; 2]>> for Knots {
    type Error = anyhow::Error;

    fn try_from(points: Vec<[f32; 2]>) -> Result<Self> {
        ensure!(
            (1..=MAX_KNOTS).contains(&points.len()),
            "embedding_evidence knots must hold 1..={MAX_KNOTS} points"
        );
        let mut previous = [0.0f32, 0.0];
        for point in &points {
            ensure!(
                point.iter().all(|v| v.is_finite())
                    && point[0] > previous[0]
                    && point[1] > previous[1],
                "embedding_evidence knots must be finite and strictly increasing from the origin"
            );
            previous = *point;
        }
        let mut knots = Self::IDENTITY;
        knots.len = points.len();
        knots.points[..points.len()].copy_from_slice(&points);
        Ok(knots)
    }
}

impl From<Knots> for Vec<[f32; 2]> {
    fn from(knots: Knots) -> Self {
        knots.points().to_vec()
    }
}

/// `connected.embedding_evidence`: the D5 rule's constants (CONNECTED.md §D5).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct EvidenceOptions {
    /// Step threshold θ on |c_k|.
    pub theta: f32,
    /// Forgetting `1 - 1/(decay_base + age_k)`; 0 disables decay.
    pub decay_base: f32,
    /// Distance exponent γ on the log_spans row width w(d).
    pub gamma: f32,
    pub curve: Curve,
    pub knots: Knots,
    /// ρ: mean predictor trust of the anchor's visited tiles (false: 1).
    pub use_trust_rho: bool,
    /// G: mean Lambert gain of the anchor's visited tiles (false: 1).
    pub use_lambert_gain: bool,
    /// Segment-slope shrink on a step reversed within `loss_credit_delay` anchors; 0 is off.
    pub reversal_penalty: f32,
    /// T anchors: the reversal window (the delayed-loss credit is deferred).
    pub loss_credit_delay: u32,
    /// Zero every counter before each anchor (the sign-rule control).
    pub reset_each_step: bool,
}

impl Default for EvidenceOptions {
    fn default() -> Self {
        Self {
            theta: 1.0,
            decay_base: 16.0,
            gamma: 1.0,
            curve: Curve::Knots,
            knots: Knots::IDENTITY,
            use_trust_rho: true,
            use_lambert_gain: true,
            reversal_penalty: 0.0,
            loss_credit_delay: 64,
            reset_each_step: false,
        }
    }
}

impl EvidenceOptions {
    /// The D5 control: f = sign, G = 1, γ = 0, ρ = 1, no decay, reset each step, θ = 1.
    #[cfg(test)]
    pub fn sign_control() -> Self {
        Self {
            theta: 1.0,
            decay_base: 0.0,
            gamma: 0.0,
            curve: Curve::Sign,
            use_trust_rho: false,
            use_lambert_gain: false,
            reset_each_step: true,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.theta.is_finite() && self.theta > 0.0,
            "embedding_evidence theta must be positive"
        );
        ensure!(
            self.decay_base == 0.0 || (self.decay_base.is_finite() && self.decay_base >= 1.0),
            "embedding_evidence decay_base must be 0 (off) or at least 1"
        );
        ensure!(
            self.gamma.is_finite() && (0.0..=2.0).contains(&self.gamma),
            "embedding_evidence gamma must be in [0, 2]"
        );
        ensure!(
            self.reversal_penalty.is_finite() && (0.0..1.0).contains(&self.reversal_penalty),
            "embedding_evidence reversal_penalty must be in [0, 1)"
        );
        ensure!(
            self.curve == Curve::Knots || self.reversal_penalty == 0.0,
            "embedding_evidence reversal_penalty needs curve knots"
        );
        ensure!(
            (1..=4096).contains(&self.loss_credit_delay),
            "embedding_evidence loss_credit_delay must be 1..=4096"
        );
        Ok(())
    }

    /// f_θ(s) under `slopes` (learned segment slopes) and the segment index it used.
    pub fn drive(&self, slopes: &[f32], signal: f32) -> (f32, usize) {
        if self.curve == Curve::Sign || signal == 0.0 {
            return (sign(signal), 0);
        }
        let x = signal.abs();
        let (mut value, mut start) = (0.0f32, 0.0f32);
        let points = self.knots.points();
        for (segment, (point, slope)) in points.iter().zip(slopes).enumerate() {
            if x <= point[0] || segment + 1 == points.len() {
                return (signal.signum() * (value + slope * (x - start)), segment);
            }
            value += slope * (point[0] - start);
            start = point[0];
        }
        (0.0, 0)
    }
}

/// -1, 0 or +1.
pub(super) fn sign(value: f32) -> f32 {
    if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Serde skip: no evidence block outside evidence mode.
pub(super) fn is_absent(value: &Option<EvidenceOptions>) -> bool {
    value.is_none()
}

/// Admission of `embedding_update` / `embedding_evidence` together.
pub(super) fn validate(options: &Options) -> Result<()> {
    match (options.embedding_update, options.embedding_evidence) {
        (EmbeddingUpdate::Sign, None) => Ok(()),
        (EmbeddingUpdate::Sign, Some(_)) => {
            anyhow::bail!("embedding_evidence requires embedding_update evidence")
        }
        (EmbeddingUpdate::Evidence, evidence) => {
            ensure!(
                !options.precision.uses_float_forward(),
                "embedding_update evidence steps trits directly; it refuses FP32-forward precision"
            );
            evidence.unwrap_or_default().validate()
        }
    }
}

/// Per-interval mean ρ and G the evidence rule used, for the report row; None in sign mode.
pub(super) fn report(
    state: &super::connected_state::State,
    previous: &super::connected_state::Counters,
    interval_anchors: u64,
) -> Option<serde_json::Value> {
    let rule = active(&state.options)?;
    let mean = |now: f64, before: f64| {
        (interval_anchors > 0).then(|| (now - before) / interval_anchors as f64)
    };
    let counters = &state.counters;
    Some(serde_json::json!({
        "theta": rule.theta, "gamma": rule.gamma,
        "rho_mean": mean(counters.evidence_rho_sum, previous.evidence_rho_sum),
        "gain_mean": mean(counters.evidence_gain_sum, previous.evidence_gain_sum),
        "sigma_g": state.evidence.as_ref().map(|e| e.sigma_square.sqrt()),
    }))
}

/// E gradient with each pooled byte weighted `w^γ` (undoing the B3 `1/w` dilution at γ = 1),
/// built from `readout` (the task's E gradient) under the thread's tuned γ; None when γ = 0
/// or no row pools more than one byte, where the summed gradient already is the signal.
pub(super) fn distance_gradient(
    shared: &super::shared::Shared,
    prefix: &super::shared::Prefix,
    prefix_adjoint: &[f32],
    readout: &[f32],
    table: Option<&[Vec<f32>]>,
) -> Result<Option<Vec<f32>>> {
    let gamma = super::tuning::current().embedding_gamma;
    let pooled = prefix
        .landmark_spans
        .as_ref()
        .is_some_and(|spans| spans.iter().any(|(start, end)| end - start > 1));
    if gamma == 0.0 || !pooled {
        return Ok(None);
    }
    let built;
    let columns = match (table, &prefix.conv_weights) {
        (Some(table), _) => table,
        (None, Some(_)) => {
            built = super::connected_embedding_columns::table(shared)?;
            &built
        }
        (None, None) => &[],
    };
    let mut signal = readout.to_vec();
    shared.add_prefix_gradient_scaled(prefix, prefix_adjoint, &mut signal, columns, gamma)?;
    Ok(Some(signal))
}

/// The evidence block in force, or None in sign mode.
pub(super) fn active(options: &Options) -> Option<EvidenceOptions> {
    (options.embedding_update == EmbeddingUpdate::Evidence)
        .then(|| options.embedding_evidence.unwrap_or_default())
}

/// Evidence state exists exactly in evidence mode and matches its shape and schema.
pub(super) fn check_state(
    options: &Options,
    evidence: Option<&Evidence>,
    len: usize,
) -> Result<()> {
    match (active(options), evidence) {
        (None, None) => Ok(()),
        (Some(active), Some(evidence)) => evidence.check(len, &active),
        _ => anyhow::bail!(
            "embedding evidence state does not match embedding_update; refusing to load"
        ),
    }
}
