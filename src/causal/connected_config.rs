//! Connected learning controls and admission; see AGENTS.md §Connected training.

use super::core_config::{Config, Data};
use super::core_schedule::Decay;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

/// How tile transformations receive training credit on each connected step.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum CreditMode {
    #[default]
    Lanes,
    AnchorExact,
    AnchorPredicted,
    Hybrid,
}

impl CreditMode {
    pub const fn is_default(&self) -> bool {
        matches!(self, Self::Lanes)
    }

    pub const fn uses_lanes(self) -> bool {
        matches!(self, Self::Lanes | Self::Hybrid)
    }
}

/// How each tile visit selects its active FFN channel window and projection perspective.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum SliceMode {
    #[default]
    Full,
    Windowed,
    Hybrid,
}

impl SliceMode {
    pub const fn is_default(&self) -> bool {
        matches!(self, Self::Full)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Options {
    #[serde(
        default,
        skip_serializing_if = "super::connected_precision::Precision::is_ternary"
    )]
    pub precision: super::connected_precision::Precision,
    pub lanes: usize,
    pub workers: usize,
    pub visits: usize,
    pub memory_capacity: usize,
    pub predictor_rate: f64,
    pub gain_min: f32,
    pub gain_max: f32,
    pub max_update_norm: f64,
    /// Decoupled decay: a touched master keeps `1 - weight_decay * step rate * realized multiplier`.
    pub weight_decay: f64,
    /// Per-matrix master RMS bound, restored by uniform projection after each commit.
    pub master_rms_cap: f64,
    /// Adam rate of predicted-credit (local) tile steps and their decay; E, bias and routes keep
    /// `rate`, the predictor `predictor_rate`.
    pub local_rate: f64,
    /// Schedule on `local_rate` by anchor index (v5.2); the other learners stay constant.
    pub local_decay: Decay,
    #[serde(default, skip_serializing_if = "CreditMode::is_default")]
    pub credit_mode: CreditMode,
    #[serde(default, skip_serializing_if = "SliceMode::is_default")]
    pub slice_mode: SliceMode,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            precision: super::connected_precision::Precision::Ternary,
            lanes: 8,
            workers: 4,
            visits: 4,
            memory_capacity: 32,
            predictor_rate: 0.003,
            gain_min: 0.25,
            gain_max: 4.0,
            max_update_norm: 1.0,
            weight_decay: 0.01,
            master_rms_cap: 1.5,
            local_rate: 3e-4,
            local_decay: Decay::Constant,
            credit_mode: CreditMode::Lanes,
            slice_mode: SliceMode::Full,
        }
    }
}

impl Options {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=8).contains(&self.lanes)
                && (1..=4).contains(&self.workers)
                && (1..=4).contains(&self.visits)
                && (8..=64).contains(&self.memory_capacity),
            "connected lanes, workers, visits or memory capacity out of range"
        );
        ensure!(
            self.predictor_rate.is_finite()
                && self.predictor_rate > 0.0
                && self.predictor_rate <= 0.1,
            "invalid connected predictor rate"
        );
        ensure!(
            self.gain_min.is_finite()
                && self.gain_max.is_finite()
                && (0.0..=1.0).contains(&self.gain_min)
                && self.gain_min > 0.0
                && (1.0..=8.0).contains(&self.gain_max),
            "invalid connected gain bounds"
        );
        ensure!(
            self.max_update_norm.is_finite()
                && self.max_update_norm > 0.0
                && self.max_update_norm <= 4.0,
            "invalid connected update norm bound"
        );
        ensure!(
            self.weight_decay.is_finite() && self.weight_decay > 0.0 && self.weight_decay <= 1.0,
            "connected weight decay must be in (0, 1]"
        );
        ensure!(
            self.master_rms_cap.is_finite() && (1.0..=8.0).contains(&self.master_rms_cap),
            "connected master RMS cap must be in [1, 8]"
        );
        ensure!(
            self.local_rate.is_finite() && self.local_rate > 0.0 && self.local_rate <= 0.1,
            "connected local rate must be in (0, 0.1]"
        );
        self.local_decay.validate()?;
        // Its long-run factor must stay positive: cosine with floor 0 would hand Adam rate 0.
        ensure!(
            self.local_decay.factor(u64::MAX) > 0.0,
            "connected local_decay must keep the local rate positive"
        );
        Ok(())
    }

    pub fn validate_run(&self, config: &Config) -> Result<()> {
        self.validate()?;
        // A tile step's realized multiplier never exceeds gain_max, so every decay keeps a master.
        // max() is future-proofing: within current ranges only `rate` can trip this bound.
        let rate = config.rate.max(self.local_rate);
        ensure!(
            self.weight_decay * rate * f64::from(self.gain_max) < 1.0,
            "connected weight_decay * max(rate, local_rate) * gain_max must be below 1"
        );
        ensure!(
            matches!(config.data, Data::Corpus { .. }),
            "connected training requires corpus data"
        );
        ensure!(
            !config.float_forward
                && config.history
                && config.batch == 1
                && config.decay == Decay::Constant
                && config.explore == 0.0,
            "connected training requires ternary, history on, batch 1, constant rate and explore 0"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    /// A valid connected corpus config with default connected options.
    fn base() -> Value {
        json!({"schema":1,"out":"work/core-runs/connected-config-test",
            "data":{"kind":"corpus","root":"work/corpora/test","manifest_sha256":"test","window":32},
            "seed":7,"rate":0.003,"anchors":8,"wall_seconds":60,"checkpoint_every":8,
            "eval_every":8,"eval_cases":1,"resume":false,"connected":{}})
    }

    /// Whether admission refuses `base()` with `connected[key]` set to `value`.
    fn refused(key: &str, value: Value) -> Result<bool> {
        let mut invalid = base();
        invalid["connected"][key] = value;
        Ok(serde_json::from_value::<Config>(invalid)?
            .validate()
            .is_err())
    }

    #[test]
    fn connected_identity_and_admission_cover_execution_policy() -> Result<()> {
        let base = base();
        let config: Config = serde_json::from_value(base.clone())?;
        config.validate()?;
        let identity = config.identity()?;
        assert!(serde_json::to_value(config.connected.unwrap())?["precision"].is_null());
        assert!(serde_json::to_value(config.knobs())?["connected_fp32"].is_null());
        let mut explicit_ternary = base.clone();
        explicit_ternary["connected"]["precision"] = json!("ternary");
        assert_eq!(
            identity,
            serde_json::from_value::<Config>(explicit_ternary)?.identity()?
        );
        let mut measured = base.clone();
        measured["connected_eval"] =
            json!({"budget_seconds":180,"retention_spans":6,"sample_bytes":128});
        let measurement_config: Config = serde_json::from_value(measured.clone())?;
        measurement_config.validate()?;
        assert_eq!(identity, measurement_config.identity()?);
        measured["connected"] = serde_json::Value::Null;
        assert!(serde_json::from_value::<Config>(measured)?
            .validate()
            .is_err());
        for (key, value) in [
            ("lanes", json!(4)),
            ("workers", json!(2)),
            ("gain_max", json!(2.0)),
            ("predictor_rate", json!(0.001)),
            ("precision", json!("fp32")),
            ("weight_decay", json!(0.02)),
            ("master_rms_cap", json!(2.0)),
            ("local_rate", json!(0.001)),
            ("local_decay", json!({"kind":"inverse_sqrt","anchors":50})),
            ("credit_mode", json!("anchor_exact")),
            ("slice_mode", json!("windowed")),
        ] {
            let mut changed = base.clone();
            changed["connected"][key] = value;
            let config: Config = serde_json::from_value(changed)?;
            config.validate()?;
            assert_ne!(identity, config.identity()?);
        }
        for (key, value) in [
            ("float_forward", json!(true)),
            ("history", json!(false)),
            ("batch", json!(2)),
            ("explore", json!(0.1)),
            ("eval_spans", json!(129)),
            ("eval_cases", json!(5)),
        ] {
            let mut invalid = base.clone();
            invalid[key] = value;
            assert!(serde_json::from_value::<Config>(invalid)?
                .validate()
                .is_err());
        }
        for (key, value) in [
            ("lanes", json!(9)),
            ("workers", json!(5)),
            ("gain_min", json!(0.0)),
            ("memory_capacity", json!(65)),
            ("weight_decay", json!(0.0)),
            ("weight_decay", json!(1.5)),
            ("master_rms_cap", json!(0.5)),
            ("master_rms_cap", json!(9.0)),
        ] {
            assert!(refused(key, value)?, "accepted {key}");
        }
        // Each value is in range, but a step realized at gain_max 4 would keep 1 - 1.0 * 0.5 * 4 < 0.
        let mut decaying = base.clone();
        decaying["rate"] = json!(0.5);
        decaying["connected"]["weight_decay"] = json!(1.0);
        assert!(serde_json::from_value::<Config>(decaying)?
            .validate()
            .is_err());
        Ok(())
    }

    #[test]
    fn local_rate_and_schedule_admission_refuse_unusable_values() -> Result<()> {
        // Out-of-range rates; the shared schedule rules (zero anchors; a cosine floor above 1,
        // which only `Decay::validate` refuses); and a schedule reaching zero (floor 0, which
        // only the positive-factor guard refuses).
        for (key, value) in [
            ("local_rate", json!(0.0)),
            ("local_rate", json!(0.2)),
            ("local_decay", json!({"kind":"inverse_sqrt","anchors":0})),
            (
                "local_decay",
                json!({"kind":"cosine","anchors":9,"floor":1.5}),
            ),
            (
                "local_decay",
                json!({"kind":"cosine","anchors":9,"floor":0.0}),
            ),
        ] {
            let shown = value.to_string();
            assert!(refused(key, value)?, "accepted {key} {shown}");
        }
        Ok(())
    }
}
