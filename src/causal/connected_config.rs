//! Connected learning controls and admission; see AGENTS.md §Connected training.

use super::core_config::{Config, Data};
use super::core_schedule::Decay;
use super::geometry::{tiles_of, MAX_RADIUS};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

pub(super) use super::connected_replay::Replay;
pub(super) use super::connected_restart_config::Restart;
pub(super) use super::connected_route::RouteTraining;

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

#[path = "connected_config_tiles.rs"]
mod tiles;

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
    pub weight_decay: f64,
    pub master_rms_cap: f64,
    /// Adam first-moment decay (default 0.9); omitted from identity when default.
    #[serde(skip_serializing_if = "super::connected_adam::is_default_beta1")]
    pub adam_beta1: f64,
    /// Adam second-moment decay (default 0.999); omitted from identity when default.
    #[serde(skip_serializing_if = "super::connected_adam::is_default_beta2")]
    pub adam_beta2: f64,
    /// Scale every Adam step by `rate_match_factor(adam_beta1)`; omitted from identity when false.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub adam_rate_match: bool,
    pub local_rate: f64,
    pub local_decay: Decay,
    #[serde(default, skip_serializing_if = "CreditMode::is_default")]
    pub credit_mode: CreditMode,
    #[serde(default, skip_serializing_if = "SliceMode::is_default")]
    pub slice_mode: SliceMode,
    #[serde(default, skip_serializing_if = "RouteTraining::is_default")]
    pub route_training: RouteTraining,
    #[serde(default, skip_serializing_if = "super::connected_route::is_zero")]
    pub route_explore: f64,
    /// Walk routes (CONNECTED.md §Walk routes): tiles per walk, 0 without walks.
    #[serde(skip_serializing_if = "super::connected_walk::is_zero")]
    pub walk_visits: u32,
    #[serde(skip_serializing_if = "super::connected_walk::is_off")]
    pub route_inversion: bool,
    /// Admit inversion that can never flip a preference (min reachable s(u) >= 0).
    #[serde(skip_serializing_if = "super::connected_walk::is_off")]
    pub route_inversion_soft: bool,
    #[serde(skip_serializing_if = "super::connected_walk::is_off")]
    pub route_turn: bool,
    #[serde(skip_serializing_if = "super::connected_walk::is_default_horizon")]
    pub route_horizon: u32,
    #[serde(skip_serializing_if = "super::connected_walk::is_default_kappa")]
    pub route_kappa: f64,
    #[serde(skip_serializing_if = "super::connected_wave::is_one")]
    pub anchor_batch: u32,
    #[serde(skip_serializing_if = "super::connected_wave::is_one")]
    pub tail_queries: u32,
    #[serde(skip_serializing_if = "super::connected_tile_wave::WaveOrder::is_position")]
    pub wave_order: super::connected_tile_wave::WaveOrder,
    #[serde(skip_serializing_if = "super::connected_trace::MemoryKind::is_records")]
    pub memory_kind: super::connected_trace::MemoryKind,
    /// Trace memory writes credit traces (false: content traces only).
    #[serde(skip_serializing_if = "is_true")]
    pub trace_credit: bool,
    /// Tile order scales tile and shared steps by the curriculum scale (false: unscaled).
    #[serde(skip_serializing_if = "is_true")]
    pub wave_rate_scale: bool,
    /// Tile order: tile k also attends tile k-1's outputs at the R most recent positions.
    #[serde(skip_serializing_if = "super::connected_deep::is_zero")]
    pub deep_rows: u32,
    /// Deep rows read the nearest R log-span rows 33+ bytes back, not the R newest positions.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub deep_far: bool,
    /// Where far deep rows read their vector: tile k-1's output or the final routed state.
    #[serde(skip_serializing_if = "super::connected_deep::DeepSource::is_default")]
    pub deep_source: super::connected_deep::DeepSource,
    /// Oracle rows (`deep_source: oracle`): bytes of context hashed into a row's code.
    #[serde(skip_serializing_if = "super::connected_deep::oracle::is_default_bytes")]
    pub deep_oracle_bytes: u8,
    /// Deep-row adjoints reach earlier same-wave positions (false: detached rows).
    #[serde(skip_serializing_if = "is_true")]
    pub deep_rows_credit: bool,
    /// Tile order runs a loaded tile's N visits batched (bitwise equal; never run identity).
    #[serde(skip_serializing)]
    pub batch_visits: bool,
    /// Fsync each working tile blob (false: only checkpoint copies are fsynced; never identity).
    #[serde(skip_serializing)]
    pub sync_tiles: bool,
    /// Verify sha256 on every tile read (false: not for working blobs this process wrote;
    /// checkpoint files always are; never identity).
    #[serde(skip_serializing)]
    pub verify_tiles: bool,
    #[serde(default, skip_serializing)]
    pub write_behind_tiles: usize,
    #[serde(default, skip_serializing)]
    pub resident_tiles: Option<usize>,
    #[serde(skip_serializing_if = "is_true")]
    pub history: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay: Option<Replay>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restart: Option<Restart>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub balance: Option<super::connected_balance::Balance>,
    #[serde(skip_serializing_if = "super::connected_reach::is_unit_lag")]
    pub memory_lag: u64,
    #[serde(skip_serializing_if = "is_true")]
    pub visit_norm: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared: Option<super::connected_sections::SharedOptions>,
    #[serde(skip_serializing_if = "super::connected_context::is_off")]
    pub context_rows: bool,
    #[serde(skip_serializing_if = "super::connected_context::is_off")]
    pub context_gate: bool,
    #[serde(skip_serializing_if = "super::connected_prefix_conv::is_off")]
    pub prefix_conv: bool,
    #[serde(skip_serializing_if = "super::connected_prefix_conv::is_off")]
    pub prefix_conv_wide: bool,
    #[serde(skip_serializing_if = "super::connected_prefix_conv::is_off")]
    pub rope: bool,
    #[serde(skip_serializing_if = "super::connected_prefix_conv::is_off")]
    pub prefix_landmark: bool,
    #[serde(skip_serializing_if = "super::connected_prefix_conv::is_off")]
    pub log_spans: bool,
    #[serde(skip_serializing_if = "super::connected_prefix_conv::is_off")]
    pub window_curriculum: bool,
    /// exp/farsignal match pointers, far-adjoint predictor and far gain; absent when off.
    #[serde(
        default,
        deserialize_with = "super::connected_farsignal::deserialize",
        skip_serializing_if = "Option::is_none"
    )]
    pub farsignal: Option<super::connected_farsignal::Farsignal>,
}

fn is_true(value: &bool) -> bool {
    *value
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
            adam_beta1: super::connected_adam::Betas::DEFAULT.first,
            adam_beta2: super::connected_adam::Betas::DEFAULT.second,
            adam_rate_match: false,
            local_rate: 3e-4,
            local_decay: Decay::Constant,
            credit_mode: CreditMode::Lanes,
            slice_mode: SliceMode::Full,
            route_training: RouteTraining::Sampled,
            route_explore: 0.0,
            walk_visits: 0,
            route_inversion: false,
            route_inversion_soft: false,
            route_turn: false,
            route_horizon: super::connected_walk::DEFAULT_HORIZON,
            route_kappa: super::connected_walk::DEFAULT_KAPPA,
            anchor_batch: 1,
            tail_queries: 1,
            wave_order: super::connected_tile_wave::WaveOrder::Position,
            memory_kind: super::connected_trace::MemoryKind::Records,
            trace_credit: true,
            wave_rate_scale: true,
            deep_rows: 0,
            deep_far: false,
            deep_oracle_bytes: super::connected_deep::oracle::DEFAULT_BYTES,
            deep_source: super::connected_deep::DeepSource::Previous,
            deep_rows_credit: true,
            batch_visits: true,
            sync_tiles: true,
            verify_tiles: true,
            write_behind_tiles: 0,
            resident_tiles: None,
            history: true,
            replay: None,
            restart: None,
            balance: None,
            memory_lag: 1,
            visit_norm: true,
            shared: None,
            context_rows: false,
            context_gate: false,
            prefix_conv: false,
            prefix_conv_wide: false,
            rope: false,
            prefix_landmark: false,
            log_spans: false,
            window_curriculum: false,
            farsignal: None,
        }
    }
}

impl Options {
    /// The run's Adam moment decay rates.
    pub(super) fn adam_betas(&self) -> super::connected_adam::Betas {
        super::connected_adam::Betas::new(self.adam_beta1, self.adam_beta2, self.adam_rate_match)
    }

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
        super::connected_adam::validate_betas(self)?;
        self.local_decay.validate()?;
        super::connected_route::validate(self)?;
        super::connected_wave::validate(self)?;
        // Its long-run factor must stay positive: cosine with floor 0 would hand Adam rate 0.
        ensure!(
            self.local_decay.factor(u64::MAX) > 0.0,
            "connected local_decay must keep the local rate positive"
        );
        self.restart.map_or(Ok(()), |restart| restart.validate())?;
        super::connected_reach::validate(self)?;
        self.balance
            .map_or(Ok(()), |b| b.validate(self.credit_mode))?;
        super::connected_sections::validate_options(self)?;
        super::connected_context::validate(self)?;
        super::connected_prefix_conv::validate_options(self)?;
        super::connected_trace::validate(self)?;
        super::connected_deep::validate(self)?;
        super::connected_farsignal::validate(self)?;
        self.validate_paging_and_replay()
    }

    /// Store paging bounds and replay's anchor-exact-only admission.
    fn validate_paging_and_replay(&self) -> Result<()> {
        ensure!(
            self.write_behind_tiles <= super::connected_store::MAX_WRITE_BEHIND
                && (self.workers..=tiles_of(MAX_RADIUS)).contains(&self.resident()),
            "connected write_behind_tiles must be 0..=64 and resident_tiles workers..=<tile count>"
        );
        if let Some(replay) = self.replay {
            ensure!(
                (1..=4096).contains(&replay.capacity) && (1..=8).contains(&replay.per_anchor),
                "connected replay capacity must be 1..=4096 and per_anchor 1..=8"
            );
            ensure!(
                self.credit_mode == CreditMode::AnchorExact,
                "connected replay requires credit_mode anchor_exact"
            );
        }
        ensure!(
            self.restart.is_none_or(|restart| restart.replay == 0)
                || self.credit_mode == CreditMode::AnchorExact,
            "connected restart replay requires credit_mode anchor_exact"
        );
        // The Lambert law ignores the local schedule, so a non-constant one would be silent.
        ensure!(
            self.restart
                .is_none_or(|restart| restart.law != super::connected_restart_config::Law::Lambert)
                || self.local_decay == Decay::Constant,
            "connected restart law lambert requires a constant local_decay"
        );
        Ok(())
    }

    /// These options with `paging`'s store-only and execution controls, which a resume may change.
    pub fn with_paging(self, paging: &Self) -> Self {
        Self {
            batch_visits: paging.batch_visits,
            sync_tiles: paging.sync_tiles,
            verify_tiles: paging.verify_tiles,
            write_behind_tiles: paging.write_behind_tiles,
            resident_tiles: paging.resident_tiles,
            ..self
        }
    }

    /// The decoded-bundle residency cap the store enforces.
    pub fn resident(&self) -> usize {
        self.resident_tiles.unwrap_or(self.workers)
    }

    pub fn validate_run(&self, config: &Config) -> Result<()> {
        self.validate()?;
        self.validate_tiles(config.topology()?)?;
        super::connected_wave::validate_run(self, config)?;
        let plasticity = self.restart.map_or(1.0, |restart| restart.max_plasticity());
        let multiplier = super::connected_balance::max_multiplier(self);
        let rate = config
            .rate
            .max(self.local_rate * plasticity.max(1.0) * multiplier);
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
#[path = "connected_config_contracts.rs"]
mod tests;
