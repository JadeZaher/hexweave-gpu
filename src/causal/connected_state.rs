//! Complete connected-learning state at quiescent checkpoint boundaries; see AGENTS.md.

use super::connected_config::Options;
use super::connected_gain::Gain;
use super::connected_predictor::Predictor;
use super::connected_sections;
use super::connected_signal::Memory;
use super::connected_wave::Waves;
use super::cursor::Cursor;
use super::geometry::{Geometry, Topology, VOCAB};
use super::shared::Shared;
use super::state_codec::{decode_shared, encode_shared};
use super::tuning::Latent;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[path = "connected_state_validate.rs"]
mod validation;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Counters {
    pub loss_sum: f64,
    pub predictor_fits: u64,
    pub predictor_mse_sum: f64,
    pub predictor_zero_mse_sum: f64,
    pub predictor_cosine_sum: f64,
    pub observed_records: u64,
    pub predicted_records: u64,
    pub local_updates: u64,
    pub local_visits: Vec<u64>,
    pub anchor_visits: Vec<u64>,
    pub route_updates: u64,
    pub local_groups: u64,
    pub collision_deferrals: u64,
    pub cross_lane_reads: u64,
    pub memory_reads: u64,
    pub retrieved_records: u64,
    pub tile_transitions: u64,
    pub embedding_transitions: u64,
    pub opposed_momentum: u64,
    pub local_base_norm_sum: f64,
    pub local_applied_norm_sum: f64,
    pub local_boosted: u64,
    pub local_damped: u64,
    #[serde(default)]
    pub readout_rms_sum: f64,
    /// Per anchor, the mean raw (pre-normalization) RMS of its observed visits, summed.
    #[serde(default)]
    pub visit_rms_sum: f64,
    /// Running maximum of any observed visit's raw RMS.
    #[serde(default)]
    pub visit_rms_max: f64,
    #[serde(default)]
    pub knot_overflow_sum: f64,
    /// Running per-tile maximum of `UpdateMetrics::max_rms`.
    #[serde(default)]
    pub master_rms_max: Vec<f64>,
    /// Sum over anchors of their relative E-plus-local-tile change (CONNECTED.md §Warm restarts).
    #[serde(default)]
    pub change_sum: f64,
    /// Evidence mode only: per-anchor ρ and G summed (CONNECTED.md §D5); omitted at 0.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub evidence_rho_sum: f64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub evidence_gain_sum: f64,
    /// Anchor waves completed and tiles they stepped (CONNECTED.md §Anchor waves); omitted at 0.
    #[serde(default, skip_serializing_if = "Waves::is_unused")]
    pub waves: Waves,
}

fn is_zero(value: &f64) -> bool {
    *value == 0.0
}

impl Counters {
    /// Zeroed counters with one slot per tile in every per-tile field.
    pub fn sized(tiles: usize) -> Self {
        Self {
            local_visits: vec![0; tiles],
            anchor_visits: vec![0; tiles],
            master_rms_max: vec![0.0; tiles],
            ..Self::default()
        }
    }
}

pub(super) struct State {
    pub options: Options,
    pub geometry: Geometry,
    /// The run's mesh, sweep path and start tile; every per-tile collection has its length.
    pub topology: &'static Topology,
    pub seed: u64,
    pub cursor: Cursor,
    pub anchors: u64,
    pub epoch: u64,
    pub shared: Shared,
    pub shared_latent: Option<Latent>,
    /// Adam state whose weights are the readout-bias master; None before the first anchor.
    pub bias_latent: Option<Latent>,
    pub predictor: Predictor,
    pub memory: Memory,
    pub gains: Vec<Gain>,
    pub baseline: f32,
    pub counters: Counters,
    pub ready: bool,
    /// Session-only prioritized replay buffer; never checkpointed (CONNECTED.md §Replay).
    pub replay: super::connected_replay::Buffer,
    /// Session-only live memory-read tally for the logs (CONNECTED.md §Memory reach).
    pub reach: super::connected_reach::Reach,
    /// Per-tile warm-restart state, present exactly when `options.restart` is.
    pub restarts: Option<Vec<super::connected_restart::TileRestart>>,
    /// Per-tile visit-balance estimates, present exactly when `options.balance` is.
    pub balance: Option<super::connected_balance::Estimate>,
    /// Shared sections and their queue, present exactly when `options.shared` is.
    pub sections: Option<super::connected_sections::Sections>,
    /// Session-only contextual-row buffer, present exactly when `options.context_rows` is.
    pub context: Option<super::connected_context::Context>,
    /// Context gate master (`weights[0]` is g), present exactly when `options.context_gate` is.
    pub gate: Option<Latent>,
    /// Depthwise causal prefix conv master (`LAGS * width`), present when `options.prefix_conv` is.
    pub prefix_conv: Option<Latent>,
    /// Deep-row rolling cache, present exactly when `options.deep_rows` is; checkpointed.
    pub deep: Option<super::connected_deep::Cache>,
    /// Walk-route charges and turn, present exactly under `route_training: walk`.
    pub walk: Option<super::connected_walk::Charges>,
    /// D5 evidence counters, present exactly under `embedding_update: evidence`; checkpointed.
    pub evidence: Option<super::connected_evidence::Evidence>,
    /// Session-only E trit reversal tally for the logs (CONNECTED.md §D5).
    pub trits: super::connected_trit_probe::TritProbe,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AdamRecord {
    weights: Vec<f32>,
    moments: Vec<f32>,
    step: u64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    schema: u32,
    geometry: Geometry,
    options: Options,
    seed: u64,
    cursor: Cursor,
    anchors: u64,
    epoch: u64,
    shared_version: u64,
    shared_latent: Option<AdamRecord>,
    bias: Vec<f32>,
    bias_latent: Option<AdamRecord>,
    predictor: Predictor,
    memory: Memory,
    gains: Vec<Gain>,
    baseline: f32,
    counters: Counters,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    restarts: Option<Vec<super::connected_restart::TileRestart>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    balance: Option<super::connected_balance::Estimate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    shared: Option<super::connected_sections::Saved>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    gate: Option<AdamRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prefix_conv: Option<AdamRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    deep: Option<super::connected_deep::Cache>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    walk: Option<super::connected_walk::Charges>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    evidence: Option<super::connected_evidence::Evidence>,
}

impl AdamRecord {
    fn of(latent: &Latent) -> Self {
        Self {
            weights: latent.weights.clone(),
            moments: latent.moments.clone(),
            step: latent.step,
        }
    }

    fn latent(self) -> Latent {
        Latent {
            weights: self.weights,
            moments: self.moments,
            step: self.step,
        }
    }
}

impl State {
    pub fn new(
        geometry: Geometry,
        topology: &'static Topology,
        seed: u64,
        cursor: Cursor,
        options: &Options,
    ) -> Result<Self> {
        options.validate_tiles(topology)?;
        let tiles = topology.tiles();
        let mut shared = Shared::new(geometry, seed)?;
        shared.bias = Some(vec![0.0; VOCAB]);
        let mut state = Self {
            options: *options,
            geometry,
            topology,
            seed,
            cursor,
            anchors: 0,
            epoch: 0,
            shared,
            shared_latent: None,
            bias_latent: None,
            predictor: Predictor::new(geometry, topology, seed)?,
            memory: super::connected_balance::memory(geometry, options)?,
            gains: (0..tiles).map(|_| Gain::new()).collect(),
            baseline: (VOCAB as f32).ln(),
            counters: Counters::sized(tiles),
            ready: true,
            replay: Default::default(),
            reach: Default::default(),
            restarts: super::connected_restart::fresh(options, topology),
            balance: super::connected_balance::fresh(options, tiles),
            sections: super::connected_sections::fresh(geometry, topology, seed, options)?,
            context: super::connected_context::fresh(geometry, options),
            gate: super::connected_context_gate::fresh(options),
            prefix_conv: super::connected_prefix_conv::fresh(geometry, options),
            deep: super::connected_deep::fresh(options, tiles),
            walk: super::connected_walk::fresh(options, topology),
            evidence: super::connected_evidence::active(options)
                .map(|e| super::connected_evidence::Evidence::fresh(geometry.width * VOCAB, &e)),
            trits: Default::default(),
        };
        if options.precision.uses_float_forward() {
            state.shared_latent = Some(super::connected_adam::fresh(
                &state.shared.embedding,
                0,
                state.shared.embedding.len(),
            )?);
            state.attach_view(options.precision.forward_view())?;
        }
        Ok(state)
    }

    pub fn attach_view(&mut self, mode: super::connected_precision::View) -> Result<()> {
        if self.options.precision.uses_float_forward() {
            let latent = self
                .shared_latent
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing FP32 shared master"))?;
            super::connected_precision::attach_shared(&mut self.shared, latent, mode)?;
        }
        super::connected_sections::attach_view(&mut self.sections, self.options.precision, mode)
    }

    pub fn payloads(&self) -> Result<BTreeMap<String, Vec<u8>>> {
        self.validate()?;
        let (sections, shared) = super::connected_sections::save(self)?;
        let record = Record {
            schema: 1,
            geometry: self.geometry,
            options: self.options,
            seed: self.seed,
            cursor: self.cursor.clone(),
            anchors: self.anchors,
            epoch: self.epoch,
            shared_latent: self.shared_latent.as_ref().map(AdamRecord::of),
            shared_version: self.shared.version,
            bias: self.shared.bias.clone().unwrap_or_default(),
            bias_latent: self.bias_latent.as_ref().map(AdamRecord::of),
            predictor: self.predictor.clone(),
            memory: self.memory.clone(),
            gains: self.gains.clone(),
            baseline: self.baseline,
            counters: self.counters.clone(),
            restarts: self.restarts.clone(),
            balance: self.balance.clone(),
            shared,
            gate: self.gate.as_ref().map(AdamRecord::of),
            prefix_conv: self.prefix_conv.as_ref().map(AdamRecord::of),
            deep: self.deep.clone(),
            walk: self.walk.clone(),
            evidence: self.evidence.clone(),
        };
        let mut payloads = BTreeMap::from([
            ("connected.json".into(), serde_json::to_vec(&record)?),
            ("shared.bin".into(), encode_shared(&self.shared)?),
        ]);
        payloads.extend(sections);
        Ok(payloads)
    }

    pub fn restore(
        payloads: &BTreeMap<String, Vec<u8>>,
        geometry: Geometry,
        topology: &'static Topology,
        seed: u64,
    ) -> Result<Self> {
        let raw = payloads
            .get("connected.json")
            .ok_or_else(|| anyhow::anyhow!("missing connected state"))?;
        let record: Record = serde_json::from_slice(raw)?;
        let expected = 2 + connected_sections::count(&record.options);
        ensure!(payloads.len() == expected, "unexpected connected payloads");
        ensure!(
            record.schema == 1 && record.geometry == geometry && record.seed == seed,
            "connected state identity mismatch"
        );
        let packed = payloads
            .get("shared.bin")
            .ok_or_else(|| anyhow::anyhow!("missing connected embedding"))?;
        let mut shared = decode_shared(packed, geometry, record.shared_version)?;
        shared.bias = Some(record.bias);
        let sections =
            connected_sections::load(payloads, record.shared, geometry, topology, &record.options)?;
        topology.check_len(record.gains.len(), "connected state")?;
        record.options.validate_tiles(topology)?;
        super::connected_evidence::check_state(
            &record.options,
            record.evidence.as_ref(),
            shared.embedding.len(),
        )?;
        let mut counters = record.counters;
        // Absent from records older than the field: one zero per tile, as the array default was.
        if counters.master_rms_max.is_empty() {
            counters.master_rms_max = vec![0.0; topology.tiles()];
        }
        let mut state = Self {
            geometry,
            topology,
            options: record.options,
            seed,
            cursor: record.cursor,
            anchors: record.anchors,
            epoch: record.epoch,
            shared,
            shared_latent: record.shared_latent.map(AdamRecord::latent),
            bias_latent: record.bias_latent.map(AdamRecord::latent),
            predictor: record.predictor,
            memory: record.memory,
            gains: record.gains,
            baseline: record.baseline,
            counters,
            ready: true,
            replay: Default::default(),
            reach: Default::default(),
            restarts: record.restarts,
            balance: record.balance,
            sections,
            context: super::connected_context::fresh(geometry, &record.options),
            gate: record.gate.map(AdamRecord::latent),
            prefix_conv: record.prefix_conv.map(AdamRecord::latent),
            deep: record.deep,
            walk: record.walk,
            evidence: record.evidence,
            trits: Default::default(),
        };
        state.attach_view(state.options.precision.forward_view())?;
        state.validate()?;
        Ok(state)
    }
}
