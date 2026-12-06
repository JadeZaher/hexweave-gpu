//! exp/farsignal options: match pointers (S1), the measure-only far-adjoint predictor (S2) and
//! far-gain sampling; see AGENTS.md §Far signal.

use super::connected_config::Options;
use super::connected_deep::FAR_FROM;
use anyhow::{ensure, Result};
use serde::{Deserialize, Deserializer, Serialize};

#[path = "connected_farsignal_match.rs"]
pub(super) mod matcher;

#[path = "connected_farsignal_aux.rs"]
pub(super) mod aux;

#[path = "connected_farsignal_credit.rs"]
pub(super) mod credit;

#[path = "connected_farsignal_telemetry.rs"]
pub(super) mod telemetry;

#[path = "connected_farsignal_synthetic.rs"]
pub(super) mod synthetic;

#[path = "connected_farsignal_gain.rs"]
pub(super) mod gain;

/// Largest pointer reach: the rope table holds distances below 4096.
pub(super) const MAX_REACH: u32 = 4095;

/// Whether a found pointer adds a deep row (`add`) or only names an aux target among the fixed
/// rows (`off`; `replace` was cut from v1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum PointerRows {
    #[default]
    Off,
    Add,
}

/// How the pointed row is weighted in the gated softmax: with the other deep rows' shared
/// learned gate, or held open at the constant gate 1 (`add` rows only).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum PointerGate {
    #[default]
    Shared,
    Open,
}

/// How deep rows are weighted: by the tile's shared learned gate, or all held open at the
/// constant gate 1 so they compete with the window rows on equal terms (the pinned gate).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum DeepGate {
    #[default]
    Learned,
    Open,
}

/// The farsignal settings; absent from the options identity unless one feature is on.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Farsignal {
    /// Matched n-gram length (0: no pointers).
    pub pointer_n: u8,
    pub pointer_rows: PointerRows,
    /// Gate of the pointed row: the shared learned gate or the constant 1 (needs `add`).
    #[serde(skip_serializing_if = "is_shared")]
    pub pointer_gate: PointerGate,
    /// Gate of every deep row: the shared learned gate or the constant 1 (the gate never trains).
    #[serde(skip_serializing_if = "is_learned")]
    pub deep_gate: DeepGate,
    /// Farthest pointer distance, also the cache's retained positions.
    pub pointer_reach: u32,
    /// lambda of the tile-local auxiliary attention loss on the deep-only softmax.
    pub pointer_aux: f32,
    /// Anneal: the aux weight is 0 for waves starting at or after this many anchors (0: never).
    #[serde(skip_serializing_if = "is_zero")]
    pub pointer_aux_until: u64,
    /// Control arm: point at a non-matching position drawn from the batch's pointer distances.
    pub pointer_decoy: bool,
    /// Measure-only pointer: the matched row is appended as in `add`, with no aux target and no
    /// gate exemption, so the credit rank can be read in a run the pointer does not train.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub pointer_measure: bool,
    /// Rank of the measure-only far-adjoint predictor (0: off).
    pub synthetic_rank: u8,
    pub synthetic_rate: f64,
    /// Injection scale; refused unless 0 in v1 (measure-only).
    pub synthetic_scale: f32,
    /// Positions per wave rerun with every gate at 0 for the far-gain telemetry.
    pub far_gain_samples: u32,
}

impl Default for Farsignal {
    fn default() -> Self {
        Self {
            pointer_n: 0,
            pointer_rows: PointerRows::Off,
            pointer_gate: PointerGate::Shared,
            deep_gate: DeepGate::Learned,
            pointer_reach: 512,
            pointer_aux: 0.0,
            pointer_aux_until: 0,
            pointer_decoy: false,
            pointer_measure: false,
            synthetic_rank: 0,
            synthetic_rate: 0.001,
            synthetic_scale: 0.0,
            far_gain_samples: 0,
        }
    }
}

/// Serde skip: the default gate mode stays out of the options identity.
fn is_shared(gate: &PointerGate) -> bool {
    *gate == PointerGate::Shared
}

/// Serde skip: an unset anneal stays out of the options identity.
fn is_zero(value: &u64) -> bool {
    *value == 0
}

/// Serde skip: the default deep-gate mode stays out of the options identity.
fn is_learned(gate: &DeepGate) -> bool {
    *gate == DeepGate::Learned
}

/// Whether every deep row of the run is held at the constant gate 1 (`deep_gate: open`).
pub(super) fn deep_open(options: &Options) -> bool {
    of(options).is_some_and(|f| f.deep_gate == DeepGate::Open)
}

impl Farsignal {
    /// Whether any feature is on (otherwise the settings normalize to absent).
    pub fn is_on(&self) -> bool {
        self.pointer_n > 0
            || self.synthetic_rank > 0
            || self.far_gain_samples > 0
            || self.deep_gate == DeepGate::Open
    }

    /// Whether a found pointer's row is appended to the deep rows (`add` or `pointer_measure`).
    pub fn adds_row(&self) -> bool {
        self.pointer_rows == PointerRows::Add || self.pointer_measure
    }

    /// The aux weight of a wave starting at `anchors`, derived from the count (resume-safe).
    pub fn aux_at(&self, anchors: u64) -> f32 {
        if self.pointer_aux_until > 0 && anchors >= self.pointer_aux_until { 0.0 } else { self.pointer_aux }
    }

    /// Pointer settings when pointers are on.
    pub fn pointing(&self) -> Option<&Self> {
        (self.pointer_n > 0).then_some(self)
    }
}

/// Serde reader: all-off settings (explicit zeros) are the default identity, `None`; off
/// settings with a non-default knob are refused rather than silently dropped.
pub(super) fn deserialize<'de, D: Deserializer<'de>>(reader: D) -> Result<Option<Farsignal>, D::Error> {
    let value: Option<Farsignal> = Option::deserialize(reader)?;
    match value {
        Some(value) if !value.is_on() && value != Farsignal::default() => Err(serde::de::Error::custom(
            "farsignal knobs need pointer_n, synthetic_rank, far_gain_samples or deep_gate open",
        )),
        Some(value) => Ok(value.is_on().then_some(value)),
        None => Ok(None),
    }
}

/// The settings of a run (None when off).
pub(super) fn of(options: &Options) -> Option<&Farsignal> {
    options.farsignal.as_ref()
}

/// The pointer row shift: final-state and previous-tile rows hold the byte after the match end
/// (p = s + 1); oracle and next-byte rows already encode it (p = s).
pub(super) fn shift(options: &Options) -> usize {
    use super::connected_deep::DeepSource;
    match options.deep_source {
        DeepSource::Previous | DeepSource::Final => 1,
        DeepSource::Oracle | DeepSource::FinalNext => 0,
    }
}

/// The cache reach pointers need (0 without pointers).
pub(super) fn pointer_reach(options: &Options) -> usize {
    of(options).and_then(Farsignal::pointing).map_or(0, |f| f.pointer_reach as usize)
}

/// Admission: deep rows on, bounded knobs, measure-only S2, decoy and aux need pointers.
pub(super) fn validate(options: &Options) -> Result<()> {
    let Some(f) = of(options) else { return Ok(()) };
    ensure!(f.is_on(), "farsignal settings are normalized away when off");
    ensure!(options.deep_rows > 0, "connected farsignal requires deep_rows");
    ensure!(f.pointer_n <= 32, "connected farsignal pointer_n must be 0..=32");
    let pointed = f.pointer_n > 0;
    ensure!(
        pointed
            || (f.pointer_rows == PointerRows::Off
                && f.pointer_gate == PointerGate::Shared
                && f.pointer_aux == 0.0
                && f.pointer_aux_until == 0
                && !f.pointer_decoy
                && !f.pointer_measure),
        "connected farsignal pointer_rows, pointer_gate, pointer_aux, pointer_decoy and pointer_measure need pointer_n"
    );
    ensure!(
        !f.pointer_measure
            || (f.pointer_rows == PointerRows::Off && f.pointer_aux == 0.0 && f.pointer_gate == PointerGate::Shared),
        "connected farsignal pointer_measure appends the row itself: drop pointer_rows, pointer_aux and pointer_gate open"
    );
    ensure!(
        f.pointer_gate == PointerGate::Shared || f.pointer_rows == PointerRows::Add,
        "connected farsignal pointer_gate open needs pointer_rows add"
    );
    ensure!(
        f.deep_gate == DeepGate::Learned || f.pointer_gate == PointerGate::Shared,
        "connected farsignal deep_gate open already holds every deep row at gate 1; drop pointer_gate open"
    );
    ensure!(
        (FAR_FROM as u32 + 1..=MAX_REACH).contains(&f.pointer_reach),
        "connected farsignal pointer_reach must be {}..={MAX_REACH}",
        FAR_FROM + 1
    );
    ensure!(
        f.pointer_aux.is_finite() && (0.0..=1.0).contains(&f.pointer_aux),
        "connected farsignal pointer_aux must be in [0, 1]"
    );
    ensure!(
        f.pointer_aux_until == 0 || f.pointer_aux > 0.0,
        "connected farsignal pointer_aux_until needs pointer_aux > 0"
    );
    ensure!(
        f.pointer_aux_until == 0 || f.pointer_gate == PointerGate::Shared,
        "connected farsignal pointer_aux_until refuses pointer_gate open: the exemption would outlive the scaffold; use deep_gate open"
    );
    ensure!(
        f.pointer_aux_until == 0 || f.deep_gate == DeepGate::Open,
        "connected farsignal pointer_aux_until needs deep_gate open so every row stays at gate 1 after the scaffold"
    );
    ensure!(f.synthetic_rank <= 32, "connected farsignal synthetic_rank must be 0..=32");
    ensure!(
        f.synthetic_rate.is_finite() && f.synthetic_rate > 0.0 && f.synthetic_rate <= 0.1,
        "connected farsignal synthetic_rate must be in (0, 0.1]"
    );
    // The critic showed injection unsound before the predictor explains any variance.
    ensure!(
        f.synthetic_scale == 0.0,
        "connected farsignal synthetic_scale must be 0 in v1 (the predictor is measure-only)"
    );
    ensure!(
        f.far_gain_samples <= options.anchor_batch,
        "connected farsignal far_gain_samples must be at most anchor_batch"
    );
    Ok(())
}

/// Deep rows a frame may hold beyond `deep_rows`: the pointer row in `add` mode.
pub(super) fn extra_rows(options: &Options) -> usize {
    usize::from(of(options).is_some_and(|f| f.pointer_n > 0 && f.adds_row()))
}

/// Admission bytes beyond the pointer-widened cache (`reach_of`): per cache its byte history
/// and the matcher's chain table; the predictor with moments and one wave's f64 fit; one
/// tile's collected cached-row samples; the far-gain states.
pub(super) fn bytes(options: &Options, (width, depths): (usize, usize), (positions, caches): (usize, usize)) -> usize {
    let Some(f) = of(options) else { return 0 };
    let reach = pointer_reach(options);
    // History byte, chain link, and a hash entry (slice, index, control) per searched position.
    let matcher = (reach + positions) * (1 + 8 + 40);
    let factors = 2 * width * usize::from(f.synthetic_rank);
    let predictor = depths * factors * (3 * 4 + 8);
    let rows = options.deep_rows as usize + extra_rows(options);
    let samples = if f.synthetic_rank > 0 { positions * rows * (width * 4 + 48) } else { 0 };
    let gain = f.far_gain_samples as usize * width * 4 * 2;
    caches.max(1) * matcher + predictor + samples + gain
}
