//! Shared-memory reach: `memory_lag` admission, live-read accounting and the history input; see
//! CONNECTED.md §Memory reach and visit normalization switches.

use super::connected_config::Options;
use super::connected_state::State;
use anyhow::{ensure, Result};
use serde_json::{json, Value};
use std::ops::RangeInclusive;

/// Representable `connected.memory_lag` values; above 64 only under tile-order waves.
pub(super) const LAGS: RangeInclusive<u64> = 1..=512;

/// Largest admitted lag outside tile-order waves.
const POSITION_MAX_LAG: u64 = 64;

/// Serde default for a memory record without `lag`: the one-anchor limit of every earlier run.
pub(super) fn unit_lag() -> u64 {
    1
}

/// Serde skip: the default lag stays out of options identity and the memory record.
pub(super) fn is_unit_lag(lag: &u64) -> bool {
    *lag == 1
}

/// Admission of `connected.memory_lag`.
pub(super) fn validate(options: &Options) -> Result<()> {
    let tile = options.wave_order == super::connected_tile_wave::WaveOrder::Tile;
    let maximum = if tile { *LAGS.end() } else { POSITION_MAX_LAG };
    ensure!(
        (1..=maximum).contains(&options.memory_lag),
        "connected memory_lag must be in 1..={maximum}"
    );
    Ok(())
}

/// Largest live-read lag since the last report; process telemetry, reset by `Reach::report`.
static INTERVAL_LAG_MAX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Effective records `(Σa)²/Σa²` of each live read since the last report (bounded; for the p90).
static INTERVAL_EFFECTIVE: std::sync::Mutex<Vec<f32>> = std::sync::Mutex::new(Vec::new());

/// Most effective-record samples one report interval keeps for its p90.
const EFFECTIVE_SAMPLES: usize = 1 << 20;

/// Session-only tally of live training-anchor memory reads; never checkpointed.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Reach {
    reads: u64,
    records: u64,
    lag_sum: u64,
    lag_max: u64,
    effective_reads: u64,
    effective_sum: f64,
}

impl Reach {
    /// Reads, mean records per read and mean shared-revision lag since `previous`; session max.
    pub fn report(&self, previous: &Self, memory_lag: u64) -> Value {
        let reads = self.reads - previous.reads;
        let records = self.records - previous.records;
        let lags = (self.lag_sum - previous.lag_sum) as f64;
        let effective_reads = self.effective_reads - previous.effective_reads;
        let effective =
            (self.effective_sum - previous.effective_sum) / effective_reads.max(1) as f64;
        json!({"memory_lag": memory_lag, "reads": reads,
            "effective_records_mean": (effective_reads > 0).then_some(effective),
            "effective_records_p90": interval_p90(),
            "records_per_read": (reads > 0).then(|| records as f64 / reads as f64),
            "mean_lag": (records > 0).then(|| lags / records as f64),
            "lag_max": INTERVAL_LAG_MAX.swap(0, std::sync::atomic::Ordering::Relaxed),
            "session_lag_max": self.lag_max})
    }

    /// Largest shared-revision lag any live read has averaged this session.
    #[cfg(test)]
    pub fn lag_max(&self) -> u64 {
        self.lag_max
    }
}

/// A live training anchor's read at `tile` under the anchor's own shared revision, tallied.
pub(super) fn anchor_read(
    state: &mut State,
    input: &[f32],
    tile: usize,
    revisions: &[u64],
    options: &Options,
) -> Result<Vec<f32>> {
    state.counters.memory_reads += 1;
    let retrieval =
        state
            .memory
            .query_report(input, tile, state.epoch, revisions, state.anchors, None)?;
    let reach = &mut state.reach;
    reach.reads += 1;
    reach.records += retrieval.records as u64;
    reach.lag_sum += retrieval.lag_sum;
    reach.lag_max = reach.lag_max.max(retrieval.lag_max);
    INTERVAL_LAG_MAX.fetch_max(retrieval.lag_max, std::sync::atomic::Ordering::Relaxed);
    if retrieval.weight_square_sum > 0.0 {
        let effective = retrieval.weight_sum.powi(2) / retrieval.weight_square_sum;
        reach.effective_reads += 1;
        reach.effective_sum += effective;
        let mut samples = INTERVAL_EFFECTIVE.lock().unwrap_or_else(|e| e.into_inner());
        if samples.len() < EFFECTIVE_SAMPLES {
            samples.push(effective as f32);
        }
    }
    let history = options.history_input(retrieval.values);
    super::connected_trace::observe_history(&history);
    Ok(history)
}

/// Nearest-rank p90 of this interval's effective-record samples, clearing them.
fn interval_p90() -> Option<f32> {
    let mut samples =
        std::mem::take(&mut *INTERVAL_EFFECTIVE.lock().unwrap_or_else(|e| e.into_inner()));
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(f32::total_cmp);
    let rank = (samples.len() * 9).div_ceil(10).max(1);
    Some(samples[rank - 1])
}

impl Options {
    /// The tile history input: retrieved memory, or zeros of its width under the ablation.
    pub fn history_input(&self, retrieved: Vec<f32>) -> Vec<f32> {
        if self.history {
            retrieved
        } else {
            vec![0.0; retrieved.len()]
        }
    }
}
