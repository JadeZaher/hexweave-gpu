//! Interval telemetry of deep rows (gates, row RMS ratio, attention mass, loss by position in
//! wave); process-lifetime, never state. See CONNECTED.md §Deep rows.

use serde_json::{json, Value};
use std::sync::Mutex;

/// Loss buckets by position in wave, `t mod N` split into quarters.
const BUCKETS: usize = 4;

/// Sums since the last report, plus each tile's latest gate.
struct Interval {
    deep_rms: f64,
    shallow_rms: f64,
    rows: u64,
    mass: f64,
    visits: u64,
    /// Deep rows present and positions counted over every deep-tile visit (zero rows included).
    present: u64,
    positions: u64,
    /// Sum over present rows of the waves since their source was written.
    age: u64,
    loss: [f64; BUCKETS],
    count: [u64; BUCKETS],
    gates: Vec<Option<f32>>,
}

const EMPTY: Interval = Interval {
    deep_rms: 0.0,
    shallow_rms: 0.0,
    rows: 0,
    mass: 0.0,
    visits: 0,
    present: 0,
    positions: 0,
    age: 0,
    loss: [0.0; BUCKETS],
    count: [0; BUCKETS],
    gates: Vec::new(),
};

static INTERVAL: Mutex<Interval> = Mutex::new(EMPTY);

fn rms(values: &[f32], width: usize) -> (f64, u64) {
    let rows = values.chunks_exact(width.max(1));
    let count = rows.len() as u64;
    let sum = rows
        .map(|row| (row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / width as f64).sqrt())
        .sum();
    (sum, count)
}

/// Adds one deep visit: its deep and window rows' RMS and its deep attention mass share.
pub(in crate::causal) fn observe_rows(deep: &[f32], window: &[f32], width: usize, mass: f64) {
    let (deep_sum, deep_count) = rms(deep, width);
    let (window_sum, window_count) = rms(window, width);
    if let Ok(mut interval) = INTERVAL.lock() {
        if deep_count > 0 && window_count > 0 {
            interval.deep_rms += deep_sum / deep_count as f64;
            interval.shallow_rms += window_sum / window_count as f64;
            interval.rows += 1;
        }
        interval.mass += mass;
        interval.visits += 1;
    }
}

/// Counts one deep-tile visit that has `rows` deep rows (0 when the window or story is too short).
pub(in crate::causal) fn observe_presence(rows: usize, age: u64) {
    if let Ok(mut interval) = INTERVAL.lock() {
        interval.present += rows as u64;
        interval.age += age;
        interval.positions += 1;
    }
}

/// Adds one training position's loss at `index` of a wave of `length`.
pub(in crate::causal) fn observe_loss(index: usize, length: usize, loss: f32) {
    let bucket = (index * BUCKETS / length.max(1)).min(BUCKETS - 1);
    if let Ok(mut interval) = INTERVAL.lock() {
        interval.loss[bucket] += f64::from(loss);
        interval.count[bucket] += 1;
    }
}

/// Records `tile`'s gate after its step.
pub(in crate::causal) fn observe_tile(tile: usize, gate: f32) {
    if let Ok(mut interval) = INTERVAL.lock() {
        if interval.gates.len() <= tile {
            interval.gates.resize(tile + 1, None);
        }
        interval.gates[tile] = Some(gate);
    }
}

/// The interval's deep-row report; resets the sums (latest gates persist).
pub(in crate::causal) fn report(
    options: &super::super::connected_config::Options,
    tiles: usize,
) -> Value {
    let Ok(mut interval) = INTERVAL.lock() else {
        return Value::Null;
    };
    interval.gates.resize(tiles, None);
    let seen: Vec<f64> = interval
        .gates
        .iter()
        .flatten()
        .map(|g| f64::from(*g))
        .collect();
    let mean = |sum: f64, count: u64| (count > 0).then(|| sum / count as f64);
    let losses: Vec<_> = (0..BUCKETS)
        .map(|b| mean(interval.loss[b], interval.count[b]))
        .collect();
    let mut result = json!({
        "rows": options.deep_rows,
        "far": options.deep_far,
        "reach": super::reach_of(options),
        "credit": options.deep_rows_credit,
        "gate": interval.gates,
        "gate_mean": (!seen.is_empty()).then(|| seen.iter().sum::<f64>() / seen.len() as f64),
        "deep_to_shallow_rms": (interval.shallow_rms > 0.0)
            .then(|| interval.deep_rms / interval.shallow_rms),
        "deep_mass": mean(interval.mass, interval.visits),
        "rows_present_mean": mean(interval.present as f64, interval.positions),
        "row_age_waves_mean": mean(interval.age as f64, interval.present),
        "source": options.deep_source,
        "key_adjoint": super::keys::report(),
        "loss_by_wave_quarter": losses,
    });
    if options.farsignal.is_some() {
        result["farsignal"] = super::super::connected_farsignal::telemetry::report();
    }
    let gates = std::mem::take(&mut interval.gates);
    *interval = Interval { gates, ..EMPTY };
    result
}
