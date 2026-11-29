//! Interval telemetry of trace memory (pre-clip read norm, gates, trace RMS); process-lifetime,
//! never state. See CONNECTED.md §Trace memory.

use super::{rms, Traces, COUNT};
use serde_json::{json, Value};
use std::sync::Mutex;

/// One tile's latest gates and per-trace RMS.
type Latest = ([f32; COUNT], [f32; COUNT]);

/// Sums since the last report, plus each tile's latest gates and trace RMS.
struct Interval {
    norm_sum: f64,
    reads: u64,
    history_sum: f64,
    histories: u64,
    tiles: Vec<Option<Latest>>,
}

static INTERVAL: Mutex<Interval> = Mutex::new(Interval {
    norm_sum: 0.0,
    reads: 0,
    history_sum: 0.0,
    histories: 0,
    tiles: Vec::new(),
});

/// Adds one read's pre-clip `||sum_k g_k T_k q||`.
pub(in crate::causal) fn observe_read(norm: f32) {
    if let Ok(mut interval) = INTERVAL.lock() {
        interval.norm_sum += f64::from(norm);
        interval.reads += 1;
    }
}

/// Adds one training read's post-clip history norm, under either memory kind.
pub(in crate::causal) fn observe_history(history: &[f32]) {
    let norm = super::super::connected_signal::length(history);
    if let Ok(mut interval) = INTERVAL.lock() {
        interval.history_sum += norm;
        interval.histories += 1;
    }
}

/// The interval's mean post-clip history norm (records or trace); resets its sums.
pub(in crate::causal) fn history_report() -> Option<f64> {
    let mut interval = INTERVAL.lock().ok()?;
    let mean = (interval.histories > 0).then(|| interval.history_sum / interval.histories as f64);
    interval.history_sum = 0.0;
    interval.histories = 0;
    mean
}

/// Records `tile`'s gates and per-trace RMS after its pass-4 writes.
pub(in crate::causal) fn observe_tile(tile: usize, traces: &Traces) {
    let values = std::array::from_fn(|k| rms(&traces.matrices[k]));
    if let Ok(mut interval) = INTERVAL.lock() {
        if interval.tiles.len() <= tile {
            interval.tiles.resize(tile + 1, None);
        }
        interval.tiles[tile] = Some((traces.gates, values));
    }
}

/// The interval's mean pre-clip norm, and per trace the mean gate and RMS over observed tiles;
/// resets the read sums (the per-tile latest values persist).
pub(in crate::causal) fn report(options: &super::super::connected_config::Options) -> Value {
    let Ok(mut interval) = INTERVAL.lock() else {
        return Value::Null;
    };
    let seen: Vec<_> = interval.tiles.iter().flatten().collect();
    let mean = |pick: &dyn Fn(&Latest) -> f32| {
        (!seen.is_empty())
            .then(|| seen.iter().map(|t| f64::from(pick(t))).sum::<f64>() / seen.len() as f64)
    };
    let gates: Vec<_> = (0..COUNT).map(|k| mean(&|t| t.0[k])).collect();
    let values: Vec<_> = (0..COUNT).map(|k| mean(&|t| t.1[k])).collect();
    let result = json!({
        "read_norm_mean": (interval.reads > 0).then(|| interval.norm_sum / interval.reads as f64),
        "reads": interval.reads,
        "gate_mean": gates,
        "trace_rms_mean": values,
        "tiles": seen.len(),
        "anchor_batch": options.anchor_batch,
        "half_lives": (0..COUNT).map(|k| super::half_life(k, options.anchor_batch)).collect::<Vec<_>>(),
        "trace_credit": options.trace_credit,
    });
    interval.norm_sum = 0.0;
    interval.reads = 0;
    result
}
