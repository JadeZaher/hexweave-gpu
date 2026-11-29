//! Wall-clock split of the anchor wave by phase and of the tile work by part; process-lifetime
//! telemetry only, never state. See docs/HONEY-GROUPS.md §11 and CONNECTED.md §Tile clock.

use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub(super) const PREFIX: usize = 0;
pub(super) const ROUTE: usize = 1;
pub(super) const GATHER: usize = 2;
pub(super) const SHARED: usize = 3;
pub(super) const BOUNDARY: usize = 4;
pub(super) const SETTLE: usize = 5;
const NAMES: [&str; 6] = ["prefix", "route", "gather", "shared", "boundary", "settle"];

pub(super) const ATTN_FWD: usize = 0;
pub(super) const PULSE_FWD: usize = 1;
pub(super) const FFN_FWD: usize = 2;
pub(super) const NORM_ROUTE: usize = 3;
pub(super) const FFN_BWD: usize = 4;
pub(super) const PULSE_BWD: usize = 5;
pub(super) const ATTN_BWD: usize = 6;
pub(super) const GRAD_OBJECT: usize = 7;
pub(super) const TASK: usize = 8;
pub(super) const CREDIT: usize = 9;
pub(super) const FLUSH: usize = 10;
pub(super) const APPLY: usize = 11;
pub(super) const OBSERVE: usize = 12;
pub(super) const SHARED_STEP: usize = 13;
pub(super) const ADVANCE: usize = 14;
const TILE_NAMES: [&str; 15] = [
    "attn_fwd",
    "pulse_fwd",
    "ffn_fwd",
    "norm_route",
    "ffn_bwd",
    "pulse_bwd",
    "attn_bwd",
    "grad_object",
    "task",
    "credit",
    "flush",
    "apply",
    "observe",
    "shared_step",
    "advance",
];

/// Tile passes by (forward, backward, evaluation forward, evaluation backward) x (batched,
/// per-visit), so an arm that silently did not batch is visible in the log.
pub(super) const FORWARD: usize = 0;
pub(super) const BACKWARD: usize = 1;
pub(super) const EVAL_FORWARD: usize = 2;
pub(super) const EVAL_BACKWARD: usize = 3;
const PASS_NAMES: [&str; 4] = ["forward", "backward", "eval_forward", "eval_backward"];

static PASSES: [[AtomicU64; 2]; 4] = [const { [const { AtomicU64::new(0) }; 2] }; 4];

static NANOS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

static TILE_NANOS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];

/// Adds the time since `started` to `phase` and returns a fresh start.
pub(super) fn lap(phase: usize, started: Instant) -> Instant {
    NANOS[phase].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    Instant::now()
}

/// Adds the time since `started` to tile part `part` and returns a fresh start.
pub(super) fn tile_lap(part: usize, started: Instant) -> Instant {
    TILE_NANOS[part].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    Instant::now()
}

/// Counts one tile pass of `kind`, batched or one visit at a time.
pub(super) fn count_pass(kind: usize, batched: bool) {
    PASSES[kind][usize::from(!batched)].fetch_add(1, Ordering::Relaxed);
}

/// Cumulative batched and per-visit tile passes by kind.
pub(super) fn pass_report() -> Value {
    let mut value = json!({});
    for (name, counts) in PASS_NAMES.iter().zip(&PASSES) {
        value[*name] = json!({
            "batched": counts[0].load(Ordering::Relaxed),
            "per_visit": counts[1].load(Ordering::Relaxed),
        });
    }
    value
}

/// Cumulative seconds per phase since process start.
pub(super) fn report() -> Value {
    seconds(&NAMES, &NANOS)
}

/// Cumulative seconds per tile part since process start (nested inside the phases).
pub(super) fn tile_report() -> Value {
    seconds(&TILE_NAMES, &TILE_NANOS)
}

fn seconds(names: &[&str], nanos: &[AtomicU64]) -> Value {
    let mut value = json!({});
    for (name, nanos) in names.iter().zip(nanos) {
        value[*name] = json!(nanos.load(Ordering::Relaxed) as f64 * 1e-9);
    }
    value
}
