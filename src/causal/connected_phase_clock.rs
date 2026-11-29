//! Wall-clock split of the anchor wave by phase; process-lifetime telemetry only, never state.
//! See docs/HONEY-GROUPS.md §11.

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

static NANOS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Adds the time since `started` to `phase` and returns a fresh start.
pub(super) fn lap(phase: usize, started: Instant) -> Instant {
    NANOS[phase].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    Instant::now()
}

/// Cumulative seconds per phase since process start.
pub(super) fn report() -> Value {
    let mut value = json!({});
    for (name, nanos) in NAMES.iter().zip(&NANOS) {
        value[*name] = json!(nanos.load(Ordering::Relaxed) as f64 * 1e-9);
    }
    value
}
