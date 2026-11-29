//! Interval telemetry of walk routes (traffic per tile and wedge, raw first choice, inversion
//! and turn effects, walk length); process-lifetime sums, never state. See CONNECTED.md
//! §Walk routes.

use super::super::connected_state::State;
use super::super::geometry::WEDGES;
use super::{crossing, dwell, min_factor, WaveRoute};
use serde_json::{json, Value};
use std::sync::Mutex;

/// Sums since the last report.
struct Interval {
    walks: u64,
    length: u64,
    traffic: Vec<u64>,
    wedges: [f64; WEDGES],
    first: Vec<u64>,
    first_halt: u64,
    firsts: u64,
    decisions: u64,
    factor: f64,
    inverted: u64,
    turned: u64,
    logit_max: f64,
    advances: u64,
}

const EMPTY: Interval = Interval {
    walks: 0,
    length: 0,
    traffic: Vec::new(),
    wedges: [0.0; WEDGES],
    first: Vec::new(),
    first_halt: 0,
    firsts: 0,
    decisions: 0,
    factor: 0.0,
    inverted: 0,
    turned: 0,
    logit_max: 0.0,
    advances: 0,
};

static INTERVAL: Mutex<Interval> = Mutex::new(EMPTY);

/// Adds one training wave's executed route and its per-wedge tile counts.
pub(super) fn observe(route: &WaveRoute, wedges: &[usize; WEDGES], advanced: bool, tiles: usize) {
    let Ok(mut interval) = INTERVAL.lock() else {
        return;
    };
    // Per-tile sums sized by the run's tile count (the interval starts empty).
    interval.traffic.resize(tiles, 0);
    interval.first.resize(tiles, 0);
    interval.walks += 1;
    interval.length += route.tiles.len() as u64;
    for &tile in &route.tiles {
        interval.traffic[tile] += 1;
    }
    let outer = (route.tiles.len() - 1).max(1) as f64;
    for (sum, count) in interval.wedges.iter_mut().zip(wedges) {
        *sum += *count as f64 / outer;
    }
    let stats = &route.stats;
    match stats.first {
        Some(Some(tile)) => interval.first[tile] += 1,
        Some(None) => interval.first_halt += 1,
        None => {}
    }
    interval.firsts += u64::from(stats.first.is_some());
    interval.decisions += stats.decisions;
    interval.factor += stats.factor_sum;
    interval.inverted += stats.inverted;
    interval.turned += stats.turned;
    interval.logit_max = interval.logit_max.max(stats.logit_max);
    interval.advances += u64::from(advanced);
}

/// The interval's walk report plus the state's turn, charges and staleness; resets the sums.
pub(in crate::causal) fn report(state: &State) -> Value {
    let Some(charges) = &state.walk else {
        return Value::Null;
    };
    let Ok(mut interval) = INTERVAL.lock() else {
        return Value::Null;
    };
    let share = |count: f64, total: u64| (total > 0).then(|| count / total as f64);
    let walks = interval.walks;
    let options = &state.options;
    let tiles = state.topology.tiles();
    interval.traffic.resize(tiles, 0);
    interval.first.resize(tiles, 0);
    let fair = f64::from(options.walk_visits - 1) / (tiles - 1) as f64;
    let result = json!({
        "visits": options.walk_visits,
        "inversion": options.route_inversion,
        "turn_enabled": options.route_turn,
        "walks": walks,
        "mean_length": share(interval.length as f64, walks),
        "tile_share": interval.traffic.iter().map(|&c| share(c as f64, walks)).collect::<Vec<_>>(),
        "wedge_share": interval.wedges.map(|c| share(c, walks)),
        "raw_first_share": interval
            .first
            .iter()
            .map(|&c| share(c as f64, interval.firsts))
            .collect::<Vec<_>>(),
        "raw_first_halt_share": share(interval.first_halt as f64, interval.firsts),
        "mean_inversion_factor": share(interval.factor, interval.decisions),
        "inversion_changed": share(interval.inverted as f64, interval.decisions),
        "turn_changed": share(interval.turned as f64, interval.decisions),
        "turn": charges.turn,
        "dwell": dwell(options.route_kappa),
        "turn_advances": interval.advances,
        "raw_logit_max": interval.logit_max,
        "min_reachable_factor": min_factor(options.walk_visits, options.route_kappa, tiles),
        "factor_crossing": crossing(options.route_kappa, 0.0),
        "baseline": charges.baseline,
        "tile_charge": charges.tiles.iter().map(|c| c / fair).collect::<Vec<_>>(),
        "wedge_charge": charges.wedges.iter().map(|c| c * WEDGES as f64).collect::<Vec<_>>(),
        "waves_since_visit_max": charges.last.iter().map(|l| charges.waves - l).max(),
    });
    *interval = EMPTY;
    result
}
