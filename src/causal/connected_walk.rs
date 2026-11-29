//! Walk routes for tile-order waves: one learned no-revisit walk per block of positions,
//! optional Lambert inversion and rotation step, traffic charges, route baseline and turn
//! state; see CONNECTED.md §Walk routes.

use super::connected_config::Options;
use super::connected_state::State;
use super::geometry::{Topology, VOCAB, WEDGES};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

#[path = "connected_walk_admit.rs"]
mod admit;
pub(super) use admit::{
    is_default_horizon, is_default_kappa, is_off, is_zero, validate, validate_tiles,
};

#[path = "connected_walk_route.rs"]
mod route;
#[cfg(test)]
pub(super) use route::{decide, executed};
pub(super) use route::{Mean, Move, Walker, WaveRoute};

#[path = "connected_walk_window.rs"]
mod window;
pub(super) use window::{block_walker, Window};

#[path = "connected_walk_step.rs"]
mod step;
pub(super) use step::{route_step, RouteStep};

#[path = "connected_walk_telemetry.rs"]
mod telemetry;
pub(super) use telemetry::report;

/// Default averaging horizon of the traffic charges and route baseline, in waves.
pub(super) const DEFAULT_HORIZON: u32 = 64;

/// Default Lambert offset kappa (zero crossing of `factor` near u = 2.68).
pub(super) const DEFAULT_KAPPA: f64 = 1.0;

/// Hash salt of a wave's walk sampler (`WALK`).
const WALK_SALT: u64 = 0x5741_4c4b;

/// Lambert traffic factor: `s(u) = 2 u e^(1-u) - kappa` for u >= 1, else 1. `u e^(1-u)` is the
/// curve inverted by Lambert W (https://en.wikipedia.org/wiki/Lambert_W_function).
pub(super) fn factor(u: f64, kappa: f64) -> f64 {
    if u < 1.0 {
        1.0
    } else {
        2.0 * u * (1.0 - u).exp() - kappa
    }
}

/// The u >= 1 where `factor` falls to `level` (1 when it already has). The closed form is
/// -W_{-1}(-c/e) with c = (kappa + level)/2, the lower branch `connected_gain::lambert_w` lacks,
/// so it is found by bisection on the decreasing side of `factor`.
pub(super) fn crossing(kappa: f64, level: f64) -> f64 {
    if factor(1.0, kappa) <= level {
        return 1.0;
    }
    let (mut low, mut high) = (1.0f64, 64.0f64);
    for _ in 0..80 {
        let middle = 0.5 * (low + high);
        if factor(middle, kappa) > level {
            low = middle;
        } else {
            high = middle;
        }
    }
    high
}

/// Dwell level of the turn: the u where s(u) = 1/2.
pub(super) fn dwell(kappa: f64) -> f64 {
    crossing(kappa, 0.5)
}

/// Smallest s(u) walks of `visits` of `tiles` tiles can reach: a tile on every walk has u =
/// (tiles-1)/(V-1), and s decreases past fair share.
pub(super) fn min_factor(visits: u32, kappa: f64, tiles: usize) -> f64 {
    factor((tiles - 1) as f64 / f64::from(visits.max(2) - 1), kappa)
}

/// Training-side walk state in `connected.json`: traffic charges per tile and wedge, the turn,
/// waves folded, each tile's last visiting wave, the route baseline and the block window.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Charges {
    /// Exponential share of walks visiting each tile over `route_horizon` waves.
    pub tiles: Vec<f64>,
    /// Exponential share of each wedge in the walks' non-centre tiles.
    pub wedges: Vec<f64>,
    /// Rotation step k in 0..6.
    pub turn: usize,
    /// Waves folded into the charges.
    pub waves: u64,
    /// The `waves` count after each tile's last visit (0: never visited).
    pub last: Vec<u64>,
    /// Route baseline: exponential mean wave loss over `route_horizon` waves.
    pub baseline: f64,
    /// Decision inputs of the current and previous training wave (`connected_walk_window`).
    pub window: Window,
}

/// Fresh charges exactly when `options` walk: every tile at fair share (u = 1; the centre, on
/// every walk, at 1) and every wedge at 1/6, so the first waves do not invert.
pub(super) fn fresh(options: &Options, topology: &Topology) -> Option<Charges> {
    let tiles = topology.tiles();
    let fair = f64::from(options.walk_visits.max(2) - 1) / (tiles - 1) as f64;
    options.walks().then(|| Charges {
        tiles: (0..tiles)
            .map(|tile| if tile == topology.start() { 1.0 } else { fair })
            .collect(),
        wedges: vec![1.0 / WEDGES as f64; WEDGES],
        turn: 0,
        waves: 0,
        last: vec![0; tiles],
        baseline: (VOCAB as f64).ln(),
        window: Window::default(),
    })
}

/// State check: charges present exactly under walk routes, shaped and bounded.
pub(super) fn validate_state(state: &State) -> Result<()> {
    ensure!(
        state.walk.is_some() == state.options.walks(),
        "connected walk charges/options mismatch"
    );
    if let Some(charges) = &state.walk {
        let unit = |values: &[f64]| {
            values
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        };
        ensure!(
            charges.tiles.len() == state.topology.tiles()
                && charges.wedges.len() == WEDGES
                && charges.last.len() == state.topology.tiles()
                && charges.turn < WEDGES
                && unit(&charges.tiles)
                && unit(&charges.wedges)
                && charges.last.iter().all(|&last| last <= charges.waves)
                && charges.baseline.is_finite(),
            "invalid connected walk charges"
        );
        charges.window.validate(state.geometry)?;
    }
    Ok(())
}

impl Options {
    /// Whether this run routes by learned walks.
    pub fn walks(&self) -> bool {
        self.route_training == super::connected_route::RouteTraining::Walk
    }
}

/// What one block's decisions see, frozen at its start: walk length, per-tile Lambert factors
/// (None without inversion) and the turn k.
#[derive(Clone, Debug)]
pub(super) struct Steering {
    /// The run's mesh and its turn tables.
    pub topology: &'static Topology,
    pub visits: usize,
    pub factors: Option<Vec<f32>>,
    pub turn: usize,
}

impl Steering {
    /// Steering from `charges` under `options`; None unless walking.
    pub fn of(
        options: &Options,
        charges: Option<&Charges>,
        topology: &'static Topology,
    ) -> Option<Self> {
        let charges = charges.filter(|_| options.walks())?;
        let visits = options.walk_visits as usize;
        let tiles = topology.tiles();
        let fair = (visits - 1) as f64 / (tiles - 1) as f64;
        let factors = options.route_inversion.then(|| {
            (0..tiles)
                .map(|tile| match tile {
                    start if start == topology.start() => 1.0,
                    _ => factor(charges.tiles[tile] / fair, options.route_kappa) as f32,
                })
                .collect()
        });
        let turn = if options.route_turn { charges.turn } else { 0 };
        Some(Self {
            topology,
            visits,
            factors,
            turn,
        })
    }
}

/// The training sampler of the wave starting at `anchor` (deterministic per wave).
pub(super) fn random(state: &State, anchor: u64) -> Option<u64> {
    #[cfg(test)]
    if ARGMAX.with(std::cell::Cell::get) {
        return None;
    }
    Some(super::tuning::hash(state.seed, &[anchor, WALK_SALT]))
}

#[cfg(test)]
thread_local! {
    /// Test switch: training walks take the argmax.
    pub(super) static ARGMAX: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test log: (stream position, route tiles) of every walk forward on this thread.
    pub(super) static ROUTES: std::cell::RefCell<Vec<(u64, Vec<usize>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Test log of the route each stream position took; a no-op outside tests.
pub(super) fn log_routes(keys: impl Iterator<Item = u64>, tiles: &[usize]) {
    #[cfg(test)]
    ROUTES.with(|log| {
        let mut log = log.borrow_mut();
        log.extend(keys.map(|key| (key, tiles.to_vec())));
    });
    #[cfg(not(test))]
    let _ = (keys, tiles);
}

/// Wave end (training only): fold the executed walk into the charges (exponential, weight
/// 1/tau, from fair share) and the wave's mean `loss` into the route baseline, advance the turn
/// when the receiving wedge's charge passes the dwell level, and record telemetry.
pub(super) fn settle(state: &mut State, route: &WaveRoute, loss: f64) -> Result<()> {
    let (options, topology) = (state.options, state.topology);
    let charges = state
        .walk
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("connected walk without charges"))?;
    charges.waves += 1;
    let weight = 1.0 / f64::from(options.route_horizon);
    charges.baseline += weight * (loss - charges.baseline);
    let mut counts = [0usize; WEDGES];
    let mut receiving: Option<(usize, usize)> = None;
    for &tile in &route.tiles {
        if let Some(group) = topology.wedge(tile) {
            counts[group] += 1;
            // Most tiles wins; ties keep the wedge reached first.
            if receiving.is_none_or(|(_, best)| counts[group] > best) {
                receiving = Some((group, counts[group]));
            }
        }
    }
    for tile in 0..topology.tiles() {
        let visited = route.tiles.contains(&tile);
        charges.tiles[tile] += weight * (f64::from(u8::from(visited)) - charges.tiles[tile]);
        if visited {
            charges.last[tile] = charges.waves;
        }
    }
    let outer = (route.tiles.len() - 1).max(1) as f64;
    for (group, count) in counts.iter().enumerate() {
        charges.wedges[group] += weight * (*count as f64 / outer - charges.wedges[group]);
    }
    let turned = match receiving {
        Some((group, _)) if options.route_turn => {
            charges.wedges[group] * WEDGES as f64 > dwell(options.route_kappa)
        }
        _ => false,
    };
    if turned {
        charges.turn = (charges.turn + 1) % WEDGES;
    }
    telemetry::observe(route, &counts, turned, topology.tiles());
    Ok(())
}

#[cfg(test)]
#[path = "connected_walk_contracts.rs"]
mod contracts;

#[cfg(test)]
#[path = "connected_walk_batch_contracts.rs"]
mod batch_contracts;
