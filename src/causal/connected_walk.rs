//! Walk routes for tile-order waves: one learned no-revisit walk per wave, optional Lambert
//! inversion and rotation step, traffic charges and turn state; see CONNECTED.md §Walk routes.

use super::connected_config::Options;
use super::connected_state::State;
use super::geometry::{wedge, START_TILE, TILES, WEDGES};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

#[path = "connected_walk_admit.rs"]
mod admit;
pub(super) use admit::{is_default_horizon, is_default_kappa, is_off, is_zero, validate};

#[path = "connected_walk_route.rs"]
mod route;
#[cfg(test)]
pub(super) use route::{decide, executed};
pub(super) use route::{Mean, Move, Walker, WaveRoute};

#[path = "connected_walk_telemetry.rs"]
mod telemetry;
pub(super) use telemetry::report;

/// Default averaging horizon of the traffic charges, in waves.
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

/// Dwell level: the u >= 1 where `factor` falls to 1/2 (u = 1 when it is already there). The
/// closed form is -W_{-1}(-c/e) with c = (kappa + 1/2)/2, the lower branch `connected_gain::
/// lambert_w` lacks, so it is found by bisection on the decreasing side of `factor`.
pub(super) fn dwell(kappa: f64) -> f64 {
    if factor(1.0, kappa) <= 0.5 {
        return 1.0;
    }
    let (mut low, mut high) = (1.0f64, 64.0f64);
    for _ in 0..80 {
        let middle = 0.5 * (low + high);
        if factor(middle, kappa) > 0.5 {
            low = middle;
        } else {
            high = middle;
        }
    }
    high
}

/// Training-side walk state in `connected.json`: traffic charges per tile and wedge, the turn,
/// waves folded and each tile's last visiting wave. Never read to change a checkpoint.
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
}

/// Fresh charges exactly when `options` walk.
pub(super) fn fresh(options: &Options) -> Option<Charges> {
    options.walks().then(|| Charges {
        tiles: vec![0.0; TILES],
        wedges: vec![0.0; WEDGES],
        turn: 0,
        waves: 0,
        last: vec![0; TILES],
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
            charges.tiles.len() == TILES
                && charges.wedges.len() == WEDGES
                && charges.last.len() == TILES
                && charges.turn < WEDGES
                && unit(&charges.tiles)
                && unit(&charges.wedges)
                && charges.last.iter().all(|&last| last <= charges.waves),
            "invalid connected walk charges"
        );
    }
    Ok(())
}

impl Options {
    /// Whether this run routes by learned walks.
    pub fn walks(&self) -> bool {
        self.route_training == super::connected_route::RouteTraining::Walk
    }
}

/// What one wave's decisions see, frozen at its start: walk length, per-tile Lambert factors
/// (None without inversion) and the turn k.
#[derive(Clone, Copy, Debug)]
pub(super) struct Steering {
    pub visits: usize,
    pub factors: Option<[f32; TILES]>,
    pub turn: usize,
}

impl Steering {
    /// Steering from `charges` under `options`; None unless walking.
    pub fn of(options: &Options, charges: Option<&Charges>) -> Option<Self> {
        let charges = charges.filter(|_| options.walks())?;
        let visits = options.walk_visits as usize;
        let fair = (visits - 1) as f64 / (TILES - 1) as f64;
        let factors = options.route_inversion.then(|| {
            std::array::from_fn(|tile| match tile {
                START_TILE => 1.0,
                _ => factor(charges.tiles[tile] / fair, options.route_kappa) as f32,
            })
        });
        let turn = if options.route_turn { charges.turn } else { 0 };
        Some(Self {
            visits,
            factors,
            turn,
        })
    }
}

/// The training sampler of the wave starting at `anchor` (deterministic per wave).
pub(super) fn random(state: &State, anchor: u64) -> Option<u64> {
    Some(super::tuning::hash(state.seed, &[anchor, WALK_SALT]))
}

/// Wave end (training only): fold the executed walk into the charges, advance the turn when the
/// receiving wedge's charge passes the dwell level, and record telemetry.
pub(super) fn settle(state: &mut State, route: &WaveRoute) -> Result<()> {
    let options = state.options;
    let charges = state
        .walk
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("connected walk without charges"))?;
    charges.waves += 1;
    let weight = (1.0 / charges.waves as f64).max(1.0 / f64::from(options.route_horizon));
    let mut counts = [0usize; WEDGES];
    let mut receiving: Option<(usize, usize)> = None;
    for &tile in &route.tiles {
        if let Some(group) = wedge(tile) {
            counts[group] += 1;
            // Most tiles wins; ties keep the wedge reached first.
            if receiving.is_none_or(|(_, best)| counts[group] > best) {
                receiving = Some((group, counts[group]));
            }
        }
    }
    for tile in 0..TILES {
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
    telemetry::observe(route, &counts);
    Ok(())
}

#[cfg(test)]
#[path = "connected_walk_contracts.rs"]
mod contracts;
