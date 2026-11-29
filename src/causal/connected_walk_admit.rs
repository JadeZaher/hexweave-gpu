//! Walk-route option admission and serialization skips; see CONNECTED.md §Walk routes.

use super::super::connected_config::{CreditMode, Options};
use super::super::connected_tile_wave::WaveOrder;
use super::super::geometry::{tiles_of, MAX_RADIUS};
use super::{DEFAULT_HORIZON, DEFAULT_KAPPA};
use anyhow::{ensure, Result};

/// Serialization skip: `walk_visits: 0` (no walk) keeps every earlier identity.
pub(in crate::causal) fn is_zero(value: &u32) -> bool {
    *value == 0
}

/// Serialization skip for the default-off switches.
pub(in crate::causal) fn is_off(value: &bool) -> bool {
    !*value
}

/// Serialization skip for the default horizon.
pub(in crate::causal) fn is_default_horizon(value: &u32) -> bool {
    *value == DEFAULT_HORIZON
}

/// Serialization skip for the default kappa.
pub(in crate::causal) fn is_default_kappa(value: &f64) -> bool {
    *value == DEFAULT_KAPPA
}

/// Admission: walk options only under `route_training: walk`, which needs tile order, exact
/// credit, and none of the sweep-depth-indexed or route-policy features.
pub(in crate::causal) fn validate(options: &Options) -> Result<()> {
    if !options.walks() {
        ensure!(
            options.walk_visits == 0
                && !options.route_inversion
                && !options.route_inversion_soft
                && !options.route_turn
                && is_default_horizon(&options.route_horizon)
                && is_default_kappa(&options.route_kappa),
            "connected walk_visits, route_inversion, route_inversion_soft, route_turn, route_horizon \
             and route_kappa require route_training walk"
        );
        return Ok(());
    }
    ensure!(
        (2..=tiles_of(MAX_RADIUS) as u32).contains(&options.walk_visits),
        "connected route_training walk requires walk_visits in 2..=<tile count>"
    );
    ensure!(
        (1..=65_536).contains(&options.route_horizon)
            && options.route_kappa.is_finite()
            && options.route_kappa > 0.0
            && options.route_kappa < 2.0,
        "connected route_horizon must be 1..=65536 and route_kappa in (0, 2)"
    );
    ensure!(
        options.wave_order == WaveOrder::Tile,
        "connected route_training walk requires wave_order tile"
    );
    ensure!(
        options.credit_mode == CreditMode::AnchorExact && options.visit_norm,
        "connected route_training walk requires credit_mode anchor_exact and visit_norm"
    );
    ensure!(
        options.route_explore == 0.0
            && options.balance.is_none()
            && options.shared.is_none()
            && options.replay.is_none()
            && options.restart.is_none_or(|restart| restart.replay == 0),
        "connected route_training walk refuses route_explore, balance, shared, replay and \
         restart.replay"
    );
    ensure!(
        !options.route_inversion_soft || options.route_inversion,
        "connected route_inversion_soft requires route_inversion"
    );
    // Tail groups (tail_queries > 1) only share pass-1 window builds, so they are admitted.
    ensure!(
        options.deep_rows == 0,
        "connected route_training walk refuses deep_rows for now: deep rows index tile k-1 by \
         sweep-path depth"
    );
    ensure!(
        options.memory_kind.is_records(),
        "connected route_training walk refuses memory_kind trace for now: trace reads and \
         writes are indexed by sweep-path depth"
    );
    Ok(())
}

/// Walk admission at the run's tile count: walk length and the inversion floor.
pub(in crate::causal) fn validate_tiles(options: &Options, tiles: usize) -> Result<()> {
    if !options.walks() {
        return Ok(());
    }
    ensure!(
        (2..=tiles as u32).contains(&options.walk_visits),
        "connected route_training walk requires walk_visits in 2..={tiles} (the run's tile count)"
    );
    // A tile on every walk has u = (tiles-1)/(V-1); if s stays >= 0 there, nothing flips.
    let floor = super::min_factor(options.walk_visits, options.route_kappa, tiles);
    ensure!(
        !options.route_inversion || floor < 0.0 || options.route_inversion_soft,
        "connected route_inversion cannot flip a preference at walk_visits {} and route_kappa \
         {} (minimum reachable s(u) = {floor:.3} >= 0); raise kappa, lower walk_visits or set \
         route_inversion_soft",
        options.walk_visits,
        options.route_kappa
    );
    Ok(())
}
