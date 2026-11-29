//! Deep-row option admission; see CONNECTED.md §Deep rows.

use super::super::connected_config::Options;
use super::super::connected_route::RouteTraining;
use super::super::connected_tile_wave::WaveOrder;
use super::MAX_ROWS;
use anyhow::{ensure, Result};

/// Serialization skip: `deep_rows: 0` keeps every earlier options identity.
pub(in crate::causal) fn is_zero(value: &u32) -> bool {
    *value == 0
}

/// Admission: tile order, sweep routes, log spans with rope (distances), no contextual rows.
pub(in crate::causal) fn validate(options: &Options) -> Result<()> {
    if options.deep_rows == 0 {
        ensure!(
            options.deep_rows_credit,
            "connected deep_rows_credit false requires deep_rows"
        );
        return Ok(());
    }
    ensure!(
        options.deep_rows <= MAX_ROWS,
        "connected deep_rows must be 1..={MAX_ROWS}"
    );
    ensure!(
        options.wave_order == WaveOrder::Tile && options.route_training == RouteTraining::Sweep,
        "connected deep_rows requires wave_order tile and route_training sweep"
    );
    // A deep row's position is its rope distance, aligned with the single-byte log-span rows.
    ensure!(
        options.log_spans && options.rope,
        "connected deep_rows requires log_spans and rope"
    );
    ensure!(
        !options.context_rows && !options.context_gate,
        "connected deep_rows refuses context_rows"
    );
    // Replays re-run old positions position-major, without the rows they trained with.
    ensure!(
        options.replay.is_none() && options.restart.is_none_or(|restart| restart.replay == 0),
        "connected deep_rows refuses anchor replay and restart replay"
    );
    Ok(())
}
