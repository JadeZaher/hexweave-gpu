//! Deep-row option admission; see CONNECTED.md §Deep rows.

use super::super::connected_config::Options;
use super::super::connected_route::RouteTraining;
use super::super::connected_tile_wave::WaveOrder;
use super::{window_far_rows, FINAL_MAX_BATCH, MAX_FAR_ROWS, MAX_ROWS};
use anyhow::{ensure, Result};

/// Serialization skip: `deep_rows: 0` keeps every earlier options identity.
pub(in crate::causal) fn is_zero(value: &u32) -> bool {
    *value == 0
}

/// Admission: tile order, sweep routes, log spans with rope (distances), no contextual rows;
/// `deep_far` only bounds R lower (credit stays exact: a far row is a row of its position).
pub(in crate::causal) fn validate(options: &Options) -> Result<()> {
    if options.deep_rows == 0 {
        ensure!(
            options.deep_rows_credit,
            "connected deep_rows_credit false requires deep_rows"
        );
        ensure!(!options.deep_far, "connected deep_far requires deep_rows");
        ensure!(
            !options.deep_source.is_final(),
            "connected deep_source final or oracle requires deep_rows"
        );
        ensure!(
            options.deep_oracle_bytes == super::oracle::DEFAULT_BYTES,
            "connected deep_oracle_bytes needs deep_source oracle"
        );
        return Ok(());
    }
    if options.deep_source.is_final() {
        validate_final(options)?;
    }
    // Far rows reach hundreds of positions back, so the cache (not the window) bounds R; a
    // final-state cache is one vector per position, so the window's far spans bound it.
    let limit = match (options.deep_far, options.deep_source.is_final()) {
        (_, true) => window_far_rows() as u32,
        (true, false) => MAX_FAR_ROWS,
        (false, false) => MAX_ROWS,
    };
    ensure!(
        options.deep_rows <= limit,
        "connected deep_rows must be 1..={limit}{}",
        if options.deep_far {
            " with deep_far"
        } else {
            ""
        }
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

/// `deep_source: final`: far rows, detached, and waves short enough that every source is old.
fn validate_final(options: &Options) -> Result<()> {
    ensure!(
        options.deep_source.is_oracle() || options.deep_oracle_bytes == super::oracle::DEFAULT_BYTES,
        "connected deep_oracle_bytes needs deep_source oracle"
    );
    ensure!(
        (1..=16).contains(&options.deep_oracle_bytes),
        "connected deep_oracle_bytes must be 1..=16"
    );
    ensure!(
        options.deep_far,
        "connected deep_source final requires deep_far (near positions have no final state yet)"
    );
    ensure!(
        !options.deep_rows_credit,
        "connected deep_source final requires deep_rows_credit false: a cached final state is \
         detached (its writer has already stepped); see AGENTS.md §Final-state deep rows"
    );
    ensure!(
        options.anchor_batch as usize <= FINAL_MAX_BATCH,
        "connected deep_source final requires anchor_batch <= {FINAL_MAX_BATCH}: a position's \
         final state exists only after its wave, and far offsets start at {}",
        FINAL_MAX_BATCH
    );
    Ok(())
}
