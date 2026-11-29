//! Trace-memory option and admission; see CONNECTED.md §Trace memory.

use super::super::connected_config::{CreditMode, Options, SliceMode};
use super::super::connected_route::RouteTraining;
use super::super::connected_tile_wave::WaveOrder;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

/// Where a tile's `history` input comes from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(in crate::causal) enum MemoryKind {
    /// Similarity-weighted shared records (`connected_retrieval`).
    #[default]
    Records,
    /// The tile's own gated traces.
    Trace,
}

impl MemoryKind {
    /// Serialization skip: the default keeps every earlier options identity.
    pub fn is_records(&self) -> bool {
        *self == Self::Records
    }
}

/// Trace admission: tile order, sweep routes, full slices, no lanes and no anchor replay.
pub(in crate::causal) fn validate(options: &Options) -> Result<()> {
    if options.memory_kind.is_records() {
        return Ok(());
    }
    // The gate gradient covers only the pulse path (router and slice hash get no credit):
    // loosening slice_mode or the route rules here must revisit it.
    ensure!(
        options.wave_order == WaveOrder::Tile
            && options.route_training == RouteTraining::Sweep
            && options.slice_mode == SliceMode::Full,
        "connected memory_kind trace requires wave_order tile, route_training sweep and slice_mode full"
    );
    ensure!(
        !options.credit_mode.uses_lanes() && options.credit_mode == CreditMode::AnchorExact,
        "connected memory_kind trace requires credit_mode anchor_exact (no lanes)"
    );
    ensure!(
        options.history
            && options.replay.is_none()
            && options.restart.is_none_or(|restart| restart.replay == 0),
        "connected memory_kind trace requires history on and refuses anchor replay"
    );
    Ok(())
}
