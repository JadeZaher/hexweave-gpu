//! Tile-order wave option, admission, activation estimate and telemetry; see CONNECTED.md
//! §Tile-order waves.

use super::super::connected_config::{Options, RouteTraining};
use super::super::core_config::{Config, Data};
use super::super::geometry::{Geometry, TILES, VOCAB};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
#[cfg(not(test))]
use std::sync::atomic::{AtomicU64, Ordering};

/// Largest admitted `anchor_batch` under tile order (position order keeps `MAX_ANCHOR_BATCH`).
pub(in crate::causal) const MAX_TILE_ANCHOR_BATCH: u32 = 512;

/// Route actions of the most connected tile: six neighbours plus halt.
const MAX_ROUTES: usize = 7;

/// Admission bound on the estimated activations one tile-order wave holds.
const MAX_WAVE_ACTIVATION_BYTES: u64 = 256 << 20;

/// How an anchor wave walks its positions and tiles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(in crate::causal) enum WaveOrder {
    /// One position at a time through its whole route (`connected_wave::wave`).
    #[default]
    Position,
    /// One tile at a time for every position of the wave (`connected_tile_wave::wave`).
    Tile,
}

impl WaveOrder {
    /// Serialization skip: the default keeps every earlier options identity.
    pub fn is_position(&self) -> bool {
        *self == Self::Position
    }
}

/// Largest admitted `anchor_batch` for `options`' wave order.
pub(in crate::causal) fn max_batch(options: &Options) -> u32 {
    match options.wave_order {
        WaveOrder::Position => super::super::connected_wave::MAX_ANCHOR_BATCH,
        WaveOrder::Tile => MAX_TILE_ANCHOR_BATCH,
    }
}

/// Tile-order admission: sweep routes, waves, `resident_tiles == workers`, no contextual rows,
/// and a memory lag reaching the previous wave.
pub(in crate::causal) fn validate(options: &Options) -> Result<()> {
    if options.wave_order == WaveOrder::Position {
        return Ok(());
    }
    ensure!(
        options.route_training == RouteTraining::Sweep && options.anchor_batch > 1,
        "connected wave_order tile requires route_training sweep and anchor_batch above 1"
    );
    ensure!(
        options.resident() == options.workers && options.write_behind_tiles == 0,
        "connected wave_order tile requires resident_tiles equal to workers and          write_behind_tiles 0"
    );
    ensure!(
        !options.context_rows && !options.context_gate && options.shared.is_none(),
        "connected wave_order tile refuses context_rows, context_gate and connected.shared"
    );
    ensure!(
        options.memory_lag >= u64::from(options.anchor_batch),
        "connected wave_order tile requires memory_lag >= anchor_batch"
    );
    Ok(())
}

/// Run admission: the estimated wave activations stay within 256 MiB.
pub(in crate::causal) fn validate_run(options: &Options, config: &Config) -> Result<()> {
    if options.wave_order == WaveOrder::Position {
        return Ok(());
    }
    let Data::Corpus { window, .. } = &config.data else {
        return Ok(());
    };
    let estimate = estimate_bytes(options, config.geometry(), *window);
    ensure!(
        estimate <= MAX_WAVE_ACTIVATION_BYTES,
        "connected wave_order tile activation estimate {estimate} bytes exceeds 256 MiB for width {} ffn {} heads {} window {window}: lower anchor_batch ({}), deep_rows ({}) or the corpus window, or narrow the geometry",
        config.geometry().width,
        config.geometry().ffn,
        config.geometry().heads,
        options.anchor_batch,
        options.deep_rows
    );
    Ok(())
}

/// Estimated peak bytes of one wave: per position its window and window adjoint, and per frame
/// the visit vectors plus the activation cache (attention probabilities scale with the rows).
pub(in crate::causal) fn estimate_bytes(
    options: &Options,
    geometry: Geometry,
    window: usize,
) -> u64 {
    // Landmark spans have no closed-form row count; the window bounds them.
    let rows = if options.log_spans {
        super::super::connected_landmark::log_spans(window).len()
    } else {
        window
    };
    let (width, heads, ffn) = (geometry.width, geometry.heads, geometry.ffn);
    // Trace memory also holds every read's parts and history (CONNECTED.md §Trace memory).
    let traced = if options.memory_kind.is_records() {
        0
    } else {
        super::super::connected_trace::COUNT + 1
    };
    // Deep rows: every frame may hold R gated rows, their probabilities and their adjoints.
    let deep = options.deep_rows as usize;
    // Per frame: 18 counted width vectors plus one of slack for scalars and the window's inverse
    // row, 2 per head (score vectors and summaries), 5 FFN vectors,
    // the route heads (2 width + routes), attention probabilities, and the deep rows.
    let frame = (19 + 2 * heads + traced) * width
        + 5 * ffn
        + 2 * MAX_ROUTES
        + heads * (rows + deep)
        + 2 * deep * width;
    // Window, window adjoint and the dense readout embedding gradient (VOCAB x width).
    let position = 2 * rows * width + VOCAB * width + TILES * frame;
    // An evaluation replay under trace memory also holds every tile's overlay copy.
    let overlay = if traced == 0 {
        0
    } else {
        TILES * super::super::connected_trace::bytes(width)
    };
    // The rolling deep-row cache (CONNECTED.md §Deep rows).
    let cache = (TILES - 1) * deep * width * 4;
    (u64::from(options.anchor_batch) * position as u64) * 4 + (overlay + cache) as u64
}

/// Process-lifetime peak of measured wave activation bytes; telemetry only, never state.
#[cfg(not(test))]
static PEAK_ACTIVATION: AtomicU64 = AtomicU64::new(0);

/// Tests run concurrently on one process, so each test thread keeps its own peak.
#[cfg(test)]
thread_local! {
    static PEAK_ACTIVATION: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Raises the measured peak to `bytes`.
pub(in crate::causal) fn observe_activation(bytes: usize) {
    #[cfg(not(test))]
    PEAK_ACTIVATION.fetch_max(bytes as u64, Ordering::Relaxed);
    #[cfg(test)]
    PEAK_ACTIVATION.with(|peak| peak.set(peak.get().max(bytes as u64)));
}

/// The largest `wave_activation_bytes` any tile-order wave of this process held.
pub(in crate::causal) fn peak_activation() -> u64 {
    #[cfg(not(test))]
    return PEAK_ACTIVATION.load(Ordering::Relaxed);
    #[cfg(test)]
    PEAK_ACTIVATION.with(std::cell::Cell::get)
}

/// Bytes held in windows, frames (with caches) and window adjoints: the wave's peak.
pub(super) fn held_bytes(
    windows: &[super::Window],
    traces: &[super::Trace],
    adjoints: &[super::Adjoint],
    tasks: &[super::Task],
) -> usize {
    let float = std::mem::size_of::<f32>();
    let windows: usize = windows
        .iter()
        .map(|w| (w.prefix.memory.len() + w.prefix.inverse.len()) * float + w.prefix.bytes.len())
        .sum();
    let frames: usize = traces
        .iter()
        .flat_map(|trace| &trace.frames)
        .map(|f| {
            let vectors = f.input.len() + f.output.len() + f.history.len();
            (vectors + f.heads.len() + f.latent.len()) * float + f.cache.bytes()
        })
        .sum();
    let adjoints: usize = adjoints.iter().map(|a| a.prefix.len() * float).sum();
    let readout: usize = tasks
        .iter()
        .map(|t| t.embedding_gradient.len() * float)
        .sum();
    windows + frames + adjoints + readout
}

/// The curriculum rate scale, or 1 when `wave_rate_scale` is off.
pub(super) fn rate_scale(options: &Options, scale: f64) -> f64 {
    if options.wave_rate_scale {
        scale
    } else {
        1.0
    }
}
