//! Tile-order waves repeated K times per anchor (`connected.wave_passes`): admission, the
//! pass loop and first/last-pass loss telemetry; see CONNECTED.md §Repeated wave passes.

use super::super::connected_config::{CreditMode, Options, RouteTraining};
use super::super::connected_deep::{self as deep, Batch};
use super::super::connected_phase_clock::{self as phase_clock, lap};
use super::super::connected_state::State;
use super::super::connected_store::Store;
use super::super::connected_update::UpdateMetrics;
use super::super::connected_walk as walk;
use super::super::shared::Task;
use super::{admit::rate_scale, backward, forward, walker, Adjoint, Trace, WaveOrder, Window};
use anyhow::{ensure, Result};
use std::sync::Mutex;
use std::time::Instant;

/// Largest admitted `wave_passes`.
const MAX_PASSES: u32 = 8;

/// Serialization skip: one pass keeps every earlier options identity.
pub(in crate::causal) fn is_one(value: &u32) -> bool {
    *value == 1
}

/// Admission: 1..=8; above 1 only with tile order, anchor_exact credit and sweep routes.
pub(in crate::causal) fn validate(options: &Options) -> Result<()> {
    ensure!(
        (1..=MAX_PASSES).contains(&options.wave_passes),
        "connected wave_passes must be in 1..={MAX_PASSES}"
    );
    ensure!(
        options.wave_passes == 1
            || (options.wave_order == WaveOrder::Tile
                && options.credit_mode == CreditMode::AnchorExact
                && options.route_training == RouteTraining::Sweep),
        "connected wave_passes above 1 requires wave_order tile, credit_mode anchor_exact and route_training sweep"
    );
    // Trace memory writes this wave's adjoint-derived rows in pass k for pass k+1 to read (label leak).
    ensure!(
        options.wave_passes == 1 || options.memory_kind.is_records(),
        "connected wave_passes above 1 requires memory_kind records (trace memory leaks labels across passes)"
    );
    // Each pass advances tile revisions by one, so the source-tile lag must exceed K.
    ensure!(
        options.wave_passes == 1 || options.memory_lag > u64::from(options.wave_passes),
        "connected wave_passes above 1 requires memory_lag greater than wave_passes"
    );
    Ok(())
}

/// What the last pass leaves for the wave's bookkeeping.
pub(super) struct Outcome {
    pub traces: Vec<Trace>,
    pub tasks: Vec<Task>,
    pub adjoints: Vec<Adjoint>,
    pub updates: Vec<(usize, UpdateMetrics)>,
    pub route: walk::WaveRoute,
    pub losses: f64,
}

/// Pass inputs shared by every pass of one wave.
pub(super) struct Wave<'a> {
    pub windows: &'a [Window],
    pub rows: Option<(&'a Batch, &'a deep::Cache)>,
    pub revisions: &'a [u64],
    pub rate: f64,
    pub anchor: u64,
}

/// Runs the wave's forward, readout and backward `wave_passes` times on the same windows
/// (Gauss-Seidel: pass k+1 reads the tiles pass k stepped); the last pass's results are kept.
pub(super) fn run(
    state: &mut State,
    store: &mut Store,
    options: &Options,
    wave: &Wave<'_>,
    mut clock: Instant,
) -> Result<Outcome> {
    let (windows, passes) = (wave.windows, options.wave_passes);
    let mean = windows.iter().map(|window| window.scale).sum::<f64>() / windows.len() as f64;
    let scale = rate_scale(options, mean);
    let (mut first, mut updates) = (0.0, Vec::new());
    for pass in 1..=passes {
        let (walker, mut window) = walker(state, options);
        let route = (wave.revisions, walker, window.as_mut());
        let (mut traces, reads, route) =
            forward(state, store, options, route, (windows, wave.rows))?;
        if pass == passes {
            walk::log_routes(
                state.anchors..state.anchors + windows.len() as u64,
                &route.tiles,
            );
            if let (Some(charges), Some(window)) = (state.walk.as_mut(), window) {
                charges.window = window;
            }
        }
        clock = lap(phase_clock::ROUTE, clock);
        let started = Instant::now();
        let tasks = (traces.iter().zip(windows))
            .map(|(trace, window)| state.shared.task(&trace.output, window.target))
            .collect::<Result<Vec<_>>>()?;
        phase_clock::tile_lap(phase_clock::TASK, started);
        clock = lap(phase_clock::GATHER, clock);
        // Walk routes train on the wave's mean loss against the route baseline before this wave.
        let losses =
            tasks.iter().map(|task| f64::from(task.loss)).sum::<f64>() / tasks.len() as f64;
        if pass == 1 {
            first = losses;
        }
        let baseline = state.walk.as_ref().map_or(0.0, |charges| charges.baseline);
        let steer = (&route, wave.rate, (losses - baseline) as f32);
        let held = (windows, traces.as_mut_slice(), reads.as_slice());
        // The tile step's schedule anchor is the wave's last, as at the position-order boundary.
        let (adjoints, stepped) = backward(
            state,
            store,
            options,
            held,
            (&tasks, wave.rows),
            (wave.anchor, scale),
            steer,
            clock,
        )?;
        updates.extend(stepped);
        clock = Instant::now();
        if pass == passes {
            observe(first, losses);
            return Ok(Outcome {
                traces,
                tasks,
                adjoints,
                updates,
                route,
                losses,
            });
        }
    }
    unreachable!("wave_passes is at least one")
}

/// Interval sums of the first- and last-pass wave mean losses and the waves they cover.
static INTERVAL: Mutex<(f64, f64, u64)> = Mutex::new((0.0, 0.0, 0));

#[cfg(test)]
thread_local! {
    static LAST_WAVE: std::cell::Cell<(f64, f64)> = const { std::cell::Cell::new((0.0, 0.0)) };
}

/// Records one wave's first- and last-pass mean loss; telemetry only, never state.
fn observe(first: f64, last: f64) {
    if let Ok(mut sums) = INTERVAL.lock() {
        *sums = (sums.0 + first, sums.1 + last, sums.2 + 1);
    }
    #[cfg(test)]
    LAST_WAVE.with(|wave| wave.set((first, last)));
}

/// Test hook: this thread's most recent wave `(first, last)` mean pass losses.
#[cfg(test)]
pub(in crate::causal) fn last_wave() -> (f64, f64) {
    LAST_WAVE.with(|wave| wave.get())
}

/// Adds the interval's mean first- and last-pass wave losses to a log line, then resets them.
pub(in crate::causal) fn report(value: &mut serde_json::Value, options: &Options) {
    if options.wave_passes <= 1 {
        return;
    }
    let (first, last, waves) = INTERVAL
        .lock()
        .map(|mut sums| std::mem::take(&mut *sums))
        .unwrap_or_default();
    let mean = |sum: f64| (waves > 0).then(|| sum / waves as f64);
    value["wave_passes"] = serde_json::json!(options.wave_passes);
    value["wave_passes_first_loss"] = serde_json::json!(mean(first));
    value["wave_passes_last_loss"] = serde_json::json!(mean(last));
}
