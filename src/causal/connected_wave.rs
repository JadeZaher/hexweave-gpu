//! Anchor waves: tiles frozen over `anchor_batch` anchors, then one step each; see CONNECTED.md
//! §Anchor waves.

use super::connected_anchor::{self, Credit};
use super::connected_config::{CreditMode, Options};
use super::connected_lane_apply::{route_gain, routed, Accumulator};
use super::connected_phase_clock as phase_clock;
use super::connected_restart::{self as restart, Mark};
use super::connected_state::State;
use super::connected_step::{self, Tally};
use super::connected_store::Store;
use super::connected_tile_wave::{self as tile_wave, WaveOrder};
use super::core_config::Config;
use super::execution::TrainingSource;
use super::tuning;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

/// Largest admitted `connected.anchor_batch`: the reference path's batch.
pub(super) const MAX_ANCHOR_BATCH: u32 = 128;

/// Waves completed and the tiles their boundaries stepped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Waves {
    pub completed: u64,
    pub tiles_stepped: u64,
}

impl Waves {
    /// Whether no wave has run; such counters are omitted from checkpoints and reports.
    pub fn is_unused(&self) -> bool {
        *self == Self::default()
    }
}

/// Serialization skip for the default `anchor_batch`.
pub(super) fn is_one(value: &u32) -> bool {
    *value == 1
}

/// Admission: 1..=128 (512 under tile order); above 1 only under `anchor_exact`, no replay.
pub(super) fn validate(options: &Options) -> Result<()> {
    let maximum = tile_wave::max_batch(options);
    ensure!(
        (1..=maximum).contains(&options.anchor_batch),
        "connected anchor_batch must be in 1..={maximum}"
    );
    super::connected_tail::validate(options)?;
    tile_wave::validate(options)?;
    tile_wave::validate_passes(options)?;
    if options.anchor_batch == 1 {
        return Ok(());
    }
    ensure!(
        options.credit_mode == CreditMode::AnchorExact,
        "connected anchor_batch above 1 requires credit_mode anchor_exact"
    );
    ensure!(
        options.replay.is_none() && options.restart.is_none_or(|restart| restart.replay == 0),
        "connected anchor_batch above 1 refuses connected.replay and restart.replay: \
         both assume one tile update per anchor"
    );
    Ok(())
}

/// Run admission: the anchor limit and every checkpoint and evaluation fall on a wave end (the
/// shared wave when `connected.shared` is set; it is a multiple of `anchor_batch`).
pub(super) fn validate_run(options: &Options, config: &Config) -> Result<()> {
    let batch = u64::from(
        options
            .shared
            .map_or(options.anchor_batch, |shared| shared.wave),
    );
    ensure!(
        [config.anchors, config.checkpoint_every, config.eval_every]
            .iter()
            .all(|value| value.is_multiple_of(batch)),
        "connected anchors, checkpoint_every and eval_every must be multiples of anchor_batch \
         and of shared.wave"
    );
    tile_wave::validate_run(options, config)
}

/// Wave counters: none at batch 1, waves within anchors, at most every tile per wave.
pub(super) fn validate_state(state: &State) -> Result<()> {
    let waves = state.counters.waves;
    ensure!(
        (state.options.anchor_batch > 1 || waves.is_unused())
            && waves.completed <= state.anchors
            && waves.tiles_stepped
                <= waves
                    .completed
                    .saturating_mul(state.topology.tiles() as u64)
                    .saturating_mul(u64::from(state.options.wave_passes))
            // K > 1 admits only tile-order sweep waves, which step every tile on every pass.
            && (state.options.wave_passes == 1
                || waves.tiles_stepped
                    == waves.completed
                        * state.topology.tiles() as u64
                        * u64::from(state.options.wave_passes)),
        "connected wave accounting mismatch"
    );
    Ok(())
}

/// The training step: the rest of the aligned shared wave when `connected.shared` is set (its
/// write included), else one `unit`.
pub(super) fn step<S: TrainingSource>(
    state: &mut State,
    store: &mut Store,
    source: &S,
    options: Options,
    rate: f64,
    threaded: bool,
) -> Result<f32> {
    if options.shared.is_some() {
        return super::connected_sections_write::step(
            state, store, source, options, rate, threaded,
        );
    }
    unit(state, store, source, options, rate, threaded)
}

/// `connected_step::step` at batch 1, else the rest of the aligned anchor wave.
pub(super) fn unit<S: TrainingSource>(
    state: &mut State,
    store: &mut Store,
    source: &S,
    options: Options,
    rate: f64,
    threaded: bool,
) -> Result<f32> {
    unit_in(
        state,
        store,
        source,
        (options, options.wave_order),
        rate,
        threaded,
    )
}

/// `unit` walking the wave in `order` (tests drive both orders under one options value).
pub(super) fn unit_in<S: TrainingSource>(
    state: &mut State,
    store: &mut Store,
    source: &S,
    (options, order): (Options, WaveOrder),
    rate: f64,
    threaded: bool,
) -> Result<f32> {
    let batch = u64::from(options.anchor_batch);
    if batch == 1 {
        return connected_step::step(state, store, source, options, rate, threaded);
    }
    state.validate()?;
    // Run boundaries are wave ends, and waves are whole tail groups (validate_run).
    ensure!(
        state
            .anchors
            .is_multiple_of(u64::from(options.tail_queries)),
        "connected tail group resumed mid-group"
    );
    ensure!(
        store.precision == options.precision && state.options == options,
        "connected wave precision/options mismatch"
    );
    store.quiescent()?;
    source.validate(&state.cursor)?;
    tuning::set_connected(&options);
    state.ready = false;
    let gpu_wave = state.geometry == super::geometry::Geometry::candidate()
        && options.precision.uses_float_forward();
    gpu_wave.then(|| super::gpu_live::set_wave_active(true));
    // Waves cover anchors [k b, (k + 1) b), so numerics depend only on the anchor index.
    let length = batch - state.anchors % batch;
    let result = match order {
        WaveOrder::Position => wave(state, store, source, options, rate, length),
        WaveOrder::Tile => tile_wave::wave(state, store, source, options, rate, length),
    };
    gpu_wave.then(|| super::gpu_live::set_wave_active(false));
    if result.is_ok() {
        state.ready = true;
        if let Err(error) = state.validate() {
            state.ready = false;
            return Err(error);
        }
    }
    result
}

/// Tile credit summed over a wave: route and exact local gradients, and each tile's route gain
/// as of its last routing anchor.
#[derive(Default)]
struct Pending {
    routes: Accumulator,
    locals: Accumulator,
    route_gains: Vec<f32>,
}

/// `length` anchors under frozen tiles, then the boundary; returns the wave's mean loss.
fn wave<S: TrainingSource>(
    state: &mut State,
    store: &mut Store,
    source: &S,
    options: Options,
    rate: f64,
    length: u64,
) -> Result<f32> {
    // Tiles commit only at the boundary, so one revision snapshot serves every anchor.
    let revisions = store.revisions();
    let start = Mark::of(state);
    let tiles = state.topology.tiles();
    let mut pending = Pending {
        route_gains: vec![0.0; tiles],
        ..Pending::default()
    };
    let (mut visited, mut loss) = (vec![0u64; tiles], 0.0f64);
    let tail = u64::from(options.tail_queries);
    let mut index = 0;
    while index < length {
        let group = if tail > 1 && state.anchors.is_multiple_of(tail) && index + tail <= length {
            let clock = std::time::Instant::now();
            let built = super::connected_tail::prefixes(state, source, tail as usize)?;
            phase_clock::lap(phase_clock::PREFIX, clock);
            built
        } else {
            None
        };
        let size = group.as_ref().map_or(1, Vec::len);
        let mut built = group.map(Vec::into_iter);
        let mut deferred = Vec::with_capacity(size);
        for member in 0..size {
            let mark = Mark::of(state);
            let prefix = built.as_mut().and_then(Iterator::next);
            let tally = anchor(
                state,
                store,
                source,
                options,
                rate,
                &revisions,
                &mut pending,
                prefix,
                &mut deferred,
            )?;
            if member + 1 == size && !deferred.is_empty() {
                // Frozen across the group, then one tick per query in cursor order.
                let clock = std::time::Instant::now();
                for credit in deferred.drain(..) {
                    connected_step::step_shared(state, &credit, rate, &options)?;
                }
                phase_clock::lap(phase_clock::SHARED, clock);
            }
            let seen = restart::visited(state, &mark);
            if index + 1 == length {
                // Before the last anchor advances, as at batch 1: the rate's anchor is that anchor.
                let clock = std::time::Instant::now();
                boundary(state, store, &options, rate, std::mem::take(&mut pending))?;
                phase_clock::lap(phase_clock::BOUNDARY, clock);
            }
            connected_step::advance(state, source, &tally)?;
            restart::observe_loss(state, &seen, tally.loss)?;
            for (count, flag) in visited.iter_mut().zip(seen) {
                *count += u64::from(flag);
            }
            loss += f64::from(tally.loss);
            index += 1;
        }
    }
    let clock = std::time::Instant::now();
    restart::settle(state, store, source, &start, visited, length)?;
    phase_clock::lap(phase_clock::SETTLE, clock);
    Ok((loss / length as f64) as f32)
}

/// One anchor: E, bias and all per-anchor bookkeeping now; its tile credit joins `pending`. A
/// tail query brings its group-built `prefix` and leaves its shared credit in `deferred`.
#[allow(clippy::too_many_arguments)]
fn anchor<S: TrainingSource>(
    state: &mut State,
    store: &mut Store,
    source: &S,
    options: Options,
    rate: f64,
    revisions: &[u64],
    pending: &mut Pending,
    built: Option<super::shared::Prefix>,
    deferred: &mut Vec<Credit>,
) -> Result<Tally> {
    let tail = built.is_some();
    let (prefix, trace) = match built {
        None => {
            let (_, prefix, trace) =
                connected_step::forward(state, store, source, options, revisions)?;
            (prefix, trace)
        }
        Some(prefix) => {
            let clock = std::time::Instant::now();
            let trace = connected_step::route(state, store, options, revisions, &prefix, clock)?;
            (prefix, trace)
        }
    };
    let target = source.anchor_target(&state.cursor)?;
    let clock = std::time::Instant::now();
    let mut credit = connected_anchor::gather(&state.shared, store, &prefix, &trace, target.byte)?;
    let clock = phase_clock::lap(phase_clock::GATHER, clock);
    super::connected_sections_read::observe(state, store, &prefix, &trace, &mut credit)?;
    let observed_target = state.shared.target_feature(target.byte)?;
    let tally = Tally::of(&trace, &credit)?;
    // The advantage uses this anchor's baseline; only the route step waits.
    let advantage = credit.loss - state.baseline;
    for tile in (0..state.topology.tiles()).filter(|&tile| routed(&options, &trace, tile)) {
        let gradient =
            connected_anchor::route_gradient(store, state.geometry, &trace, tile, advantage)?;
        pending.routes.add(tile, gradient)?;
        // The gain batch 1 would use for this anchor's route step (before its observations).
        pending.route_gains[tile] = route_gain(state, store, tile, &options);
    }
    if !tail {
        connected_step::step_shared(state, &credit, rate, &options)?;
    }
    connected_step::observe(state, &trace, &credit, &observed_target, revisions, options)?;
    for (frame, gradient) in trace
        .frames
        .iter()
        .zip(std::mem::take(&mut credit.gradients))
    {
        state.counters.local_visits[frame.tile] += 1;
        pending.locals.add_exact(frame.tile, gradient)?;
    }
    if tail {
        deferred.push(credit);
    }
    phase_clock::lap(phase_clock::SHARED, clock);
    Ok(tally)
}

/// Route steps, then one mean local step per touched tile, each checked out alone.
fn boundary(
    state: &mut State,
    store: &mut Store,
    options: &Options,
    rate: f64,
    pending: Pending,
) -> Result<()> {
    let gains = pending.route_gains;
    pending
        .routes
        .apply_routes(state, store, options, rate, &gains)?;
    // Non-persisted guard: one mean local step per touched tile per wave.
    let (before, tiles) = (state.counters.local_updates, pending.locals.tiles());
    pending
        .locals
        .apply_with_trust(state, store, options, false)?;
    let stepped = state.counters.local_updates - before;
    ensure!(
        stepped <= tiles,
        "connected wave stepped a tile more than once"
    );
    state.counters.waves.completed += 1;
    state.counters.waves.tiles_stepped += stepped;
    store.quiescent()
}

#[cfg(test)]
#[path = "connected_wave_contracts.rs"]
mod contracts;
