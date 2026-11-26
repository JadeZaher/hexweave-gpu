//! Observed anchor followed by predictor-driven local lanes; see AGENTS.md.

use super::connected_anchor::{self, Credit, Trace};
use super::connected_config::{CreditMode, Options};
use super::connected_lane_apply::{track_rms, Accumulator};
use super::connected_signal::{Kind, Record};
use super::connected_state::State;
use super::connected_store::Store;
use super::connected_update::{self, Mode};
use super::execution::TrainingSource;
use super::geometry::TILES;
use super::shared::Prefix;
use super::tile_gradients::TileGradients;
use super::tuning;
use anyhow::{ensure, Result};

/// Only a complete anchor-plus-local phase can become checkpointable.
pub(super) fn step<S: TrainingSource>(
    state: &mut State,
    store: &mut Store,
    source: &S,
    options: Options,
    rate: f64,
    threaded: bool,
) -> Result<f32> {
    state.validate()?;
    anyhow::ensure!(
        store.precision == options.precision && state.options == options,
        "connected step precision/options mismatch"
    );
    store.quiescent()?;
    source.validate(&state.cursor)?;
    tuning::set_slice_mode(options.slice_mode);
    state.ready = false;
    let result = complete(state, store, source, options, rate, threaded);
    if result.is_ok() {
        state.ready = true;
        if let Err(error) = state.validate() {
            state.ready = false;
            return Err(error);
        }
    }
    result
}

fn complete<S: TrainingSource>(
    state: &mut State,
    store: &mut Store,
    source: &S,
    options: Options,
    rate: f64,
    threaded: bool,
) -> Result<f32> {
    let bytes = source.pending_prefix(&state.cursor)?;
    let prefix = state.shared.prefix(&bytes)?;
    let revisions = std::array::from_fn(|id| store.slots[id].meta.revision);
    let random = tuning::hash(state.seed, &[state.anchors, 0x414e4348]);
    let trace = connected_anchor::forward(
        store,
        state.geometry,
        &prefix,
        options.visits,
        Some(random),
        |tile, input| {
            state.counters.memory_reads += 1;
            state
                .memory
                .query(input, tile, state.epoch, &revisions, state.anchors)
        },
    )?;
    // The target is unavailable to every route computation above this boundary.
    let target = source.anchor_target(&state.cursor)?;
    let credit = connected_anchor::gather(&state.shared, store, &prefix, &trace, target.byte)?;
    // The label feature under the E that produced these corrections (CONNECTED.md §v5).
    let observed_target = state.shared.target_feature(target.byte)?;
    // The readout input is normalized, so the scale bound applies to each raw visit output.
    let (visit_mean, visit_max) = visit_rms(&trace);
    ensure!(
        visit_max <= 1e3,
        "connected visit output exceeded its bound"
    );
    update_routes(state, store, &trace, credit.loss, options, rate)?;
    let embedding = connected_update::apply_embedding(
        &mut state.shared,
        &mut state.shared_latent,
        &credit.embedding,
        rate,
        &options,
    )?;
    state.counters.embedding_transitions += embedding.transitions as u64;
    if let Some(gradient) = &credit.bias_gradient {
        connected_update::apply_bias(
            &mut state.shared,
            &mut state.bias_latent,
            gradient,
            rate,
            &options,
        )?;
    }
    observe(
        state,
        &trace,
        &credit,
        &observed_target,
        &revisions,
        options,
    )?;
    // Local lanes consume the newly updated E (fresh prefix inside `apply_tile_credit`) and step
    // tiles at the scheduled `local_rate`; `rate` above drove routes, E and the bias.
    apply_tile_credit(
        state,
        store,
        &bytes,
        &prefix,
        &trace,
        credit.gradients,
        &observed_target,
        target.byte,
        options,
        threaded,
    )?;
    source.advance_anchor(&mut state.cursor)?;
    state.anchors += 1;
    state.counters.loss_sum += f64::from(credit.loss);
    state.counters.readout_rms_sum += f64::from(credit.output_rms);
    state.counters.visit_rms_sum += visit_mean;
    state.counters.visit_rms_max = state.counters.visit_rms_max.max(visit_max);
    state.counters.knot_overflow_sum += knot_overflow(&trace);
    state.baseline = 0.9 * state.baseline + 0.1 * credit.loss;
    Ok(credit.loss)
}

#[allow(clippy::too_many_arguments)]
fn apply_tile_credit(
    state: &mut State,
    store: &mut Store,
    bytes: &[u8],
    anchor_prefix: &Prefix,
    trace: &Trace,
    exact_gradients: Vec<TileGradients>,
    observed_target: &[f32],
    target: u8,
    options: Options,
    threaded: bool,
) -> Result<()> {
    match options.credit_mode {
        CreditMode::Lanes => {
            let local_prefix = state.shared.prefix(bytes)?;
            super::connected_lanes::run(state, store, &local_prefix, target, options, threaded)
        }
        CreditMode::AnchorPredicted => super::connected_lanes::run_anchor_predicted(
            state,
            store,
            anchor_prefix,
            trace,
            observed_target,
            options,
        ),
        CreditMode::AnchorExact | CreditMode::Hybrid => {
            let mut gradients = Accumulator::default();
            for (frame, gradient) in trace.frames.iter().zip(exact_gradients) {
                state.counters.local_visits[frame.tile] += 1;
                gradients.add_exact(frame.tile, gradient)?;
            }
            if options.credit_mode == CreditMode::Hybrid {
                let local_prefix = state.shared.prefix(bytes)?;
                super::connected_lanes::run_with_accumulator(
                    state,
                    store,
                    &local_prefix,
                    target,
                    options,
                    threaded,
                    gradients,
                    true,
                )
            } else {
                gradients.apply_with_trust(state, store, &options, false)?;
                store.quiescent()
            }
        }
    }
}

/// Mean fraction of FFN preactivations beyond the outer knots over the anchor's frames.
pub(super) fn knot_overflow(trace: &Trace) -> f64 {
    let total: f64 = trace
        .frames
        .iter()
        .map(|frame| f64::from(frame.knot_overflow))
        .sum();
    total / trace.frames.len().max(1) as f64
}

/// Mean and maximum raw (pre-normalization) visit RMS over the anchor's frames.
pub(super) fn visit_rms(trace: &Trace) -> (f64, f64) {
    let values = trace.frames.iter().map(|frame| f64::from(frame.raw_rms));
    let maximum = values.clone().fold(0.0, f64::max);
    let mean = values.sum::<f64>() / trace.frames.len().max(1) as f64;
    (mean, maximum)
}

fn update_routes(
    state: &mut State,
    store: &mut Store,
    trace: &Trace,
    loss: f32,
    options: Options,
    rate: f64,
) -> Result<()> {
    for tile in 0..TILES {
        if !trace
            .frames
            .iter()
            .any(|frame| frame.tile == tile && frame.action.is_some())
        {
            continue;
        }
        let gradient = connected_anchor::route_gradient(
            store,
            state.geometry,
            trace,
            tile,
            loss - state.baseline,
        )?;
        let revision = store.slots[tile].meta.revision;
        let gain = state.gains[tile].value_at(state.epoch, revision, &options);
        let mut lease = store.checkout(tile)?;
        let update = (|| {
            let (tile, latents) = lease.parts_mut()?;
            connected_update::apply(
                tile,
                latents,
                &gradient,
                rate,
                gain,
                &options,
                Mode::RouteOnly,
            )
        })();
        let update = match update {
            Ok(update) => update,
            Err(error) => {
                store.abort(tile);
                return Err(error);
            }
        };
        store.commit(lease)?;
        state.counters.route_updates += 1;
        state.counters.tile_transitions += update.transitions as u64;
        state.counters.opposed_momentum += update.opposed_momentum as u64;
        track_rms(&mut state.counters, tile, update.max_rms);
    }
    Ok(())
}

/// Fits every frame's observed correction, conditioned on the anchor's label feature `target`.
pub(super) fn observe(
    state: &mut State,
    trace: &Trace,
    credit: &Credit,
    target: &[f32],
    revisions: &[u64; TILES],
    options: Options,
) -> Result<()> {
    for (frame, correction) in trace.frames.iter().zip(&credit.corrections) {
        let record = Record {
            input: frame.input.clone(),
            output: frame.output.clone(),
            history: frame.history.clone(),
            correction: correction.clone(),
            tile_id: frame.tile,
            revision: revisions[frame.tile],
            shared_revision: state.anchors,
            epoch: state.epoch,
            kind: Kind::Observed,
            lane: None,
        };
        let metrics = state
            .predictor
            .fit(&record, target, options.predictor_rate)?;
        state.gains[frame.tile].observe(&metrics, state.epoch, revisions[frame.tile], &options)?;
        state.memory.publish(record)?;
        state.epoch += 1;
        state.counters.predictor_fits += 1;
        state.counters.predictor_mse_sum += metrics.mse;
        state.counters.predictor_zero_mse_sum += metrics.zero_mse;
        state.counters.predictor_cosine_sum += metrics.cosine;
        state.counters.observed_records += 1;
        state.counters.anchor_visits[frame.tile] += 1;
    }
    Ok(())
}
