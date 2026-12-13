//! Observed anchor followed by predictor-driven local lanes; see AGENTS.md.

use super::{
    connected_anchor::{self, Credit, Trace},
    connected_config::{CreditMode, Options},
    connected_lane_apply::Accumulator,
    connected_restart::{self as restart, Mark},
    connected_signal::{Kind, Record},
    connected_state::State,
    connected_store::Store,
    connected_update,
    execution::TrainingSource,
    shared::Prefix,
    tile_gradients::TileGradients,
    tuning,
};
use anyhow::{ensure, Context, Result};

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
    tuning::set_connected(&options);
    state.ready = false;
    let mark = Mark::of(state);
    // Restarts run once the anchor's updates are all committed.
    let result = complete(state, store, source, options, rate, threaded)
        .and_then(|loss| restart::finish(state, store, source, &mark, loss).map(|()| loss));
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
    let revisions = store.revisions();
    let (bytes, prefix, trace) = forward(state, store, source, options, &revisions)?;
    let full = source.pending_prefix(&state.cursor)?.len();
    let (s, tile_opts) = super::connected_landmark::scaled(options, bytes.len(), full);
    let target = source.anchor_target(&state.cursor)?;
    let mut credit = connected_anchor::gather(&state.shared, store, &prefix, &trace, target.byte)?;
    super::connected_sections_read::observe(state, store, &prefix, &trace, &mut credit)?;
    let mut replayed = Accumulator::default();
    super::connected_replay::run(state, store, source, &mut replayed)?;
    let observed_target = state.shared.target_feature(target.byte)?;
    let tally = Tally::of(&trace, &credit)?;
    let shared_r = rate * s;
    super::connected_lane_apply::update_routes(
        state,
        store,
        &trace,
        credit.loss,
        options,
        shared_r,
    )?;
    step_shared(state, &credit, shared_r, &options)?;
    observe(
        state,
        &trace,
        &credit,
        &observed_target,
        &revisions,
        options,
    )?;
    apply_tile_credit(
        state,
        store,
        &bytes,
        &prefix,
        &trace,
        credit.gradients,
        &observed_target,
        target.byte,
        tile_opts,
        threaded,
        replayed,
    )?;
    if let Some(replay) = options.replay {
        state.replay.admit(
            state.cursor.supervised_targets,
            credit.loss,
            replay.capacity,
        );
    }
    advance(state, source, &tally)?;
    Ok(credit.loss)
}

/// One anchor's target-free forward pass under tile `revisions`: prefix bytes, prefix, trace.
pub(super) fn forward<S: TrainingSource>(
    state: &mut State,
    store: &mut Store,
    source: &S,
    options: Options,
    revisions: &[u64],
) -> Result<(Vec<u8>, Prefix, Trace)> {
    let clock = std::time::Instant::now();
    let (bytes, _) =
        super::connected_prefix_conv::slice_for_step(state, source.pending_prefix(&state.cursor)?);
    let prefix = super::connected_context::anchor_prefix(state, &bytes)?;
    let clock = super::connected_phase_clock::lap(super::connected_phase_clock::PREFIX, clock);
    let trace = route(state, store, options, revisions, &prefix, clock)?;
    Ok((bytes, prefix, trace))
}

/// The live anchor's route over a built `prefix` (ROUTE time counted from `clock`).
pub(super) fn route(
    state: &mut State,
    store: &mut Store,
    options: Options,
    revisions: &[u64],
    prefix: &Prefix,
    clock: std::time::Instant,
) -> Result<Trace> {
    // Sections change only at shared-wave ends, so this read uses completed waves' weights.
    let sections = state.sections.as_ref();
    let entry = super::connected_sections_read::entry(sections, state.geometry, prefix)?;
    let draw = super::connected_route::anchor(&options, state, state.anchors);
    let trace = connected_anchor::forward_from(
        store,
        state.geometry,
        prefix,
        entry,
        options.visits,
        draw,
        |tile, input| super::connected_reach::anchor_read(state, input, tile, revisions, &options),
    )?;
    super::connected_context::push_anchor(state, &trace);
    super::connected_phase_clock::lap(super::connected_phase_clock::ROUTE, clock);
    Ok(trace)
}

pub(super) struct Tally {
    pub loss: f32,
    output_rms: f32,
    visit: (f64, f64),
    knot_overflow: f64,
    route: super::connected_balance::Visit,
}

impl Tally {
    /// The anchor's scalars; the readout input is normalized, so each raw visit output is bounded.
    pub fn of(trace: &Trace, credit: &Credit) -> Result<Self> {
        let visit = trace.visit_rms();
        ensure!(visit.1 <= 1e3, "connected visit output exceeded its bound");
        Ok(Self {
            loss: credit.loss,
            output_rms: credit.output_rms,
            visit,
            knot_overflow: trace.knot_overflow(),
            route: super::connected_balance::Visit::of(trace),
        })
    }
}

/// Steps E and the readout bias on one anchor's credit; both Adam clocks track `anchors`.
pub(super) fn step_shared(
    state: &mut State,
    credit: &Credit,
    rate: f64,
    options: &Options,
) -> Result<()> {
    let before = state.shared.embedding.clone();
    let embedding = match (
        super::connected_evidence::active(options),
        state.evidence.is_some(),
    ) {
        (Some(rule), true) => {
            let tiles = credit.tiles.as_deref();
            let weights = super::connected_evidence::signal_weights(state, tiles, &rule);
            let signal = credit
                .evidence_embedding
                .as_ref()
                .unwrap_or(&credit.embedding);
            let evidence = state
                .evidence
                .as_mut()
                .context("missing embedding evidence")?;
            evidence.apply(&mut state.shared, signal, weights, &rule, state.anchors)?
        }
        (Some(_), false) => anyhow::bail!("missing embedding evidence"),
        (None, _) => connected_update::apply_embedding(
            &mut state.shared,
            &mut state.shared_latent,
            &credit.embedding,
            rate,
            options,
        )?,
    };
    state.trits.observe(&before, &state.shared.embedding);
    state.counters.embedding_transitions += embedding.transitions as u64;
    state.counters.change_sum += restart::relative(&embedding);
    super::connected_landmark::step_extras(state, credit, rate, options)
}

pub(super) fn advance<S: TrainingSource>(
    state: &mut State,
    source: &S,
    tally: &Tally,
) -> Result<()> {
    source.advance_anchor(&mut state.cursor)?;
    state.anchors += 1;
    let counters = &mut state.counters;
    counters.loss_sum += f64::from(tally.loss);
    counters.readout_rms_sum += f64::from(tally.output_rms);
    counters.visit_rms_sum += tally.visit.0;
    counters.visit_rms_max = counters.visit_rms_max.max(tally.visit.1);
    counters.knot_overflow_sum += tally.knot_overflow;
    super::connected_balance::observe(state, &tally.route, tally.loss)?;
    state.baseline = 0.9 * state.baseline + 0.1 * tally.loss;
    Ok(())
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
    replayed: Accumulator,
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
            let mut gradients = replayed;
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
                let (before, tiles) = (state.counters.local_updates, gradients.tiles());
                gradients.apply_with_trust(state, store, &options, false)?;
                ensure!(
                    state.counters.local_updates - before <= tiles,
                    "double tile step"
                );
                store.quiescent()
            }
        }
    }
}

pub(super) fn observe(
    state: &mut State,
    trace: &Trace,
    credit: &Credit,
    target: &[f32],
    revisions: &[u64],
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
        restart::observe_visit(state, frame.tile, &frame.input, &frame.history)?;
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
