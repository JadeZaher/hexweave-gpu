//! Embedding and readout-bias step of one anchor's credit: Adam/sign or D5 evidence.

use super::{
    connected_anchor::Credit, connected_config::Options, connected_restart as restart,
    connected_state::State, connected_update,
};
use anyhow::{Context, Result};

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
            state.counters.evidence_rho_sum += f64::from(weights.rho);
            state.counters.evidence_gain_sum += f64::from(weights.gain);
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
