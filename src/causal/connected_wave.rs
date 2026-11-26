//! Multi-anchor wave stepping with stacked RTX 4060 FFN outer-product reductions.

use super::connected_anchor;
use super::connected_config::{CreditMode, Options};
use super::connected_lane_apply::Accumulator;
use super::connected_state::State;
use super::connected_step::{self as step, knot_overflow, observe, visit_rms};
use super::connected_store::Store;
use super::connected_update;
use super::execution::TrainingSource;
use super::geometry::TILES;
use super::tuning;
use anyhow::{ensure, Result};

/// Steps `wave_len` consecutive anchors, stacking FFN backward queues on the RTX 4060 when `wave_len > 1`.
pub(super) fn step_wave<S: TrainingSource>(
    state: &mut State,
    store: &mut Store,
    source: &S,
    options: Options,
    rate: f64,
    threaded: bool,
    wave_len: usize,
) -> Result<f32> {
    ensure!(wave_len >= 1, "wave_len must be at least 1");
    if wave_len == 1 || options.credit_mode != CreditMode::AnchorExact {
        let mut last = 0.0;
        for _ in 0..wave_len {
            last = step::step(state, store, source, options, rate, threaded)?;
        }
        return Ok(last);
    }
    state.validate()?;
    ensure!(
        store.precision == options.precision && state.options == options,
        "connected wave precision/options mismatch"
    );
    store.quiescent()?;
    source.validate(&state.cursor)?;
    tuning::set_slice_mode(options.slice_mode);
    state.ready = false;
    super::gpu_live::set_wave_active(true);
    let result = complete_wave(state, store, source, options, rate, wave_len);
    super::gpu_live::set_wave_active(false);
    if result.is_ok() {
        state.ready = true;
        if let Err(error) = state.validate() {
            state.ready = false;
            return Err(error);
        }
    }
    result
}

fn complete_wave<S: TrainingSource>(
    state: &mut State,
    store: &mut Store,
    source: &S,
    options: Options,
    rate: f64,
    wave_len: usize,
) -> Result<f32> {
    let revisions = std::array::from_fn(|id| store.slots[id].meta.revision);
    let mut route_accum = Accumulator::default();
    let mut local_accum = Accumulator::default();
    let mut loss_total = 0.0f32;
    for _ in 0..wave_len {
        let bytes = source.pending_prefix(&state.cursor)?;
        let prefix = state.shared.prefix(&bytes)?;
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
        let target = source.anchor_target(&state.cursor)?;
        let credit = connected_anchor::gather(&state.shared, store, &prefix, &trace, target.byte)?;
        let observed_target = state.shared.target_feature(target.byte)?;
        let (visit_mean, visit_max) = visit_rms(&trace);
        ensure!(
            visit_max <= 1e3,
            "connected visit output exceeded its bound"
        );
        for tile in 0..TILES {
            if trace
                .frames
                .iter()
                .any(|f| f.tile == tile && f.action.is_some())
            {
                let rg = connected_anchor::route_gradient(
                    store,
                    state.geometry,
                    &trace,
                    tile,
                    credit.loss - state.baseline,
                )?;
                route_accum.add(tile, rg)?;
            }
        }
        // E and the bias step every anchor: their Adam step counts are pinned to `anchors`.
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
        for (frame, gradient) in trace.frames.iter().zip(credit.gradients) {
            state.counters.local_visits[frame.tile] += 1;
            local_accum.add_exact(frame.tile, gradient)?;
        }
        source.advance_anchor(&mut state.cursor)?;
        state.anchors += 1;
        state.counters.loss_sum += f64::from(credit.loss);
        state.counters.readout_rms_sum += f64::from(credit.output_rms);
        state.counters.visit_rms_sum += visit_mean;
        state.counters.visit_rms_max = state.counters.visit_rms_max.max(visit_max);
        state.counters.knot_overflow_sum += knot_overflow(&trace);
        state.baseline = 0.9 * state.baseline + 0.1 * credit.loss;
        loss_total += credit.loss;
    }
    // Only the paged tiles (routes, then transformations) wait for the wave boundary.
    route_accum.apply_routes(state, store, &options, rate)?;
    local_accum.apply_with_trust(state, store, &options, false)?;
    store.quiescent()?;
    Ok(loss_total / wave_len as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::causal::connected_config::SliceMode;
    use crate::causal::connected_precision::Precision;
    use crate::causal::connected_storage_contracts::fresh;
    use crate::causal::connected_train::fresh_state;
    use crate::causal::core_corpus::Corpus;
    use crate::causal::geometry::Geometry;
    use crate::causal::gpu_live;
    use crate::causal::storage_paths::digest;
    use serde_json::{json, Value};

    /// Loss of a second four-anchor wave, its host residency peak and the GPU session counters.
    fn second_wave(name: &str, gpu: bool) -> Result<(f32, usize, Value)> {
        let options = Options {
            precision: Precision::Fp32,
            credit_mode: CreditMode::AnchorExact,
            slice_mode: SliceMode::Windowed,
            anchor_batch: 4,
            ..Options::default()
        };
        options.validate()?;
        let _guard = tuning::scoped(tuning::Knobs {
            connected: true,
            connected_fp32: true,
            slice_mode: options.slice_mode,
            ..tuning::Knobs::core(0.002, 7)
        });
        if gpu {
            gpu_live::reset_session(false);
        }
        let (out, geometry) = (fresh(name)?, Geometry::candidate());
        let train: Vec<u8> = b"Once there was a small red fox. "
            .iter()
            .cycle()
            .take(4096)
            .copied()
            .collect();
        let heldout = b"A small story.";
        let entry = |bytes: &[u8]| json!({"bytes":bytes.len(),"sha256":digest(bytes)});
        let manifest = serde_json::to_vec(&json!({"schema":1,"kind":"byte-corpus",
            "files":{"train.txt":entry(&train),"heldout.txt":entry(heldout)}}))?;
        let root = out.join("corpus");
        std::fs::create_dir_all(&root)?;
        std::fs::write(root.join("train.txt"), &train)?;
        std::fs::write(root.join("heldout.txt"), heldout)?;
        std::fs::write(root.join("manifest.json"), &manifest)?;
        let mut corpus = Corpus::open(&root, &digest(&manifest), 32)?;
        corpus.window = geometry.context;
        let mut state = fresh_state(geometry, 7, &corpus, &options)?;
        let mut store = Store::new_precision(&out.join("tiles"), geometry, 7, 4, Precision::Fp32)?;
        step_wave(&mut state, &mut store, &corpus, options, 0.002, false, 4)?;
        let loss = step_wave(&mut state, &mut store, &corpus, options, 0.002, false, 4)?;
        ensure!(
            state.anchors == 8,
            "two waves of four must consume eight anchors"
        );
        Ok((loss, store.stats().peak_resident, gpu_live::stats()))
    }

    #[test]
    fn gpu_stacked_wave_matches_the_host_wave_within_both_residency_caps() -> Result<()> {
        // A thread that never opened a GPU session takes the host outer-product path.
        let host = std::thread::spawn(|| second_wave("wave-host", false))
            .join()
            .expect("host wave panicked")?;
        let live = second_wave("wave-gpu", true)?;
        assert!(host.2["wave_gpu_flushes"].is_null() && host.1 <= 4 && live.1 <= 4);
        assert!(live.2["wave_gpu_flushes"].as_u64().unwrap_or(0) >= 1);
        assert!(live.2["peak_resident_vram_slots"].as_u64().unwrap_or(9) <= 4);
        // The second wave reads the first wave's updates, so equal loss means equal gradients.
        assert!(
            (host.0 - live.0).abs() < 1e-3,
            "host {} vs GPU {}",
            host.0,
            live.0
        );
        Ok(())
    }
}
