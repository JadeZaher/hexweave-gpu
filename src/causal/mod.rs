//! Owned causal byte-model implementation; see AGENTS.md.

pub use decoding::Decoder;

mod assay_measure;
#[cfg(test)]
mod assay_observation;
mod assay_source;
mod assay_state;
mod assay_update;
mod attention;
mod attention_reverse;
mod checkpoint_state;
mod child_io;
mod config;
mod connected_adam;
mod connected_anchor;
mod connected_calibration;
mod connected_checkpoint;
mod connected_checkpoint_io;
mod connected_completion;
mod connected_config;
mod connected_decode;
mod connected_eval;
mod connected_eval_config;
mod connected_gain;
mod connected_lane_apply;
mod connected_lanes;
mod connected_precision;
#[cfg(test)]
mod connected_precision_contracts;
mod connected_predictor;
#[cfg(test)]
mod connected_predictor_contracts;
mod connected_quantization;
mod connected_signal;
mod connected_simd;
mod connected_state;
mod connected_step;
mod connected_store;
mod connected_store_codec;
mod connected_store_read;
mod connected_train;
mod connected_update;
mod connected_update_scale;
mod connected_wave;
mod core_ahead;
mod core_batch;
mod core_best;
mod core_checkpoint;
#[cfg(test)]
mod core_codec;
mod core_completion;
mod core_config;
mod core_corpus;
mod core_drill;
mod core_eval;
mod core_gradients;
mod core_log;
mod core_redeal;
mod core_route;
mod core_schedule;
mod core_stream;
mod core_stream_read;
mod core_train;
mod credit;
mod cursor;
mod data;
mod data_contracts;
mod data_guard;
mod data_io;
mod data_provenance;
mod decoding;
mod evaluation;
mod execution;
#[cfg(test)]
mod execution_legacy;
mod ffn;
mod generation;
mod geometry;
mod gpu_cuda;
mod gpu_live;
mod gpu_queue;
mod history;
mod immutable;
mod norm;
mod positions;
mod predictor;
#[cfg(test)]
mod predictor_joint;
mod pulse;
mod replay;
mod resident;
mod routing;
mod shared;
mod state;
mod state_codec;
mod state_counters;
mod storage_paths;
mod store_api;
mod telemetry;
mod tile;
mod tile_gradients;
mod tuning;
mod tuning_measure;
mod tuning_sources;
mod tuning_update;
mod weights;

#[cfg(test)]
mod assay_contracts;
#[cfg(test)]
mod attention_contracts;
#[cfg(test)]
mod connected_bias_contracts;
#[cfg(test)]
mod connected_contracts;
#[cfg(test)]
mod connected_curve_contracts;
#[cfg(test)]
mod connected_numeric_contracts;
#[cfg(test)]
mod connected_storage_contracts;
#[cfg(test)]
mod core_batch_contracts;
#[cfg(test)]
mod core_contracts;
#[cfg(test)]
mod core_paged_experiment;
#[cfg(test)]
mod core_redeal_contracts;
#[cfg(test)]
mod core_reproduction_contract;
#[cfg(test)]
mod core_resume_contracts;
#[cfg(test)]
mod data_schema_contracts;
#[cfg(test)]
mod data_tests;
#[cfg(test)]
mod execution_contracts;
#[cfg(test)]
mod float_contracts;
#[cfg(test)]
mod generation_contracts;
#[cfg(test)]
mod history_contracts;
#[cfg(test)]
mod numerical_tests;
#[cfg(test)]
mod parameter_contracts;
#[cfg(test)]
mod replay_contracts;
#[cfg(test)]
mod scratch_dir;
#[cfg(test)]
mod tuning_harness;

pub fn plan() -> anyhow::Result<serde_json::Value> {
    config::plan()
}

/// Run the RTX 4060 CUDA PTX + AVX2/FMA3 stacked tile-queue benchmark (`hexweave gpu-bench`).
pub fn gpu_bench(waves: usize, wave_size: usize, slice: &str) -> anyhow::Result<serde_json::Value> {
    let slice_mode = match slice {
        "full" => connected_config::SliceMode::Full,
        "windowed" => connected_config::SliceMode::Windowed,
        "hybrid" => connected_config::SliceMode::Hybrid,
        other => anyhow::bail!("unknown slice mode {other:?}"),
    };
    gpu_queue::gpu_bench(waves, wave_size, slice_mode)
}

/// Core training path: `hexweave train --config <json>`; see AGENTS.md §core.
pub fn train(config: &std::path::Path) -> anyhow::Result<serde_json::Value> {
    core_train::run(config)
}

/// Generate from a verified corpus checkpoint; see AGENTS.md.
pub fn complete(
    config: &std::path::Path,
    checkpoint: &str,
    prompt: &str,
    limit: usize,
) -> anyhow::Result<serde_json::Value> {
    std::thread::scope(|scope| {
        scope
            .spawn(|| core_completion::complete(config, checkpoint, prompt, limit))
            .join()
            .map_err(|_| anyhow::anyhow!("completion thread panicked"))?
    })
}

/// Complete with a chosen decoder; connected checkpoints also take bounded decoder diagnostics.
#[allow(clippy::too_many_arguments)]
pub fn complete_audit(
    config: &std::path::Path,
    checkpoint: &str,
    prompt: &str,
    limit: usize,
    trace_bytes: usize,
    generated_feedback: bool,
    quantize_audit: bool,
    decoder: Decoder,
) -> anyhow::Result<serde_json::Value> {
    let decode = connected_decode::Options {
        trace_bytes,
        generated_feedback,
        quantize_audit,
        decoder,
    };
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                core_completion::complete_options(
                    config, checkpoint, prompt, limit, decode, decoder,
                )
            })
            .join()
            .map_err(|_| anyhow::anyhow!("completion thread panicked"))?
    })
}
