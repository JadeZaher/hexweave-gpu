//! GPU-accelerated single-query attention prefix scoring and weighted summary reduction.

use super::attention::Cache;
use super::gpu_cuda::{CudaContext, ATTN_SCRATCH_ELEMS};
use super::norm;
use super::positions;
use super::tile::Tile;
use super::tile_gradients::{K, O, Q, V};
use anyhow::{ensure, Result};

const MIN_GPU_PREFIX_LEN: usize = 64;

/// Try GPU-accelerated attention forward; returns `None` if no context is active or out of bounds.
pub(super) fn try_attention_forward(
    tile: &Tile,
    input: &[f32],
    memory: &[f32],
) -> Option<Result<Cache>> {
    if super::tuning::current().rope {
        return None;
    }
    let (d, h) = (tile.geometry.width, tile.geometry.heads);
    let length = memory.len() / d;
    if length < MIN_GPU_PREFIX_LEN
        || memory.len() > ATTN_SCRATCH_ELEMS
        || h * length > 262_144
        || h * d > 262_144
    {
        return None;
    }
    super::gpu_live::with_cuda(|cuda| forward_with_cuda(cuda, tile, input, memory))
}

/// Execute single-query attention forward using `cuda` for prefix dot-products and weighted sums.
pub(super) fn forward_with_cuda(
    cuda: &CudaContext,
    tile: &Tile,
    input: &[f32],
    memory: &[f32],
) -> Result<Cache> {
    let (d, h) = (tile.geometry.width, tile.geometry.heads);
    let (length, k, scale) = (memory.len() / d, d / h, (d as f32).sqrt().recip());
    ensure!(
        memory.len() == length * d
            && memory.len() <= ATTN_SCRATCH_ELEMS
            && h * length <= 262_144
            && h * d <= 262_144,
        "attention prefix exceeds GPU scratch bounds"
    );
    let score_scale = scale / (k as f32).sqrt() * super::tuning::current().attention_scale;
    let normalized = norm::rms(input)?;
    let query = tile.project(Q, &normalized.values, scale)?;
    let mut score_vectors = Vec::with_capacity(h * d);
    for head in 0..h {
        let start = head * k;
        let mut sv = tile.transpose_rows(K, start, k, &query[start..start + k])?;
        norm::scale_in_place(&mut sv, score_scale)?;
        score_vectors.extend(sv);
    }
    let rope = super::tuning::current().rope;
    let mut probabilities = if rope {
        let mut probs = vec![0.0f32; h * length];
        for head in 0..h {
            let sv = &score_vectors[head * d..(head + 1) * d];
            let scores = &mut probs[head * length..(head + 1) * length];
            for (pos, (score, row)) in scores.iter_mut().zip(memory.chunks_exact(d)).enumerate() {
                *score = positions::rope_dot(row, sv, length - 1 - pos);
            }
        }
        probs
    } else {
        cuda.attn_prefix_scores(memory, &score_vectors, length, d, h)?
    };
    for head in 0..h {
        norm::softmax(&mut probabilities[head * length..(head + 1) * length])?;
    }
    let summaries = cuda.attn_weighted_summaries(
        rope.then_some(memory),
        &probabilities,
        length,
        d,
        h,
    )?;
    norm::finite(&summaries)?;
    let mut attended = vec![0.0f32; d];
    for head in 0..h {
        let start = head * k;
        let summary = &summaries[head * d..(head + 1) * d];
        let mut value = tile.project_rows(V, start, k, summary)?;
        norm::scale_in_place(&mut value, scale)?;
        attended[start..start + k].copy_from_slice(&value);
    }
    let output = tile.project(O, &attended, scale)?;
    Ok(Cache {
        normalized,
        query,
        score_vectors,
        summaries,
        probabilities,
        attended,
        output,
        deep: Vec::new(),
        gate: 0.0,
        deep_weights: Vec::new(),
        distances: Vec::new(),
        pointed: None,
        open_pointer: false,
    })
}
