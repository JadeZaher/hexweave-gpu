//! Factored single-query attention for N positions of one tile, bitwise equal to N calls of
//! `attention::forward_rows` / `attention_reverse::backward`; see CONNECTED.md §Batched visits.

use super::attention::{distance, dot, weighted_sum, Cache};
use super::attention_reverse::{add_prefix, score_adjoint};
use super::norm;
use super::tile::Tile;
use super::tile_gradients::{accumulate_outer, TileGradients, K, O, Q, V};
use anyhow::{ensure, Result};

/// A position's window-row and deep-row adjoint sinks.
pub(super) type Sinks<'a> = (Option<&'a mut [f32]>, Option<&'a mut [f32]>);

fn refs(values: &[Vec<f32>]) -> Vec<&[f32]> {
    values.iter().map(Vec::as_slice).collect()
}

/// `forward_rows(tile, inputs[p], memories[p], deeps[p])` for every position (host path).
pub(super) fn forward(
    tile: &Tile,
    inputs: &[&[f32]],
    memories: &[&[f32]],
    deeps: Vec<Vec<f32>>,
) -> Result<Vec<Cache>> {
    let (d, h, n) = (tile.geometry.width, tile.geometry.heads, inputs.len());
    let (k, scale) = (d / h, (d as f32).sqrt().recip());
    let score_scale = scale / (k as f32).sqrt() * super::tuning::current().attention_scale;
    let rope = super::tuning::current().rope;
    let normalized = inputs
        .iter()
        .map(|input| norm::rms(input))
        .collect::<Result<Vec<_>>>()?;
    let rows: Vec<&[f32]> = normalized.iter().map(|rms| rms.values.as_slice()).collect();
    let query = tile.project_batch(Q, &rows, &vec![scale; n])?;
    let lengths: Vec<usize> = (memories.iter().zip(&deeps))
        .map(|(memory, deep)| (memory.len() + deep.len()) / d)
        .collect();
    let mut score_vectors: Vec<Vec<f32>> = (0..n).map(|_| Vec::with_capacity(h * d)).collect();
    let mut summaries = vec![vec![0.0; h * d]; n];
    let mut probabilities: Vec<Vec<f32>> = lengths.iter().map(|l| vec![0.0; h * l]).collect();
    let mut attended = vec![vec![0.0; d]; n];
    for head in 0..h {
        let start = head * k;
        let heads: Vec<&[f32]> = query.iter().map(|q| &q[start..start + k]).collect();
        let mut vectors = tile.transpose_rows_batch(K, (start, k), &heads)?;
        for p in 0..n {
            let (memory, deep, length) = (memories[p], &deeps[p], lengths[p]);
            let shallow = memory.len() / d;
            norm::scale_in_place(&mut vectors[p], score_scale)?;
            let scores = &mut probabilities[p][head * length..(head + 1) * length];
            let rows = memory.chunks_exact(d).chain(deep.chunks_exact(d));
            for (pos, (score, row)) in scores.iter_mut().zip(rows).enumerate() {
                *score = if rope {
                    super::positions::rope_dot(row, &vectors[p], distance(shallow, pos))
                } else {
                    dot(row, &vectors[p])
                };
            }
            norm::softmax(scores)?;
            let summary = &mut summaries[p][head * d..(head + 1) * d];
            weighted_sum(summary, memory, &scores[..shallow]);
            weighted_sum(summary, deep, &scores[shallow..]);
            norm::finite(summary)?;
        }
        let views: Vec<&[f32]> = summaries
            .iter()
            .map(|s| &s[head * d..(head + 1) * d])
            .collect();
        let values = tile.project_rows_batch(V, (start, k), &views)?;
        for (p, mut value) in values.into_iter().enumerate() {
            norm::scale_in_place(&mut value, scale)?;
            attended[p][start..start + k].copy_from_slice(&value);
            score_vectors[p].extend_from_slice(&vectors[p]);
        }
    }
    let output = tile.project_batch(O, &refs(&attended), &vec![scale; n])?;
    let parts = normalized
        .into_iter()
        .zip(query)
        .zip(score_vectors)
        .zip(summaries);
    let parts = parts
        .zip(probabilities)
        .zip(attended)
        .zip(output)
        .zip(deeps);
    Ok(parts
        .map(
            |(
                (
                    (((((normalized, query), score_vectors), summaries), probabilities), attended),
                    output,
                ),
                deep,
            )| Cache {
                normalized,
                query,
                score_vectors,
                summaries,
                probabilities,
                attended,
                output,
                deep,
            },
        )
        .collect())
}

/// `attention_reverse::backward` for every position; weight terms go straight into `sum`.
pub(super) fn backward(
    tile: &Tile,
    (memories, caches): (&[&[f32]], &[&Cache]),
    upstreams: &[Vec<f32>],
    sinks: &mut [Sinks<'_>],
    mut sum: Option<&mut TileGradients>,
) -> Result<Vec<Vec<f32>>> {
    for ((_, deep), cache) in sinks.iter().zip(caches) {
        if let Some(deep) = deep.as_deref() {
            ensure!(deep.len() == cache.deep.len(), "deep row adjoint shape");
        }
    }
    let (d, h, n) = (tile.geometry.width, tile.geometry.heads, upstreams.len());
    let (k, scale) = (d / h, (d as f32).sqrt().recip());
    let mix = super::tuning::current().attention_mix;
    let outputs: Vec<Vec<f32>> = (upstreams.iter())
        .map(|upstream| upstream.iter().map(|b| mix * b).collect())
        .collect();
    if let Some(sum) = sum.as_deref_mut() {
        for (output, cache) in outputs.iter().zip(caches) {
            accumulate_outer(&mut sum.values[O], output, &cache.attended, scale)?;
        }
    }
    let attended = tile.transpose_batch(O, &refs(&outputs), &vec![scale; n])?;
    let mut queries = vec![vec![0.0; d]; n];
    for head in 0..h {
        let start = head * k;
        let context = (memories, caches, attended.as_slice());
        let query = heads_backward(tile, context, head, sinks, sum.as_deref_mut())?;
        for (adjoint, part) in queries.iter_mut().zip(query) {
            adjoint[start..start + k].copy_from_slice(&part);
        }
    }
    for (prefix, deep) in sinks.iter() {
        if let Some(prefix) = prefix.as_deref() {
            norm::finite(prefix)?;
        }
        if let Some(deep) = deep.as_deref() {
            norm::finite(deep)?;
        }
    }
    if let Some(sum) = sum {
        for (query, cache) in queries.iter().zip(caches) {
            accumulate_outer(&mut sum.values[Q], query, &cache.normalized.values, scale)?;
        }
    }
    let normalized = tile.transpose_batch(Q, &refs(&queries), &vec![scale; n])?;
    let jobs = normalized.iter().zip(caches).zip(upstreams);
    jobs.map(|((adjoint, cache), upstream)| {
        let rms = &cache.normalized;
        let mut result = norm::backward(&rms.values, rms.inverse, adjoint)?;
        norm::add(&mut result, upstream)?;
        Ok(result)
    })
    .collect()
}

/// One head's backward for every position; returns each position's query adjoint part.
fn heads_backward(
    tile: &Tile,
    (memories, caches, attended): (&[&[f32]], &[&Cache], &[Vec<f32>]),
    head: usize,
    sinks: &mut [Sinks<'_>],
    mut sum: Option<&mut TileGradients>,
) -> Result<Vec<Vec<f32>>> {
    let d = tile.geometry.width;
    let (k, scale) = (d / tile.geometry.heads, (d as f32).sqrt().recip());
    let score_scale = scale / (k as f32).sqrt() * super::tuning::current().attention_scale;
    let rope = super::tuning::current().rope;
    let start = head * k;
    let values: Vec<&[f32]> = attended.iter().map(|a| &a[start..start + k]).collect();
    let mut summaries = tile.transpose_rows_batch(V, (start, k), &values)?;
    let mut scores = Vec::with_capacity(caches.len());
    let mut vectors = Vec::with_capacity(caches.len());
    for (p, (memory, cache)) in memories.iter().zip(caches).enumerate() {
        let shallow = memory.len() / d;
        let length = shallow + cache.deep.len() / d;
        norm::scale_in_place(&mut summaries[p], scale)?;
        let probabilities = &cache.probabilities[head * length..(head + 1) * length];
        let rows = || memory.chunks_exact(d).chain(cache.deep.chunks_exact(d));
        let score = score_adjoint(rows(), &summaries[p], probabilities)?;
        let mut vector = vec![0.0; d];
        if rope {
            for (pos, (row, &value)) in rows().zip(&score).enumerate() {
                let dist = distance(shallow, pos) as isize;
                super::positions::rope_add_scaled(&mut vector, row, value, -dist);
            }
        } else {
            weighted_sum(&mut vector, memory, &score[..shallow]);
            weighted_sum(&mut vector, &cache.deep, &score[shallow..]);
        }
        norm::finite(&vector)?;
        scores.push(score);
        vectors.push(vector);
    }
    let mut queries = tile.project_rows_batch(K, (start, k), &refs(&vectors))?;
    for (p, (memory, cache)) in memories.iter().zip(caches).enumerate() {
        norm::scale_in_place(&mut queries[p], score_scale)?;
        if let Some(sum) = sum.as_deref_mut() {
            let keys = &mut sum.values[K][start * d..(start + k) * d];
            accumulate_outer(
                keys,
                &cache.query[start..start + k],
                &vectors[p],
                score_scale,
            )?;
            let summary = &cache.summaries[head * d..(head + 1) * d];
            let rows = &mut sum.values[V][start * d..(start + k) * d];
            accumulate_outer(rows, values[p], summary, scale)?;
        }
        let shallow = memory.len() / d;
        let length = shallow + cache.deep.len() / d;
        let probabilities = &cache.probabilities[head * length..(head + 1) * length];
        let key = &cache.score_vectors[head * d..(head + 1) * d];
        let (score, summary) = (&scores[p], &summaries[p]);
        let (prefix, deep) = &mut sinks[p];
        if let Some(prefix) = prefix.as_deref_mut() {
            let parts = (&score[..shallow], &probabilities[..shallow]);
            add_prefix(prefix, parts, key, summary, |pos| shallow - 1 - pos);
        }
        if let Some(deep) = deep.as_deref_mut() {
            let parts = (&score[shallow..], &probabilities[shallow..]);
            add_prefix(deep, parts, key, summary, |pos| pos + 1);
        }
    }
    Ok(queries)
}
