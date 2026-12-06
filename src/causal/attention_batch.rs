//! Factored single-query attention for N positions of one tile, bitwise equal to N calls of
//! `attention::forward_rows` / `attention_reverse::backward`; see CONNECTED.md §Batched visits.

use super::attention::{
    check_distances, dot, gated_softmax, mass_weights, row_distance, weighted_sum, Cache, DeepRows,
};
use super::attention_reverse::{add_prefix, gate_gradient, score_adjoint, DeepSink};
use super::norm;
use super::tile::Tile;
use super::tile_gradients::{accumulate_outer, TileGradients, K, O, Q, V};
use anyhow::{ensure, Result};

/// A position's window-row and deep-row adjoint sinks.
pub(super) type Sinks<'a> = (Option<&'a mut [f32]>, Option<DeepSink<'a>>);

fn refs(values: &[Vec<f32>]) -> Vec<&[f32]> {
    values.iter().map(Vec::as_slice).collect()
}

/// `forward_rows(tile, inputs[p], memories[p], deeps[p])` for every position (host path),
/// the deep rows under each position's mass gate.
pub(super) fn forward(
    tile: &Tile,
    inputs: &[&[f32]],
    memories: &[&[f32]],
    deeps: Vec<DeepRows>,
) -> Result<Vec<Cache>> {
    let (d, h, n) = (tile.geometry.width, tile.geometry.heads, inputs.len());
    deeps.iter().try_for_each(|deep| check_distances(deep, d))?;
    let pointed: Vec<(Option<usize>, bool)> = deeps.iter().map(|deep| (deep.pointed, deep.open_pointer)).collect();
    let (deeps, mut distances): (Vec<(Vec<f32>, f32)>, Vec<Vec<usize>>) =
        deeps.into_iter().map(|deep| ((deep.rows, deep.gate), deep.distances)).unzip();
    let (k, scale) = (d / h, (d as f32).sqrt().recip());
    let score_scale = scale / (k as f32).sqrt() * super::tuning::current().attention_scale;
    let rope = super::tuning::current().rope;
    let normalized = inputs
        .iter()
        .map(|input| norm::rms(input))
        .collect::<Result<Vec<_>>>()?;
    let rows: Vec<&[f32]> = normalized.iter().map(|rms| rms.values.as_slice()).collect();
    let query = tile.project_batch(Q, &rows, &vec![scale; n])?;
    // Window rows plus the deep rows only while the gate is open (exactly off at g = 0).
    let holds: Vec<Option<usize>> = (deeps.iter().zip(&pointed))
        .map(|((deep, _), (row, open))| row.filter(|row| *open && *row < deep.len() / d))
        .collect();
    let opens: Vec<usize> = (deeps.iter().zip(&holds))
        .map(|((deep, gate), held)| if *gate == 0.0 && held.is_none() { 0 } else { deep.len() / d })
        .collect();
    let lengths: Vec<usize> = (memories.iter().zip(&opens))
        .map(|(memory, open)| memory.len() / d + open)
        .collect();
    let mut deep_weights: Vec<Vec<f32>> = (deeps.iter())
        .map(|(deep, _)| vec![0.0; h * (deep.len() / d)])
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
            let (memory, (deep, gate), length) = (memories[p], &deeps[p], lengths[p]);
            let (shallow, rows, open) = (memory.len() / d, deep.len() / d, opens[p]);
            norm::scale_in_place(&mut vectors[p], score_scale)?;
            let vector = &vectors[p];
            let score = |pos: usize, row: &[f32]| {
                if rope {
                    super::positions::rope_dot(row, vector, row_distance(&distances[p], shallow, pos))
                } else {
                    dot(row, vector)
                }
            };
            let scores = &mut probabilities[p][head * length..(head + 1) * length];
            for (pos, (value, row)) in scores.iter_mut().zip(memory.chunks_exact(d)).enumerate() {
                *value = score(pos, row);
            }
            let deep_scores: Vec<f32> = (deep.chunks_exact(d).enumerate())
                .map(|(i, row)| score(shallow + i, row))
                .collect();
            let weights = &mut deep_weights[p][head * rows..(head + 1) * rows];
            if open == 0 {
                mass_weights(&scores[..shallow], &deep_scores, (0.0, None), weights);
                norm::softmax(scores)?;
            } else {
                scores[shallow..].copy_from_slice(&deep_scores);
                gated_softmax(scores, shallow, (*gate, holds[p]), weights)?;
            }
            let summary = &mut summaries[p][head * d..(head + 1) * d];
            weighted_sum(summary, memory, &scores[..shallow]);
            if open > 0 {
                weighted_sum(summary, deep, &scores[shallow..]);
            }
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
    let mut caches = Vec::with_capacity(n);
    let parts = normalized
        .into_iter()
        .zip(query)
        .zip(score_vectors)
        .zip(summaries);
    let parts = parts.zip(probabilities).zip(attended).zip(output);
    for (
        ((((((normalized, query), vectors), summaries), probabilities), attended), output),
        ((deep, gate), weights),
    ) in parts.zip(deeps.into_iter().zip(deep_weights))
    {
        caches.push(Cache {
            normalized,
            query,
            score_vectors: vectors,
            summaries,
            probabilities,
            attended,
            output,
            deep,
            gate,
            deep_weights: weights,
            distances: std::mem::take(&mut distances[caches.len()]),
            pointed: pointed[caches.len()].0,
            open_pointer: pointed[caches.len()].1,
        });
    }
    Ok(caches)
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
        if let Some(deep) = deep.as_ref() {
            ensure!(
                deep.rows.len() == cache.deep.len(),
                "deep row adjoint shape"
            );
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
        if let Some(deep) = deep.as_ref() {
            norm::finite(deep.rows)?;
            ensure!(deep.gate.is_finite(), "nonfinite deep gate gradient");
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
        let (shallow, open) = (memory.len() / d, cache.open_rows(d));
        let length = shallow + open;
        norm::scale_in_place(&mut summaries[p], scale)?;
        let probabilities = &cache.probabilities[head * length..(head + 1) * length];
        let rows = || {
            memory
                .chunks_exact(d)
                .chain(cache.deep.chunks_exact(d).take(open))
        };
        let score = score_adjoint(rows(), &summaries[p], probabilities)?;
        let mut vector = vec![0.0; d];
        if rope {
            for (pos, (row, &value)) in rows().zip(&score).enumerate() {
                let dist = row_distance(&cache.distances, shallow, pos) as isize;
                super::positions::rope_add_scaled(&mut vector, row, value, -dist);
            }
        } else {
            weighted_sum(&mut vector, memory, &score[..shallow]);
            weighted_sum(&mut vector, &cache.deep[..open * d], &score[shallow..]);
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
        let (shallow, open) = (memory.len() / d, cache.open_rows(d));
        let length = shallow + open;
        let probabilities = &cache.probabilities[head * length..(head + 1) * length];
        let key = &cache.score_vectors[head * d..(head + 1) * d];
        let (score, summary) = (&scores[p], &summaries[p]);
        let (prefix, deep) = &mut sinks[p];
        if let Some(prefix) = prefix.as_deref_mut() {
            let parts = (&score[..shallow], &probabilities[..shallow]);
            add_prefix(prefix, parts, key, summary, |pos| shallow - 1 - pos);
        }
        if let Some(deep) = deep.as_mut() {
            let rows = memory
                .chunks_exact(d)
                .chain(cache.deep.chunks_exact(d).take(open));
            *deep.gate += gate_gradient(cache, (tile.id, head), (rows, probabilities), summary);
            if open > 0 {
                let parts = (&score[shallow..], &probabilities[shallow..]);
                add_prefix(deep.rows, parts, key, summary, |row| cache.deep_distance(row));
            }
        }
    }
    Ok(queries)
}
