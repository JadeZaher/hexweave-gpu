//! Adjoint of factored single-query attention; see STUDY.md.

use super::attention::{dot, row_distance, weighted_sum, Cache};
use super::norm;
use super::tile::Tile;
use super::tile_gradients::{self as grad, TileGradients, K, O, Q, V};
use anyhow::Result;

/// Where the deep rows' adjoints and the mass gate's gradient are added.
pub(super) struct DeepSink<'a> {
    pub rows: &'a mut [f32],
    pub gate: &'a mut f64,
}

/// Adjoint of `forward_rows`; `sinks` take the window rows' adjoints and the deep rows'
/// adjoints plus the mass gate's gradient.
pub(super) fn backward(
    tile: &Tile,
    memory: &[f32],
    cache: &Cache,
    upstream: &[f32],
    (mut prefix, mut deep): (Option<&mut [f32]>, Option<DeepSink<'_>>),
    mut gradients: Option<&mut TileGradients>,
) -> Result<Vec<f32>> {
    if let Some(deep) = deep.as_ref() {
        anyhow::ensure!(deep.rows.len() == cache.deep.len(), "deep row adjoint shape");
    }
    let (d, h) = (tile.geometry.width, tile.geometry.heads);
    let (k, scale) = (d / h, (d as f32).sqrt().recip());
    let mix = super::tuning::current().attention_mix;
    let output_adjoint: Vec<_> = upstream.iter().map(|b| mix * b).collect();
    grad::outer(
        gradients.as_deref_mut(),
        O,
        &output_adjoint,
        &cache.attended,
        scale,
    )?;
    let attended_adjoint = tile.transpose(O, &output_adjoint, scale)?;
    let mut query_adjoint = vec![0.0; d];
    for head in 0..h {
        let query = head_backward(
            tile,
            memory,
            cache,
            &attended_adjoint,
            head,
            (prefix.as_deref_mut(), deep.as_mut()),
            gradients.as_deref_mut(),
        )?;
        query_adjoint[head * k..(head + 1) * k].copy_from_slice(&query);
    }
    if let Some(prefix) = prefix {
        norm::finite(prefix)?;
    }
    if let Some(deep) = deep {
        norm::finite(deep.rows)?;
        anyhow::ensure!(deep.gate.is_finite(), "nonfinite deep gate gradient");
    }
    grad::outer(
        gradients,
        Q,
        &query_adjoint,
        &cache.normalized.values,
        scale,
    )?;
    let normalized_adjoint = tile.transpose(Q, &query_adjoint, scale)?;
    let mut result = norm::backward(
        &cache.normalized.values,
        cache.normalized.inverse,
        &normalized_adjoint,
    )?;
    // The attention residual also sends upstream directly to the tile's input.
    norm::add(&mut result, upstream)?;
    Ok(result)
}

/// Per head the adjoints of the softmax logits `p_i (g_i - sum_j p_j g_j)` over the window rows
/// (then open deep rows), for the attention reach probe; `upstream` is `u`'s adjoint.
pub(super) fn logit_adjoints(
    tile: &Tile,
    memory: &[f32],
    cache: &Cache,
    upstream: &[f32],
) -> Result<Vec<f32>> {
    let (d, h) = (tile.geometry.width, tile.geometry.heads);
    let (k, scale) = (d / h, (d as f32).sqrt().recip());
    let mix = super::tuning::current().attention_mix;
    let output_adjoint: Vec<_> = upstream.iter().map(|b| mix * b).collect();
    let attended_adjoint = tile.transpose(O, &output_adjoint, scale)?;
    let open = cache.open_rows(d);
    let length = memory.len() / d + open;
    let mut adjoints = Vec::with_capacity(h * length);
    for head in 0..h {
        let mut summary = tile.transpose_rows(V, head * k, k, &attended_adjoint[head * k..(head + 1) * k])?;
        norm::scale_in_place(&mut summary, scale)?;
        let probabilities = &cache.probabilities[head * length..(head + 1) * length];
        let rows = memory.chunks_exact(d).chain(cache.deep.chunks_exact(d).take(open));
        adjoints.extend(score_adjoint(rows, &summary, probabilities)?);
    }
    Ok(adjoints)
}

fn head_backward(
    tile: &Tile,
    memory: &[f32],
    cache: &Cache,
    attended_adjoint: &[f32],
    head: usize,
    (prefix, deep): (Option<&mut [f32]>, Option<&mut DeepSink<'_>>),
    gradients: Option<&mut TileGradients>,
) -> Result<Vec<f32>> {
    let d = tile.geometry.width;
    let shallow = memory.len() / d;
    let open = cache.open_rows(d);
    let (length, k, scale) = (
        shallow + open,
        d / tile.geometry.heads,
        (d as f32).sqrt().recip(),
    );
    let score_scale = scale / (k as f32).sqrt() * super::tuning::current().attention_scale;
    let start = head * k;
    let value_adjoint = &attended_adjoint[start..start + k];
    let mut summary_adjoint = tile.transpose_rows(V, start, k, value_adjoint)?;
    norm::scale_in_place(&mut summary_adjoint, scale)?;
    let probabilities = &cache.probabilities[head * length..(head + 1) * length];
    let rows = || memory.chunks_exact(d).chain(cache.deep.chunks_exact(d).take(open));
    let scores = score_adjoint(rows(), &summary_adjoint, probabilities)?;
    let mut score_vector_adjoint = vec![0.0; d];
    let rope = super::tuning::current().rope;
    if rope {
        for (pos, (row, &score)) in rows().zip(&scores).enumerate() {
            let dist = row_distance(&cache.distances, shallow, pos) as isize;
            super::positions::rope_add_scaled(&mut score_vector_adjoint, row, score, -dist);
        }
    } else {
        weighted_sum(&mut score_vector_adjoint, memory, &scores[..shallow]);
        weighted_sum(&mut score_vector_adjoint, &cache.deep[..open * d], &scores[shallow..]);
    }
    norm::finite(&score_vector_adjoint)?;
    let mut query = tile.project_rows(K, start, k, &score_vector_adjoint)?;
    norm::scale_in_place(&mut query, score_scale)?;
    if let Some(gradient) = gradients {
        grad::add_outer(
            &mut gradient.values[K][start * d..(start + k) * d],
            &cache.query[start..start + k],
            &score_vector_adjoint,
            score_scale,
        )?;
        grad::add_outer(
            &mut gradient.values[V][start * d..(start + k) * d],
            value_adjoint,
            &cache.summaries[head * d..(head + 1) * d],
            scale,
        )?;
    }
    let key = &cache.score_vectors[head * d..(head + 1) * d];
    if let Some(prefix) = prefix {
        let (scores, probabilities) = (&scores[..shallow], &probabilities[..shallow]);
        add_prefix(
            prefix,
            (scores, probabilities),
            key,
            &summary_adjoint,
            |pos| shallow - 1 - pos,
        );
    }
    if let Some(deep) = deep {
        *deep.gate += gate_gradient(cache, (tile.id, head), (rows(), probabilities), &summary_adjoint);
        if open > 0 {
            let (scores, probabilities) = (&scores[shallow..], &probabilities[shallow..]);
            let parts = (scores, probabilities);
            add_prefix(deep.rows, parts, key, &summary_adjoint, |row| cache.deep_distance(row));
        }
    }
    Ok(query)
}

/// `dL/dg` of one head: `sum_j q_j (c_j - c_mean)`, with `c = row . dL/dsummary`, `q_j =
/// exp(s_j) / Z` and `c_mean` the probability-weighted mean over the attended rows; nonzero at
/// g = 0, where the deep rows hold no probability. A row held at gate 1 (`pointer_gate: open`)
/// has `dp/dg` only through the normaliser, which the shared mean already carries, so it adds no
/// term of its own.
pub(super) fn gate_gradient<'a>(
    cache: &Cache,
    (tile, head): (usize, usize),
    (attended, probabilities): (impl Iterator<Item = &'a [f32]>, &[f32]),
    summary: &[f32],
) -> f64 {
    let mean: f64 = attended
        .zip(probabilities)
        .map(|(row, p)| f64::from(*p) * f64::from(dot(row, summary)))
        .sum();
    let rows = cache.deep.len() / summary.len();
    let weights = &cache.deep_weights[head * rows..(head + 1) * rows];
    let deep = cache.deep.chunks_exact(summary.len()).zip(weights);
    let held = cache.open_pointer_row(summary.len());
    let terms: Vec<f64> = deep
        .enumerate()
        .map(|(i, (row, q))| match held == Some(i) {
            true => 0.0,
            false => f64::from(*q) * (f64::from(dot(row, summary)) - mean),
        })
        .collect();
    let total = terms.iter().sum();
    if let Some(pointed) = cache.pointed.and_then(|row| terms.get(row)) {
        super::connected_farsignal::telemetry::observe_gate_split(*pointed, total - pointed);
    }
    if let Some(row) = cache.pointed {
        observe_credit_rank(cache, (tile, head), row, summary);
    }
    total
}

/// Telemetry only: ranks the pointed deep row among all deep rows by `u_j = -dot(row_j, summary)`.
fn observe_credit_rank(cache: &Cache, (tile, head): (usize, usize), pointed: usize, summary: &[f32]) {
    let c: Vec<f64> = cache.deep.chunks_exact(summary.len()).map(|row| f64::from(dot(row, summary))).collect();
    if let Some(r) = super::connected_farsignal::credit::credit_rank(&c, pointed) {
        super::connected_farsignal::telemetry::observe_credit_rank(tile, head, r.rank, r.z_pointed, r.top_z, r.rows);
    }
}

pub(super) fn score_adjoint<'a>(
    rows: impl Iterator<Item = &'a [f32]>,
    summary: &[f32],
    probabilities: &[f32],
) -> Result<Vec<f32>> {
    let mut scores: Vec<_> = rows.map(|row| dot(row, summary)).collect();
    let mean = dot(probabilities, &scores);
    // Softmax adjoint: p_i * (dL/dp_i - sum_j p_j * dL/dp_j).
    for (score, &probability) in scores.iter_mut().zip(probabilities) {
        *score = probability * (*score - mean);
    }
    norm::finite(&scores)?;
    Ok(scores)
}

/// Row adjoints of one head; `distance_of(pos)` is row `pos`'s rope distance.
pub(super) fn add_prefix(
    prefix: &mut [f32],
    (scores, probabilities): (&[f32], &[f32]),
    key: &[f32],
    value: &[f32],
    distance_of: impl Fn(usize) -> usize,
) {
    let rope = super::tuning::current().rope;
    for (pos, ((row, &score), &probability)) in prefix
        .chunks_exact_mut(key.len())
        .zip(scores)
        .zip(probabilities)
        .enumerate()
    {
        // A prefix row affects both its attention score and its weighted value.
        if rope {
            let dist = distance_of(pos) as isize;
            super::positions::rope_add_scaled(row, key, score, dist);
            for (out, &v) in row.iter_mut().zip(value) {
                *out += probability * v;
            }
        } else {
            for ((out, &k), &v) in row.iter_mut().zip(key).zip(value) {
                *out += score * k;
                *out += probability * v;
            }
        }
    }
}
