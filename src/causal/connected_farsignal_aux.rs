//! Tile-local auxiliary attention loss on the deep-only softmax (exp/farsignal S1b); see
//! AGENTS.md §Far signal.

use super::super::attention::Cache;
use super::super::norm;
use super::super::tile::Tile;
use super::super::tile_gradients::{self as grad, TileGradients, K, Q};
use anyhow::{ensure, Result};

/// One visit's unscaled aux loss `-mean_h log q_ptr` and mean pointed mass, adding its K and Q gradient into `gradients`.
/// `L = -lambda mean_h log q_ptr`, `q = w / sum w` over the deep rows' ungated weights, so
/// `dL/ds_i = lambda (q_i - 1[i = ptr]) / heads`. Tile-local: the query adjoint stops at Q,
/// rows and the gate get nothing (None without a pointed row).
pub(in crate::causal) fn backward(
    tile: &Tile,
    cache: &Cache,
    lambda: f32,
    gradients: &mut TileGradients,
) -> Result<Option<(f64, f64)>> {
    let (d, h) = (tile.geometry.width, tile.geometry.heads);
    let rows = cache.deep.len() / d;
    let Some(pointed) = cache.pointed.filter(|row| *row < rows) else { return Ok(None) };
    let (k, scale) = (d / h, (d as f32).sqrt().recip());
    let knobs = super::super::tuning::current();
    let score_scale = scale / (k as f32).sqrt() * knobs.attention_scale;
    let mut query_adjoint = vec![0.0; d];
    let (mut loss, mut mass) = (0.0f64, 0.0f64);
    for head in 0..h {
        let weights = &cache.deep_weights[head * rows..(head + 1) * rows];
        let total: f32 = weights.iter().sum();
        ensure!(total.is_finite() && total > 0.0, "invalid deep-only softmax mass");
        let q: Vec<f32> = weights.iter().map(|w| w / total).collect();
        loss -= f64::from(q[pointed].max(f32::MIN_POSITIVE)).ln();
        mass += f64::from(q[pointed]);
        let mut vector = vec![0.0; d];
        for (row, (values, probability)) in cache.deep.chunks_exact(d).zip(&q).enumerate() {
            let target = if row == pointed { 1.0 } else { 0.0 };
            let delta = lambda * (probability - target) / h as f32;
            if knobs.rope {
                let distance = cache.deep_distance(row) as isize;
                super::super::positions::rope_add_scaled(&mut vector, values, delta, -distance);
            } else {
                vector.iter_mut().zip(values).for_each(|(v, x)| *v += delta * x);
            }
        }
        norm::finite(&vector)?;
        let start = head * k;
        let mut query = tile.project_rows(K, start, k, &vector)?;
        norm::scale_in_place(&mut query, score_scale)?;
        let keys = &mut gradients.values[K][start * d..(start + k) * d];
        grad::add_outer(keys, &cache.query[start..start + k], &vector, score_scale)?;
        query_adjoint[start..start + k].copy_from_slice(&query);
    }
    grad::outer(Some(gradients), Q, &query_adjoint, &cache.normalized.values, scale)?;
    let heads = h as f64;
    Ok(Some((loss / heads, mass / heads)))
}

/// One visit's per-head probability of the pointed row in the softmax the forward used (gate
/// times its ungated weight; the weight itself when held open) and of all window rows; read
/// from the cache, no extra forward. None without a pointed row.
pub(in crate::causal) fn effective_masses(tile: &Tile, cache: &Cache) -> Option<Vec<(f64, f64)>> {
    let (d, h) = (tile.geometry.width, tile.geometry.heads);
    let rows = cache.deep.len() / d;
    let pointed = cache.pointed.filter(|row| *row < rows)?;
    let gate = if cache.open_pointer_row(d).is_some() { 1.0 } else { cache.gate };
    let length = cache.probabilities.len() / h;
    let shallow = length - cache.open_rows(d);
    let head = |head: usize| {
        let pointer = f64::from(gate * cache.deep_weights[head * rows + pointed]);
        let window = cache.probabilities[head * length..head * length + shallow].iter().map(|p| f64::from(*p)).sum::<f64>();
        (pointer, window)
    };
    Some((0..h).map(head).collect())
}

/// One visit's per-head probability on all deep rows in the softmax the forward used (needs no
/// pointer); None when the visit read no deep rows.
pub(in crate::causal) fn deep_masses(tile: &Tile, cache: &Cache) -> Option<Vec<f64>> {
    let (d, h) = (tile.geometry.width, tile.geometry.heads);
    let open = cache.open_rows(d);
    let length = cache.probabilities.len() / h;
    (cache.deep.len() > 0).then(|| {
        let mass = |head: usize| cache.probabilities[head * length + length - open..(head + 1) * length].iter().map(|p| f64::from(*p)).sum();
        (0..h).map(mass).collect()
    })
}

/// The Frobenius norms of a gradient's K and Q matrices.
pub(in crate::causal) fn key_query_norms(gradients: &TileGradients) -> [f64; 2] {
    [K, Q].map(|m| gradients.values[m].iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt())
}

/// One tile's aux terms over the wave's visits in position order, added to its sum without
/// counting visits (so the batched and per-visit backward stay equal and the apply step's one
/// visit divisor makes them a per-position mean); logs the pointed mass, the aux loss and
/// |aux mean| / |main mean| for K and Q. At lambda 0 only the mass is observed.
pub(in crate::causal) fn wave_terms<'a>(
    tile: &Tile,
    caches: impl Iterator<Item = &'a super::super::tile::Cache>,
    lambda: f32,
    sum: &mut super::super::connected_lane_apply::Accumulator,
) -> Result<()> {
    super::telemetry::observe_weight(lambda);
    let mut aux = TileGradients::zeros(tile.geometry, tile.topology, tile.id)?;
    let mut any = false;
    for cache in caches {
        if let Some((loss, mass)) = backward(tile, Tile::attention_cache(cache), lambda, &mut aux)? {
            super::telemetry::observe_aux(mass, loss);
            any = true;
        }
        if let Some(heads) = effective_masses(tile, Tile::attention_cache(cache)) {
            // Head order as before, so the mean-over-heads means stay bit-identical.
            let (pointer, window) = heads.iter().fold((0.0, 0.0), |(p, w), (hp, hw)| (p + hp, w + hw));
            let count = heads.len() as f64;
            super::telemetry::observe_effective(pointer / count, window / count);
            super::telemetry::observe_effective_heads(tile.id, &heads);
        }
        if let Some(masses) = deep_masses(tile, Tile::attention_cache(cache)) {
            super::telemetry::observe_deep_heads(tile.id, &masses);
        }
    }
    if !any || lambda == 0.0 {
        return Ok(());
    }
    // Both sides as the apply step sees them: the tile's sum over the wave's visits divided by
    // its visit count (`Accumulator::take_mean_with_count`); add_terms adds no visit.
    if let Some((main, visits)) = sum.peek(tile.id).filter(|(_, visits)| *visits > 0) {
        let mean = |norms: [f64; 2]| norms.map(|norm| norm / f64::from(visits));
        let (main, terms) = (mean(key_query_norms(main)), mean(key_query_norms(&aux)));
        let ratio = |a: f64, m: f64| if m > 0.0 { a / m } else { 0.0 };
        super::telemetry::observe_ratio(ratio(terms[0], main[0]), ratio(terms[1], main[1]));
    }
    sum.add_terms(tile.id, &aux)
}
