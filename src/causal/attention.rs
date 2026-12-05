//! Single-query attention over immutable prefix rows; see STUDY.md.

use super::norm::{self, Rms};
use super::tile::Tile;
use super::tile_gradients::{TileGradients, K, O, Q, V};
use anyhow::Result;

/// Replay scratch: per-head vectors and probabilities, without per-token K/V projections.
pub(super) struct Cache {
    pub normalized: Rms,
    pub query: Vec<f32>,
    pub score_vectors: Vec<f32>,
    pub summaries: Vec<f32>,
    /// Per head the window rows' probabilities, then the deep rows' only while the gate is open.
    pub probabilities: Vec<f32>,
    pub attended: Vec<f32>,
    pub output: Vec<f32>,
    /// Deep rows after the window, newest first (CONNECTED.md §Deep rows).
    pub deep: Vec<f32>,
    /// The mass gate g: a deep row's softmax weight is `g exp(s)`.
    pub gate: f32,
    /// Per head and deep row `exp(s) / Z`, so its probability is g times this; kept at g = 0
    /// for the gate's gradient.
    pub deep_weights: Vec<f32>,
    /// Per deep row its rope distance; empty when the rows sit at the table's offsets.
    pub distances: Vec<usize>,
    /// The deep row a match pointer names (exp/farsignal aux target and dL/dg split).
    pub pointed: Option<usize>,
    /// The pointed row sits at a constant gate 1 (`pointer_gate: open`); the rest keep `gate`.
    pub open_pointer: bool,
}

/// One visit's deep rows (newest first), their mass gate and, when any row sits off the offset
/// table (exp/farsignal pointer rows), every row's true rope distance.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct DeepRows {
    pub rows: Vec<f32>,
    pub gate: f32,
    pub distances: Vec<usize>,
    /// The row a match pointer names, if any.
    pub pointed: Option<usize>,
    /// `pointer_gate: open`: the pointed row's gate is the constant 1, whatever `gate` is.
    pub open_pointer: bool,
}

impl From<(Vec<f32>, f32)> for DeepRows {
    fn from((rows, gate): (Vec<f32>, f32)) -> Self {
        Self { rows, gate, ..Self::default() }
    }
}

/// Rope distances must stay inside the 4096-entry rope table.
const DISTANCE_LIMIT: usize = 4096;

/// Refuses per-row distances that disagree with the row count or leave the rope table.
pub(super) fn check_distances(deep: &DeepRows, width: usize) -> Result<()> {
    anyhow::ensure!(
        deep.distances.is_empty()
            || (deep.distances.len() * width == deep.rows.len()
                && deep.distances.iter().all(|d| *d < DISTANCE_LIMIT)),
        "deep-row distances must match the rows and stay below {DISTANCE_LIMIT}"
    );
    Ok(())
}

/// Rope distance of row `pos` (window rows, then deep rows) under per-row `distances`.
pub(super) fn row_distance(distances: &[usize], shallow: usize, pos: usize) -> usize {
    match pos.checked_sub(shallow).and_then(|row| distances.get(row)) {
        Some(distance) => *distance,
        None => distance(shallow, pos),
    }
}

impl Cache {
    /// Rope distance of deep row `row` (its own distance when the visit carries them).
    pub fn deep_distance(&self, row: usize) -> usize {
        self.distances.get(row).copied().unwrap_or_else(|| deep_distance(row))
    }

    /// The deep row held at gate 1 (`pointer_gate: open`), when this visit has one.
    pub fn open_pointer_row(&self, width: usize) -> Option<usize> {
        let rows = self.deep.len() / width;
        self.pointed.filter(|row| self.open_pointer && *row < rows)
    }

    /// Deep rows inside `probabilities`: all of them while the gate is open (or a pointer row is
    /// held open), none at g = 0.
    pub fn open_rows(&self, width: usize) -> usize {
        if self.gate == 0.0 && self.open_pointer_row(width).is_none() {
            0
        } else {
            self.deep.len() / width
        }
    }
}

/// Rope distance of row `pos` of `shallow` window rows followed by deep rows: window rows count
/// back from the newest (distance 0); deep row i is position t-(i+1), distance i+1 (far deep
/// rows: the offset of their log span, see `connected_deep::offset`).
pub(super) fn distance(shallow: usize, pos: usize) -> usize {
    if pos < shallow {
        shallow - 1 - pos
    } else {
        deep_distance(pos - shallow)
    }
}

/// Rope distance of deep row `row` under the thread's `deep_far` knob.
pub(super) fn deep_distance(row: usize) -> usize {
    super::connected_deep::offset(super::tuning::current().deep_far, row)
}

/// Attend from one evolving state to the shared byte-plus-position prefix.
pub(super) fn forward(tile: &Tile, input: &[f32], memory: &[f32]) -> Result<Cache> {
    forward_rows(tile, input, memory, DeepRows::default())
}

/// `forward` over the window rows then `deep` rows (newest first), each at its own distance,
/// the deep rows' softmax weights scaled by the mass gate. At g = 0 the window probabilities
/// and the output are exactly those without deep rows.
pub(super) fn forward_rows(
    tile: &Tile,
    input: &[f32],
    memory: &[f32],
    deep: impl Into<DeepRows>,
) -> Result<Cache> {
    let deep = deep.into();
    check_distances(&deep, tile.geometry.width)?;
    let DeepRows { rows: deep, gate, distances, pointed, open_pointer } = deep;
    if deep.is_empty() {
        if let Some(res) = super::gpu_attention::try_attention_forward(tile, input, memory) {
            return res;
        }
    }
    let (d, h) = (tile.geometry.width, tile.geometry.heads);
    let (shallow, rows) = (memory.len() / d, deep.len() / d);
    let held = pointed.filter(|row| open_pointer && *row < rows);
    let open = if gate == 0.0 && held.is_none() { 0 } else { rows };
    let (length, k, scale) = (shallow + open, d / h, (d as f32).sqrt().recip());
    let score_scale = scale / (k as f32).sqrt() * super::tuning::current().attention_scale;
    let normalized = norm::rms(input)?;
    let query = tile.project(Q, &normalized.values, scale)?;
    let mut score_vectors = Vec::with_capacity(h * d);
    let mut summaries = vec![0.0; h * d];
    let mut probabilities = vec![0.0; h * length];
    let mut deep_weights = vec![0.0; h * rows];
    let mut attended = vec![0.0; d];
    let rope = super::tuning::current().rope;
    for head in 0..h {
        let start = head * k;
        // Factor q_h dot (K_h row) into row dot (K_h^T q_h), then scan the prefix.
        let mut score_vector = tile.transpose_rows(K, start, k, &query[start..start + k])?;
        norm::scale_in_place(&mut score_vector, score_scale)?;
        let score = |pos: usize, row: &[f32]| {
            if rope {
                super::positions::rope_dot(row, &score_vector, row_distance(&distances, shallow, pos))
            } else {
                dot(row, &score_vector)
            }
        };
        let scores = &mut probabilities[head * length..(head + 1) * length];
        for (pos, (value, row)) in scores.iter_mut().zip(memory.chunks_exact(d)).enumerate() {
            *value = score(pos, row);
        }
        let deep_scores: Vec<f32> = deep
            .chunks_exact(d)
            .enumerate()
            .map(|(i, row)| score(shallow + i, row))
            .collect();
        let weights = &mut deep_weights[head * rows..(head + 1) * rows];
        if open == 0 {
            mass_weights(&scores[..shallow], &deep_scores, (0.0, None), weights);
            norm::softmax(scores)?;
        } else {
            scores[shallow..].copy_from_slice(&deep_scores);
            gated_softmax(scores, shallow, (gate, held), weights)?;
        }
        let summary = &mut summaries[head * d..(head + 1) * d];
        // Linearity lets V_h project one weighted summary instead of every prefix row.
        weighted_sum(summary, memory, &scores[..shallow]);
        if open > 0 {
            weighted_sum(summary, &deep, &scores[shallow..]);
        }
        norm::finite(summary)?;
        let mut value = tile.project_rows(V, start, k, summary)?;
        norm::scale_in_place(&mut value, scale)?;
        attended[start..start + k].copy_from_slice(&value);
        score_vectors.extend(score_vector);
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
        deep,
        gate,
        deep_weights,
        distances,
        pointed,
        open_pointer,
    })
}

/// `exp(s_j) / Z` for each deep score, Z the window mass plus `gate` times the deep mass (the
/// `held` row, if any, at gate 1 instead), taken from the overall maximum so no exponent overflows.
pub(super) fn mass_weights(window: &[f32], deep: &[f32], (gate, held): (f32, Option<usize>), out: &mut [f32]) {
    let top = window
        .iter()
        .chain(deep)
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let window_mass: f32 = window.iter().map(|s| (s - top).exp()).sum();
    let mut deep_mass: f32 = deep.iter().map(|s| (s - top).exp()).sum();
    let mut total = window_mass;
    if let Some(row) = held {
        let own = (deep[row] - top).exp();
        deep_mass = deep.iter().enumerate().filter(|(i, _)| *i != row).map(|(_, s)| (s - top).exp()).sum();
        total += own;
    }
    total += gate * deep_mass;
    for (weight, s) in out.iter_mut().zip(deep) {
        *weight = (s - top).exp() / total;
    }
}

/// Softmax with rows from `shallow` on weighted by `gate` (`w = g exp(s)`; the `held` deep row
/// by 1), in place; `weights` receives the deep rows' ungated `exp(s) / Z`.
pub(super) fn gated_softmax(
    values: &mut [f32],
    shallow: usize,
    (gate, held): (f32, Option<usize>),
    weights: &mut [f32],
) -> Result<()> {
    norm::finite(values)?;
    let (window, deep) = values.split_at(shallow);
    mass_weights(window, deep, (gate, held), weights);
    let top = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for (pos, value) in values.iter_mut().enumerate() {
        let weight = (*value - top).exp();
        let held_row = held.is_some_and(|row| pos == shallow + row);
        *value = if pos < shallow || held_row { weight } else { gate * weight };
    }
    let sum: f32 = values.iter().sum();
    anyhow::ensure!(sum.is_finite() && sum > 0.0, "invalid gated softmax mass");
    values.iter_mut().for_each(|value| *value /= sum);
    Ok(())
}

/// Propagate conditional adjoints, optionally accumulating prefix or parameter credit.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn backward(
    tile: &Tile,
    memory: &[f32],
    cache: &Cache,
    upstream: &[f32],
    prefix: Option<&mut [f32]>,
    gradients: Option<&mut TileGradients>,
) -> Result<Vec<f32>> {
    super::attention_reverse::backward(tile, memory, cache, upstream, (prefix, None), gradients)
}

/// `backward` that also accumulates the deep rows' adjoints into `deep` (CONNECTED.md §Deep rows).
pub(super) fn backward_rows(
    tile: &Tile,
    memory: &[f32],
    cache: &Cache,
    upstream: &[f32],
    sinks: (
        Option<&mut [f32]>,
        Option<super::attention_reverse::DeepSink<'_>>,
    ),
    gradients: Option<&mut TileGradients>,
) -> Result<Vec<f32>> {
    super::attention_reverse::backward(tile, memory, cache, upstream, sinks, gradients)
}

pub(super) fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

pub(super) fn weighted_sum(output: &mut [f32], memory: &[f32], weights: &[f32]) {
    for (row, &weight) in memory.chunks_exact(output.len()).zip(weights) {
        for (sum, &value) in output.iter_mut().zip(row) {
            *sum += weight * value;
        }
    }
}
