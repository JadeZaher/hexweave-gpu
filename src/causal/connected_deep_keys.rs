//! Key-adjoint telemetry: the exact adjoint every attended cached deep row receives, as seen
//! per source key; process-lifetime and read-only (the trainer's gradients are untouched). See
//! AGENTS.md §Key-adjoint telemetry.

use super::{Batch, Source};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Mutex;

/// One key in `SAMPLE` (by absolute position) keeps per-(reader, key) vectors.
pub(in crate::causal) const SAMPLE: u64 = 8;

/// Most (reader, key) entries held per interval and per view: the ones with the smallest hash,
/// whatever order they arrive in, so the report does not depend on arrival order.
const MAX_PAIRS: usize = 8192;

fn rank(reader: u64, key: u64) -> u64 {
    super::super::tuning::hash(0x4b45_5953, &[reader, key])
}

/// The adjoints one reading position sent to one key, summed and as unit vectors.
struct Pair {
    rank: u64,
    total: Vec<f32>,
    units: Vec<f32>,
    tiles: u32,
}

/// One view of the rows (all attended cached rows, or the top attention decile).
#[derive(Default)]
struct View {
    visits: u64,
    norm: f64,
    ratio: f64,
    pairs: HashMap<(u64, u64), Pair>,
}

#[derive(Default)]
struct Interval {
    all: View,
    top: View,
}

static KEYS: Mutex<Option<Interval>> = Mutex::new(None);

fn norm(values: &[f32]) -> f64 {
    values.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt()
}

impl View {
    fn add(&mut self, (reader, key): (u64, u64), adjoint: &[f32], reader_norm: f64) {
        let length = norm(adjoint);
        self.visits += 1;
        self.norm += length;
        if reader_norm > 0.0 {
            self.ratio += length / reader_norm;
        }
        if key % SAMPLE != 0 || length == 0.0 {
            return;
        }
        let pair_rank = rank(reader, key);
        if !self.pairs.contains_key(&(reader, key)) && self.pairs.len() >= MAX_PAIRS {
            // Full: admit only a smaller rank, evicting the largest (never a final member).
            let Some((&worst, worst_rank)) = (self.pairs.iter())
                .map(|(at, pair)| (at, pair.rank))
                .max_by_key(|(_, rank)| *rank)
            else {
                return;
            };
            if pair_rank >= worst_rank {
                return;
            }
            self.pairs.remove(&worst);
        }
        let width = adjoint.len();
        let pair = self.pairs.entry((reader, key)).or_insert_with(|| Pair {
            rank: pair_rank,
            total: vec![0.0; width],
            units: vec![0.0; width],
            tiles: 0,
        });
        for ((total, unit), a) in pair.total.iter_mut().zip(&mut pair.units).zip(adjoint) {
            *total += *a;
            *unit += *a / length as f32;
        }
        pair.tiles += 1;
    }

    /// Mean pairwise cosine of unit vectors with sum `sum` over `count`: (|sum|^2 - n) / (n (n - 1)).
    fn cosine(sum: &[f32], count: f64) -> f64 {
        (norm(sum).powi(2) - count) / (count * (count - 1.0))
    }

    fn report(&self) -> Value {
        let mean = |sum: f64, count: usize| (count > 0).then(|| sum / count as f64);
        // Across tiles at one reading position: pairs with at least two tile adjoints.
        let (mut tile_cos, mut tile_pairs) = (0.0, 0usize);
        // Across readers at one key: each reader's total adjoint, as a unit vector.
        let mut per_key: HashMap<u64, (Vec<f32>, f64)> = HashMap::new();
        let (mut total_norm, mut readers) = (0.0, 0usize);
        for ((_, key), pair) in &self.pairs {
            if pair.tiles >= 2 {
                tile_cos += View::cosine(&pair.units, f64::from(pair.tiles));
                tile_pairs += 1;
            }
            let length = norm(&pair.total);
            total_norm += length;
            readers += 1;
            let entry = per_key
                .entry(*key)
                .or_insert_with(|| (vec![0.0; pair.total.len()], 0.0));
            entry.0.iter_mut().zip(&pair.total).for_each(|(s, t)| *s += *t / length as f32);
            entry.1 += 1.0;
        }
        let (mut reader_cos, mut cos_keys) = (0.0, 0usize);
        for (sum, count) in per_key.values().filter(|(_, count)| *count >= 2.0) {
            reader_cos += View::cosine(sum, *count);
            cos_keys += 1;
        }
        json!({
            "row_visits": self.visits,
            "norm_mean": mean(self.norm, self.visits as usize),
            "norm_over_output_adjoint": mean(self.ratio, self.visits as usize),
            "sampled_pairs": readers, "sampled_keys": per_key.len(),
            "pair_norm_mean": mean(total_norm, readers),
            "readers_per_key": mean(readers as f64, per_key.len()),
            "cos_across_readers": mean(reader_cos, cos_keys), "cos_across_readers_keys": cos_keys,
            "cos_across_tiles": mean(tile_cos, tile_pairs), "cos_across_tiles_pairs": tile_pairs,
        })
    }
}

/// Feeds one tile visit of reading position `index`: `adjoint` holds its deep rows' adjoints
/// (newest first), `weights` each row's attention weight (empty at gate 0), `reader_norm` the
/// next-byte output adjoint's length at the reader. Only rows read from the cache count.
pub(in crate::causal) fn observe(
    batch: &Batch,
    index: usize,
    (adjoint, weights): (&[f32], &[f32]),
    reader_norm: f64,
) {
    let (sources, rows) = (&batch.sources[index], weights.len());
    if rows == 0 || adjoint.len() % rows != 0 {
        return;
    }
    let width = adjoint.len() / rows;
    // Top attention decile of this visit's deep rows (at least one).
    let mut order: Vec<usize> = (0..rows).collect();
    order.sort_by(|a, b| weights[*b].total_cmp(&weights[*a]));
    let top: Vec<usize> = order[..(rows / 10).max(1)].to_vec();
    let reader = batch.keys[index];
    let Ok(mut guard) = KEYS.lock() else { return };
    let interval = guard.get_or_insert_with(Interval::default);
    for (row, source) in sources.iter().enumerate().take(rows) {
        let Source::Cached(back) = source else { continue };
        let key = batch.keys[0] - 1 - *back as u64;
        let a = &adjoint[row * width..(row + 1) * width];
        interval.all.add((reader, key), a, reader_norm);
        if top.contains(&row) {
            interval.top.add((reader, key), a, reader_norm);
        }
    }
}

/// The interval's key-adjoint record, resetting it.
pub(in crate::causal) fn report() -> Value {
    let Ok(mut guard) = KEYS.lock() else { return Value::Null };
    let interval = guard.take().unwrap_or_default();
    json!({"all": interval.all.report(), "top_decile": interval.top.report(),
        "sample": format!("1 key in {SAMPLE}, at most {MAX_PAIRS} (reader, key) pairs per view")})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis(index: usize) -> Vec<f32> {
        let mut vector = vec![0.0; 4];
        vector[index] = 2.0;
        vector
    }

    fn value(view: &View, field: &str) -> f64 {
        view.report()[field].as_f64().unwrap()
    }

    #[test]
    fn cosines_are_one_for_identical_adjoints_and_zero_for_orthogonal_ones() {
        // Key 8 is sampled. Readers 100 and 101 send identical adjoints; reader 100's second
        // tile repeats its first.
        let mut same = View::default();
        same.add((100, 8), &axis(0), 1.0);
        same.add((101, 8), &axis(0), 1.0);
        same.add((100, 8), &axis(0), 1.0);
        assert!((value(&same, "cos_across_readers") - 1.0).abs() < 1e-6);
        assert!((value(&same, "cos_across_tiles") - 1.0).abs() < 1e-6);
        assert_eq!(value(&same, "readers_per_key"), 2.0);
        // Two readers on orthogonal axes; one reader whose two tiles are orthogonal.
        let mut readers = View::default();
        readers.add((100, 8), &axis(0), 1.0);
        readers.add((101, 8), &axis(1), 1.0);
        assert!(value(&readers, "cos_across_readers").abs() < 1e-6);
        let mut tiles = View::default();
        tiles.add((100, 8), &axis(0), 1.0);
        tiles.add((100, 8), &axis(1), 1.0);
        assert!(value(&tiles, "cos_across_tiles").abs() < 1e-6);
        // Norms: |a| = 2 against an output adjoint of 1 is a ratio of 2; unsampled keys count
        // in the norms but hold no pair.
        let mut norms = View::default();
        norms.add((100, 9), &axis(0), 1.0);
        assert_eq!((value(&norms, "norm_mean"), value(&norms, "norm_over_output_adjoint")), (2.0, 2.0));
        assert_eq!(norms.report()["sampled_pairs"], 0);
    }
}
