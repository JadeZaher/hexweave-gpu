//! Deep rows: tile k attends tile k-1's outputs at the R most recent earlier positions, gated
//! and typed per tile, with a rolling cache across waves; see CONNECTED.md §Deep rows.

use super::connected_config::Options;
use super::geometry::Geometry;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use super::connected_farsignal::matcher::Pointing;
use super::connected_farsignal::synthetic::{self, Synthetic};

#[path = "connected_deep_admit.rs"]
mod admit;
pub(super) use admit::{is_zero, validate};

#[path = "connected_deep_telemetry.rs"]
mod telemetry;
pub(super) use telemetry::{observe_loss, observe_presence, observe_rows, observe_tile, report};

#[path = "connected_deep_far.rs"]
mod far;
pub(super) use far::{
    offset, reach, reach_of, window_far_rows, DeepSource, FINAL_MAX_BATCH, MAX_FAR_ROWS,
};
pub(super) use far::FAR_FROM;

#[path = "connected_deep_keys.rs"]
pub(super) mod keys;

#[path = "connected_deep_oracle.rs"]
pub(super) mod oracle;

#[path = "connected_deep_wave.rs"]
mod wave;
pub(super) use wave::{train, Batch, Credit};

/// Largest admitted `deep_rows`: the newest 32 log-span rows are single bytes.
pub(super) const MAX_ROWS: u32 = 32;

/// Upper bound of the mass gate, clamped to [0, GATE_LIMIT] after each Adam step: at 1 a deep
/// row weighs like a window row with the same score.
pub(super) const GATE_LIMIT: f32 = 1.0;

/// A tile's deep-row gate and type vector (FP32) with their Adam moments, stored in its bundle.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Gate {
    pub gate: f32,
    pub kind: Vec<f32>,
    /// `deep_source: final_next`: a learned 256 x width embedding of the source's target byte,
    /// zero-initialised like the type vector (empty otherwise).
    pub table: Vec<f32>,
    /// First moments (gate, type, table), then second moments in the same order.
    pub moments: Vec<f32>,
    pub step: u64,
}

impl Gate {
    /// Gate and type vector at exactly 0, so the rows start as zero vectors.
    pub fn new(width: usize) -> Self {
        Self {
            gate: 0.0,
            kind: vec![0.0; width],
            table: Vec::new(),
            moments: vec![0.0; 2 * (width + 1)],
            step: 0,
        }
    }

    /// The tile's gate (or `zero`), refused when its byte table disagrees with `deep_source`:
    /// `final_next` needs the table and no other source has one.
    pub fn of<'a>(tile: &'a super::tile::Tile, zero: &'a Gate, next: bool) -> Result<&'a Gate> {
        let gate = tile.deep.as_deref().unwrap_or(zero);
        ensure!(
            tile.deep.is_none() || gate.table.is_empty() != next,
            "deep-row byte table does not match deep_source (final_next needs it, others refuse it)"
        );
        Ok(gate)
    }

    /// A gate that also holds the byte embedding table, all zero.
    pub fn with_table(width: usize) -> Self {
        Self {
            table: vec![0.0; 256 * width],
            moments: vec![0.0; 2 * (width + 1 + 256 * width)],
            ..Self::new(width)
        }
    }

    pub fn validate(&self, width: usize) -> Result<()> {
        ensure!(
            self.kind.len() == width
                && (self.table.is_empty() || self.table.len() == 256 * width)
                && self.moments.len() == 2 * (width + 1 + self.table.len())
                && (0.0..=GATE_LIMIT).contains(&self.gate)
                && self.kind.iter().chain(&self.table).chain(&self.moments).all(|v| v.is_finite())
                && self.moments[width + 1 + self.table.len()..].iter().all(|v| *v >= 0.0),
            "invalid deep-row gate"
        );
        Ok(())
    }

    /// The deep row of one earlier output: `output + type` (the gate scales its softmax weight).
    pub fn row<'a>(&'a self, output: &'a [f32]) -> impl Iterator<Item = f32> + 'a {
        output.iter().zip(&self.kind).map(|(o, t)| o + t)
    }

    /// `row` plus the embedding of `byte` when the gate holds a table.
    pub fn row_with<'a>(&'a self, output: &'a [f32], byte: u8) -> impl Iterator<Item = f32> + 'a {
        let width = self.kind.len();
        let embedding = (!self.table.is_empty()).then(|| &self.table[usize::from(byte) * width..][..width]);
        self.row(output)
            .enumerate()
            .map(move |(i, value)| value + embedding.map_or(0.0, |e| e[i]))
    }

    /// One Adam step (Kingma & Ba 2014, arXiv:1412.6980) of gate and type; the gate is clamped
    /// to [0, GATE_LIMIT], so a step against it at 0 leaves the forward exactly off.
    pub fn step(&mut self, gradient: &[f64], rate: f64, betas: super::connected_adam::Betas) {
        let (decay1, decay2) = (betas.first, betas.second);
        let (gain1, gain2) = (
            super::connected_adam::Betas::complement(decay1),
            super::connected_adam::Betas::complement(decay2),
        );
        let rate = rate * betas.rate_scale;
        self.step += 1;
        let (count, step) = (1 + self.kind.len() + self.table.len(), self.step as i32);
        for (index, gradient) in gradient.iter().enumerate().take(count) {
            let m = decay1 * f64::from(self.moments[index]) + gain1 * gradient;
            let v = decay2 * f64::from(self.moments[count + index]) + gain2 * gradient * gradient;
            self.moments[index] = m as f32;
            self.moments[count + index] = v as f32;
            let corrected =
                (m / (1.0 - decay1.powi(step))) / ((v / (1.0 - decay2.powi(step))).sqrt() + 1e-8);
            if index == 0 {
                let gate = f64::from(self.gate) - rate * corrected;
                let limit = f64::from(GATE_LIMIT);
                self.gate = gate.clamp(0.0, limit) as f32;
            } else if index <= self.kind.len() {
                self.kind[index - 1] = (f64::from(self.kind[index - 1]) - rate * corrected) as f32;
            } else {
                let at = index - 1 - self.kind.len();
                self.table[at] = (f64::from(self.table[at]) - rate * corrected) as f32;
            }
        }
    }
}

/// Serialized byte length of a gate at `width` (width, gate, type, moments, step).
pub(super) fn bytes(width: usize) -> usize {
    8 + 4 * (1 + width + 2 * (width + 1)) + 8
}

/// Where one deep row comes from, newest first: a position of the current batch, or the rolling
/// cache `back` positions before its newest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Source {
    Batch(usize),
    Cached(usize),
}

/// Rolling session cache: per path depth below the last (or, `last`, one vector per position:
/// the final state), the outputs of the last `reach` (the farthest row's offset) positions,
/// newest at the back, each written once when its position is processed. Detached; cleared at
/// stream start and on any key gap.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Cache {
    rows: usize,
    /// Rows read the nearest log-span rows 33+ bytes back (`deep_far`); omitted when false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    far: bool,
    /// Rows hold each position's final routed state (`deep_source: final`); omitted when false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    last: bool,
    /// Rows add an embedding of their source's target byte (`final_next`); omitted when false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    next: bool,
    /// The target byte of each cached position (`next` only), newest at the back.
    #[serde(default, skip_serializing_if = "VecDeque::is_empty")]
    bytes: VecDeque<u8>,
    /// Oracle rows (diagnostic): the context length in bytes, 0 for real states; omitted when 0.
    #[serde(default, skip_serializing_if = "is_zero_bytes")]
    oracle: u8,
    newest: Option<u64>,
    depths: Vec<VecDeque<Vec<f32>>>,
    /// Match pointers (exp/farsignal); omitted when off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pointer: Option<Pointing>,
    /// Every deep row is held at gate 1 (`deep_gate: open`); omitted when false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub deep_open: bool,
    /// Each cached position's own byte (its window's last), newest at the back (pointers only).
    #[serde(default, skip_serializing_if = "VecDeque::is_empty")]
    pub history: VecDeque<u8>,
    /// Measure-only far-adjoint predictor (exp/farsignal S2); omitted when off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthetic: Option<Synthetic>,
    /// The newest position awaits its target byte (generation; see `fill`); omitted when false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    unfilled: bool,
}

impl Cache {
    /// Heap bytes of the cached rows.
    pub fn bytes(&self) -> usize {
        let floats: usize = self.depths.iter().flatten().map(Vec::len).sum();
        floats * std::mem::size_of::<f32>()
    }

    pub fn new(rows: usize, tiles: usize) -> Self {
        Self::with(rows, false, tiles)
    }

    /// A cache of `rows` near or `far` deep rows.
    pub fn with(rows: usize, far: bool, tiles: usize) -> Self {
        Self::sourced(rows, (far, false), tiles)
    }

    /// A cache of `rows` rows, `(far, last)`: far offsets, final-state source.
    pub fn sourced(rows: usize, (far, last): (bool, bool), tiles: usize) -> Self {
        Self {
            rows,
            far,
            last,
            next: false,
            bytes: VecDeque::new(),
            oracle: 0,
            newest: None,
            depths: (0..Self::depth_count(last, tiles))
                .map(|_| VecDeque::with_capacity(reach(far, rows)))
                .collect(),
            pointer: None,
            deep_open: false,
            history: VecDeque::new(),
            synthetic: None,
            unfilled: false,
        }
    }

    /// Vectors kept per position: one per path depth below the last, or one final state.
    pub fn depth_count(last: bool, tiles: usize) -> usize {
        if last {
            1
        } else {
            tiles - 1
        }
    }

    /// Whether the tile at path `depth` reads rows: all of them for final-state rows (they come
    /// from earlier waves), those below the first for previous-tile rows.
    pub fn reads(&self, depth: usize) -> bool {
        depth > 0 || self.last
    }

    /// Positions retained (R near; the farthest row's offset far; at least the pointer reach).
    pub fn reach(&self) -> usize {
        reach(self.far, self.rows).max(self.pointer.map_or(0, |p| p.reach as usize))
    }

    /// Whether the cache holds final states (no same-wave source exists).
    pub fn is_last(&self) -> bool {
        self.last
    }

    /// Records the newest position's own byte for the pointer matcher (pointer caches only).
    pub fn push_own(&mut self, byte: u8) {
        if self.pointer.is_some() {
            self.history.push_back(byte);
            if self.history.len() > self.reach() {
                self.history.pop_front();
            }
        }
    }

    /// Whether a batch starting at `key` continues the cached positions.
    pub fn follows(&self, key: u64) -> bool {
        self.newest.and_then(|n| n.checked_add(1)) == Some(key)
    }

    /// Positions held.
    pub fn len(&self) -> usize {
        self.depths[0].len()
    }

    /// Appends position `key`'s per-depth outputs; a stream `start` or a key that does not follow
    /// the newest empties the cache first. On a next-byte or oracle cache the position is left unfilled.
    pub fn push<'a>(&mut self, key: u64, start: bool, outputs: impl Iterator<Item = &'a [f32]>) -> Result<()> {
        self.push_next(key, start, outputs, None)
    }

    /// The target byte of the cached position `back` before the newest (`next` caches); refused
    /// for the newest while it is unfilled.
    pub fn byte(&self, back: usize) -> Result<u8> {
        ensure!(back > 0 || !self.unfilled, "the newest deep-row byte is not known yet (generation)");
        Ok(self.bytes[self.bytes.len() - 1 - back])
    }

    /// Whether the newest position still awaits its target byte.
    pub fn is_unfilled(&self) -> bool {
        self.unfilled
    }

    /// Late fill (generation): the newest position's target is the own byte `byte` of the
    /// following position `key`; a no-op unless the newest is unfilled and `key` follows it.
    pub fn fill(&mut self, key: u64, byte: u8, seed: u64) {
        if !self.unfilled || !self.follows(key) {
            return;
        }
        if let (true, Some(newest)) = (self.next, self.bytes.back_mut()) {
            *newest = byte;
        }
        if let (true, Some(row)) = (self.oracle > 0, self.depths[0].back_mut()) {
            oracle::add_byte(seed, row, byte);
        }
        self.unfilled = false;
    }

    /// `push` that also records the position's target `byte` in a `next` cache; without a byte
    /// an oracle or `next` position stays unfilled, and a following push is refused until `fill`.
    pub fn push_next<'a>(
        &mut self,
        key: u64,
        start: bool,
        outputs: impl Iterator<Item = &'a [f32]>,
        byte: Option<u8>,
    ) -> Result<()> {
        let fresh = start || !self.follows(key);
        ensure!(fresh || !self.unfilled, "deep-row position {key} pushed before its predecessor's byte was filled");
        if fresh {
            self.depths.iter_mut().for_each(VecDeque::clear);
            self.bytes.clear();
            self.history.clear();
        }
        let reach = self.reach();
        if self.next {
            self.bytes.push_back(byte.unwrap_or(0));
            if self.bytes.len() > reach {
                self.bytes.pop_front();
            }
        }
        // Final-state rows keep only the position's last output.
        let outputs: Vec<&[f32]> = if self.last {
            outputs.last().into_iter().collect()
        } else {
            outputs.collect()
        };
        for (deque, output) in self.depths.iter_mut().zip(outputs) {
            deque.push_back(output.to_vec());
            if deque.len() > reach {
                deque.pop_front();
            }
        }
        self.unfilled = byte.is_none() && (self.next || self.oracle > 0);
        self.newest = Some(key);
        Ok(())
    }

    /// The output of path depth `depth` held `back` positions before the newest.
    pub fn output(&self, depth: usize, back: usize) -> &[f32] {
        let deque = &self.depths[if self.last { 0 } else { depth }];
        &deque[deque.len() - 1 - back]
    }

    /// Where position `index` of a batch with consecutive `keys`, stream-`starts` flags and
    /// window byte `lengths` reads its deep rows, newest first; a stream start cuts every older
    /// row, and a far row also needs its span inside the window (its distance below the length).
    pub fn sources(
        &self,
        (keys, starts, lengths): (&[u64], &[bool], &[usize]),
        index: usize,
    ) -> Vec<Source> {
        let mut sources = Vec::with_capacity(self.rows);
        for row in 0..self.rows {
            let j = offset(self.far, row);
            if self.far && j >= lengths[index] {
                break;
            }
            if j <= index {
                if starts[index - j + 1..=index].iter().any(|start| *start) {
                    break;
                }
                sources.push(Source::Batch(index - j));
                continue;
            }
            let follows = self.newest.and_then(|n| n.checked_add(1)) == Some(keys[0]);
            if starts[..=index].iter().any(|start| *start) || !follows {
                break;
            }
            let back = j - index - 1;
            if back >= self.len() {
                break;
            }
            sources.push(Source::Cached(back));
        }
        sources
    }

    pub fn validate(&self, geometry: Geometry, options: &Options, tiles: usize) -> Result<()> {
        let length = self.len();
        ensure!(
            self.rows == options.deep_rows as usize
                && self.far == options.deep_far
                && self.last == options.deep_source.is_final()
                && self.oracle == oracle_bytes(options)
                && self.next == options.deep_source.is_next()
                && self.bytes.len() == if self.next { length } else { 0 }
                && self.pointer == Pointing::of(options)
                && self.deep_open == super::connected_farsignal::deep_open(options)
                && self.history.len() == if self.pointer.is_some() { length } else { 0 }
                && self.depths.len() == Self::depth_count(self.last, tiles)
                && length <= self.reach()
                && (!self.unfilled || ((self.next || self.oracle > 0) && length > 0))
                && (length == 0) == self.newest.is_none(),
            "deep-row cache shape mismatch"
        );
        let rows = self.depths.iter().flat_map(|deque| {
            std::iter::once(deque.len() == length)
                .chain(deque.iter().map(|row| row.len() == geometry.width))
        });
        ensure!(
            rows.into_iter().all(|ok| ok),
            "deep-row cache shape mismatch"
        );
        let finite = self
            .depths
            .iter()
            .flatten()
            .flatten()
            .all(|v| v.is_finite());
        ensure!(finite, "deep-row cache is not finite");
        synthetic::validate(self.synthetic.as_ref(), options, (geometry.width, self.depths.len()))
    }
}

/// Serde skip for the cache's oracle context length.
fn is_zero_bytes(value: &u8) -> bool {
    *value == 0
}

/// The oracle context length of a run (0 unless `deep_source` is oracle).
pub(super) fn oracle_bytes(options: &Options) -> u8 {
    if options.deep_source.is_oracle() {
        options.deep_oracle_bytes
    } else {
        0
    }
}

/// A fresh empty cache exactly when `options.deep_rows` is set.
pub(super) fn fresh(options: &Options, tiles: usize) -> Option<Cache> {
    let flags = (options.deep_far, options.deep_source.is_final());
    (options.deep_rows > 0).then(|| {
        let mut cache = Cache::sourced(options.deep_rows as usize, flags, tiles);
        cache.oracle = oracle_bytes(options);
        cache.next = options.deep_source.is_next();
        cache.pointer = Pointing::of(options);
        cache.deep_open = super::connected_farsignal::deep_open(options);
        cache
    })
}

/// `fresh` for a training state: also the far-adjoint predictor when `synthetic_rank` is set.
pub(super) fn fresh_state(options: &Options, tiles: usize, (width, seed): (usize, u64)) -> Option<Cache> {
    fresh(options, tiles).map(|mut cache| {
        cache.synthetic = Synthetic::fresh(options, (width, cache.depths.len(), seed));
        cache
    })
}

#[cfg(test)]
#[path = "connected_deep_contracts.rs"]
mod contracts;

#[cfg(test)]
#[path = "connected_deep_math_contracts.rs"]
mod math_contracts;

#[cfg(test)]
#[path = "connected_deep_far_contracts.rs"]
mod far_contracts;

#[cfg(test)]
#[path = "connected_deep_final_contracts.rs"]
mod final_contracts;

#[cfg(test)]
#[path = "connected_deep_oracle_contracts.rs"]
mod oracle_contracts;

#[cfg(test)]
#[path = "connected_farsignal_contracts.rs"]
mod farsignal_contracts;

#[cfg(test)]
#[path = "connected_farsignal_until_contracts.rs"]
mod farsignal_until_contracts;

#[cfg(test)]
#[path = "connected_farsignal_match_contracts.rs"]
mod farsignal_match_contracts;

#[cfg(test)]
#[path = "connected_farsignal_aux_contracts.rs"]
mod farsignal_aux_contracts;
