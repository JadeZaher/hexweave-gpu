//! Match pointers: an LZ77 hash-chain matcher (Ziv & Lempel 1977, IEEE Trans. Inf. Theory 23(3))
//! over the cache's rolling byte history and the batch; see AGENTS.md §Far signal.

use super::super::connected_config::Options;
use super::super::connected_deep::{Source, FAR_FROM};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

/// Chain candidates one lookup walks (zlib's `max_chain` bound keeps the scan linear).
const MAX_CHAIN: usize = 256;

/// Draws a decoy tries from the batch's pointer distances, then uniformly.
const DECOY_TRIES: u64 = 8;

/// A run's pointer settings as the cache records them (the checkpointed identity).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::causal) struct Pointing {
    pub n: u8,
    pub shift: u8,
    pub reach: u32,
    pub decoy: bool,
    pub add: bool,
    /// The pointed row is held at gate 1 (`pointer_gate: open`); omitted when shared.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub open: bool,
}

impl Pointing {
    /// The settings of `options` when pointers are on.
    pub fn of(options: &Options) -> Option<Self> {
        let f = super::of(options)?.pointing()?;
        Some(Self {
            n: f.pointer_n,
            shift: super::shift(options) as u8,
            reach: f.pointer_reach,
            decoy: f.pointer_decoy,
            add: f.pointer_rows == super::PointerRows::Add,
            open: f.pointer_gate == super::PointerGate::Open,
        })
    }
}

/// Why a position has a pointer or not (telemetry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::causal) enum Reason {
    Covered,
    /// No earlier occurrence of the n-gram in the stream.
    None,
    /// Only occurrences pointing fewer than `FAR_FROM` positions back (or into this final wave).
    Near,
    /// The nearest far occurrence lies beyond `reach`.
    BeyondReach,
    /// Decoy arm: no non-matching position found.
    DecoyFailed,
}

/// A pointer: where the pointed row reads and its true rope distance t - p.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::causal) struct Pointer {
    pub source: Source,
    pub distance: usize,
}

/// One batch's search space: cached history (when it continues) then the batch's own bytes.
struct Sequence<'a> {
    bytes: Vec<u8>,
    history: usize,
    starts: &'a [bool],
    pointing: Pointing,
    /// Same-wave sources are allowed (false for final-state caches).
    batch_sources: bool,
}

impl Sequence<'_> {
    /// First sequence index of position `t`'s stream (a stream start cuts everything older).
    fn low(&self, t: usize) -> usize {
        let index = t - self.history;
        (0..=index).rev().find(|j| self.starts[*j]).map_or(0, |j| self.history + j)
    }

    /// The n-gram ending at `t`, when it lies inside the stream from `low`.
    fn gram(&self, t: usize, low: usize) -> Option<&[u8]> {
        let n = usize::from(self.pointing.n);
        (t + 1 >= low + n).then(|| &self.bytes[t + 1 - n..=t])
    }

    /// The source of sequence position `p`: a cached position or, if allowed, a batch position.
    fn source(&self, p: usize) -> Option<Source> {
        match p.checked_sub(self.history) {
            Some(position) => self.batch_sources.then_some(Source::Batch(position)),
            None => Some(Source::Cached(self.history - 1 - p)),
        }
    }
}

/// Every batch position's pointer (or why none): `history` only when the batch continues the
/// cache, `own` each position's last window byte, `keys` drive the decoy's keyed hash.
pub(in crate::causal) fn find(
    pointing: Pointing,
    history: Option<&VecDeque<u8>>,
    (own, starts, keys): (&[u8], &[bool], &[u64]),
    (seed, batch_sources): (u64, bool),
) -> Vec<(Option<Pointer>, Reason)> {
    let cached: Vec<u8> = history.map(|h| h.iter().copied().collect()).unwrap_or_default();
    let sequence = Sequence {
        history: cached.len(),
        bytes: [cached, own.to_vec()].concat(),
        starts,
        pointing,
        batch_sources,
    };
    let found = real(&sequence);
    if !pointing.decoy {
        return found;
    }
    let pool: Vec<usize> = found.iter().filter_map(|(p, _)| p.map(|p| p.distance)).collect();
    found
        .iter()
        .enumerate()
        .map(|(index, (pointer, reason))| match pointer {
            Some(real) => decoy(&sequence, (index, real.distance), &pool, (seed, keys[index])),
            None => (None, *reason),
        })
        .collect()
}

/// The nearest far match of every batch position (hash chain, newest first).
fn real(sequence: &Sequence<'_>) -> Vec<(Option<Pointer>, Reason)> {
    let (n, total) = (usize::from(sequence.pointing.n), sequence.bytes.len());
    let mut head: HashMap<&[u8], usize> = HashMap::new();
    let mut previous = vec![usize::MAX; total];
    let mut out = Vec::with_capacity(total - sequence.history);
    for t in 0..total {
        if t >= sequence.history {
            out.push(lookup(sequence, t, (&head, &previous)));
        }
        if t + 1 >= n {
            let gram = &sequence.bytes[t + 1 - n..=t];
            previous[t] = head.insert(gram, t).unwrap_or(usize::MAX);
        }
    }
    out
}

/// Walks position `t`'s chain: the first occurrence pointing at least `FAR_FROM` back wins.
fn lookup(
    sequence: &Sequence<'_>,
    t: usize,
    (head, previous): (&HashMap<&[u8], usize>, &[usize]),
) -> (Option<Pointer>, Reason) {
    let low = sequence.low(t);
    let Some(gram) = sequence.gram(t, low) else { return (None, Reason::None) };
    let (n, shift) = (usize::from(sequence.pointing.n), usize::from(sequence.pointing.shift));
    let (mut s, mut near) = (head.get(gram).copied().unwrap_or(usize::MAX), false);
    for _ in 0..MAX_CHAIN {
        if s == usize::MAX || s + 1 < low + n {
            break;
        }
        let distance = t - (s + shift);
        if distance > sequence.pointing.reach as usize {
            return (None, Reason::BeyondReach);
        }
        match (distance >= FAR_FROM).then(|| sequence.source(s + shift)).flatten() {
            Some(source) => return (Some(Pointer { source, distance }), Reason::Covered),
            None => near = true,
        }
        s = previous[s];
    }
    (None, if near { Reason::Near } else { Reason::None })
}

/// A control pointer at a non-matching position: a distance from the batch's pointer pool
/// (same distribution), else uniform in range, chosen by a keyed hash.
fn decoy(
    sequence: &Sequence<'_>,
    (index, distance): (usize, usize),
    pool: &[usize],
    (seed, key): (u64, u64),
) -> (Option<Pointer>, Reason) {
    let t = sequence.history + index;
    let low = sequence.low(t);
    let Some(gram) = sequence.gram(t, low) else { return (None, Reason::DecoyFailed) };
    let shift = usize::from(sequence.pointing.shift);
    let farthest = (sequence.pointing.reach as usize).min(t.saturating_sub(low + shift));
    if farthest < FAR_FROM {
        return (None, Reason::DecoyFailed);
    }
    for attempt in 0..2 * DECOY_TRIES {
        let draw = super::super::tuning::hash(seed, &[key, 0x4445_434f, attempt]);
        let candidate = if attempt < DECOY_TRIES {
            pool[(draw % pool.len() as u64) as usize]
        } else {
            FAR_FROM + (draw % (farthest - FAR_FROM + 1) as u64) as usize
        };
        if candidate == distance || candidate > farthest {
            continue;
        }
        let s = t - candidate - shift;
        if sequence.gram(s, low) == Some(gram) {
            continue;
        }
        if let Some(source) = sequence.source(t - candidate) {
            return (Some(Pointer { source, distance: candidate }), Reason::Covered);
        }
    }
    (None, Reason::DecoyFailed)
}

/// Telemetry: how often the byte after each pointer's matched n-gram equals the target byte
/// (for the decoy arm: how often a non-matching pointer is right by chance).
pub(in crate::causal) fn observe_next_bytes(
    pointing: Pointing,
    history: Option<&VecDeque<u8>>,
    (own, targets): (&[u8], &[u8]),
    found: &[(Option<Pointer>, Reason)],
) {
    let cached = history.map_or(0, |h| h.len());
    let stream: Vec<u8> = history.into_iter().flatten().chain(own).copied().collect();
    let (mut hits, mut total) = (0u64, 0u64);
    for (index, (pointer, _)) in found.iter().enumerate() {
        let Some(pointer) = pointer else { continue };
        // The matched gram ends at s = t - distance - shift; its next byte is the stream's at s + 1.
        let Some(at) = (cached + index + 1).checked_sub(pointer.distance + usize::from(pointing.shift)) else { continue };
        if let (Some(byte), Some(target)) = (stream.get(at), targets.get(index)) {
            total += 1;
            hits += u64::from(byte == target);
        }
    }
    super::telemetry::observe_next_bytes(pointing.decoy, hits, total);
}

/// One batch's pointers as the deep-row batch keeps them.
pub(in crate::causal) struct Pointers {
    /// Per position its pointer (if any) and the reason.
    pub found: Vec<(Option<Pointer>, Reason)>,
    /// Per position its own byte (its window's last), pushed into the cache history.
    pub own: Vec<u8>,
    /// Per position its fixed rows (before the pointer row).
    pub fixed: Vec<usize>,
    pub add: bool,
    /// The pointed row is held at gate 1.
    pub open: bool,
}
