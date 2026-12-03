//! Which earlier positions a deep row reads: the R newest (near), or the R nearest log-span
//! rows 33 or more bytes back (far); see AGENTS.md §Far deep rows.

use super::super::connected_config::Options;
use super::super::connected_landmark::log_spans;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// First rope distance a far row may take; positions 1..=32 are single-byte window rows.
pub(in crate::causal) const FAR_FROM: usize = 33;

/// Largest admitted far `deep_rows`: its reach is 471 positions (4.1 MiB per cache at width 128).
pub(in crate::causal) const MAX_FAR_ROWS: u32 = 48;

/// The rope table's size: no row reaches this far.
const DISTANCE_LIMIT: usize = 4096;

/// Span-end distances of the log-span rows at `FAR_FROM` or beyond, nearest first (read off
/// `log_spans` itself, so the rows and the spans can not drift apart).
fn far_table() -> &'static [usize] {
    static TABLE: OnceLock<Vec<usize>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let spans = log_spans(DISTANCE_LIMIT);
        let mut distances: Vec<usize> = spans
            .iter()
            .map(|&(_, end)| DISTANCE_LIMIT - end)
            .filter(|distance| *distance >= FAR_FROM)
            .collect();
        distances.sort_unstable();
        distances
    })
}

/// Where a far deep row's vector comes from at its source position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(in crate::causal) enum DeepSource {
    /// The output of the tile before the reader on the path (one vector per path depth).
    #[default]
    Previous,
    /// The final routed state of the position, what the readout sees (one vector per position).
    Final,
    /// Diagnostic, not a model feature: a fixed code of the text (`connected_deep_oracle.rs`).
    Oracle,
    /// The final state plus a learned embedding of the byte that followed it (q's target).
    FinalNext,
}

impl DeepSource {
    /// Serialization skip: `previous` keeps every earlier options identity.
    pub fn is_default(&self) -> bool {
        *self == Self::Previous
    }

    /// Whether the cache holds one vector per position (a final state or an oracle code).
    pub fn is_final(self) -> bool {
        matches!(self, Self::Final | Self::Oracle | Self::FinalNext)
    }

    /// Whether each row also adds a learned embedding of its source's target byte.
    pub fn is_next(self) -> bool {
        self == Self::FinalNext
    }

    pub fn is_oracle(self) -> bool {
        self == Self::Oracle
    }
}

/// Far rows available in a 4095-byte window (log spans 33 or more bytes back): the final-source cap.
pub(in crate::causal) fn window_far_rows() -> usize {
    far_table().len()
}

/// Largest batch a final-source cache serves: offsets start at `FAR_FROM`, so a position of a
/// batch of at most this many has every far source in an earlier batch (its final state exists).
pub(in crate::causal) const FINAL_MAX_BATCH: usize = FAR_FROM + 1;

/// How many positions back deep row `row` (newest first) reads, which is also its rope distance.
pub(in crate::causal) fn offset(far: bool, row: usize) -> usize {
    if far {
        far_table()[row]
    } else {
        row + 1
    }
}

/// Positions a cache of `rows` deep rows must retain: the farthest row's offset.
pub(in crate::causal) fn reach(far: bool, rows: usize) -> usize {
    rows.checked_sub(1).map_or(0, |last| offset(far, last))
}

/// `reach` of a run's options (0 without deep rows), widened to the pointer reach.
pub(in crate::causal) fn reach_of(options: &Options) -> usize {
    let pointers = super::super::connected_farsignal::pointer_reach(options);
    reach(options.deep_far, options.deep_rows as usize).max(pointers)
}
