//! Which earlier positions a deep row reads: the R newest (near), or the R nearest log-span
//! rows 33 or more bytes back (far); see AGENTS.md §Far deep rows.

use super::super::connected_config::Options;
use super::super::connected_landmark::log_spans;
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

/// `reach` of a run's options (0 without deep rows).
pub(in crate::causal) fn reach_of(options: &Options) -> usize {
    reach(options.deep_far, options.deep_rows as usize)
}
