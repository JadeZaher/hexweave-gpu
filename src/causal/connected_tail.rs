//! Multi-query tail: K consecutive anchors share one byte-row build under frozen shared weights;
//! see CONNECTED.md §Tail queries.

use super::connected_config::Options;
use super::connected_landmark::{curriculum, slice_with};
use super::connected_prefix_conv::{columns, offsets_for_len, pool, raw_row, weights};
use super::connected_state::State;
use super::execution::TrainingSource;
use super::shared::Prefix;
use anyhow::{ensure, Result};

/// Largest admitted `connected.tail_queries`.
pub(super) const MAX_TAIL_QUERIES: u32 = 16;

/// Admission: 1..=16; above 1 the wave is a multiple of K (so every run boundary is a group
/// boundary), and contextual rows, either replay and shared sections are refused.
pub(super) fn validate(options: &Options) -> Result<()> {
    let tail = options.tail_queries;
    ensure!(
        (1..=MAX_TAIL_QUERIES).contains(&tail),
        "connected tail_queries must be in 1..={MAX_TAIL_QUERIES}"
    );
    if tail == 1 {
        return Ok(());
    }
    ensure!(
        options.anchor_batch.is_multiple_of(tail) && options.anchor_batch > 1,
        "connected tail_queries above 1 requires anchor_batch to be a multiple of it"
    );
    ensure!(
        !options.context_rows
            && options.replay.is_none()
            && options.restart.is_none_or(|restart| restart.replay == 0)
            && options.shared.is_none(),
        "connected tail_queries above 1 refuses context_rows, connected.replay, \
         restart.replay and connected.shared"
    );
    Ok(())
}

/// The prefixes of the `k` anchors from the cursor, each equal to a fresh build at its position
/// under the current shared weights; None when their windows are not suffixes of one byte run
/// (epoch wrap), so those positions run alone.
pub(super) fn prefixes<S: TrainingSource>(
    state: &State,
    source: &S,
    k: usize,
) -> Result<Option<Vec<Prefix>>> {
    // One curriculum draw per group, keyed by its first anchor.
    prefixes_at(state, source, state.cursor.clone(), k, curriculum(state))
}

/// `prefixes` from `cursor` under curriculum `fraction`, shared weights as they stand now.
pub(super) fn prefixes_at<S: TrainingSource>(
    state: &State,
    source: &S,
    mut cursor: super::cursor::Cursor,
    k: usize,
    fraction: Option<f64>,
) -> Result<Option<Vec<Prefix>>> {
    let mut run: Vec<u8> = Vec::new();
    let mut windows = Vec::with_capacity(k);
    for query in 0..k {
        let full = source.pending_prefix(&cursor)?;
        if query == 0 {
            run.clone_from(&full);
        } else if !run.ends_with(&full) {
            return Ok(None);
        }
        let (bytes, _) = slice_with(fraction, full);
        // Window `query` is run[start..end] with end = run.len() at this point.
        windows.push((run.len() - bytes.len(), bytes));
        if query + 1 < k {
            run.push(source.anchor_target(&cursor)?.byte);
            source.advance_anchor(&mut cursor)?;
        }
    }
    let conv = weights(&state.prefix_conv);
    let (Some(conv), true) = (conv, state.options.rope) else {
        // No conv or absolute positions: a row depends on its window start, so build each alone.
        let built = windows.iter().map(|(_, bytes)| state.shared.prefix_with_conv(bytes, conv));
        return built.collect::<Result<_>>().map(Some);
    };
    shared_build(state, &run, &windows, conv).map(Some)
}

/// Raw rows built once over `run`; each query re-pools its own spans. A row with fewer in-window
/// lags than in `run` (the first `max lag` rows of a window starting after byte 0) is rebuilt.
fn shared_build(
    state: &State,
    run: &[u8],
    windows: &[(usize, Vec<u8>)],
    conv: &[f32],
) -> Result<Vec<Prefix>> {
    let shared = &state.shared;
    let lags = offsets_for_len(conv.len(), shared.geometry.width)?;
    super::norm::vector(conv, lags.len() * shared.geometry.width)?;
    let reach = lags.iter().copied().max().unwrap_or(0);
    let first = windows.iter().map(|(start, _)| *start).min().unwrap_or(0);
    let columns = columns(shared, run)?;
    let rows = (first..run.len())
        .map(|position| raw_row(&columns, position, conv, lags))
        .collect::<Result<Vec<_>>>()?;
    let mut prefixes = Vec::with_capacity(windows.len());
    for (start, bytes) in windows {
        let start = *start;
        let own = &columns[start..start + bytes.len()];
        let rebuilt = if start == 0 { 0 } else { reach.min(bytes.len()) };
        let head = (0..rebuilt)
            .map(|position| raw_row(own, position, conv, lags))
            .collect::<Result<Vec<_>>>()?;
        let row = |index: usize| match head.get(index) {
            Some(row) => row.as_slice(),
            None => rows[start + index - first].as_slice(),
        };
        prefixes.push(pool(shared, bytes, row, conv)?);
    }
    Ok(prefixes)
}

#[cfg(test)]
#[path = "connected_tail_contracts.rs"]
mod contracts;
