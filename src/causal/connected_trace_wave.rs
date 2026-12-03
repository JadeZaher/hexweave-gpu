//! Trace memory inside a tile-order wave: pass-2 reads and pass-4 gate step and writes; see
//! CONNECTED.md §Trace memory.

use super::super::connected_anchor::Trace;
use super::super::connected_config::Options;
use super::super::norm;
use super::super::tile::Tile;
use super::{observe_tile, Read, Traces, COUNT};
use anyhow::Result;

/// The read of `tile`'s traces at `input`; a tile without traces reads zero.
pub(in crate::causal) fn read_tile(tile: &Tile, input: &[f32]) -> Result<Read> {
    match &tile.traces {
        Some(traces) => traces.read(input),
        None => {
            let width = tile.geometry.width;
            norm::vector(input, width)?;
            Ok(Read {
                history: vec![0.0; width],
                parts: vec![vec![0.0; width]; COUNT],
                norm: 0.0,
            })
        }
    }
}

/// One tile's pass-4 trace work: the wave's mean gate gradient and, per position in cursor
/// order, the visit's input, output and post-score correction.
pub(in crate::causal) struct Writes<'a> {
    gradient: [f64; COUNT],
    /// `anchor_batch` (the half-life unit) and whether credit traces are written.
    wave: u32,
    credit: bool,
    rows: Vec<(&'a [f32], &'a [f32], &'a [f32])>,
}

impl<'a> Writes<'a> {
    /// Rows of path `depth` from every position; `corrections` are each position's adjoint
    /// records so far, whose last is this tile's.
    pub fn of(
        gates: &[f64; COUNT],
        depth: usize,
        traces: &'a [Trace],
        corrections: impl Iterator<Item = &'a Vec<Vec<f32>>>,
        options: &Options,
    ) -> Self {
        let count = traces.len().max(1) as f64;
        let rows = traces
            .iter()
            .zip(corrections)
            .filter_map(|(trace, corrections)| {
                let frame = &trace.frames[depth];
                let correction = corrections.last()?;
                Some((&frame.input[..], &frame.output[..], &correction[..]))
            });
        Self {
            gradient: gates.map(|sum| sum / count),
            wave: options.anchor_batch,
            credit: options.trace_credit,
            rows: rows.collect(),
        }
    }
}

/// After the tile's step and inside its lease: one gate step at `rate`, then every write in
/// cursor order (traces start at zero on a tile's first trace step).
pub(in crate::causal) fn train(
    tile: &mut Tile,
    writes: &Writes<'_>,
    rate: f64,
    betas: crate::causal::connected_adam::Betas,
) -> Result<()> {
    let (id, width) = (tile.id, tile.geometry.width);
    let traces = tile
        .traces
        .get_or_insert_with(|| Box::new(Traces::new(width)));
    traces.step_gates(&writes.gradient, rate, betas);
    for (input, output, correction) in &writes.rows {
        let correction = writes.credit.then_some(*correction);
        traces.write(input, output, correction, writes.wave)?;
    }
    observe_tile(id, traces);
    Ok(())
}
