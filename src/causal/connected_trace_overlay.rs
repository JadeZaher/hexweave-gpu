//! Copy-on-read trace overlay of an evaluation or completion replay: written after scoring,
//! dropped with the replay, never committed. See CONNECTED.md §Trace memory.

use super::super::connected_anchor::Frame;
use super::super::connected_config::Options;
use super::super::connected_store::Store;
use super::super::geometry::TILES;
use super::super::store_api::TileStore;
use super::{Read, Traces};
use anyhow::{ensure, Result};

/// Every tile's traces as copied from the store when the replay began.
#[derive(Clone)]
pub(in crate::causal) struct Overlay {
    tiles: Vec<Traces>,
    /// `anchor_batch` (the half-life unit) and whether credit traces are written.
    wave: u32,
    credit: bool,
}

impl Overlay {
    /// Copies all tiles' traces (zero traces where a tile has none yet); the store is only read.
    pub fn copy(store: &mut Store, options: &Options) -> Result<Self> {
        let width = store.geometry.width;
        let tiles = (0..TILES)
            .map(|id| {
                store.read(id, |tile| {
                    Ok(tile
                        .traces
                        .as_deref()
                        .cloned()
                        .unwrap_or_else(|| Traces::new(width)))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            tiles,
            wave: options.anchor_batch,
            credit: options.trace_credit,
        })
    }

    /// The overlay read of `tile` at `input`.
    pub fn read(&self, tile: usize, input: &[f32]) -> Result<Read> {
        self.tiles[tile].read(input)
    }

    /// One scored position's writes in visit order: content from each frame's output, credit
    /// from its post-score correction.
    pub fn write(&mut self, frames: &[Frame], corrections: &[Vec<f32>]) -> Result<()> {
        ensure!(
            frames.len() == corrections.len(),
            "trace overlay correction count"
        );
        for (frame, correction) in frames.iter().zip(corrections) {
            let correction = self.credit.then_some(&correction[..]);
            let traces = &mut self.tiles[frame.tile];
            traces.write(&frame.input, &frame.output, correction, self.wave)?;
        }
        Ok(())
    }

    /// Test view of one tile's overlay traces.
    #[cfg(test)]
    pub fn traces(&self, tile: usize) -> &Traces {
        &self.tiles[tile]
    }
}
