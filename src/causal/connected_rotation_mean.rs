//! Mean tile for the W0 weight-mixture probe: FP32 weight views averaged into derived copies.

use crate::causal::connected_precision::Weights;
use crate::causal::connected_store::Store;
use crate::causal::store_api::TileStore;
use crate::causal::tile::Tile;
use crate::causal::tile_gradients::{P, ROUTER};
use anyhow::{ensure, Context, Result};

/// The two pair tiles and the mean tile at each tile's own identity (id, traces).
pub(in crate::causal) struct Tiles {
    pub a: Tile,
    pub b: Tile,
    pub mean_a: Tile,
    pub mean_b: Tile,
}

#[derive(Clone, Copy)]
pub(in crate::causal) enum Slot {
    A,
    B,
    MeanA,
    MeanB,
}

/// Element-wise mean of every learned matrix the forward reads from the FP32 weight views
/// (Q K V O G A DOWN CURVE U, and the gain/shift/curve rows `[0, 2d)` of P); the route rows of
/// P and the ROUTER matrix (unused on the sweep path, shapes differ by tile) stay `a`'s own.
fn mean_weights(a: &Tile, b: &Tile) -> Result<Weights> {
    let (wa, wb) = (a.weights.as_ref(), b.weights.as_ref());
    let (wa, wb) = (
        wa.context("mixes need FP32 weight views")?,
        wb.context("mixes need FP32 weight views")?,
    );
    ensure!(
        wa.mode == wb.mode && wa.matrices.len() == wb.matrices.len(),
        "mixed weight views differ"
    );
    let shared_head = 2 * a.geometry.width * a.geometry.width;
    let matrices = wa
        .matrices
        .iter()
        .zip(&wb.matrices)
        .enumerate()
        .map(|(index, (x, y))| {
            let count = match index {
                ROUTER => 0,
                P => shared_head,
                _ => x.len(),
            };
            ensure!(
                x.len() >= count
                    && y.len() >= count
                    && (index == P || index == ROUTER || x.len() == y.len()),
                "mixed matrix shapes differ"
            );
            let mut mixed = x.clone();
            mixed[..count]
                .iter_mut()
                .zip(&y[..count])
                .for_each(|(m, v)| *m = (*m + v) * 0.5);
            Ok(mixed)
        });
    Ok(Weights {
        version: a.version,
        mode: wa.mode,
        matrices: matrices.collect::<Result<_>>()?,
        packed: None,
    })
}

/// `tile` carrying the mean of its weights and `other`'s (its own route rows), identity kept.
fn with_mean(tile: &Tile, other: &Tile) -> Result<Tile> {
    let mut out = tile.clone();
    out.weights = Some(mean_weights(tile, other)?);
    Ok(out)
}

impl Tiles {
    /// Decodes the two tiles one at a time through the store's own residency, keeps copies.
    pub fn load(store: &mut Store, first: usize, second: usize) -> Result<Self> {
        let a = store.read(first, |tile| Ok(tile.clone()))?;
        let b = store.read(second, |tile| Ok(tile.clone()))?;
        Self::mixed(a, b)
    }

    pub fn mixed(a: Tile, b: Tile) -> Result<Self> {
        Ok(Self {
            mean_a: with_mean(&a, &b)?,
            mean_b: with_mean(&b, &a)?,
            a,
            b,
        })
    }

    pub fn get(&self, slot: Slot) -> &Tile {
        match slot {
            Slot::A => &self.a,
            Slot::B => &self.b,
            Slot::MeanA => &self.mean_a,
            Slot::MeanB => &self.mean_b,
        }
    }
}
