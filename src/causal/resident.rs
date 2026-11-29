//! All-tiles-resident store for the core path; checkpoints persist it whole. See AGENTS.md §core.

use super::geometry::{Geometry, Topology};
use super::store_api::TileStore;
use super::tile::Tile;
use anyhow::{ensure, Result};

pub(super) struct ResidentStore {
    // Sparse route visits select computation; this Vec still owns every packed tile.
    pub tiles: Vec<Tile>,
}

impl ResidentStore {
    /// Fresh seeded tiles, identical to every other store's initialization.
    pub fn new(geometry: Geometry, topology: &'static Topology, seed: u64) -> Result<Self> {
        let tiles = (0..topology.tiles())
            .map(|id| Tile::new(geometry, topology, id, seed))
            .collect::<Result<_>>()?;
        Ok(Self { tiles })
    }

    /// Adopt restored tiles, checking order and geometry.
    pub fn from_tiles(tiles: Vec<Tile>, geometry: Geometry) -> Result<Self> {
        ensure!(
            !tiles.is_empty()
                && tiles.len() == tiles[0].topology.tiles()
                && tiles.iter().enumerate().all(|(id, tile)| {
                    tile.id == id && tile.geometry == geometry && tile.topology == tiles[0].topology
                }),
            "resident tile set mismatch"
        );
        Ok(Self { tiles })
    }
}

impl TileStore for ResidentStore {
    fn topology(&self) -> &'static Topology {
        self.tiles[0].topology
    }

    fn versions(&self) -> Result<Vec<u64>> {
        Ok(self.tiles.iter().map(|tile| tile.version).collect())
    }

    fn optimizer_steps(&self) -> Result<Vec<u64>> {
        Ok(super::core_schedule::tile_steps(self.tiles.len()))
    }

    fn read<T>(&mut self, id: usize, visit: impl FnOnce(&Tile) -> Result<T>) -> Result<T> {
        visit(&self.tiles[id])
    }

    fn update<T>(&mut self, id: usize, visit: impl FnOnce(&mut Tile) -> Result<T>) -> Result<T> {
        // Publication happens at checkpoints; returning from this callback does not evict.
        visit(&mut self.tiles[id])
    }
}
