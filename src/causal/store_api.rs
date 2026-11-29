use super::geometry::Topology;
use super::tile::Tile;
use anyhow::Result;

/// Keep decoded tile ownership inside each storage operation.
pub(super) trait TileStore {
    /// The run's mesh: one tile per id.
    fn topology(&self) -> &'static Topology;
    fn versions(&self) -> Result<Vec<u64>>;
    fn optimizer_steps(&self) -> Result<Vec<u64>>;
    // The callback permits eviction after a visit; each implementation chooses residency.
    fn read<T>(&mut self, id: usize, visit: impl FnOnce(&Tile) -> Result<T>) -> Result<T>;
    fn update<T>(&mut self, id: usize, visit: impl FnOnce(&mut Tile) -> Result<T>) -> Result<T>;
}
