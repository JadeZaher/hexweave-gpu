//! Test-suite defaults: the `Topology::built()` mesh (19 tiles under `tiles19`, else 7), so tests
//! written against one count keep their meaning; runs never see these (CONNECTED.md §Tile count).

/// The test suite's tile count.
pub(in crate::causal) const TILES: usize = if cfg!(feature = "tiles19") { 19 } else { 7 };
/// The test suite's centre tile.
pub(in crate::causal) const START_TILE: usize = TILES / 2;

/// The test suite's mesh.
pub(in crate::causal) fn mesh() -> &'static crate::topology::Mesh {
    super::Topology::built().mesh()
}

/// `rot^k(tile)` on the test suite's mesh.
pub(in crate::causal) fn turn(tile: usize, k: usize) -> usize {
    super::Topology::built().turn(tile, k)
}

/// `rot^-k(tile)` on the test suite's mesh.
pub(in crate::causal) fn unturn(tile: usize, k: usize) -> usize {
    super::Topology::built().unturn(tile, k)
}
