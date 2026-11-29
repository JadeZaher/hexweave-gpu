//! Connected options checked against the run's tile count; see CONNECTED.md §Tile count.

use super::super::geometry::Topology;
use super::Options;
use anyhow::{ensure, Result};

impl Options {
    /// Per-tile bounds of these options at `topology`'s tile count, naming the dial refused.
    pub fn validate_tiles(&self, topology: &Topology) -> Result<()> {
        let (tiles, radius) = (topology.tiles(), topology.radius());
        ensure!(
            (self.workers..=tiles).contains(&self.resident()),
            "connected resident_tiles must be in workers..={tiles} (the tile count at geometry.radius {radius}), got {}",
            self.resident()
        );
        if let Some(dial) = self.restart.and_then(|restart| restart.plasticity) {
            dial.check(topology)?;
        }
        super::super::connected_walk::validate_tiles(self, tiles)
    }
}
