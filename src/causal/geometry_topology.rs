//! Run-owned tile topology (mesh, sweep path, start tile, turn tables), interned per radius;
//! see CONNECTED.md §Tile count.

use super::turn::{check, rotation, wedges, WEDGES};
use crate::causal::connected_sweep::{self, Step};
use crate::topology::Mesh;
use anyhow::{ensure, Result};
use std::sync::OnceLock;

/// Largest hex radius a run may choose: 3 (37 tiles).
pub(in crate::causal) const MAX_RADIUS: usize = 3;

/// One radius's mesh and every table derived from it, built and checked once.
#[derive(Debug)]
pub(in crate::causal) struct Topology {
    radius: usize,
    mesh: Mesh,
    path: Vec<Step>,
    rotation: Vec<usize>,
    wedges: Vec<Option<usize>>,
}

/// Tiles in a radius-`radius` hex.
pub(in crate::causal) const fn tiles_of(radius: usize) -> usize {
    3 * radius * (radius + 1) + 1
}

impl Topology {
    /// The interned topology of `radius` (1..=MAX_RADIUS).
    pub fn of(radius: usize) -> Result<&'static Self> {
        ensure!(
            (1..=MAX_RADIUS).contains(&radius),
            "geometry radius must be in 1..={MAX_RADIUS} (7, 19 or 37 tiles), got {radius}"
        );
        static BUILT: [OnceLock<Topology>; MAX_RADIUS] = [const { OnceLock::new() }; MAX_RADIUS];
        let slot = &BUILT[radius - 1];
        if let Some(built) = slot.get() {
            return Ok(built);
        }
        let built = Self::build(radius)?;
        Ok(slot.get_or_init(|| built))
    }

    /// The topology with `count` tiles (7, 19 or 37).
    pub fn with_tiles(count: usize) -> Result<&'static Self> {
        let radius = (1..=MAX_RADIUS).find(|&radius| tiles_of(radius) == count);
        let radius = radius.ok_or_else(|| {
            anyhow::anyhow!("{count} tiles is not an admitted hex (7, 19 or 37 tiles)")
        })?;
        Self::of(radius)
    }

    /// Test-suite default: radius 2 under the `tiles19` feature, else 1 (never used by runs).
    #[cfg(test)]
    pub fn built() -> &'static Self {
        Self::of(if cfg!(feature = "tiles19") { 2 } else { 1 }).expect("radius 1 and 2 build")
    }

    fn build(radius: usize) -> Result<Self> {
        let mesh = Mesh::new(radius)?;
        let path = connected_sweep::build(&mesh, mesh.len() / 2)?;
        let rotation = rotation(&mesh)?;
        check(&mesh, &rotation)?;
        let wedges = wedges(&mesh);
        Ok(Self {
            radius,
            mesh,
            path,
            rotation,
            wedges,
        })
    }

    pub fn radius(&self) -> usize {
        self.radius
    }

    pub fn tiles(&self) -> usize {
        self.mesh.len()
    }

    /// The centre tile `(q, r) = (0, 0)`: the middle id of the point-symmetric q-then-r order.
    pub fn start(&self) -> usize {
        self.mesh.len() / 2
    }

    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// The sweep path: every tile once, centre first, by adjacent actions.
    pub fn path(&self) -> &[Step] {
        &self.path
    }

    /// Legal route actions of tile `id`: one per mesh neighbour plus halt.
    pub fn routes(&self, id: usize) -> Result<usize> {
        ensure!(id < self.tiles(), "invalid causal tile ID");
        Ok(self.mesh.neighbors(id)?.len() + 1)
    }

    /// `rot^k(tile)`, k taken mod 6.
    pub fn turn(&self, tile: usize, k: usize) -> usize {
        (0..k % WEDGES).fold(tile, |t, _| self.rotation[t])
    }

    /// `rot^-k(tile)`.
    pub fn unturn(&self, tile: usize, k: usize) -> usize {
        self.turn(tile, WEDGES - k % WEDGES)
    }

    /// The wedge of a tile; None for the centre.
    pub fn wedge(&self, tile: usize) -> Option<usize> {
        self.wedges[tile]
    }

    /// Checks a per-tile collection has this topology's length; `what` names it.
    pub fn check_len(&self, length: usize, what: &str) -> Result<()> {
        ensure!(
            length == self.tiles(),
            "{what} has {length} tiles but the run has {} (radius {})",
            self.tiles(),
            self.radius
        );
        Ok(())
    }
}

impl PartialEq for Topology {
    fn eq(&self, other: &Self) -> bool {
        self.radius == other.radius
    }
}
