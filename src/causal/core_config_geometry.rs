//! The run config's `geometry` block (shape plus optional radius) and the tile-count dial;
//! see CONNECTED.md §Geometry settings and §Tile count.

use super::super::geometry::{tiles_of, Geometry, Topology, MAX_RADIUS};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

/// `geometry` in a run config: the tile shape and, optionally, the hex radius.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::causal) struct GeometryBlock {
    pub width: usize,
    pub ffn: usize,
    pub heads: usize,
    pub context: usize,
    /// Hex radius 1..=3 (7, 19 or 37 tiles); absent means `tiles`, else 7 tiles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<usize>,
}

impl GeometryBlock {
    /// The tile shape alone.
    pub fn shape(self) -> Geometry {
        let Self {
            width,
            ffn,
            heads,
            context,
            ..
        } = self;
        Geometry {
            width,
            ffn,
            heads,
            context,
        }
    }
}

impl From<Geometry> for GeometryBlock {
    fn from(geometry: Geometry) -> Self {
        let Geometry {
            width,
            ffn,
            heads,
            context,
        } = geometry;
        Self {
            width,
            ffn,
            heads,
            context,
            radius: None,
        }
    }
}

/// Serialization skips a block that says nothing beyond the default (candidate shape, no radius).
pub(super) fn is_default_block(value: &Option<GeometryBlock>) -> bool {
    value.is_none_or(|block| block.radius.is_none() && block.shape() == Geometry::candidate())
}

/// The run's topology from `geometry.radius` and the `tiles` alias; neither means 7 tiles.
pub(super) fn topology(radius: Option<usize>, tiles: Option<usize>) -> Result<&'static Topology> {
    let admitted = format!("1..={MAX_RADIUS}");
    if let Some(radius) = radius {
        ensure!(
            (1..=MAX_RADIUS).contains(&radius),
            "geometry.radius must be in {admitted} (7, 19 or 37 tiles), got {radius}"
        );
    }
    match (radius, tiles) {
        (Some(radius), Some(tiles)) => {
            ensure!(
                tiles_of(radius) == tiles,
                "geometry.radius {radius} means {} tiles but tiles is {tiles}; drop one or make them agree",
                tiles_of(radius)
            );
            Topology::of(radius)
        }
        (Some(radius), None) => Topology::of(radius),
        (None, Some(tiles)) => {
            let radius = (1..=MAX_RADIUS).find(|&radius| tiles_of(radius) == tiles);
            let radius = radius.ok_or_else(|| {
                anyhow::anyhow!(
                    "tiles must be 7, 19 or 37 (geometry.radius {admitted}), got {tiles}"
                )
            })?;
            Topology::of(radius)
        }
        (None, None) => Topology::of(1),
    }
}
