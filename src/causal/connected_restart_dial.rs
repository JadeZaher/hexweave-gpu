//! `connected.restart.plasticity`: one value per tile, a plain JSON array of the run's tile count;
//! see CONNECTED.md §Tile count.

use super::super::geometry::{tiles_of, Topology, MAX_RADIUS};
use anyhow::{ensure, Result};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Most tiles any admitted radius has (37).
const CAPACITY: usize = tiles_of(MAX_RADIUS);

/// Per-tile plasticity values, inline so the options holding them stay `Copy`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::causal) struct Plasticity {
    length: usize,
    values: [f64; CAPACITY],
}

impl Plasticity {
    /// Values from a slice of at most 37 entries.
    pub fn from_slice(values: &[f64]) -> Result<Self> {
        ensure!(
            values.len() <= CAPACITY,
            "connected restart plasticity has {} entries; at most {CAPACITY} tiles exist",
            values.len()
        );
        let mut inline = [0.0; CAPACITY];
        inline[..values.len()].copy_from_slice(values);
        Ok(Self {
            length: values.len(),
            values: inline,
        })
    }

    pub fn as_slice(&self) -> &[f64] {
        &self.values[..self.length]
    }

    pub fn iter(&self) -> std::slice::Iter<'_, f64> {
        self.as_slice().iter()
    }

    /// Refuses a dial whose length is not the run's tile count.
    pub fn check(&self, topology: &Topology) -> Result<()> {
        ensure!(
            self.length == topology.tiles(),
            "connected restart plasticity has {} entries but the run has {} tiles (geometry.radius {}); give one per tile",
            self.length,
            topology.tiles(),
            topology.radius()
        );
        Ok(())
    }
}

impl std::ops::Index<usize> for Plasticity {
    type Output = f64;

    fn index(&self, tile: usize) -> &f64 {
        &self.as_slice()[tile]
    }
}

impl Serialize for Plasticity {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.as_slice())
    }
}

impl<'de> Deserialize<'de> for Plasticity {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let values = Vec::<f64>::deserialize(deserializer)?;
        Self::from_slice(&values).map_err(serde::de::Error::custom)
    }
}
