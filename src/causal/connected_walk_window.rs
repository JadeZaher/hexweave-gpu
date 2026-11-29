//! Block window of walk-route decision inputs: per depth, the summed router inputs of the
//! current block of `anchor_batch` stream positions and the previous block's means, which
//! decide the next block's route; see CONNECTED.md §Walk routes.

use super::super::geometry::{Geometry, START_TILE};
use super::route::Mean;
use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Route slots of the centre tile, the most any tile has; heads are stored padded to it.
fn slots(geometry: Geometry) -> Result<usize> {
    geometry.routes(START_TILE)
}

/// Per-depth router inputs (output | heads padded | latent | history), summed in f64.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::causal) struct Window {
    /// Block (stream position div `anchor_batch`) the sums belong to; None before any.
    pub block: Option<u64>,
    /// Current block: per depth, summed rows (empty when unobserved) and position counts.
    pub sums: Vec<Vec<f64>>,
    pub counts: Vec<u64>,
    /// Previous observed block: per depth, mean rows (empty: none observed, read as zeros).
    pub previous: Vec<Vec<f32>>,
    /// The current block's decided route (tiles, actions); evaluation reuses it in the block.
    #[serde(skip)]
    pub route: Option<(Vec<usize>, Vec<Option<usize>>)>,
}

impl Window {
    /// Enters `block`: a new block rolls the current sums into `previous` and forgets the route.
    pub fn begin(&mut self, block: u64) {
        if self.block == Some(block) {
            return;
        }
        if self.block.is_some() {
            self.previous = self
                .sums
                .iter()
                .zip(&self.counts)
                .map(|(sum, &count)| {
                    sum.iter()
                        .map(|s| (s / count.max(1) as f64) as f32)
                        .collect()
                })
                .collect();
        }
        self.sums.clear();
        self.counts.clear();
        self.route = None;
        self.block = Some(block);
    }

    /// Adds one position's router inputs at `depth`.
    pub fn observe(&mut self, geometry: Geometry, depth: usize, parts: [&[f32]; 4]) -> Result<()> {
        let (d, r) = (geometry.width, slots(geometry)?);
        let width = 5 * d + r;
        if self.sums.len() <= depth {
            self.sums.resize(depth + 1, Vec::new());
            self.counts.resize(depth + 1, 0);
        }
        let sum = &mut self.sums[depth];
        sum.resize(width, 0.0);
        let [output, heads, latent, history] = parts;
        let offsets = [
            (0, output),
            (d, heads),
            (3 * d + r, latent),
            (4 * d + r, history),
        ];
        for (offset, values) in offsets {
            for (s, v) in sum[offset..].iter_mut().zip(values) {
                *s += f64::from(*v);
            }
        }
        self.counts[depth] += 1;
        Ok(())
    }

    /// The previous block's mean inputs at `depth` for a tile with `routes` slots (zeros when
    /// that depth was not reached).
    pub fn mean(&self, geometry: Geometry, depth: usize, routes: usize) -> Result<Mean> {
        let (d, r) = (geometry.width, slots(geometry)?);
        let zeros = vec![0.0; 5 * d + r];
        let row = self
            .previous
            .get(depth)
            .filter(|row| !row.is_empty())
            .unwrap_or(&zeros);
        Ok(Mean {
            output: row[..d].to_vec(),
            heads: row[d..3 * d + routes].to_vec(),
            latent: row[3 * d + r..4 * d + r].to_vec(),
            history: row[4 * d + r..5 * d + r].to_vec(),
        })
    }

    /// Shape and finiteness check against `geometry`.
    pub fn validate(&self, geometry: Geometry) -> Result<()> {
        let width = 5 * geometry.width + slots(geometry)?;
        anyhow::ensure!(
            self.sums.len() == self.counts.len()
                && self.sums.iter().all(|s| s.is_empty() || s.len() == width)
                && self
                    .previous
                    .iter()
                    .all(|p| p.is_empty() || p.len() == width)
                && self.sums.iter().flatten().all(|v| v.is_finite())
                && self.previous.iter().flatten().all(|v| v.is_finite()),
            "invalid connected walk window"
        );
        Ok(())
    }
}
