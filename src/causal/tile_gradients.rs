use super::geometry::{Geometry, Topology, MATRIX_COUNT};
use super::norm;
use anyhow::{ensure, Result};

pub(super) const Q: usize = 0;
pub(super) const K: usize = 1;
pub(super) const V: usize = 2;
pub(super) const O: usize = 3;
pub(super) const G: usize = 4;
pub(super) const A: usize = 5;
pub(super) const DOWN: usize = 6;
pub(super) const CURVE: usize = 7;
pub(super) const ROUTER: usize = 8;
pub(super) const U: usize = 9;
pub(super) const P: usize = 10;

pub(super) struct TileGradients {
    pub values: [Vec<f32>; MATRIX_COUNT],
    /// Bytes counted live at creation, released on drop even if a caller empties `values`.
    counted: usize,
}

impl TileGradients {
    pub fn zeros(geometry: Geometry, topology: &Topology, id: usize) -> Result<Self> {
        geometry.validate()?;
        let shapes = geometry.shapes(topology, id)?;
        let values = std::array::from_fn(|i| vec![0.0; shapes[i].0 * shapes[i].1]);
        let counted = values.iter().map(Vec::len).sum::<usize>() * std::mem::size_of::<f32>();
        super::live_bytes::grow(counted);
        Ok(Self { values, counted })
    }

    pub fn validate(&self, geometry: Geometry, topology: &Topology, id: usize) -> Result<()> {
        for (values, (r, c)) in self.values.iter().zip(geometry.shapes(topology, id)?) {
            norm::vector(values, r * c)?;
        }
        Ok(())
    }
}

impl Drop for TileGradients {
    fn drop(&mut self) {
        super::live_bytes::shrink(self.counted);
    }
}

pub(super) fn outer(
    gradient: Option<&mut TileGradients>,
    index: usize,
    left: &[f32],
    right: &[f32],
    scale: f32,
) -> Result<()> {
    if let Some(gradient) = gradient {
        add_outer(&mut gradient.values[index], left, right, scale)?;
    }
    Ok(())
}

pub(super) fn add_outer(output: &mut [f32], left: &[f32], right: &[f32], scale: f32) -> Result<()> {
    accumulate_outer(output, left, right, scale)?;
    norm::finite(output)
}

/// `add_outer` without the whole-output finite scan: batched visits add every position's
/// term straight into the tile sum and check that sum once (CONNECTED.md §Batched visits).
pub(super) fn accumulate_outer(
    output: &mut [f32],
    left: &[f32],
    right: &[f32],
    scale: f32,
) -> Result<()> {
    ensure!(
        !left.is_empty() && !right.is_empty(),
        "empty outer product shape"
    );
    ensure!(
        output.len() == left.len() * right.len(),
        "outer product shape mismatch"
    );
    norm::finite(left)?;
    norm::finite(right)?;
    ensure!(scale.is_finite(), "nonfinite outer scale");
    for (row, &l) in output.chunks_exact_mut(right.len()).zip(left) {
        for (value, &r) in row.iter_mut().zip(right) {
            *value += (l * scale) * r;
        }
    }
    Ok(())
}
