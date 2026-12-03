//! Far gain (exp/farsignal telemetry): a few sampled wave positions rerun along the same path
//! with every deep row absent (gate 0, exactly the no-row forward), reusing each tile's history
//! read; gain = closed-gate loss minus real loss in bits. See AGENTS.md §Far signal.

use super::super::connected_deep::Batch;
use super::super::shared::{Shared, Task};
use super::super::tile::{Cache, Forward, Tile};
use anyhow::Result;

/// The sampled positions and their closed-gate states, advanced one path tile at a time.
pub(in crate::causal) struct Shadow {
    indices: Vec<usize>,
    states: Vec<Vec<f32>>,
}

impl Shadow {
    /// `samples` evenly spaced positions of a wave whose depth-0 inputs are `inputs` (None at 0).
    pub fn new(samples: u32, inputs: &[Vec<f32>]) -> Option<Self> {
        let (count, length) = (samples as usize, inputs.len());
        (count > 0 && length > 0).then(|| {
            let mut indices: Vec<usize> = (0..count.min(length)).map(|j| j * length / count.min(length)).collect();
            indices.dedup();
            let states = indices.iter().map(|i| inputs[*i].clone()).collect();
            Self { indices, states }
        })
    }

    /// One tile: a sampled position whose closed-gate state still equals its real input and
    /// that read no deep row takes the real output; otherwise it reruns without deep rows.
    pub fn visit(
        &mut self,
        tile: &Tile,
        (memories, inputs, histories): (&[&[f32]], &[Vec<f32>], &[Vec<f32>]),
        deep: &[bool],
        forwards: &[(Forward, Cache)],
    ) -> Result<()> {
        for (index, state) in self.indices.iter().zip(self.states.iter_mut()) {
            let next = if !deep[*index] && state == &inputs[*index] {
                forwards[*index].0.output.clone()
            } else {
                tile.forward_cached(state, memories[*index], &histories[*index])?.0.output
            };
            *state = next;
        }
        Ok(())
    }

    /// Logs each sampled position's gain against its real `tasks` loss, split by whether the
    /// batch found it a pointer.
    pub fn observe(&self, shared: &Shared, (targets, weights): (&[u8], &[f32]), tasks: &[Task], batch: Option<&Batch>) -> Result<()> {
        for (index, state) in self.indices.iter().zip(&self.states) {
            let closed = shared.task_weighted(state, targets[*index], weights[*index])?.loss;
            let gain = f64::from(closed - tasks[*index].loss) / std::f64::consts::LN_2;
            let covered = batch
                .and_then(|b| b.pointers.as_ref())
                .is_some_and(|p| p.found[*index].0.is_some());
            super::telemetry::observe_gain(covered, gain);
        }
        Ok(())
    }
}
