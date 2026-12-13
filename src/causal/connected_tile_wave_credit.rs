//! Pass 5a of a tile-order wave: each position's window adjoint into its E, conv and gate
//! credit; see CONNECTED.md §Tile-order waves.

use super::super::connected_anchor::Credit;
use super::super::shared::{Shared, Task};
use super::super::{connected_embedding_columns as columns, norm, tuning};
use super::{Adjoint, Window};
use anyhow::Result;

/// Pass 5a over the wave: positions are independent, so up to `workers` scoped threads each
/// take a contiguous run, joined in cursor order (equal to the serial map, first error too).
pub(super) fn credits(
    shared: &Shared,
    windows: &[Window],
    (tasks, adjoints): (Vec<Task>, Vec<Adjoint>),
    workers: usize,
) -> Result<Vec<Credit>> {
    let conv = windows.iter().any(|w| w.prefix.conv_weights.is_some());
    let columns = if conv {
        columns::table(shared)?
    } else {
        Vec::new()
    };
    let size = windows.len().div_ceil(workers.max(1)).max(1);
    let knobs = tuning::current();
    let mut jobs = windows.iter().zip(tasks).zip(adjoints);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        loop {
            let chunk: Vec<_> = jobs.by_ref().take(size).collect();
            if chunk.is_empty() {
                break;
            }
            let columns = columns.as_slice();
            handles.push(scope.spawn(move || {
                tuning::install(knobs);
                (chunk.into_iter())
                    .map(|((window, task), adjoint)| credit(shared, window, task, adjoint, columns))
                    .collect::<Result<Vec<_>>>()
            }));
        }
        let mut credits = Vec::with_capacity(windows.len());
        for handle in handles {
            let part = handle
                .join()
                .map_err(|_| anyhow::anyhow!("credit worker panicked"))?;
            credits.extend(part?);
        }
        Ok(credits)
    })
}

/// Pass 5a: a position's window adjoint into its E, conv and gate credit, as `gather` ends.
fn credit(
    shared: &Shared,
    window: &Window,
    task: Task,
    adjoint: Adjoint,
    columns: &[Vec<f32>],
) -> Result<Credit> {
    let Adjoint {
        upstream,
        mut corrections,
        mut norms,
        prefix: mut prefix_adjoint,
    } = adjoint;
    corrections.reverse();
    norms.reverse();
    let final_row = prefix_adjoint.len() - shared.geometry.width;
    let upstream = super::super::connected_sections_read::entry_adjoint(None, upstream)?;
    norm::add(&mut prefix_adjoint[final_row..], &upstream)?;
    let mut embedding = task.embedding_gradient;
    let prefix = &window.prefix;
    let evidence_embedding = super::super::connected_evidence::distance_gradient(
        shared,
        prefix,
        &prefix_adjoint,
        &embedding,
        Some(columns),
    )?;
    let conv_gradient =
        shared.add_prefix_gradient_with_table(prefix, &prefix_adjoint, &mut embedding, columns)?;
    let gate_gradient = super::super::connected_context_gate::gradient(
        prefix,
        &prefix_adjoint,
        shared.geometry.width,
    )?;
    Ok(Credit {
        loss: task.loss,
        corrections,
        gradients: Vec::new(),
        embedding,
        bias_gradient: task.bias_gradient,
        output_rms: task.output_rms,
        adjoint_norms: norms,
        read_adjoint: None,
        gate_gradient,
        conv_gradient,
        tiles: None,
        evidence_embedding,
    })
}
