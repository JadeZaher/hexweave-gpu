//! Gradients of the causal short-conv prefix rows into E and the conv weights; see
//! CONNECTED.md §Speed notes.

use super::connected_prefix_conv::offsets_for_len;
use anyhow::Result;

/// Accumulates one prefix row's pre-RMS adjoint across its byte span into `gradient` (E) and
/// optionally `conv_grad`.
#[allow(clippy::too_many_arguments)]
pub(super) fn accumulate_span(
    shared: &super::shared::Shared,
    prefix: &super::shared::Prefix,
    start: usize,
    end: usize,
    row: &[f32],
    gradient: &mut [f32],
    (conv_grad, columns): (Option<&mut [f32]>, &[Vec<f32>]),
) -> Result<()> {
    let mut conv_grad = conv_grad;
    for i in start..end {
        let byte = usize::from(prefix.bytes[i]);
        for (j, &value) in row.iter().enumerate() {
            gradient[j * super::geometry::VOCAB + byte] += value;
        }
        if let (Some(w), Some(cg)) = (&prefix.conv_weights, conv_grad.as_deref_mut()) {
            add_row_gradient(shared, &prefix.bytes, i, row, w, gradient, (cg, columns))?;
        }
    }
    Ok(())
}

/// Accumulates the causal short-conv gradients into `gradient` (E) and `conv_grad` for row `i`.
pub(super) fn add_row_gradient(
    shared: &super::shared::Shared,
    bytes: &[u8],
    i: usize,
    row: &[f32],
    weights: &[f32],
    gradient: &mut [f32],
    (conv_grad, columns): (&mut [f32], &[Vec<f32>]),
) -> Result<()> {
    let d = shared.geometry.width;
    let lags = offsets_for_len(weights.len(), d)?;
    for (tap, &lag) in lags.iter().enumerate() {
        if let Some(prev) = i.checked_sub(lag) {
            let prev_byte = usize::from(bytes[prev]);
            let prev_col = &columns[prev_byte];
            let offset = tap * d;
            for j in 0..d {
                gradient[j * super::geometry::VOCAB + prev_byte] += weights[offset + j] * row[j];
                conv_grad[offset + j] += prev_col[j] * row[j];
            }
        }
    }
    Ok(())
}
