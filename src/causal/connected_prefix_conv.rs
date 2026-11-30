//! EXPERIMENT causal short-conv prefix rows: each row adds a learned depthwise linear mix of
//! preceding byte embeddings before RMS normalization, with exact gradients.

use super::connected_adam as adam;
use super::connected_config::{CreditMode, Options};
use super::connected_state::State;
use super::geometry::Geometry;
use super::tuning::Latent;
use anyhow::{ensure, Result};

/// Default 3-lag offsets (4-byte local receptive field).
pub(super) const NARROW_OFFSETS: [usize; 3] = [1, 2, 3];
/// Dilated 8-lag offsets (17-byte ~3-4 word phrase receptive field).
pub(super) const WIDE_OFFSETS: [usize; 8] = [1, 2, 3, 4, 6, 8, 12, 16];

/// Serde skip: the default (off) stays out of options identity and serialization.
pub(super) fn is_off(value: &bool) -> bool {
    !*value
}

/// Active lag offsets for `options`.
pub(super) fn offsets(options: &Options) -> &'static [usize] {
    if options.prefix_conv_wide {
        &WIDE_OFFSETS
    } else {
        &NARROW_OFFSETS
    }
}

/// Resolves lag offsets from a weight vector length and model width.
pub(super) fn offsets_for_len(weights_len: usize, width: usize) -> Result<&'static [usize]> {
    if weights_len == NARROW_OFFSETS.len() * width {
        Ok(&NARROW_OFFSETS)
    } else if weights_len == WIDE_OFFSETS.len() * width {
        Ok(&WIDE_OFFSETS)
    } else {
        anyhow::bail!("prefix conv weight shape mismatch")
    }
}

pub(super) use super::connected_landmark::{
    log_spans, slice_for_step, spans as landmark_spans, MAX_LANDMARK_BYTES, RECENT_BYTES,
};

/// Admission: `anchor_exact` only, and mutually exclusive with `context_rows` and `shared` so the
/// pilot stays attributable. `prefix_conv_wide` and `prefix_landmark` require `prefix_conv`.
pub(super) fn validate_options(options: &Options) -> Result<()> {
    ensure!(
        !options.window_curriculum || options.rope,
        "connected window_curriculum requires rope"
    );
    ensure!(
        !options.prefix_conv_wide || options.prefix_conv,
        "connected prefix_conv_wide requires prefix_conv"
    );
    ensure!(
        !options.prefix_landmark || (options.prefix_conv && options.rope),
        "connected prefix_landmark requires prefix_conv and rope"
    );
    ensure!(
        !options.log_spans || (options.prefix_conv && options.rope && !options.prefix_landmark),
        "connected log_spans requires prefix_conv and rope, and refuses prefix_landmark"
    );
    if !options.prefix_conv {
        return Ok(());
    }
    ensure!(
        options.credit_mode == CreditMode::AnchorExact,
        "connected prefix_conv requires credit_mode anchor_exact"
    );
    ensure!(
        !options.context_rows,
        "connected prefix_conv refuses context_rows (keeps the pilot attributable)"
    );
    ensure!(
        options.shared.is_none(),
        "connected prefix_conv refuses connected.shared (keeps the pilot attributable)"
    );
    Ok(())
}

/// A fresh zero-initialized depthwise conv master (`lags * width` weights) when `prefix_conv` is
/// enabled; at step 0 the forward pass is bit-exact with raw prefix rows.
pub(super) fn fresh(geometry: Geometry, options: &Options) -> Option<Latent> {
    options.prefix_conv.then(|| {
        let len = offsets(options).len() * geometry.width;
        Latent {
            weights: vec![0.0; len],
            moments: vec![0.0; 2 * len],
            step: 0,
        }
    })
}

/// Current depthwise conv weights (`lags * width`), or `None` when off.
pub(super) fn weights(conv: &Option<Latent>) -> Option<&[f32]> {
    conv.as_ref().map(|latent| latent.weights.as_slice())
}

/// One AdamW step of the depthwise conv weights on the shared anchor clock (no-op when off).
pub(super) fn step(
    conv: &mut Option<Latent>,
    gradient: Option<&[f32]>,
    rate: f64,
    options: &Options,
) -> Result<()> {
    if let (Some(latent), Some(gradient)) = (conv, gradient) {
        super::connected_update::apply_vector(latent, gradient, rate, options)?;
    }
    Ok(())
}

/// Present exactly when the option is; finite `lags * width` master whose Adam clock tracks
/// `anchors`.
pub(super) fn validate(state: &State) -> Result<()> {
    ensure!(
        state.prefix_conv.is_some() == state.options.prefix_conv,
        "connected prefix_conv/options mismatch"
    );
    if let Some(latent) = &state.prefix_conv {
        let expected = offsets(&state.options).len() * state.geometry.width;
        adam::validate(latent, expected)?;
        ensure!(
            latent.step == state.anchors,
            "connected prefix_conv step mismatch"
        );
    }
    Ok(())
}

/// Builds a prefix with a learned depthwise causal short conv over preceding byte embeddings
/// before RMS normalization.
pub(super) fn build_prefix(
    shared: &super::shared::Shared,
    bytes: &[u8],
    weights: &[f32],
) -> Result<super::shared::Prefix> {
    let d = shared.geometry.width;
    let lags = offsets_for_len(weights.len(), d)?;
    super::norm::vector(weights, lags.len() * d)?;
    check_length(shared, bytes.len())?;
    let columns = columns(shared, bytes)?;
    let raw_rows = (0..bytes.len())
        .map(|position| raw_row(&columns, position, weights, lags))
        .collect::<Result<Vec<_>>>()?;
    pool(shared, bytes, |index| raw_rows[index].as_slice(), weights)
}

/// The visible-length bound: the landmark ceiling under span pooling, else the model context.
fn check_length(shared: &super::shared::Shared, len: usize) -> Result<()> {
    let knobs = super::tuning::current();
    let max_bytes = if knobs.prefix_landmark || knobs.log_spans {
        MAX_LANDMARK_BYTES
    } else {
        shared.geometry.context
    };
    ensure!(
        (1..=max_bytes).contains(&len),
        "invalid visible prefix length"
    );
    Ok(())
}

/// Position-free embedding columns of `bytes`.
pub(super) fn columns(shared: &super::shared::Shared, bytes: &[u8]) -> Result<Vec<Vec<f32>>> {
    let table = super::connected_embedding_columns::table(shared)?;
    Ok(bytes
        .iter()
        .map(|&byte| table[usize::from(byte)].clone())
        .collect())
}

/// Pre-RMS row `position` of a window with embedding `columns`: its column, its position and
/// the causal conv taps that fall inside the window.
pub(super) fn raw_row(
    columns: &[Vec<f32>],
    position: usize,
    weights: &[f32],
    lags: &[usize],
) -> Result<Vec<f32>> {
    let mut column = columns[position].clone();
    let d = column.len();
    super::positions::add(position, &mut column)?;
    for (tap, &lag) in lags.iter().enumerate() {
        if let Some(prev) = position.checked_sub(lag) {
            let w = &weights[tap * d..(tap + 1) * d];
            let p = &columns[prev];
            for j in 0..d {
                column[j] += w[j] * p[j];
            }
        }
    }
    Ok(column)
}

/// Pools pre-RMS rows (`row(i)` for byte i) into the prefix of `bytes`: span means under
/// `log_spans` / `prefix_landmark`, else one RMS row per byte.
pub(super) fn pool<'a>(
    shared: &super::shared::Shared,
    bytes: &[u8],
    row: impl Fn(usize) -> &'a [f32],
    weights: &[f32],
) -> Result<super::shared::Prefix> {
    let d = shared.geometry.width;
    check_length(shared, bytes.len())?;
    let knobs = super::tuning::current();
    let mut memory = Vec::with_capacity(bytes.len() * d);
    let mut inverse = Vec::with_capacity(bytes.len());
    let spans = if knobs.log_spans {
        Some(log_spans(bytes.len()))
    } else if knobs.prefix_landmark && bytes.len() > RECENT_BYTES {
        Some(landmark_spans(bytes, RECENT_BYTES))
    } else {
        None
    };
    if let Some(spans) = &spans {
        for &(start, end) in spans {
            let mut mean = vec![0.0f32; d];
            for index in start..end {
                let col = row(index);
                for j in 0..d {
                    mean[j] += col[j];
                }
            }
            let inv = ((end - start) as f32).recip();
            mean.iter_mut().for_each(|v| *v *= inv);
            let pooled = super::norm::rms(&mean)?;
            memory.extend(pooled.values);
            inverse.push(pooled.inverse);
        }
    } else {
        for index in 0..bytes.len() {
            let normalized = super::norm::rms(row(index))?;
            memory.extend(normalized.values);
            inverse.push(normalized.inverse);
        }
    }
    Ok(super::shared::Prefix {
        bytes: bytes.to_vec(),
        memory,
        inverse,
        shared_version: shared.version,
        gated_states: None,
        conv_weights: Some(weights.to_vec()),
        landmark_spans: spans,
    })
}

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

#[cfg(test)]
#[path = "connected_prefix_conv_contracts.rs"]
mod contracts;
