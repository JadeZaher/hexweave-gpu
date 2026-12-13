//! Hierarchical 3-tier landmark spans (sentence / word / byte) and analog window curriculum.

use super::connected_state::State;

/// Recent full-resolution byte suffix kept unpooled under `prefix_landmark`.
pub(super) const RECENT_BYTES: usize = 128;
/// Word-level landmark horizon behind the newest byte; older bytes pool by sentence boundary.
const WORD_HORIZON: usize = 1024;
/// Maximum raw byte window when hierarchical `prefix_landmark` or `log_spans` is active.
pub(super) const MAX_LANDMARK_BYTES: usize = 16384;

/// 3-tier hierarchical spans: sentence-pooled (`0..sent_end`), word-pooled (`sent_end..word_end`),
/// and 1-byte (`word_end..len`).
pub(super) fn spans(bytes: &[u8], recent: usize) -> Vec<(usize, usize)> {
    let word_end = bytes.len().saturating_sub(recent);
    let sent_end = bytes.len().saturating_sub(WORD_HORIZON).min(word_end);
    let mut out = Vec::with_capacity(sent_end / 40 + (word_end - sent_end) / 4 + recent + 2);
    let mut start = 0;
    for (i, &b) in bytes[..sent_end].iter().enumerate() {
        if matches!(b, b'.' | b'!' | b'?' | b'\n' | b';' | 0x03) {
            out.push((start, i + 1));
            start = i + 1;
        }
    }
    if start < sent_end {
        out.push((start, sent_end));
        start = sent_end;
    }
    for (i, &b) in bytes[sent_end..word_end].iter().enumerate() {
        let pos = sent_end + i;
        if b <= b' ' || b.is_ascii_punctuation() {
            out.push((start, pos + 1));
            start = pos + 1;
        }
    }
    if start < word_end {
        out.push((start, word_end));
    }
    for i in word_end..bytes.len() {
        out.push((i, i + 1));
    }
    out
}

/// Steps the readout bias, context gate, and prefix conv masters for one anchor.
pub(super) fn step_extras(
    state: &mut State,
    credit: &super::connected_anchor::Credit,
    rate: f64,
    options: &super::connected_config::Options,
) -> anyhow::Result<()> {
    if let Some(gradient) = &credit.bias_gradient {
        super::connected_update::apply_bias(
            &mut state.shared,
            &mut state.bias_latent,
            gradient,
            rate,
            options,
        )?;
    }
    super::connected_context_gate::step(&mut state.gate, credit.gate_gradient, rate, options)?;
    super::connected_prefix_conv::step(
        &mut state.prefix_conv,
        credit.conv_gradient.as_deref(),
        rate,
        options,
    )
}

/// Context-scaled training signal `(active / full)^0.5` and tile options when `window_curriculum`
/// is active.
pub(super) fn scaled(
    options: super::connected_config::Options,
    active: usize,
    full: usize,
) -> (f64, super::connected_config::Options) {
    if !options.window_curriculum {
        return (1.0, options);
    }
    let s = (active as f64 / full.max(1) as f64).sqrt();
    let tile_opts = super::connected_config::Options {
        local_rate: options.local_rate * s,
        ..options
    };
    (s, tile_opts)
}

/// Tierless log-scale spans walking backward from the newest byte: width grows smoothly as
/// `max(1, dist / 16)` (letter -> word -> word-pair -> phrase -> sentence); exactly 116 rows
/// for 4,095 B and 139 for 16,383 B.
pub(super) fn log_spans(len: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(128);
    let mut end = len;
    while end > 0 {
        let dist = len - end;
        let width = (dist / 16).max(1);
        let start = end.saturating_sub(width);
        out.push((start, end));
        end = start;
    }
    out.reverse();
    out
}

/// Continuous (analog) loss-adaptive suffix of `full` in `[128, full]` plus its context-scaled
/// training signal `(keep / full)^0.5` (1.0 when curriculum is off).
pub(super) fn slice_for_step(state: &State, full: Vec<u8>) -> (Vec<u8>, f64) {
    slice_with(curriculum(state), full)
}

/// This anchor's curriculum fraction `draw^exponent` (hashing `anchors`), or None when off.
pub(super) fn curriculum(state: &State) -> Option<f64> {
    curriculum_at(state, state.anchors)
}

/// The curriculum fraction keyed by `anchor` under the current baseline (tile-order waves).
pub(super) fn curriculum_at(state: &State, anchor: u64) -> Option<f64> {
    if !state.options.window_curriculum {
        return None;
    }
    let progress = ((4.0 - f64::from(state.baseline)) / 2.0).clamp(0.0, 1.0);
    let exponent = 2.5 - 2.0 * progress;
    let draw = (super::tuning::hash(state.seed, &[anchor, 0x5749_4e44]) >> 11) as f64
        / (1u64 << 53) as f64;
    Some(draw.powf(exponent))
}

/// `slice_for_step` under a curriculum fraction drawn earlier (one draw per tail group).
pub(super) fn slice_with(fraction: Option<f64>, full: Vec<u8>) -> (Vec<u8>, f64) {
    let Some(fraction) = fraction.filter(|_| full.len() > RECENT_BYTES) else {
        return (full, 1.0);
    };
    let keep = ((RECENT_BYTES as f64 + (full.len() - RECENT_BYTES) as f64 * fraction).round()
        as usize)
        .min(full.len());
    let scale = (keep as f64 / full.len() as f64).sqrt();
    (full[full.len() - keep..].to_vec(), scale)
}
