//! Oracle deep rows (`deep_source: "oracle"`): a diagnostic, not a model feature. The row of
//! source position q is a fixed code of the text, `C_ctx[hash(n bytes before q's target)] +
//! C_byte[q's target]`; see AGENTS.md §Oracle deep rows for the byte-index convention.

use super::super::core_corpus::START;
use super::super::tuning::hash;

/// Entries of the fixed context table: the context hash is taken modulo this.
pub(in crate::causal) const CONTEXT_TABLE: u64 = 4096;

/// Default `deep_oracle_bytes`.
pub(in crate::causal) const DEFAULT_BYTES: u8 = 6;

/// Serialization skip: the default context length stays out of the options identity.
pub(in crate::causal) fn is_default_bytes(value: &u8) -> bool {
    *value == DEFAULT_BYTES
}

/// The `n` bytes before a target: the tail of the window `bytes` (text before the target, led by
/// `[START]` at a story start), left-padded with 0 where the window is shorter. A `[START]` byte
/// reads as 0, so a window with or without it (training and evaluation build both) agrees.
fn context(window: &[u8], n: usize) -> Vec<u8> {
    let tail = &window[window.len().saturating_sub(n)..];
    let mut bytes = vec![0u8; n - tail.len()];
    bytes.extend(tail.iter().map(|b| if *b == START { 0 } else { *b }));
    bytes
}

/// FNV-1a over the context bytes (Fowler, Noll and Vo), modulo the table size.
fn context_index(bytes: &[u8]) -> u64 {
    let hashed = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
    });
    hashed % CONTEXT_TABLE
}

/// Element `e` of table `tag` entry `index`: uniform with RMS 1/sqrt(2), so the sum of a context
/// and a byte entry has RMS 1, the scale of a post-visit-normalized final state.
fn entry(seed: u64, tag: u64, index: u64, e: usize) -> f32 {
    let uniform = (hash(seed, &[0x4f52_4143, tag, index, e as u64]) >> 11) as f64 / (1u64 << 53) as f64;
    ((uniform * 2.0 - 1.0) * 3f64.sqrt() * std::f64::consts::FRAC_1_SQRT_2) as f32
}

/// The oracle row of the position whose target is `target` after the text `window` (the bytes
/// before the target, `[START]`-led at a story start), `width` floats, from the run `seed`.
pub(in crate::causal) fn code(seed: u64, width: usize, n: usize, window: &[u8], target: u8) -> Vec<f32> {
    let index = context_index(&context(window, n));
    (0..width)
        .map(|e| entry(seed, 1, index, e) + entry(seed, 2, u64::from(target), e))
        .collect()
}

/// `code` without the target's entry: the row part a generated position knows before its byte.
pub(in crate::causal) fn context_code(seed: u64, width: usize, n: usize, window: &[u8]) -> Vec<f32> {
    let index = context_index(&context(window, n));
    (0..width).map(|e| entry(seed, 1, index, e)).collect()
}

/// Adds the target entry to a `context_code` row: one f32 rounding, so equal to `code` bitwise.
pub(in crate::causal) fn add_byte(seed: u64, row: &mut [f32], byte: u8) {
    for (e, value) in row.iter_mut().enumerate() {
        *value += entry(seed, 2, u64::from(byte), e);
    }
}
