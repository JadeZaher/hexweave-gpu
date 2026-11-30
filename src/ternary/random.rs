//! Counter-based stochastic-rounding draws and the SplitMix64 seed stream.

/// Counter-based uniform draw in [0, 1) for one coordinate of a stream.
pub(super) fn uniform(stream: u64, index: usize) -> f64 {
    let mut state = stream.wrapping_add((index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    (splitmix64(&mut state) >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
}

// SplitMix64: https://prng.di.unimi.it/splitmix64.c
pub(super) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}
