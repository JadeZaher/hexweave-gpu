//! Interference probe wave draws: story-aware train windows of consecutive positions; see
//! CONNECTED.md §Interference probe.

use crate::causal::core_corpus::{Corpus, END};
use crate::causal::core_mined::Weights;
use crate::causal::tuning;
use anyhow::{bail, Result};

/// Consecutive train positions per wave.
pub(super) const WAVE: usize = 32;
/// Train bytes read before a candidate start to find its story's beginning.
const LOOKBACK: u64 = 4096;
/// Story bytes a wave's first target must already have behind it.
const MIN_DEPTH: u64 = 256;
const ATTEMPTS: u64 = 4096;

/// One drawn wave: the train offset of its first target, its story's first byte and which
/// targets are mined positions.
pub(super) struct Wave {
    pub start: u64,
    pub story: u64,
    pub mined: Vec<bool>,
}

/// Draws wave `slot`: a hashed start (or, `seeded`, a start 0..32 before a hashed mined offset so the
/// wave holds it) at least `MIN_DEPTH` bytes into a story that has no end inside the wave and
/// is not in `used`; the story is then recorded.
pub(super) fn draw(
    corpus: &Corpus,
    mined: &Weights,
    (seed, slot, seeded): (u64, u64, bool),
    used: &mut Vec<u64>,
) -> Result<Wave> {
    let wave = WAVE as u64;
    let room = corpus.length().saturating_sub(LOOKBACK + wave + 1);
    if room == 0 {
        bail!("interference probe needs a train file longer than {} bytes", LOOKBACK + wave + 1);
    }
    for attempt in 0..ATTEMPTS {
        let draw = tuning::hash(seed, &[slot, attempt, 0x494e_5446]);
        let start = match seeded {
            true => mined.at((draw % mined.count() as u64) as usize).saturating_sub((draw >> 40) % wave),
            false => LOOKBACK + draw % room,
        };
        if start < LOOKBACK || start + wave >= corpus.length() {
            continue;
        }
        let bytes = corpus.read(start - LOOKBACK, start + wave)?;
        let (before, inside) = bytes.split_at(LOOKBACK as usize);
        let Some(end) = before.iter().rposition(|&byte| byte == END) else {
            continue;
        };
        let story = start - LOOKBACK + end as u64 + 1;
        if start - story < MIN_DEPTH || inside.contains(&END) || used.contains(&story) {
            continue;
        }
        used.push(story);
        let mined = (0..wave).map(|at| mined.is_mined(start + at)).collect();
        return Ok(Wave { start, story, mined });
    }
    bail!("interference probe found no wave start in {ATTEMPTS} draws")
}
