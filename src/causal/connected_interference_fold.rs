//! Interference probe grouping: one tile's per-position gradients folded into group sums
//! (halves, shuffled groups, mined and ordinary) and compared; see CONNECTED.md §Interference probe.

use crate::causal::connected_anchor::Trace;
use crate::causal::connected_tile_wave::Window;
use crate::causal::norm;
use crate::causal::tile::Tile;
use crate::causal::tile_gradients::TileGradients;
use crate::causal::tuning;
use super::stats::{compare, Tally, CROSS, FULL, MINED_MINED, MINED_ORDINARY, NULL, SAME};
use super::waves::WAVE;
use super::visit_tile;
use anyhow::Result;

/// Group sum slots: the four half-waves, the four shuffled groups, then mined and ordinary
/// sums of wave a and of wave b.
const SHUFFLE: usize = 4;
const CLASS: usize = 8;
const SLOTS: usize = 12;
const HALF: usize = WAVE / 2;
/// Mined gradients kept whole per wave, to test each against the ordinary sum.
const KEEP: usize = 3;

/// Which groups each of a pair's 2 x `WAVE` positions belongs to.
pub(super) struct Plan {
    shuffle: Vec<usize>,
    mined: Vec<bool>,
}

impl Plan {
    /// Positions are split into four shuffled groups of `HALF` by a seeded hash order.
    pub fn new(seed: u64, pair: u64, mined: [&[bool]; 2]) -> Self {
        let count = 2 * WAVE;
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by_key(|&at| tuning::hash(seed, &[pair, at as u64, 0x5348_5546]));
        let mut shuffle = vec![0; count];
        order.iter().enumerate().for_each(|(rank, &at)| shuffle[at] = rank / HALF);
        Self { shuffle, mined: mined.concat() }
    }

    fn slots(&self, at: usize) -> [usize; 3] {
        let class = CLASS + 2 * (at / WAVE) + usize::from(!self.mined[at]);
        [at / HALF, SHUFFLE + self.shuffle[at], class]
    }
}

pub(super) fn add_into(sum: &mut TileGradients, gradient: &TileGradients) -> Result<()> {
    for (total, values) in sum.values.iter_mut().zip(&gradient.values) {
        norm::add(total, values)?;
    }
    Ok(())
}

/// Backward of one loaded tile for every position (`visit_tile`), folded into the group sums and
/// compared into `tally` at path step `depth`: peak memory is `SLOTS` + 1 + 2 `KEEP` tile gradients.
pub(super) fn fold_tile(
    tile: &Tile,
    depth: usize,
    (traces, windows): (&[Trace], &[Window]),
    upstream: &mut [Vec<f32>],
    (plan, tally): (&Plan, &mut Tally),
) -> Result<()> {
    let mut sums = (0..SLOTS)
        .map(|_| TileGradients::zeros(tile.geometry, tile.topology, tile.id))
        .collect::<Result<Vec<_>>>()?;
    let mut kept: Vec<(usize, TileGradients)> = Vec::new();
    visit_tile(tile, depth, (traces, windows), upstream, |at, gradient| {
        let mined = plan.mined[at];
        tally.norms[depth][usize::from(!mined)].add(&gradient);
        for slot in plan.slots(at) {
            add_into(&mut sums[slot], &gradient)?;
        }
        let wave = at / WAVE;
        if mined && kept.iter().filter(|(w, _)| *w == wave).count() < KEEP {
            kept.push((wave, gradient));
        }
        Ok(())
    })?;
    let s = |slot: usize| &sums[slot];
    let samples = &mut tally.samples;
    for wave in 0..2 {
        samples[SAME][depth].push(compare(&[s(2 * wave)], &[s(2 * wave + 1)]));
    }
    samples[CROSS][depth].push(compare(&[s(0)], &[s(3)]));
    samples[CROSS][depth].push(compare(&[s(2)], &[s(1)]));
    for group in 0..2 {
        let (x, y) = (SHUFFLE + 2 * group, SHUFFLE + 2 * group + 1);
        samples[NULL][depth].push(compare(&[s(x)], &[s(y)]));
    }
    samples[FULL][depth].push(compare(&[s(0), s(1)], &[s(2), s(3)]));
    for wave in 0..2 {
        let (mined, ordinary) = (s(CLASS + 2 * wave), s(CLASS + 2 * wave + 1));
        samples[MINED_ORDINARY][depth].push(compare(&[mined], &[ordinary]));
    }
    samples[MINED_MINED][depth].push(compare(&[s(CLASS)], &[s(CLASS + 2)]));
    for (wave, gradient) in &kept {
        if let Some(pair) = compare(&[gradient], &[s(CLASS + 2 * wave + 1)]) {
            tally.opposed[depth][0] += u64::from(pair.cosine < 0.0);
            tally.opposed[depth][1] += 1;
        }
    }
    Ok(())
}
