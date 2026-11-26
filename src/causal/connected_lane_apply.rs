//! One mean local Adam step per tile after all lanes finish; see CONNECTED.md §Scale control.

use super::connected_config::Options;
use super::connected_state::{Counters, State};
use super::connected_store::Store;
use super::connected_update::{self, Mode, UpdateMetrics};
use super::geometry::TILES;
use super::norm;
use super::tile_gradients::TileGradients;
use anyhow::Result;

/// Per-tile sums of read-only local gradients and their contribution counts for one phase.
#[derive(Default)]
pub(super) struct Accumulator {
    sums: [Option<(TileGradients, u32)>; TILES],
    exact: [bool; TILES],
}

impl Accumulator {
    /// Adds one lane visit's local gradient to `tile`'s running sum.
    pub fn add(&mut self, tile: usize, gradient: TileGradients) -> Result<()> {
        let slot = &mut self.sums[tile];
        if let Some((sum, count)) = slot {
            for (idx, (total, values)) in sum.values.iter_mut().zip(&gradient.values).enumerate() {
                if super::gpu_live::skip_host_ffn_accum(idx) {
                    continue;
                }
                norm::add(total, values)?;
            }
            *count += 1;
        } else {
            *slot = Some((gradient, 1));
        }
        Ok(())
    }

    /// Adds an exact anchor-route visit gradient to `tile`'s running sum and marks `tile` exact.
    pub fn add_exact(&mut self, tile: usize, gradient: TileGradients) -> Result<()> {
        self.exact[tile] = true;
        self.add(tile, gradient)
    }

    /// Applies each routed tile's mean `Mode::RouteOnly` gradient accumulated across a wave.
    pub fn apply_routes(
        self,
        state: &mut State,
        store: &mut Store,
        options: &Options,
        rate: f64,
    ) -> Result<()> {
        for (tile, entry) in self.sums.into_iter().enumerate() {
            let Some((mut mean, count)) = entry else {
                continue;
            };
            let visits = count as f32;
            for values in &mut mean.values {
                values.iter_mut().for_each(|value| *value /= visits);
            }
            let revision = store.slots[tile].meta.revision;
            let gain = state.gains[tile].value_at(state.epoch, revision, options);
            let mut lease = store.checkout(tile)?;
            let update = (|| {
                let (tile_ref, latents) = lease.parts_mut()?;
                connected_update::apply(
                    tile_ref,
                    latents,
                    &mean,
                    rate,
                    gain,
                    options,
                    Mode::RouteOnly,
                )
            })();
            match update {
                Ok(u) => {
                    store.commit(lease)?;
                    state.counters.route_updates += 1;
                    state.counters.tile_transitions += u.transitions as u64;
                    state.counters.opposed_momentum += u.opposed_momentum as u64;
                    track_rms(&mut state.counters, tile, u.max_rms);
                }
                Err(error) => {
                    store.abort(tile);
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    /// Applies each tile's mean gradient; `use_trust = false` uses unit gain (`AnchorExact`),
    /// while `use_trust = true` uses `Lambert(gain)` on exact-seeded tiles and `Lambert(gain) * trust`
    /// on predicted-only tiles.
    pub fn apply_with_trust(
        self,
        state: &mut State,
        store: &mut Store,
        options: &Options,
        use_trust: bool,
    ) -> Result<()> {
        // `anchors` counts completed anchors, so during this lane phase it is the anchor's index.
        let rate = options.local_rate * options.local_decay.factor(state.anchors);
        let exact = self.exact;
        for (tile, entry) in self.sums.into_iter().enumerate() {
            let Some((mut mean, count)) = entry else {
                continue;
            };
            let revision = store.slots[tile].meta.revision;
            let lambert = state.gains[tile].value_at(state.epoch, revision, options);
            let gain = if !use_trust {
                1.0
            } else if exact[tile] {
                lambert
            } else {
                lambert * state.predictor.trust(tile) as f32
            };
            if gain <= 0.0 {
                continue;
            }
            let visits = count as f32;
            for (idx, values) in mean.values.iter_mut().enumerate() {
                if super::gpu_live::skip_host_ffn_accum(idx) {
                    continue;
                }
                values.iter_mut().for_each(|value| *value /= visits);
            }
            let update = update_tile(store, tile, &mut mean, count, rate, gain, options)?;
            record(&mut state.counters, tile, &update);
        }
        Ok(())
    }
}

/// One checked-out `Mode::Local` update; a failed update aborts the lease and poisons the store.
fn update_tile(
    store: &mut Store,
    tile: usize,
    mean: &mut TileGradients,
    count: u32,
    rate: f64,
    gain: f32,
    options: &Options,
) -> Result<UpdateMetrics> {
    let mut lease = store.checkout(tile)?;
    let update = (|| {
        super::gpu_live::flush_wave_tile(lease.tile(), mean, count)?;
        let (tile, latents) = lease.parts_mut()?;
        connected_update::apply(tile, latents, mean, rate, gain, options, Mode::Local)
    })();
    match update {
        Ok(update) => {
            store.commit(lease)?;
            Ok(update)
        }
        Err(error) => {
            store.abort(tile);
            Err(error)
        }
    }
}

/// Accounting for one applied tile: `local_updates` now counts tiles, not lane visits.
fn record(counters: &mut Counters, tile: usize, update: &UpdateMetrics) {
    counters.local_updates += 1;
    counters.tile_transitions += update.transitions as u64;
    counters.opposed_momentum += update.opposed_momentum as u64;
    counters.local_base_norm_sum += update.base_norm;
    counters.local_applied_norm_sum += update.applied_norm;
    counters.local_boosted += u64::from(update.gain > 1.0);
    counters.local_damped += u64::from(update.gain < 1.0);
    track_rms(counters, tile, update.max_rms);
}

/// Raises `tile`'s running maximum master RMS; a NaN stays visible to state validation.
pub(super) fn track_rms(counters: &mut Counters, tile: usize, max_rms: f64) {
    // f64 like every other float counter: connected.json and report.json must print it identically.
    let maximum = &mut counters.master_rms_max[tile];
    if max_rms.is_nan() || max_rms > *maximum {
        *maximum = max_rms;
    }
}
