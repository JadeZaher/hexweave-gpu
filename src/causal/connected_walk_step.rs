//! A walk decision's route step inside its tile's pass-4 lease; see CONNECTED.md §Walk routes.

use super::super::connected_config::Options;
use super::super::connected_state::State;
use super::super::connected_store::Lease;
use super::super::connected_update::{apply, Mode};
use super::super::routing;
use super::super::tile_gradients::TileGradients;
use super::Move;
use anyhow::Result;

/// A walk decision taken at a tile, with the route rate and the wave's mean advantage.
pub(in crate::causal) type RouteStep<'a> = (&'a Move, f64, f32);

/// The walk decision's policy-gradient step on its executed distribution (CONNECTED.md §Walk
/// routes), scored on the frozen tile before it changes; counted as a route update.
pub(in crate::causal) fn route_step(
    state: &mut State,
    lease: &mut Lease,
    (decided, rate, advantage): RouteStep,
    gain: f32,
    options: &Options,
) -> Result<()> {
    let mean = &decided.mean;
    let mut gradient = TileGradients::zeros(state.geometry, state.topology, decided.tile)?;
    routing::policy_on(
        lease.tile(),
        (&mean.output, &mean.latent, &mean.history),
        &decided.executed,
        decided.slot,
        advantage,
        &mut gradient,
    )?;
    let (tile, latents) = lease.parts_mut()?;
    let update = apply(
        tile,
        latents,
        &gradient,
        rate,
        gain,
        options,
        Mode::RouteOnly,
    )?;
    super::super::connected_lane_apply::count_route(&mut state.counters, decided.tile, &update);
    Ok(())
}
