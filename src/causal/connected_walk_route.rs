//! A wave's route, built one tile at a time: the sweep path, or a learned walk decided from the
//! wave's mean tile outputs (no revisits, optional inversion and turn); see CONNECTED.md
//! §Walk routes.

use super::super::geometry::{Geometry, Topology};
use super::super::tile::Tile;
use super::super::{norm, routing};
use super::window::Window;
use super::Steering;
use anyhow::{ensure, Result};

/// Mean decision inputs at one depth: the previous block's router inputs (connected_walk_window).
pub(in crate::causal) struct Mean {
    pub output: Vec<f32>,
    pub heads: Vec<f32>,
    pub latent: Vec<f32>,
    pub history: Vec<f32>,
}

/// One walk decision taken at a tile: the learned slot, the executed distribution its gradient
/// is scored on, and the mean inputs it was decided from.
pub(in crate::causal) struct Move {
    pub tile: usize,
    pub slot: usize,
    pub executed: Vec<f32>,
    pub mean: Mean,
}

/// Per-decision telemetry of one wave route.
#[derive(Clone, Debug, Default)]
pub(in crate::causal) struct Stats {
    pub decisions: u64,
    pub factor_sum: f64,
    pub inverted: u64,
    pub turned: u64,
    /// Largest |centred raw logit| over legal moves of any decision.
    pub logit_max: f64,
    /// The raw (unadjusted, unmasked) argmax destination of the first decision; None for halt.
    pub first: Option<Option<usize>>,
}

/// A wave's route: tiles in order, each tile's action slot (None at the end) and, for walks,
/// the decisions that train the router.
#[derive(Default)]
pub(in crate::causal) struct WaveRoute {
    pub tiles: Vec<usize>,
    pub actions: Vec<Option<usize>>,
    pub moves: Vec<Move>,
    pub stats: Stats,
}

/// One decision's outcome (see `decide`).
pub(in crate::causal) struct Choice {
    pub slot: usize,
    pub next: usize,
    pub executed: Vec<f32>,
    pub factor: f64,
    pub inverted: bool,
    pub turned: bool,
    /// Largest |raw logit - mean legal raw logit| (size of the raw preference).
    pub logit_max: f64,
}

/// The executed tile of each action slot at `tile` under turn k: slot j of the router's frame
/// tile rot^-k(tile) mapped through rot^k; None for halt.
fn targets(topology: &Topology, tile: usize, k: usize) -> Result<Vec<Option<usize>>> {
    let own = topology.mesh().neighbors(topology.unturn(tile, k))?;
    Ok(own
        .into_iter()
        .map(|n| Some(topology.turn(n, k)))
        .chain([None])
        .collect())
}

/// The executed distribution over `logits`' slots: softmax over `legal` slots only (zero
/// elsewhere); under inversion each legal logit is centred and a positive one multiplied by
/// its destination's factor. Also returns the mean factor over legal moves.
pub(in crate::causal) fn executed(
    logits: &[f32],
    legal: &[Option<usize>],
    factors: Option<&[f32]>,
) -> Result<(Vec<f32>, f64)> {
    ensure!(
        logits.len() == legal.len() && legal.iter().any(Option::is_some),
        "walk decision without a legal move"
    );
    let count = legal.iter().flatten().count();
    let centre = legal
        .iter()
        .zip(logits)
        .filter(|(next, _)| next.is_some())
        .map(|(_, l)| f64::from(*l))
        .sum::<f64>()
        / count as f64;
    let mut factor_sum = 0.0;
    let mut values: Vec<f32> = Vec::with_capacity(count);
    for (next, &logit) in legal.iter().zip(logits) {
        let Some(next) = next else { continue };
        values.push(match factors {
            None => logit,
            Some(factors) => {
                factor_sum += f64::from(factors[*next]);
                let centred = (f64::from(logit) - centre) as f32;
                // A disliked move (centred logit <= 0) is never flipped into a favourite.
                if centred > 0.0 {
                    centred * factors[*next]
                } else {
                    centred
                }
            }
        });
    }
    norm::softmax(&mut values)?;
    let mut legal_values = values.into_iter();
    let distribution = legal
        .iter()
        .map(|next| next.and_then(|_| legal_values.next()).unwrap_or(0.0))
        .collect();
    let factor = if factors.is_some() {
        factor_sum / count as f64
    } else {
        1.0
    };
    Ok((distribution, factor))
}

/// One walk decision at `tile`: unvisited targets are legal, halt never is; None when every
/// neighbour is visited. Samples with `random`, or takes the argmax when it is None.
pub(in crate::causal) fn decide(
    steering: &Steering,
    tile: usize,
    logits: &[f32],
    visited: &[bool],
    random: &mut Option<u64>,
) -> Result<Option<Choice>> {
    let targets = targets(steering.topology, tile, steering.turn)?;
    let legal: Vec<Option<usize>> = targets
        .iter()
        .map(|t| t.filter(|&next| !visited[next]))
        .collect();
    if legal.iter().all(Option::is_none) {
        return Ok(None);
    }
    let (distribution, factor) = executed(logits, &legal, steering.factors.as_deref())?;
    let mut slot = routing::choose(&distribution, random)?;
    if legal[slot].is_none() {
        // Rounding of a sampled draw past the last legal mass: the last legal slot.
        slot = legal.iter().rposition(Option::is_some).unwrap_or(slot);
    }
    let plain = match &steering.factors {
        Some(_) => routing::choose(&executed(logits, &legal, None)?.0, &mut None)?,
        None => slot,
    };
    let argmax = routing::choose(&distribution, &mut None)?;
    let legal_logits = || {
        legal
            .iter()
            .zip(logits)
            .filter(|(n, _)| n.is_some())
            .map(|(_, l)| f64::from(*l))
    };
    let centre = legal_logits().sum::<f64>() / legal_logits().count() as f64;
    let logit_max = legal_logits()
        .map(|l| (l - centre).abs())
        .fold(0.0, f64::max);
    let unturned = steering.topology.mesh().neighbors(tile)?;
    Ok(Some(Choice {
        slot,
        next: legal[slot].expect("legal slot"),
        executed: distribution,
        factor,
        inverted: steering.factors.is_some() && argmax != plain,
        turned: unturned.get(slot).copied() != targets[slot],
        logit_max,
    }))
}

/// Builds a wave route one tile at a time: the sweep path (no steering), a walk decided from
/// the previous block's mean inputs, or a route already decided for this block (`fixed`).
pub(in crate::causal) struct Walker {
    topology: &'static Topology,
    steering: Option<Steering>,
    random: Option<u64>,
    visited: Vec<bool>,
    route: WaveRoute,
    inputs: Option<(Geometry, Window)>,
    fixed: Option<(Vec<usize>, Vec<Option<usize>>)>,
}

impl Walker {
    /// A route from the centre; `random` None takes argmax decisions (evaluation).
    pub fn new(
        topology: &'static Topology,
        steering: Option<Steering>,
        random: Option<u64>,
    ) -> Self {
        let mut visited = vec![false; topology.tiles()];
        visited[topology.start()] = true;
        Self {
            topology,
            steering,
            random,
            visited,
            route: WaveRoute {
                tiles: vec![topology.start()],
                ..WaveRoute::default()
            },
            inputs: None,
            fixed: None,
        }
    }

    /// A walk deciding from `window`'s previous-block means.
    pub fn deciding(
        steering: Steering,
        random: Option<u64>,
        window: &Window,
        geometry: Geometry,
    ) -> Self {
        let inputs = Window {
            previous: window.previous.clone(),
            ..Window::default()
        };
        Self {
            inputs: Some((geometry, inputs)),
            ..Self::new(steering.topology, Some(steering), random)
        }
    }

    /// Replays a route already decided for this block.
    pub fn fixed(topology: &'static Topology, route: (Vec<usize>, Vec<Option<usize>>)) -> Self {
        Self {
            fixed: Some(route),
            ..Self::new(topology, None, None)
        }
    }

    /// The tile to run next.
    pub fn current(&self) -> usize {
        *self
            .route
            .tiles
            .last()
            .expect("a route starts at the centre")
    }

    /// After running the current tile: its action and the next tile, or None at the route's end.
    pub fn advance(&mut self, tile: &Tile) -> Result<Option<usize>> {
        let depth = self.route.tiles.len() - 1;
        let path = self.topology.path();
        let action = match (&self.fixed, &self.steering) {
            (Some((tiles, actions)), _) => actions[depth].map(|a| (a, tiles[depth + 1], None)),
            (None, None) => path[depth].action.map(|a| (a, path[depth + 1].tile, None)),
            (None, Some(steering)) if self.route.tiles.len() < steering.visits => {
                let (geometry, inputs) = self.inputs.as_ref().expect("a deciding walk has inputs");
                let mean = inputs.mean(*geometry, depth, tile.routes()?)?;
                let logits = routing::logits(tile, &mean.output, &mean.heads, &mean.history)?;
                if depth == 0 {
                    // Raw argmax over all slots; equal logits take the lowest index.
                    let raw = (0..logits.len())
                        .reduce(|best, i| if logits[i] > logits[best] { i } else { best })
                        .unwrap_or(0);
                    let first = self.topology.mesh().neighbors(tile.id)?.get(raw).copied();
                    self.route.stats.first = Some(first);
                }
                let visited = &self.visited;
                decide(steering, tile.id, &logits, visited, &mut self.random)?
                    .map(|choice| (choice.slot, choice.next, Some((choice, mean))))
            }
            _ => None,
        };
        self.route
            .actions
            .push(action.as_ref().map(|(slot, _, _)| *slot));
        let Some((slot, next, choice)) = action else {
            return Ok(None);
        };
        if let Some((choice, mean)) = choice {
            let stats = &mut self.route.stats;
            stats.decisions += 1;
            stats.factor_sum += choice.factor;
            stats.inverted += u64::from(choice.inverted);
            stats.turned += u64::from(choice.turned);
            stats.logit_max = stats.logit_max.max(choice.logit_max);
            self.route.moves.push(Move {
                tile: tile.id,
                slot,
                executed: choice.executed,
                mean,
            });
        }
        ensure!(!self.visited[next], "walk revisits tile {next}");
        self.visited[next] = true;
        self.route.tiles.push(next);
        Ok(Some(slot))
    }

    /// The finished route.
    pub fn finish(self) -> WaveRoute {
        self.route
    }
}
