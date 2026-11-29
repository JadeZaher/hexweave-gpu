//! Sweep routes: one fixed Hamiltonian path over the mesh; see CONNECTED.md §Sweep routes.

use super::geometry::{mesh, START_TILE, TILES};
use std::sync::OnceLock;

/// One path step: the tile and the action that moves to the next tile (None at the end).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Step {
    pub tile: usize,
    pub action: Option<usize>,
}

/// The sweep path for the compiled mesh, built once per process.
pub(super) fn path() -> &'static [Step; TILES] {
    static PATH: OnceLock<[Step; TILES]> = OnceLock::new();
    PATH.get_or_init(|| {
        let order = ring_order().expect("a hex mesh has a ring-ordered Hamiltonian path");
        std::array::from_fn(|depth| {
            let tile = order[depth];
            let action = order.get(depth + 1).map(|next| {
                let neighbours = mesh().neighbors(tile).expect("path tile is in the mesh");
                neighbours.iter().position(|id| id == next).expect("steps are adjacent")
            });
            Step { tile, action }
        })
    })
}

/// Hex distance from the centre.
fn ring(tile: usize) -> i32 {
    let point = mesh().coordinates()[tile];
    point.q.abs().max(point.r.abs()).max((point.q + point.r).abs())
}

/// Centre first, then every tile of ring k before any of ring k + 1, found by backtracking.
fn ring_order() -> Option<Vec<usize>> {
    let mut order = vec![START_TILE];
    let mut seen = [false; TILES];
    seen[START_TILE] = true;
    extend(&mut order, &mut seen).then_some(order)
}

/// Depth-first extension of `order` to every tile, adjacent steps only, inner rings first.
fn extend(order: &mut Vec<usize>, seen: &mut [bool; TILES]) -> bool {
    if order.len() == TILES {
        return true;
    }
    let innermost = (0..TILES).filter(|&tile| !seen[tile]).map(ring).min();
    let last = *order.last().expect("order starts at the centre");
    for next in mesh().neighbors(last).unwrap_or_default() {
        if seen[next] || Some(ring(next)) != innermost {
            continue;
        }
        seen[next] = true;
        order.push(next);
        if extend(order, seen) {
            return true;
        }
        order.pop();
        seen[next] = false;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::{path, ring, START_TILE, TILES};
    use crate::causal::execution::destination;
    use crate::causal::geometry::mesh;

    #[test]
    fn sweep_path_visits_every_tile_once_by_adjacent_actions() -> anyhow::Result<()> {
        let steps = path();
        assert_eq!(steps[0].tile, START_TILE);
        let mut seen = [false; TILES];
        for (depth, step) in steps.iter().enumerate() {
            assert!(!std::mem::replace(&mut seen[step.tile], true), "repeat {}", step.tile);
            let next = destination(mesh(), step.tile, step.action)?;
            assert_eq!(next, steps.get(depth + 1).map(|following| following.tile));
        }
        assert!(seen.iter().all(|&tile| tile));
        // Centre, then inner ring, then outer ring.
        let rings: Vec<i32> = steps.iter().map(|step| ring(step.tile)).collect();
        assert!(rings.windows(2).all(|pair| pair[0] <= pair[1]));
        Ok(())
    }
}
