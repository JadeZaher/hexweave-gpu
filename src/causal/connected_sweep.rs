//! Sweep routes: one fixed Hamiltonian path over the mesh; see CONNECTED.md §Sweep routes.

use crate::topology::Mesh;
use anyhow::{Context, Result};

/// One path step: the tile and the action that moves to the next tile (None at the end).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Step {
    pub tile: usize,
    pub action: Option<usize>,
}

/// The test suite's sweep path (`Topology::built()`).
#[cfg(test)]
pub(super) fn path() -> &'static [Step] {
    super::geometry::Topology::built().path()
}

/// The sweep path of `mesh` from `start` (the topology owns the result).
pub(super) fn build(mesh: &Mesh, start: usize) -> Result<Vec<Step>> {
    let order =
        ring_order(mesh, start).context("a hex mesh has a ring-ordered Hamiltonian path")?;
    (0..order.len())
        .map(|depth| {
            let tile = order[depth];
            let action = match order.get(depth + 1) {
                Some(next) => {
                    let neighbours = mesh.neighbors(tile)?;
                    let position = neighbours.iter().position(|id| id == next);
                    Some(position.context("sweep steps are adjacent")?)
                }
                None => None,
            };
            Ok(Step { tile, action })
        })
        .collect()
}

/// Hex distance from the centre.
pub(super) fn ring(mesh: &Mesh, tile: usize) -> i32 {
    let point = mesh.coordinates()[tile];
    point
        .q
        .abs()
        .max(point.r.abs())
        .max((point.q + point.r).abs())
}

/// Centre first, then every tile of ring k before any of ring k + 1, found by backtracking.
fn ring_order(mesh: &Mesh, start: usize) -> Option<Vec<usize>> {
    let mut order = vec![start];
    let mut seen = vec![false; mesh.len()];
    seen[start] = true;
    extend(mesh, &mut order, &mut seen).then_some(order)
}

/// Depth-first extension of `order` to every tile, adjacent steps only, inner rings first.
fn extend(mesh: &Mesh, order: &mut Vec<usize>, seen: &mut [bool]) -> bool {
    if order.len() == mesh.len() {
        return true;
    }
    let innermost = (0..mesh.len())
        .filter(|&tile| !seen[tile])
        .map(|tile| ring(mesh, tile))
        .min();
    let last = *order.last().expect("order starts at the centre");
    for next in mesh.neighbors(last).unwrap_or_default() {
        if seen[next] || Some(ring(mesh, next)) != innermost {
            continue;
        }
        seen[next] = true;
        order.push(next);
        if extend(mesh, order, seen) {
            return true;
        }
        order.pop();
        seen[next] = false;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::ring;
    use crate::causal::execution::destination;
    use crate::causal::geometry::Topology;

    /// Every admitted radius: each tile once, adjacent actions, inner rings first.
    #[test]
    fn sweep_path_visits_every_tile_once_by_adjacent_actions() -> anyhow::Result<()> {
        for radius in 1..=3 {
            let topology = Topology::of(radius)?;
            let (mesh, steps) = (topology.mesh(), topology.path());
            assert_eq!(
                (steps.len(), steps[0].tile),
                (topology.tiles(), topology.start())
            );
            let mut seen = vec![false; topology.tiles()];
            for (depth, step) in steps.iter().enumerate() {
                assert!(
                    !std::mem::replace(&mut seen[step.tile], true),
                    "repeat {}",
                    step.tile
                );
                let next = destination(mesh, step.tile, step.action)?;
                assert_eq!(next, steps.get(depth + 1).map(|following| following.tile));
            }
            assert!(seen.iter().all(|&tile| tile));
            let rings: Vec<i32> = steps.iter().map(|step| ring(mesh, step.tile)).collect();
            assert!(
                rings.windows(2).all(|pair| pair[0] <= pair[1]),
                "radius {radius}"
            );
        }
        Ok(())
    }

    /// The radius-1 and radius-2 paths every existing run trained on.
    #[test]
    fn existing_sweep_paths_are_pinned() -> anyhow::Result<()> {
        let tiles = |radius| -> anyhow::Result<Vec<usize>> {
            Ok(Topology::of(radius)?
                .path()
                .iter()
                .map(|s| s.tile)
                .collect())
        };
        assert_eq!(tiles(1)?, [3, 0, 1, 4, 6, 5, 2]);
        let nineteen = [
            9, 4, 5, 10, 14, 13, 8, 3, 0, 1, 2, 6, 11, 15, 18, 17, 16, 12, 7,
        ];
        assert_eq!(tiles(2)?, nineteen);
        Ok(())
    }
}
