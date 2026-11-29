//! Six-fold mesh rotation `rot` about the centre tile and the six wedge groups it permutes;
//! see CONNECTED.md §Walk routes and docs/HONEY-GROUPS.md §2.1, §15.7.

use super::{mesh, TILES};
use crate::topology::{Axial, Mesh};
use anyhow::{ensure, Context, Result};
use std::sync::OnceLock;

/// Wedge groups around the centre (one per 60° sector).
pub(in crate::causal) const WEDGES: usize = 6;

/// One 60° turn about the origin in axial coordinates: cube (x, y, z) -> (-z, -x, -y).
fn turned(point: Axial) -> Axial {
    Axial {
        q: -point.r,
        r: point.q + point.r,
    }
}

/// `rot` on `mesh`: entry `t` is the id of tile t's image under one turn.
pub(in crate::causal) fn rotation(mesh: &Mesh) -> Result<Vec<usize>> {
    let points = mesh.coordinates();
    points
        .iter()
        .map(|&point| {
            let image = turned(point);
            points
                .iter()
                .position(|&other| other == image)
                .context("hex mesh is not closed under rotation")
        })
        .collect()
}

/// Wedge of every tile: w such that rot^-w carries it into sector 0 = {q > 0, r >= 0} (an
/// inner tile, its outer corner and the next outer edge tile in the turn direction); None at
/// the centre.
pub(in crate::causal) fn wedges(mesh: &Mesh) -> Vec<Option<usize>> {
    mesh.coordinates()
        .iter()
        .map(|&point| {
            let mut current = point;
            for wedge in 0..WEDGES {
                if current.q > 0 && current.r >= 0 {
                    return Some(wedge);
                }
                // Five more turns undo one: rot^-1 = rot^5.
                current = (0..WEDGES - 1).fold(current, |p, _| turned(p));
            }
            None
        })
        .collect()
}

/// The compiled mesh's `rot` table and wedges, built and checked once per process.
fn tables() -> &'static ([usize; TILES], [Option<usize>; TILES]) {
    static TABLES: OnceLock<([usize; TILES], [Option<usize>; TILES])> = OnceLock::new();
    TABLES.get_or_init(|| {
        let rotation = rotation(mesh()).expect("hex mesh rotation");
        check(mesh(), &rotation).expect("rotation is a mesh automorphism");
        let wedges = wedges(mesh());
        (
            std::array::from_fn(|t| rotation[t]),
            std::array::from_fn(|t| wedges[t]),
        )
    })
}

/// `rot^k(tile)` on the compiled mesh, k taken mod 6.
pub(in crate::causal) fn turn(tile: usize, k: usize) -> usize {
    (0..k % WEDGES).fold(tile, |t, _| tables().0[t])
}

/// `rot^-k(tile)` on the compiled mesh.
pub(in crate::causal) fn unturn(tile: usize, k: usize) -> usize {
    turn(tile, WEDGES - k % WEDGES)
}

/// The wedge of a compiled-mesh tile; None for the centre.
pub(in crate::causal) fn wedge(tile: usize) -> Option<usize> {
    tables().1[tile]
}

/// Checks `rotation` is an automorphism of `mesh`: a permutation of order 6 fixing only the
/// centre that maps neighbours to neighbours.
pub(in crate::causal) fn check(mesh: &Mesh, rotation: &[usize]) -> Result<()> {
    let count = mesh.len();
    let mut seen = vec![false; count];
    for &image in rotation {
        ensure!(
            image < count && !std::mem::replace(&mut seen[image], true),
            "not a permutation"
        );
    }
    let centre = count / 2;
    for tile in 0..count {
        let fixed = rotation[tile] == tile;
        ensure!(fixed == (tile == centre), "rotation fixes tile {tile}");
        let orbit = (0..WEDGES).fold(tile, |t, _| rotation[t]);
        ensure!(orbit == tile, "rotation order is not 6 at {tile}");
        for next in mesh.neighbors(tile)? {
            ensure!(
                mesh.neighbors(rotation[tile])?.contains(&rotation[next]),
                "rotation breaks adjacency {tile}-{next}"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{check, rotation, wedges, WEDGES};
    use crate::topology::Mesh;

    #[test]
    fn rotation_is_a_mesh_automorphism_cycling_the_wedges() -> anyhow::Result<()> {
        // (radius, tiles per wedge): both built meshes, whatever this binary compiles.
        for (radius, per_wedge) in [(1, 1), (2, 3)] {
            let mesh = Mesh::new(radius)?;
            let rot = rotation(&mesh)?;
            check(&mesh, &rot)?;
            let wedges = wedges(&mesh);
            assert_eq!(wedges[mesh.len() / 2], None, "centre is in no wedge");
            for wedge in 0..WEDGES {
                let members = wedges.iter().filter(|&&w| w == Some(wedge)).count();
                assert_eq!(members, per_wedge, "radius {radius} wedge {wedge}");
            }
            for tile in (0..mesh.len()).filter(|&t| t != mesh.len() / 2) {
                let next = wedges[tile].map(|w| (w + 1) % WEDGES);
                assert_eq!(wedges[rot[tile]], next, "rot cycles wedges at {tile}");
            }
            // A wedge is connected and holds one inner-ring tile.
            for tile in 0..mesh.len() {
                let point = mesh.coordinates()[tile];
                let ring = point
                    .q
                    .abs()
                    .max(point.r.abs())
                    .max((point.q + point.r).abs());
                if ring == 2 {
                    let joined = mesh
                        .neighbors(tile)?
                        .iter()
                        .any(|&n| wedges[n] == wedges[tile] && n != tile);
                    assert!(joined, "outer tile {tile} touches its wedge");
                }
            }
        }
        Ok(())
    }
}
