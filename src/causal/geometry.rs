use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

#[path = "geometry_turn.rs"]
mod turn;
pub(super) use turn::WEDGES;
#[path = "geometry_topology.rs"]
mod topology;
pub(super) use topology::{tiles_of, Topology, MAX_RADIUS};
#[cfg(test)]
#[path = "geometry_suite.rs"]
mod suite;
#[cfg(test)]
pub(super) use suite::{mesh, turn, unturn, START_TILE, TILES};

pub(super) const VOCAB: usize = 256;
/// Smallest width run so far (the fixture); heads, rope and the trace rows were never exercised below it.
pub(super) const MIN_WIDTH: usize = 16;
/// Widest admissible tile: `width x width` stays inside the matrix bound.
pub(super) const MAX_WIDTH: usize = 1024;
/// Longest prefix a shape may hold: the candidate's, and below the 4096-entry rope table.
pub(super) const MAX_CONTEXT: usize = 1024;
/// Largest ternary matrix, in entries.
pub(super) const MAX_MATRIX_ENTRIES: usize = 1_048_576;
pub(super) const VISITS: usize = 4;
pub(super) const MATRIX_COUNT: usize = 11;

/// Most route actions any tile has: six neighbours plus halt (the centre, at every radius).
pub(super) const MAX_ROUTES: usize = 7;
pub(super) const EVIDENCE_RULE: &str = "threshold-one-canonical-zero-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Geometry {
    pub width: usize,
    pub ffn: usize,
    pub heads: usize,
    pub context: usize,
}

#[derive(Debug, Serialize)]
pub(super) struct Ledger {
    pub coefficients: usize,
    pub shared_coefficients: usize,
    pub largest_tile_coefficients: usize,
    pub stored_weight_bytes: usize,
    pub prefix_bytes: usize,
    pub replay_scratch_bytes: usize,
    pub anchor_core_payload_bound: usize,
    pub predictor_phase_payload_bound: usize,
    pub predictor_joint_pair_cap: usize,
    pub predictor_joint_signed_candidates_per_batch: usize,
    pub predictor_joint_candidate_pair_terms_per_batch: usize,
    pub tile_io_reserve_bytes: usize,
    pub physical_admission: bool,
}

impl Geometry {
    /// The smallest verified shape (tests and fixtures).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn fixture() -> Self {
        Self {
            width: 16,
            ffn: 48,
            heads: 2,
            context: 8,
        }
    }

    pub fn candidate() -> Self {
        Self {
            width: 128,
            ffn: 384,
            heads: 4,
            context: 1024,
        }
    }

    /// Admissible shape: dial rules (`check_dials`) and every tile matrix within the ternary bound
    /// at the largest route count any radius has (the centre's six neighbours plus halt).
    pub fn validate(self) -> Result<()> {
        self.shapes_with(MAX_ROUTES)?;
        Ok(())
    }

    /// Per-dial rules; the rationale for each bound is in CONNECTED.md §Geometry settings.
    fn check_dials(self) -> Result<()> {
        let Self {
            width,
            ffn,
            heads,
            context,
        } = self;
        ensure!(
            (MIN_WIDTH..=MAX_WIDTH).contains(&width),
            "geometry width must be in {MIN_WIDTH}..={MAX_WIDTH}, got {width}"
        );
        ensure!(
            heads >= 1 && width % heads == 0,
            "geometry heads ({heads}) must divide width ({width})"
        );
        ensure!(
            (width / heads) % 2 == 0,
            "geometry head width {} (width / heads) must be even for rotary pairs",
            width / heads
        );
        ensure!(
            (width..=MAX_MATRIX_ENTRIES).contains(&ffn),
            "geometry ffn ({ffn}) must be at least width ({width}) and fit the matrix bound"
        );
        ensure!(
            (1..=MAX_CONTEXT).contains(&context),
            "geometry context must be in 1..={MAX_CONTEXT}, got {context}"
        );
        Ok(())
    }

    /// MXFP4 rotates 128-value blocks (`mxfp4::hadamard_128`), so every matrix length must be a
    /// multiple of 128: width and ffn both, since the FFN matrices are `3 x ffn`.
    pub fn require_mxfp4(self) -> Result<()> {
        ensure!(
            self.width % 128 == 0 && self.ffn % 128 == 0,
            "MXFP4 (precision fp4) needs width and ffn to be multiples of 128 for its 128-value Hadamard rotation; got width {} and ffn {}",
            self.width,
            self.ffn
        );
        Ok(())
    }

    pub fn features(self) -> usize {
        3 * self.width + 2
    }

    /// Matrix shapes of tile `id` of `topology`.
    pub fn shapes(self, topology: &Topology, id: usize) -> Result<[(usize, usize); MATRIX_COUNT]> {
        self.shapes_with(topology.routes(id)?)
    }

    /// Matrix shapes of a tile with `r` route actions.
    fn shapes_with(self, r: usize) -> Result<[(usize, usize); MATRIX_COUNT]> {
        self.check_dials()?;
        let (d, m) = (self.width, self.ffn);
        let shapes = [
            (d, d),
            (d, d),
            (d, d),
            (d, d),
            (m, d),
            (m, d),
            (d, m),
            (3, m),
            (r, 2 * d),
            (d, 2 * d),
            (2 * d + r, d),
        ];
        for (rows, cols) in shapes {
            ensure!(
                (1..=MAX_MATRIX_ENTRIES).contains(&(rows * cols)),
                "matrix {rows}x{cols} exceeds the {MAX_MATRIX_ENTRIES}-entry ternary bound"
            );
        }
        Ok(shapes)
    }

    pub fn tile_coefficients(self, topology: &Topology, id: usize) -> Result<usize> {
        self.validate()?;
        Ok(self.shapes(topology, id)?.iter().map(|(r, c)| r * c).sum())
    }

    pub fn ledger(self, topology: &Topology, length: usize) -> Result<Ledger> {
        self.validate()?;
        ensure!(
            (1..=self.context).contains(&length),
            "invalid ledger prefix length"
        );
        // The centre tile has the most route actions (six neighbours plus halt) at any radius.
        let (d, m, h, l, r) = (
            self.width,
            self.ffn,
            self.heads,
            length,
            topology.routes(topology.start())?,
        );
        let shared = VOCAB * d + d * self.features();
        let tile = self.tile_coefficients(topology, topology.start())?;
        let mut total = shared;
        for id in 0..topology.tiles() {
            total += self.tile_coefficients(topology, id)?;
        }
        let prefix = 4 * l * d + 5 * l;
        let scratch = 4 * (2 * h * d + 2 * h * l + 9 * m + 64 * d + 8 * r + 4);
        let history = 8 * (4 * (self.features() + d) + 80) + 16;
        let anchor = shared / 4
            + 2 * shared
            + tile / 4
            + 6 * tile
            + 4 * VOCAB * d
            + prefix
            + 8 * VISITS * d
            + 32 * VISITS
            + 8 * d
            + 4 * l * d
            + 8 * VOCAB
            + scratch
            + history;
        let predictor_weights = d * self.features();
        let predictor = shared.div_ceil(4)
            + 2 * predictor_weights.div_ceil(4)
            + predictor_weights
            + history
            + 4 * (4 * (self.features() + d) + 80)
            + 16 * d
            + 48 * d
            + 8 * d
            + d
            + 16 * d
            + 4096
            + prefix
            + 8 * VISITS * d
            + 32 * VISITS
            + 8 * d;
        Ok(Ledger {
            coefficients: total,
            shared_coefficients: shared,
            largest_tile_coefficients: tile,
            stored_weight_bytes: total / 4,
            prefix_bytes: prefix,
            replay_scratch_bytes: scratch,
            anchor_core_payload_bound: anchor,
            predictor_phase_payload_bound: predictor,
            predictor_joint_pair_cap: 4,
            predictor_joint_signed_candidates_per_batch: 2 * predictor_weights,
            predictor_joint_candidate_pair_terms_per_batch: 8 * predictor_weights,
            tile_io_reserve_bytes: 2 * (tile / 4 + 2 * tile) + 4096,
            physical_admission: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Geometry, Topology};

    /// Every admitted radius: (radius, tiles, centre id).
    #[test]
    fn hex_mesh_is_symmetric_connected_and_centred() -> anyhow::Result<()> {
        for (radius, tiles, centre) in [(1, 7, 3), (2, 19, 9), (3, 37, 18)] {
            let topology = Topology::of(radius)?;
            assert_eq!((topology.tiles(), topology.start()), (tiles, centre));
            check_mesh(topology)?;
        }
        Ok(())
    }

    fn check_mesh(topology: &Topology) -> anyhow::Result<()> {
        let (mesh, radius) = (topology.mesh(), topology.radius() as i32);
        let centre = mesh.coordinates()[topology.start()];
        assert_eq!((centre.q, centre.r), (0, 0));
        let mut reached = vec![false; mesh.len()];
        let mut frontier = vec![topology.start()];
        reached[topology.start()] = true;
        while let Some(id) = frontier.pop() {
            for next in mesh.neighbors(id)? {
                assert!(
                    mesh.neighbors(next)?.contains(&id),
                    "asymmetric {id}-{next}"
                );
                if !std::mem::replace(&mut reached[next], true) {
                    frontier.push(next);
                }
            }
        }
        assert!(reached.iter().all(|&tile| tile), "unreachable tile");
        for (id, point) in mesh.coordinates().iter().enumerate() {
            // Interior tiles have six neighbours; outer-ring corners three, edges four.
            let ring = [point.q, point.r, -point.q - point.r].map(i32::abs);
            let corner = ring.iter().filter(|&&value| value == radius).count() == 2;
            let expected = match ring.into_iter().max() {
                Some(distance) if distance < radius => 6,
                _ if corner => 3,
                _ => 4,
            };
            assert_eq!(mesh.neighbors(id)?.len(), expected, "tile {id}");
            assert_eq!(topology.routes(id)?, expected + 1);
            let shapes = Geometry::candidate().shapes(topology, id)?;
            assert_eq!(shapes[8].0, expected + 1);
        }
        Ok(())
    }
}
