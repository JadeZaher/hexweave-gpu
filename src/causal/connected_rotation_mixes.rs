//! W0 weight-mixture measurement for the rotation probe (`--mixes`); see CONNECTED.md
//! §Rotation probe and docs/HONEY-GROUPS.md §22. Frozen and read-only: mean tiles are derived
//! copies of two checked-out tiles and never reach the store.

use crate::causal::connected_anchor::Trace;
use crate::causal::connected_state::State;
use crate::causal::connected_store::Store;
use crate::causal::connected_sweep::path;
use crate::causal::connected_tile_wave::Window;
use crate::causal::geometry::TILES;
use crate::causal::store_api::TileStore;
use crate::causal::tile::Tile;
use anyhow::Result;
use serde_json::{json, Value};

#[path = "connected_rotation_mean.rs"]
mod mean;
use mean::Slot;
pub(in crate::causal) use mean::Tiles;

/// Path distance of the far-pair control.
pub(super) const FAR: usize = 9;

/// First steps of the far pairs (kept when `j + FAR` is on the path).
pub(super) const FAR_STARTS: [usize; 6] = [0, 2, 4, 6, 8, 10];

/// Variants per consecutive pair, in `near_variants` order.
pub(super) const NEAR_KEYS: [&str; 5] =
    ["mean_once", "mean_twice", "a_twice", "b_twice", "mean_both"];

/// Variants per far pair, in `far_variants` order.
const FAR_KEYS: [&str; 3] = ["mean_both", "a_both", "b_both"];

/// Positions' windows, frozen traces and the revisions the unreplaced pass read under.
pub(super) struct Pass<'a> {
    pub windows: &'a [Window],
    pub traces: &'a [Trace],
    pub revisions: [u64; TILES],
}

/// One replacement: states enter `start` from the unreplaced trace; `edits` list the tiles run
/// at a step instead of its path tile (empty: step skipped).
struct Variant {
    start: usize,
    edits: Vec<(usize, Vec<Slot>)>,
    states: Vec<Vec<f32>>,
}

impl Variant {
    fn new(traces: &[Trace], start: usize, edits: Vec<(usize, Vec<Slot>)>) -> Self {
        let states = traces
            .iter()
            .map(|t| t.frames[start].input.clone())
            .collect();
        Self {
            start,
            edits,
            states,
        }
    }

    fn edit(&self, step: usize) -> Option<Vec<Slot>> {
        self.edits
            .iter()
            .find(|(s, _)| *s == step)
            .map(|(_, slots)| slots.clone())
    }

    fn live(&self, step: usize) -> bool {
        self.start <= step && self.edit(step).is_none()
    }
}

/// One tile visit of every state, re-reading memory at the state as the unreplaced pass did.
fn advance(probe: &mut State, ctx: &Pass, states: &mut [Vec<f32>], tile: &Tile) -> Result<()> {
    let options = probe.options;
    for (index, state) in states.iter_mut().enumerate() {
        let memory = &ctx.windows[index].prefix.memory;
        let history = if options.memory_kind.is_records() {
            crate::causal::connected_reach::anchor_read(
                probe,
                state,
                tile.id,
                &ctx.revisions,
                &options,
            )?
        } else {
            crate::causal::connected_trace::read_tile(tile, state)?.history
        };
        *state = tile.forward(state, memory, &history)?.output;
    }
    Ok(())
}

/// Runs the variants tile-major to the end of the path; their summed readout losses.
fn run(
    probe: &mut State,
    store: &mut Store,
    ctx: &Pass,
    tiles: &Tiles,
    variants: &mut [Variant],
) -> Result<Vec<f64>> {
    let first = variants.iter().map(|v| v.start).min().unwrap_or(TILES);
    for step in first..TILES {
        for variant in variants.iter_mut().filter(|v| v.start <= step) {
            for slot in variant.edit(step).unwrap_or_default() {
                advance(probe, ctx, &mut variant.states, tiles.get(slot))?;
            }
        }
        if variants.iter().any(|v| v.live(step)) {
            store.read(path()[step].tile, |tile| {
                for variant in variants.iter_mut().filter(|v| v.live(step)) {
                    advance(probe, ctx, &mut variant.states, tile)?;
                }
                Ok(())
            })?;
        }
    }
    variants
        .iter()
        .map(|v| {
            v.states
                .iter()
                .zip(ctx.windows)
                .map(|(s, w)| Ok(f64::from(probe.shared.task(s, w.target)?.loss)))
                .sum()
        })
        .collect()
}

/// Consecutive pair (j, j+1): mean once, mean twice, A twice, B twice, mean at both steps.
pub(super) fn near_losses(
    probe: &mut State,
    store: &mut Store,
    ctx: &Pass,
    tiles: &Tiles,
    j: usize,
) -> Result<Vec<f64>> {
    use Slot::{MeanA, MeanB, A, B};
    let make = |first: Vec<Slot>, second: Vec<Slot>| {
        Variant::new(ctx.traces, j, vec![(j, first), (j + 1, second)])
    };
    let mut variants = [
        make(vec![MeanA], vec![]),
        make(vec![MeanA, MeanA], vec![]),
        make(vec![A, A], vec![]),
        make(vec![B, B], vec![]),
        make(vec![MeanA], vec![MeanB]),
    ];
    run(probe, store, ctx, tiles, &mut variants)
}

/// Far pair (j, j + FAR): both steps stay, each runs the mean tile, A or B.
pub(super) fn far_losses(
    probe: &mut State,
    store: &mut Store,
    ctx: &Pass,
    tiles: &Tiles,
    j: usize,
) -> Result<Vec<f64>> {
    use Slot::{MeanA, MeanB, A, B};
    let make = |first: Slot, second: Slot| {
        Variant::new(
            ctx.traces,
            j,
            vec![(j, vec![first]), (j + FAR, vec![second])],
        )
    };
    let mut variants = [make(MeanA, MeanB), make(A, A), make(B, B)];
    run(probe, store, ctx, tiles, &mut variants)
}

/// Loss sums over the report half, per consecutive and far pair.
pub(super) struct Mixes {
    near: Vec<Vec<f64>>,
    far: Vec<(usize, Vec<f64>)>,
}

impl Mixes {
    pub fn new() -> Self {
        let far = FAR_STARTS
            .iter()
            .filter(|j| *j + FAR < TILES)
            .map(|j| (*j, vec![0.0; FAR_KEYS.len()]));
        Self {
            near: vec![vec![0.0; NEAR_KEYS.len()]; TILES - 1],
            far: far.collect(),
        }
    }

    /// Adds one batch; at most the store's residency plus two tile copies and the derived mean.
    pub fn add(
        &mut self,
        probe: &mut State,
        store: &mut Store,
        (windows, traces): (&[Window], &[Trace]),
    ) -> Result<()> {
        let ctx = Pass {
            windows,
            traces,
            revisions: std::array::from_fn(|id| store.slots[id].meta.revision),
        };
        for (j, sums) in self.near.iter_mut().enumerate() {
            let tiles = Tiles::load(store, path()[j].tile, path()[j + 1].tile)?;
            sums.iter_mut()
                .zip(near_losses(probe, store, &ctx, &tiles, j)?)
                .for_each(|(s, l)| *s += l);
        }
        for (j, sums) in &mut self.far {
            let tiles = Tiles::load(store, path()[*j].tile, path()[*j + FAR].tile)?;
            sums.iter_mut()
                .zip(far_losses(probe, store, &ctx, &tiles, *j)?)
                .for_each(|(s, l)| *s += l);
        }
        Ok(())
    }

    /// The `mixes` block; `skips` are the probe's identity-skip rows for the same positions.
    pub fn report(&self, count: f64, unreplaced: f64, skips: &[Value]) -> Value {
        let skip = |step: usize| {
            skips
                .iter()
                .find(|s| s["step"] == step)
                .map_or(Value::Null, |s| s["identity_skip_loss"].clone())
        };
        let rows =
            |pairs: Vec<(usize, usize, &Vec<f64>)>, keys: &[&str]| -> Vec<Value> {
                pairs.into_iter().map(|(j, k, sums)| {
                let mut row = json!({"steps": [j, k], "tiles": [path()[j].tile, path()[k].tile],
                    "unreplaced": unreplaced, "skip_first": skip(j), "skip_second": skip(k)});
                keys.iter().zip(sums).for_each(|(key, sum)| row[*key] = json!(sum / count));
                row
            }).collect()
            };
        let near = rows(
            self.near
                .iter()
                .enumerate()
                .map(|(j, s)| (j, j + 1, s))
                .collect(),
            &NEAR_KEYS,
        );
        let far = rows(
            self.far.iter().map(|(j, s)| (*j, *j + FAR, s)).collect(),
            &FAR_KEYS,
        );
        json!({"far_gap": FAR, "pairs": near, "far_pairs": far,
            "mean": means(&near, &NEAR_KEYS, unreplaced), "far_mean": means(&far, &FAR_KEYS, unreplaced),
            "averaged": "Q K V O G A DOWN CURVE U and P rows [0, 2d) of the FP32 weight views",
            "kept_per_tile": "ROUTER and P route rows (unused on the sweep path)"})
    }
}

/// Means over pairs of each key, and of every available identity-skip loss.
fn means(rows: &[Value], keys: &[&str], unreplaced: f64) -> Value {
    let mut out = json!({"unreplaced": unreplaced});
    for key in keys {
        out[*key] = json!(
            rows.iter().filter_map(|r| r[*key].as_f64()).sum::<f64>() / rows.len().max(1) as f64
        );
    }
    let skips: Vec<f64> = rows
        .iter()
        .flat_map(|r| [&r["skip_first"], &r["skip_second"]])
        .filter_map(Value::as_f64)
        .collect();
    out["skip_one"] = json!(skips.iter().sum::<f64>() / skips.len().max(1) as f64);
    out
}
