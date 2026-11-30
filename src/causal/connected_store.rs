//! Bounded tile ownership and write-back caching; see CONNECTED.md.

use super::connected_store_codec as codec;
use super::geometry::{Geometry, Topology};
use super::tile::Tile;
use super::tuning::Latents;
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[path = "connected_store_access.rs"]
mod access;
#[path = "connected_store_cache.rs"]
mod cache;
#[path = "connected_store_fingerprint.rs"]
mod fingerprint;
#[path = "connected_store_paging.rs"]
mod paging;
#[path = "connected_store_tracking.rs"]
mod tracking;

pub(super) use paging::{Stats, MAX_WRITE_BEHIND};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct TileMeta {
    pub hash: String,
    pub version: u64,
    pub steps: u64,
    pub revision: u64,
}

#[derive(Clone)]
pub(super) struct Slot {
    pub path: PathBuf,
    pub meta: TileMeta,
}

pub(super) struct Lease {
    tile: Tile,
    latents: Latents,
    id: usize,
    source: TileMeta,
    before_trits: Option<Vec<i8>>,
    last_direction: Vec<i8>,
}

impl Lease {
    pub fn tile(&self) -> &Tile {
        &self.tile
    }

    pub fn latents(&self) -> &Latents {
        &self.latents
    }

    pub fn parts_mut(&mut self) -> Result<(&mut Tile, &mut Latents)> {
        if self.before_trits.is_none() {
            self.before_trits = Some(tracking::trits(&self.tile)?);
        }
        Ok((&mut self.tile, &mut self.latents))
    }
}

pub(super) struct Store {
    pub geometry: Geometry,
    /// The run's mesh: one slot per tile.
    pub topology: &'static Topology,
    /// Refuse bundles carrying trace memory (a `memory_kind: records` run).
    pub refuse_traces: bool,
    /// Refuse bundles carrying a deep-row gate (a run without `deep_rows`).
    pub refuse_deep: bool,
    pub precision: super::connected_precision::Precision,
    pub view: super::connected_precision::View,
    pub slots: Vec<Slot>,
    root: PathBuf,
    workers: usize,
    /// Decoded-bundle cap (leased plus idle cached), `workers` unless `set_paging` raises it.
    resident: usize,
    write_behind: usize,
    /// Whether working tile blobs are fsynced (`connected.sync_tiles`; checkpoints always are).
    pub sync: bool,
    /// Whether every tile read verifies sha256 (`connected.verify_tiles`).
    pub verify: bool,
    /// Evict the least recently returned idle tile instead of the coldest (tile-order runs).
    pub recency: bool,
    /// Hash of the working blob this process last wrote per tile (reads of it may skip sha256).
    pub(super) written: Vec<Option<String>>,
    pending: Vec<paging::Pending>,
    heat: Vec<f64>,
    leased: Vec<bool>,
    cached: Vec<Lease>,
    eager: bool,
    poisoned: bool,
    stats: Stats,
}

impl Store {
    #[cfg(test)]
    pub fn new(
        root: &Path,
        geometry: Geometry,
        topology: &'static Topology,
        seed: u64,
        workers: usize,
    ) -> Result<Self> {
        Self::new_precision(
            root,
            geometry,
            topology,
            seed,
            workers,
            super::connected_precision::Precision::Ternary,
        )
    }

    pub fn new_precision(
        root: &Path,
        geometry: Geometry,
        topology: &'static Topology,
        seed: u64,
        workers: usize,
        precision: super::connected_precision::Precision,
    ) -> Result<Self> {
        ensure!(!root.exists(), "connected tile store already exists");
        let mut store = Self::empty(root, geometry, topology, workers)?;
        store.precision = precision;
        store.view = precision.forward_view();
        for id in 0..topology.tiles() {
            let mut tile = Tile::new(geometry, topology, id, seed)?;
            let values = if precision.is_ternary() {
                Vec::new()
            } else {
                super::connected_precision::fresh(&tile)?
            };
            if !precision.is_ternary() {
                super::connected_precision::attach_tile(&mut tile, &values, store.view)?;
            }
            let last_direction = vec![0; geometry.tile_coefficients(topology, id)?];
            store.stats.peak_view_bytes = store
                .stats
                .peak_view_bytes
                .max(tile.weights.as_ref().map_or(0, |w| w.bytes()));
            let slot = store.write(&tile, &values, &last_direction, 0)?;
            store.slots.push(slot);
            store.stats.peak_live = 1;
            store.stats.peak_resident = 1;
        }
        Ok(store)
    }

    fn empty(
        root: &Path,
        geometry: Geometry,
        topology: &'static Topology,
        workers: usize,
    ) -> Result<Self> {
        geometry.validate()?;
        ensure!(
            (1..=4).contains(&workers),
            "connected workers must be 1..=4"
        );
        std::fs::create_dir_all(root)?;
        let tiles = topology.tiles();
        Ok(Self {
            geometry,
            topology,
            refuse_traces: false,
            refuse_deep: false,
            precision: super::connected_precision::Precision::Ternary,
            view: super::connected_precision::View::Fp32,
            slots: Vec::new(),
            root: root.into(),
            workers,
            resident: workers,
            write_behind: 0,
            sync: true,
            verify: true,
            recency: false,
            written: vec![None; tiles],
            pending: Vec::new(),
            heat: vec![0.0; tiles],
            leased: vec![false; tiles],
            cached: Vec::new(),
            eager: false,
            poisoned: false,
            stats: Stats {
                resident_cap: workers,
                ..Stats::default()
            },
        })
    }

    pub fn stats(&self) -> Stats {
        self.stats.clone()
    }

    pub fn quiescent(&self) -> Result<()> {
        ensure!(
            !self.poisoned
                && self.stats.current_live == 0
                && self.slots.len() == self.topology.tiles(),
            "connected store has active leases or is poisoned"
        );
        Ok(())
    }

    pub fn versions(&self) -> Result<Vec<u64>> {
        ensure!(
            !self.poisoned && self.slots.len() == self.topology.tiles(),
            "connected store unavailable"
        );
        Ok(self.slots.iter().map(|slot| slot.meta.version).collect())
    }

    /// Every slot's revision, in tile order.
    pub fn revisions(&self) -> Vec<u64> {
        self.slots.iter().map(|slot| slot.meta.revision).collect()
    }

    pub fn optimizer_steps(&self) -> Result<Vec<u64>> {
        self.versions()?;
        Ok(self.slots.iter().map(|slot| slot.meta.steps).collect())
    }

    fn valid_lease(&self, lease: &Lease) -> Result<usize> {
        let id = lease.id;
        ensure!(
            !self.poisoned && id < self.topology.tiles() && self.leased[id],
            "inactive connected lease"
        );
        ensure!(
            lease.tile.id == id
                && lease.tile.geometry == self.geometry
                && self.slots[id].meta == lease.source,
            "stale connected tile lease"
        );
        Ok(id)
    }

    fn release(&mut self, id: usize) {
        self.leased[id] = false;
        self.stats.current_live -= 1;
        self.residency();
    }

    pub fn abort(&mut self, id: usize) {
        self.poisoned = true;
        if id < self.topology.tiles() && self.leased[id] {
            self.release(id);
        }
    }

    pub fn return_read(&mut self, lease: Lease) -> Result<()> {
        let result = (|| {
            let id = self.valid_lease(&lease)?;
            ensure!(
                lease.before_trits.is_none(),
                "read changed connected tile state"
            );
            Ok(id)
        })();
        match result {
            Ok(id) => self.retain(id, lease),
            Err(error) => {
                self.abort(lease.id);
                Err(error)
            }
        }
    }

    pub fn commit(&mut self, mut lease: Lease) -> Result<()> {
        let result = (|| {
            let id = self.valid_lease(&lease)?;
            ensure!(
                lease.tile.version >= lease.source.version,
                "connected tile version regressed"
            );
            let revision = lease
                .source
                .revision
                .checked_add(1)
                .context("connected revision overflow")?;
            let (transitions, reversals) = tracking::record(&mut lease)?;
            codec::validate(&lease.tile, &lease.latents)?;
            if !self.precision.is_ternary() {
                super::connected_precision::validate_masters(&lease.tile, &lease.latents)?;
                ensure!(
                    self.view == self.precision.forward_view(),
                    "cannot train a quantized diagnostic view"
                );
                let weights = lease
                    .tile
                    .weights
                    .as_ref()
                    .context("missing float committed view")?;
                ensure!(
                    weights.mode == self.view
                        && weights.version == lease.tile.version
                        && weights.matrices.len() == super::geometry::MATRIX_COUNT,
                    "stale float committed view"
                );
                for (view, (_, master)) in weights.matrices.iter().zip(&lease.latents) {
                    match self.view {
                        super::connected_precision::View::Fp32 => {
                            ensure!(*view == master.weights, "stale float committed view");
                        }
                        super::connected_precision::View::Fp4 => {
                            ensure!(
                                view.len() == master.weights.len(),
                                "stale float committed view"
                            );
                            super::norm::finite(view)?;
                        }
                        _ => {
                            ensure!(
                                *view
                                    == super::connected_precision::rounded(
                                        &master.weights,
                                        self.view
                                    )?,
                                "stale float committed view"
                            );
                        }
                    }
                }
            }
            let steps = lease
                .latents
                .iter()
                .map(|(_, state)| state.step)
                .max()
                .unwrap_or(0);
            ensure!(steps >= lease.source.steps, "connected optimizer regressed");
            self.slots[id].meta = TileMeta {
                hash: String::new(),
                version: lease.tile.version,
                steps,
                revision,
            };
            self.stats.trit_transitions += transitions;
            self.stats.trit_reversals += reversals;
            Ok(id)
        })();
        match result {
            Ok(id) => self.retain(id, lease),
            Err(error) => {
                self.abort(lease.id);
                Err(error)
            }
        }
    }
}
