//! Shared loader of the read-only checkpoint probes: snapshot, load, run, prove nothing changed.

use super::super::connected_state::State;
use super::super::connected_store::Store;
use super::super::core_config::{Config, Data};
use super::super::core_corpus::Corpus;
use super::super::geometry::{Geometry, Topology};
use super::super::{connected_checkpoint, tuning};
use super::{fingerprint, io};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

/// A checkpoint snapshot loaded for a read-only probe; `run` proves nothing changed.
pub(super) struct Opened {
    state: State,
    store: Store,
    corpus: Corpus,
    snapshot: std::path::PathBuf,
    hash: String,
    scratch: io::Scratch,
    geometry: Geometry,
    topology: &'static Topology,
    label: &'static str,
}

/// Snapshots the named checkpoint into owned scratch and loads it (store, state, corpus).
pub(super) fn open(
    config: &Config,
    checkpoint: &str,
    geometry: Geometry,
    label: &'static str,
) -> Result<Opened> {
    open_with(config, checkpoint, geometry, label, false)
}

/// `open`, optionally with a train-only corpus whose held-out file is never read.
pub(super) fn open_with(
    config: &Config,
    checkpoint: &str,
    geometry: Geometry,
    label: &'static str,
    train_only: bool,
) -> Result<Opened> {
    let options = config
        .connected
        .with_context(|| format!("{label} requires connected options"))?;
    let Data::Corpus {
        root,
        manifest_sha256: manifest,
        window,
        ..
    } = &config.data
    else {
        anyhow::bail!("{label} requires a corpus checkpoint");
    };
    let scratch = io::Scratch::new()?;
    let source = io::checkpoint_path(&config.out, checkpoint)?;
    let topology = config.topology()?;
    connected_checkpoint::check_tile_count(&source, topology)?;
    let snapshot = scratch.path.join("checkpoints").join(checkpoint);
    let hash = io::snapshot(&source, &snapshot, geometry, topology)?;
    tuning::install(config.knobs());
    let identity = config.identity()?;
    let loaded = connected_checkpoint::load(
        &snapshot,
        &scratch.path,
        geometry,
        topology,
        &identity,
        options.workers,
    )?;
    let state = State::restore(&loaded.payloads, geometry, topology, config.seed)?;
    ensure!(
        state.anchors == loaded.anchors && state.options.with_paging(&options) == options,
        "{label} state/options mismatch"
    );
    ensure!(
        &state.cursor.data.manifest_sha256 == manifest,
        "{label} corpus mismatch"
    );
    let window = (*window).max(32);
    let corpus = match train_only {
        true => Corpus::open_train(root, manifest, window)?,
        false => Corpus::open(root, manifest, window)?,
    };
    Ok(Opened {
        state,
        store: loaded.store,
        corpus,
        snapshot,
        hash,
        scratch,
        geometry,
        topology,
        label,
    })
}

impl Opened {
    /// Runs `measure`, refuses any change to the state fingerprint or snapshot, removes the
    /// scratch and stamps the report with the checkpoint name and anchors.
    pub(super) fn run(
        mut self,
        checkpoint: &str,
        measure: impl FnOnce(&State, &mut Store, &Corpus) -> Result<Value>,
    ) -> Result<Value> {
        let before = fingerprint(&self.state, &mut self.store)?;
        let mut report = measure(&self.state, &mut self.store, &self.corpus)?;
        ensure!(
            before == fingerprint(&self.state, &mut self.store)?
                && self.hash
                    == io::checkpoint_hash(&self.snapshot, self.geometry, self.topology)?,
            "{} mutated loaded state or snapshot",
            self.label
        );
        self.scratch.remove()?;
        report["checkpoint"] = json!(checkpoint);
        report["anchors"] = json!(self.state.anchors);
        Ok(report)
    }
}
