//! Owned fresh or resumable connected corpus training; see AGENTS.md.

use super::connected_checkpoint;
use super::connected_config::Options;
use super::connected_state::State;
use super::connected_store::Store;
use super::core_config::{Config, Data};
use super::core_corpus::Corpus;
use super::core_mined::Weights;
use super::execution::TrainingSource;
use super::geometry::{Geometry, Topology, VOCAB};
use super::tuning;
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[path = "connected_log.rs"]
mod log;

/// Provenance of a fresh run's readout bias, named in the report and its first log row.
const READOUT_PRIOR: &str = "corpus-log-unigram";

/// What the trainer's read-only pre-flight established.
pub(super) struct Preflight {
    pub options: Options,
    pub corpus: Corpus,
    pub identity: String,
}

/// Everything `train` checks before it writes: config validation, corpus and manifest, the mined
/// index, the evaluation request, the checkpoint rule (fresh: none present; resume: the newest
/// verifies against the identity, restores, and matches the options and the corpus cursor) and
/// the fresh anchor-zero state. Reads only; `hexweave admit` calls the same function.
pub(super) fn preflight(config: &Config) -> Result<Preflight> {
    config.validate()?;
    let options = config.connected.context("connected options missing")?;
    // The fresh state validates under the run's numerics profile.
    tuning::install(config.knobs());
    let Data::Corpus {
        root,
        manifest_sha256,
        window,
        mined_anchors,
    } = &config.data
    else {
        anyhow::bail!("connected training requires a corpus");
    };
    let mut corpus = Corpus::open(root, manifest_sha256, *window)?;
    if let Some(spec) = mined_anchors {
        let mined = Weights::load(spec, corpus.train_sha256(), corpus.length())?;
        corpus = corpus.with_mined(mined);
    }
    super::connected_eval::validate_request(
        config.eval_spans,
        config.eval_cases,
        config.connected_eval.unwrap_or_default(),
    )?;
    let identity = config.identity()?;
    let (geometry, topology) = (config.geometry(), config.topology()?);
    let state = if config.resume {
        let (anchors, precision, payloads) =
            connected_checkpoint::inspect(&config.out, geometry, topology, &identity)?
                .context("connected resume requires a complete verifying checkpoint")?;
        let mut state = State::restore(&payloads, geometry, topology, config.seed)?;
        state.options = state.options.with_paging(&options);
        ensure!(
            state.anchors == anchors,
            "connected manifest/state anchor mismatch"
        );
        ensure!(
            state.options == options && precision == options.precision,
            "connected checkpoint options mismatch"
        );
        state
    } else {
        ensure!(
            connected_checkpoint::latest(&config.out)?.is_none(),
            "fresh connected run refuses checkpoints"
        );
        fresh_state(geometry, topology, config.seed, &corpus, &options)?
    };
    corpus.validate(&state.cursor)?;
    Ok(Preflight {
        options,
        corpus,
        identity,
    })
}

pub(super) fn run(config: &Config) -> Result<Value> {
    let Preflight {
        options,
        corpus,
        identity,
    } = preflight(config)?;
    super::gpu_live::reset_session(false);
    let started = Instant::now();
    super::connected_wait_clock::start();
    std::fs::create_dir_all(&config.out)?;
    let (mut state, mut store) = open(config, &corpus, options, &identity)?;
    store.set_paging(options.resident(), options.write_behind_tiles)?;
    store.sync = options.sync_tiles;
    store.verify = options.verify_tiles;
    // A sweep and its reverse reuse only the last tiles touched; LRU keeps those (30 loads a wave, not 33).
    store.recency = options.wave_order == super::connected_tile_wave::WaveOrder::Tile;
    store.refuse_traces = options.memory_kind.is_records();
    store.refuse_deep = options.deep_rows == 0;
    corpus.validate(&state.cursor)?;
    // The contextual-row buffer is never checkpointed: a resume recomputes it (CONNECTED.md).
    super::connected_context::refill(&mut state, &mut store, &corpus)?;
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(config.out.join("log.jsonl"))?;
    let prior = (!config.resume).then_some(READOUT_PRIOR);
    let mut log = log::Log::new(file, &state, started, prior);
    let initial_anchors = state.anchors;
    let mut training_seconds = 0.0;
    let initial = evaluate(config, &state, &mut store, &corpus, &mut log, false)?;
    log.record(&state, &store, Some(initial), training_seconds)?;
    let terminal = drive(
        config,
        &mut state,
        &mut store,
        &corpus,
        &identity,
        &mut log,
        started,
        &mut training_seconds,
    )?;
    let path = checkpoint(config, &state, &mut store, &identity)?;
    let final_eval = evaluate(config, &state, &mut store, &corpus, &mut log, false)?;
    log.record(&state, &store, Some(final_eval.clone()), training_seconds)?;
    let mut report = json!({
        "schema": 1, "protocol": options.precision.protocol(), "precision": options.precision, "terminal": terminal, "anchors": state.anchors,
        "local_updates": state.counters.local_updates, "checkpoint": path,
        "elapsed_seconds": started.elapsed().as_secs_f64(), "training_seconds": training_seconds,
        "anchors_per_training_second": (state.anchors - initial_anchors) as f64 / training_seconds.max(1e-9),
        "eval": final_eval, "mechanism": state.counters, "paging": store.stats(),
        "gpu_vram_paging": super::gpu_live::stats(),
        "gains": log::gains(&state, &store), "trust": log::trust(&state), "run_identity": identity,
        "from_scratch": !config.resume, "initial_anchors": initial_anchors, "readout_prior": READOUT_PRIOR,
        "memory_records": state.memory.records.len(), "predictor_fits": state.predictor.fits,
    });
    log::add_waves(&mut report, &state, &Default::default());
    log::add_shape(&mut report, &state);
    report["memory_reach"] = state.reach.report(&Default::default(), options.memory_lag);
    if options.replay.is_some() {
        report["replay"] = state.replay.report();
    }
    if let Some(restart) = super::connected_restart::report(&state)? {
        report["restart"] = restart;
    }
    if let Some(balance) = super::connected_balance::report(&state)? {
        report["balance"] = balance;
    }
    if let Some(shared) = super::connected_sections::report(&state)? {
        report["shared"] = shared;
    }
    // Lifetime means in the report; log rows carry interval means.
    log::add_scale(&mut report, &state, &Default::default(), state.anchors);
    super::core_checkpoint::publish(
        &config.out.join("report.json"),
        &serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn drive(
    config: &Config,
    state: &mut State,
    store: &mut Store,
    corpus: &Corpus,
    identity: &str,
    log: &mut log::Log,
    started: Instant,
    training_seconds: &mut f64,
) -> Result<&'static str> {
    let options = state.options;
    let mut last_heartbeat = Instant::now();
    let terminal = loop {
        if state.anchors >= config.anchors {
            break "completed";
        }
        if config.out.join("STOP").exists() {
            break "stopped";
        }
        if started.elapsed() >= Duration::from_secs(config.wall_seconds) {
            break "deadline";
        }
        let (at, before) = (Instant::now(), state.anchors);
        super::connected_wave::step(state, store, corpus, options, config.rate, true)?;
        *training_seconds += at.elapsed().as_secs_f64();
        if state.anchors.is_multiple_of(config.checkpoint_every) {
            let saving = Instant::now();
            checkpoint(config, state, store, identity)?;
            super::connected_wait_clock::lap(super::connected_wait_clock::CHECKPOINT, saving);
        }
        let eval = if state.anchors.is_multiple_of(config.eval_every) {
            Some(evaluate(config, state, store, corpus, log, false)?)
        } else if (before + 1..=state.anchors).any(|anchors| {
            // A wave may pass a retention point; it is then probed at the wave's end.
            super::connected_eval::retention_due(anchors, config.connected_eval.unwrap_or_default())
        }) {
            Some(evaluate(config, state, store, corpus, log, true)?)
        } else {
            None
        };
        if eval.is_some() || last_heartbeat.elapsed() >= Duration::from_secs(5) {
            let logging = Instant::now();
            log.record(state, store, eval, *training_seconds)?;
            super::connected_wait_clock::lap(super::connected_wait_clock::LOG, logging);
            last_heartbeat = Instant::now();
        }
    };
    Ok(terminal)
}

fn open(
    config: &Config,
    corpus: &Corpus,
    options: Options,
    identity: &str,
) -> Result<(State, Store)> {
    let (geometry, topology) = (config.geometry(), config.topology()?);
    if config.resume {
        let loaded = connected_checkpoint::resume(
            &config.out,
            geometry,
            topology,
            identity,
            options.workers,
        )?
        .context("connected resume requires a complete verifying checkpoint")?;
        let mut state = State::restore(&loaded.payloads, geometry, topology, config.seed)?;
        // Paging controls are not checkpointed state; the resuming config supplies them.
        state.options = state.options.with_paging(&options);
        ensure!(
            state.anchors == loaded.anchors,
            "connected manifest/state anchor mismatch"
        );
        ensure!(
            state.options == options && loaded.store.precision == options.precision,
            "connected checkpoint options mismatch"
        );
        return Ok((state, loaded.store));
    }
    ensure!(
        connected_checkpoint::latest(&config.out)?.is_none(),
        "fresh connected run refuses checkpoints"
    );
    let state = fresh_state(geometry, topology, config.seed, corpus, &options)?;
    let store = Store::new_precision(
        &config.out.join("connected-tiles"),
        geometry,
        topology,
        config.seed,
        options.workers,
        options.precision,
    )?;
    Ok((state, store))
}

/// A fresh run's validated anchor-zero state, its readout bias the corpus log-unigram prior.
pub(super) fn fresh_state(
    geometry: Geometry,
    topology: &'static Topology,
    seed: u64,
    corpus: &Corpus,
    options: &Options,
) -> Result<State> {
    let mut state = State::new(geometry, topology, seed, corpus.cursor(0)?, options)?;
    state.install_readout_prior(&readout_prior(corpus.byte_counts()))?;
    state.validate()?;
    Ok(state)
}

/// Log-unigram with add-1/2 (Krichevsky-Trofimov) smoothing, ln((count_b + 0.5) / (total + 128));
/// https://en.wikipedia.org/wiki/Additive_smoothing
pub(super) fn readout_prior(counts: &[u64; VOCAB]) -> Vec<f32> {
    let total = counts.iter().sum::<u64>() as f64 + 0.5 * VOCAB as f64;
    counts
        .iter()
        .map(|&count| ((count as f64 + 0.5) / total).ln() as f32)
        .collect()
}

fn checkpoint(
    config: &Config,
    state: &State,
    store: &mut Store,
    identity: &str,
) -> Result<PathBuf> {
    state.validate()?;
    store.quiescent()?;
    if let Some(path) = connected_checkpoint::latest(&config.out)? {
        if path.ends_with(format!("a{:012}", state.anchors)) {
            return Ok(path);
        }
    }
    connected_checkpoint::save(
        &config.out,
        store,
        identity,
        state.anchors,
        &state.payloads()?,
    )
}

fn evaluate(
    config: &Config,
    state: &State,
    store: &mut Store,
    corpus: &Corpus,
    log: &mut log::Log,
    retention_only: bool,
) -> Result<Value> {
    let mut evaluation = super::connected_eval::evaluate(
        state,
        store,
        corpus,
        config.eval_spans,
        &config.out,
        config.eval_cases,
        config.connected_eval.unwrap_or_default(),
        retention_only,
    )?;
    log.assess(&mut evaluation, state.anchors);
    Ok(evaluation)
}
