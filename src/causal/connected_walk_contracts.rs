//! Walk routes: training walks are legal and stepped once, inversion and turn keep their
//! invariants, the walk gradient reduces to the policy gradient, evaluation is frozen and
//! deterministic, resume is exact, and admission.

use super::super::connected_bias_contracts::corpus;
use super::super::connected_checkpoint as checkpoint;
use super::super::connected_config::Options;
use super::super::connected_eval::replay::Replay;
use super::super::connected_state::State;
use super::super::connected_storage_contracts::fresh;
use super::super::connected_store::Store;
use super::super::connected_tile_wave::WaveOrder;
use super::super::connected_wave::unit_in;
use super::super::core_config::Config;
use super::super::core_corpus::{window_before, Corpus};
use super::super::geometry::{mesh, turn, unturn, Geometry, START_TILE, TILES};
use super::super::routing;
use super::super::tile::Tile;
use super::super::tile_gradients::TileGradients;
use super::super::tuning::{self, Knobs};
use super::*;
use super::{ARGMAX, ROUTES};
use crate::causal::geometry::Topology;
use anyhow::Result;
use serde_json::{json, Value};
use std::path::Path;

/// Walk length every test uses: legal on both the 7- and 19-tile meshes.
const V: u32 = 4;

/// FP32 tile-order walk waves of 8 with the given switches (memory history on).
pub(super) fn options(inversion: bool, turn: bool) -> Result<Options> {
    Ok(serde_json::from_value(json!({
        "precision":"fp32","lanes":2,"workers":2,"credit_mode":"anchor_exact",
        "route_training":"walk","walk_visits":V,"route_inversion":inversion,"route_turn":turn,
        "route_horizon":2,"route_kappa":1.5,"wave_order":"tile","anchor_batch":8,"memory_lag":8,
        "prefix_conv":true,"rope":true,"log_spans":true,
    }))?)
}

pub(super) fn knobs() -> tuning::Scoped {
    tuning::scoped(Knobs {
        connected: true,
        connected_fp32: true,
        ..Knobs::core(0.003, 7)
    })
}

pub(super) fn text_corpus(root: &Path) -> Result<Corpus> {
    let text: Vec<u8> = b"the cat sat on the mat. a dog ran by; "
        .iter()
        .cycle()
        .take(512)
        .copied()
        .collect();
    corpus(&root.join("corpus"), &text)
}

/// A fresh state and capped store over `corpus` under `options`.
pub(super) fn arm(root: &Path, corpus: &Corpus, options: Options) -> Result<(State, Store)> {
    let state = State::new(
        Geometry::fixture(),
        Topology::built(),
        7,
        corpus.cursor(0)?,
        &options,
    )?;
    let mut store = Store::new_precision(
        &root.join("tiles"),
        Geometry::fixture(),
        Topology::built(),
        7,
        options.workers,
        options.precision,
    )?;
    store.set_paging(options.resident(), 0)?;
    Ok((state, store))
}

/// One wave; returns its loss and each tile's version increase.
pub(super) fn wave(
    state: &mut State,
    store: &mut Store,
    corpus: &Corpus,
) -> Result<(f32, Vec<u64>)> {
    let before = store.versions()?;
    let options = state.options;
    let loss = unit_in(
        state,
        store,
        corpus,
        (options, WaveOrder::Tile),
        0.003,
        false,
    )?;
    let after = store.versions()?;
    Ok((loss, (0..TILES).map(|t| after[t] - before[t]).collect()))
}

#[test]
fn training_walks_are_legal_stepped_once_and_seeded() -> Result<()> {
    let _guard = knobs();
    let out = fresh("walk-train")?;
    let corpus = text_corpus(&out)?;
    // (inversion, turn): every switch combination keeps the walk contract.
    for (inversion, turned) in [(false, false), (true, false), (false, true), (true, true)] {
        let name = format!("{inversion}-{turned}");
        let options = options(inversion, turned)?;
        let (mut state, mut store) = arm(&out.join(&name), &corpus, options)?;
        let (mut again, mut again_store) =
            arm(&out.join(format!("{name}-again")), &corpus, options)?;
        for index in 1..=3u64 {
            let (loss, stepped) = wave(&mut state, &mut store, &corpus)?;
            // V distinct tiles stepped once each (a route step and a local step at most), and
            // V - 1 route steps: the walk had length V and no revisit.
            assert_eq!(
                stepped.iter().filter(|&&s| s > 0).count(),
                V as usize,
                "{name}"
            );
            assert!(stepped.iter().all(|&s| s <= 2) && stepped[START_TILE] > 0);
            assert_eq!(state.counters.waves.tiles_stepped, index * u64::from(V));
            assert_eq!(state.counters.route_updates, index * u64::from(V - 1));
            assert_eq!(
                wave(&mut again, &mut again_store, &corpus)?.0,
                loss,
                "{name} seeded"
            );
        }
        assert_eq!(state.payloads()?, again.payloads()?, "{name}");
        let charges = state.walk.as_ref().expect("walk charges");
        assert_eq!(charges.waves, 3);
        assert!((charges.tiles[START_TILE] - 1.0).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn lambert_factor_and_inversion_invariants() -> Result<()> {
    // (u, kappa, expected sign of s(u)): 1 below fair share, positive then negative past it.
    let cases = [
        (0.0, 1.0, 1.0),
        (0.99, 1.5, 1.0),
        (1.0, 1.0, 1.0),
        (2.0, 1.0, 1.0),
        (3.0, 1.0, -1.0),
    ];
    for (u, kappa, sign) in cases {
        let s = factor(u, kappa);
        assert!(s * sign > 0.0, "s({u}) = {s}");
        if u <= 1.0 && (u < 1.0 || kappa == 1.0) {
            assert_eq!(s, 1.0);
        }
    }
    let level = dwell(1.0);
    assert!((factor(level, 1.0) - 0.5).abs() < 1e-9 && level > 1.0);
    assert_eq!(dwell(1.5), 1.0);
    let logits = [0.9f32, -0.4, 0.3, 1.7, -1.1, 0.2, 0.0];
    let legal: Vec<Option<usize>> = vec![Some(0), Some(1), None, Some(4), Some(5), Some(6), None];
    let mut factors = vec![1.0f32; TILES];
    factors[4] = -2.0;
    let (base, _) = executed(&logits, &legal, Some(&factors))?;
    // Adding a constant to every logit changes nothing.
    let shifted: Vec<f32> = logits.iter().map(|l| l + 3.0).collect();
    let (moved, _) = executed(&shifted, &legal, Some(&factors))?;
    base.iter()
        .zip(&moved)
        .for_each(|(a, b)| assert!((a - b).abs() < 1e-6));
    // Masked slots get zero; an inverted liked move (slot 3 -> tile 4) loses mass.
    assert_eq!((base[2], base[6]), (0.0, 0.0));
    let (plain, _) = executed(&logits, &legal, Some(&vec![1.0; TILES]))?;
    assert!(base[3] < plain[3]);
    // A disliked move (slot 1, centred logit < 0) is untouched by its own factor.
    factors[1] = 1.9;
    let (raised, _) = executed(&logits, &legal, Some(&factors))?;
    assert_eq!(raised, base);
    Ok(())
}

/// A fixture tile with synthetic decision inputs.
fn decision_inputs(tile: usize) -> Result<(Tile, Mean)> {
    let geometry = Geometry::fixture();
    let (d, r) = (geometry.width, Topology::built().routes(tile)?);
    let wave = |n: usize, phase: f32| (0..n).map(|i| (i as f32 * 0.37 + phase).sin()).collect();
    Ok((
        Tile::new(geometry, Topology::built(), tile, 11)?,
        Mean {
            output: wave(d, 0.1),
            heads: wave(2 * d + r, 0.7),
            latent: wave(d, 1.3),
            history: wave(d, 2.1),
        },
    ))
}

/// The walk's route gradient for `slot` scored on `distribution`.
fn gradient(tile: &Tile, mean: &Mean, distribution: &[f32], slot: usize) -> Result<TileGradients> {
    let mut gradient = TileGradients::zeros(tile.geometry, tile.topology, tile.id)?;
    let features = (&mean.output[..], &mean.latent[..], &mean.history[..]);
    routing::policy_on(tile, features, distribution, slot, 0.75, &mut gradient)?;
    Ok(gradient)
}

#[test]
fn walk_gradient_reduces_to_policy_gradient_and_maps_back_under_a_turn() -> Result<()> {
    let (tile, mean) = decision_inputs(START_TILE)?;
    let logits = routing::logits(&tile, &mean.output, &mean.heads, &mean.history)?;
    // Switches off, nothing masked: the executed distribution is the learned one, bitwise.
    let open: Vec<Option<usize>> = (0..logits.len()).map(Some).collect();
    let (distribution, _) = executed(&logits, &open, None)?;
    let learned = routing::probabilities(&tile, &mean.output, &mean.heads, &mean.history)?;
    assert_eq!(distribution, learned);
    let mut expected = TileGradients::zeros(tile.geometry, tile.topology, tile.id)?;
    let (output, heads, latent, history) = (&mean.output, &mean.heads, &mean.latent, &mean.history);
    routing::policy(
        &tile,
        output,
        heads,
        latent,
        history,
        2,
        0.75,
        &mut expected,
    )?;
    assert_eq!(
        gradient(&tile, &mean, &distribution, 2)?.values,
        expected.values
    );
    // Under turn k the taken tile maps back to the chosen slot and the gradient is unchanged.
    let mut visited = vec![false; TILES];
    visited[START_TILE] = true;
    let plain = Steering {
        topology: Topology::built(),
        visits: TILES,
        factors: None,
        turn: 0,
    };
    let base = decide(&plain, START_TILE, &logits, &visited, &mut None)?.expect("free move");
    for k in 1..6 {
        let steering = Steering {
            turn: k,
            ..plain.clone()
        };
        let choice = decide(&steering, START_TILE, &logits, &visited, &mut None)?.expect("move");
        let back = unturn(choice.next, k);
        assert_eq!(mesh().neighbors(START_TILE)?[choice.slot], back);
        assert_eq!((choice.slot, &choice.executed), (base.slot, &base.executed));
        assert_eq!(choice.turned, choice.next != base.next);
        let turned = gradient(&tile, &mean, &choice.executed, choice.slot)?;
        assert_eq!(
            turned.values,
            gradient(&tile, &mean, &base.executed, base.slot)?.values
        );
    }
    Ok(())
}

#[test]
fn turned_walks_are_legal_on_the_mesh() -> Result<()> {
    for k in 0..6 {
        let steering = Steering {
            topology: Topology::built(),
            visits: TILES,
            factors: None,
            turn: k,
        };
        let mut random = Some(0x5eed ^ k as u64);
        let (mut tile, mut visited) = (START_TILE, vec![false; TILES]);
        visited[START_TILE] = true;
        loop {
            let routes = Topology::built().routes(tile)?;
            let logits: Vec<f32> = (0..routes).map(|i| ((i + tile) as f32).cos()).collect();
            let Some(choice) = decide(&steering, tile, &logits, &visited, &mut random)? else {
                break;
            };
            assert!(mesh().neighbors(tile)?.contains(&choice.next), "k {k}");
            assert!(
                !std::mem::replace(&mut visited[choice.next], true),
                "revisit"
            );
            assert_eq!(turn(unturn(choice.next, k), k), choice.next);
            tile = choice.next;
        }
        // Blocked only when every neighbour is visited.
        assert!(mesh().neighbors(tile)?.iter().all(|&n| visited[n]));
    }
    Ok(())
}

#[test]
fn evaluation_is_frozen_deterministic_and_resume_is_exact() -> Result<()> {
    let _guard = knobs();
    let out = fresh("walk-eval")?;
    let corpus = text_corpus(&out)?;
    let options = options(true, true)?;
    let (mut straight, mut straight_store) = arm(&out.join("straight"), &corpus, options)?;
    wave(&mut straight, &mut straight_store, &corpus)?;
    wave(&mut straight, &mut straight_store, &corpus)?;
    let run = out.join("run");
    let (mut first, mut first_store) = arm(&run, &corpus, options)?;
    wave(&mut first, &mut first_store, &corpus)?;
    checkpoint::save(&run, &mut first_store, "identity", 8, &first.payloads()?)?;
    let saved = first.payloads()?;
    // Two evaluations of the checkpoint (batch and single position) agree and leave it unchanged.
    let text = b"a dog ran by the mat; the cat sat. a dog".to_vec();
    let items: Vec<(Vec<u8>, u8, u64)> = (1..9)
        .map(|t| (window_before(&text, t, corpus.window), text[t], t as u64))
        .collect();
    let mut scores = Vec::new();
    for _ in 0..2 {
        let mut replay = Replay::new(&first, &mut first_store)?;
        let mut losses = replay.score_batch(&items)?;
        losses.push(replay.score_at(&items[0].0, items[0].1, 0, 0)?);
        scores.push(losses);
    }
    assert_eq!(scores[0], scores[1]);
    assert_eq!(first.payloads()?, saved);
    drop((first, first_store));
    let loaded =
        checkpoint::resume(&run, Geometry::fixture(), Topology::built(), "identity", 2)?.unwrap();
    let mut resumed = State::restore(&loaded.payloads, Geometry::fixture(), Topology::built(), 7)?;
    let mut store = loaded.store;
    store.set_paging(2, 0)?;
    wave(&mut resumed, &mut store, &corpus)?;
    assert_eq!(resumed.payloads()?, straight.payloads()?);
    store.flush()?;
    straight_store.flush()?;
    let metas = |store: &Store| {
        store
            .slots
            .iter()
            .map(|s| s.meta.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(metas(&store), metas(&straight_store));
    Ok(())
}

#[test]
fn walk_admission() -> Result<()> {
    let base = json!({"schema":1,"out":"work/core-runs/connected-walk-test",
        "data":{"kind":"corpus","root":"work/corpora/test","manifest_sha256":"test","window":32},
        "seed":7,"rate":0.003,"anchors":512,"wall_seconds":60,"checkpoint_every":512,
        "eval_every":512,"eval_cases":1,"resume":false,"tiles":TILES,
        "connected":{"credit_mode":"anchor_exact","route_training":"walk","walk_visits":V,
            "wave_order":"tile","workers":2,"anchor_batch":8,"memory_lag":8}});
    let config = |connected: Value| -> Result<Config> {
        let mut changed = base.clone();
        for (key, value) in connected.as_object().into_iter().flatten() {
            changed["connected"][key] = value.clone();
        }
        Ok(serde_json::from_value(changed)?)
    };
    // (connected keys, admitted)
    for (connected, admitted) in [
        (json!({}), true),
        (
            json!({"route_inversion":true,"route_turn":true,"route_kappa":1.5}),
            true,
        ),
        (json!({"tail_queries":8,"walk_visits":TILES}), true),
        (json!({"walk_visits":1}), false),
        // At V = TILES every tile has u = 1, so s >= 0: inversion only as the soft variant.
        (json!({"walk_visits":TILES,"route_inversion":true}), false),
        (
            json!({"walk_visits":TILES,"route_inversion":true,"route_inversion_soft":true}),
            true,
        ),
        (json!({"route_inversion_soft":true}), false),
        (json!({"walk_visits":TILES + 1}), false),
        (json!({"route_kappa":2.0}), false),
        (json!({"route_horizon":0}), false),
        (
            json!({"wave_order":"position","anchor_batch":1,"memory_lag":1}),
            false,
        ),
        (json!({"deep_rows":4,"log_spans":true,"rope":true}), false),
        (json!({"memory_kind":"trace"}), false),
        (json!({"balance":{"route":1.0}}), false),
        (json!({"route_training":"sweep","route_turn":true}), false),
        (json!({"route_training":"sweep","walk_visits":4}), false),
    ] {
        let shown = connected.to_string();
        assert_eq!(config(connected)?.validate().is_ok(), admitted, "{shown}");
    }
    // Defaults stay out of the options identity.
    let plain: Value = serde_json::to_value(Options::default())?;
    for key in [
        "walk_visits",
        "route_inversion",
        "route_inversion_soft",
        "route_turn",
    ] {
        assert!(plain.get(key).is_none(), "{key}");
    }
    assert!(plain.get("route_horizon").is_none() && plain.get("route_kappa").is_none());
    Ok(())
}

#[test]
fn training_evaluation_and_completion_take_the_same_block_route() -> Result<()> {
    let _guard = knobs();
    ARGMAX.with(|argmax| argmax.set(true));
    let out = fresh("walk-blocks")?;
    let corpus = text_corpus(&out)?;
    // Memory history off, so evaluation inputs do not depend on how a span is chunked.
    let options = Options {
        history: false,
        ..options(false, false)?
    };
    let (mut trained, mut trained_store) = arm(&out.join("trained"), &corpus, options)?;
    let (mut frozen, mut frozen_store) = arm(&out.join("frozen"), &corpus, options)?;
    wave(&mut trained, &mut trained_store, &corpus)?;
    wave(&mut frozen, &mut frozen_store, &corpus)?;
    ROUTES.with(|log| log.take());
    // Block 1 (positions 8..16) is decided from block 0's inputs with the post-block-0 tiles.
    wave(&mut trained, &mut trained_store, &corpus)?;
    let training = ROUTES.with(|log| log.take());
    let window = frozen.walk.as_ref().expect("walk charges").window.clone();
    let text = b"a dog ran by the mat; the cat sat. a dog ran by the mat".to_vec();
    let items: Vec<(Vec<u8>, u8, u64)> = (8..24)
        .map(|t| (window_before(&text, t, corpus.window), text[t], t as u64))
        .collect();
    let mut runs = Vec::new();
    // Tile-major evaluation in two chunkings, then one position at a time (completion's path).
    for chunk in [3, 16, 1] {
        let mut replay = Replay::new(&frozen, &mut frozen_store)?;
        replay.seed_walk(window.clone());
        for part in items.chunks(chunk) {
            match chunk {
                1 => {
                    replay.score_at(&part[0].0, part[0].1, part[0].2, 0)?;
                }
                _ => {
                    replay.score_batch(part)?;
                }
            }
        }
        runs.push(ROUTES.with(|log| log.take()));
    }
    ARGMAX.with(|argmax| argmax.set(false));
    assert_eq!(runs[0].len(), 16);
    assert!(
        runs.iter().all(|run| run == &runs[0]),
        "routes depend on chunking"
    );
    assert_eq!(&runs[0][..8], &training[..]);
    Ok(())
}
