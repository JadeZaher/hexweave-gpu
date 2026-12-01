//! Interference probe: the pair statistic on hand-made vectors, the probe's per-position
//! gradients against the trainer's batched wave sum, and the checkpoint left untouched.

use super::fold::add_into;
use super::stats::{compare, Pair};
use super::*;
use crate::causal::connected_bias_contracts::corpus;
use crate::causal::connected_checkpoint;
use crate::causal::connected_config::Options;
use crate::causal::connected_storage_contracts::fresh;
use crate::causal::geometry::{Topology, TILES};
use crate::causal::storage_paths::digest;
use crate::causal::tile::Reverse;
use crate::causal::tile_gradients::Q;

fn gradient(values: &[f32]) -> TileGradients {
    let mut gradient = TileGradients::zeros(Geometry::fixture(), Topology::built(), 0).unwrap();
    gradient.values[Q][..values.len()].copy_from_slice(values);
    gradient
}

#[test]
fn pair_statistic_handles_signs_zeros_and_summed_groups() {
    let (x, y, z) = (gradient(&[1.0, 1.0, 0.0]), gradient(&[1.0, -1.0, 1.0]), gradient(&[0.0; 3]));
    let (unit_x, unit_y) = (gradient(&[1.0, 0.0, 0.0]), gradient(&[0.0, 1.0, 0.0]));
    let negated = gradient(&[-1.0, -1.0, 0.0]);
    let pair = |cosine, sign| Some(Pair { cosine, sign });
    let near = |got: Option<Pair>, want: Option<Pair>| match (got, want) {
        (Some(g), Some(w)) => (g.cosine - w.cosine).abs() < 1e-12 && (g.sign - w.sign).abs() < 1e-12,
        (g, w) => g == w,
    };
    let cases = [
        (compare(&[&x], &[&x]), pair(1.0, 1.0)),
        (compare(&[&x], &[&negated]), pair(-1.0, 0.0)),
        // A zero coordinate casts no vote; the vectors are orthogonal; one of two votes agrees.
        (compare(&[&x], &[&y]), pair(0.0, 0.5)),
        (compare(&[&x], &[&z]), None),
        // Disjoint supports: no coordinate votes, so the sign rate is the chance level.
        (compare(&[&unit_x], &[&unit_y]), pair(0.0, 0.5)),
        // The sum of a group is compared, not each member.
        (compare(&[&unit_x, &unit_y], &[&x]), pair(1.0, 1.0)),
    ];
    for (at, (got, want)) in cases.into_iter().enumerate() {
        assert!(near(got, want), "case {at}: {got:?} vs {want:?}");
    }
}

/// 40 stories of 420 bytes, each ended by the story terminator, so waves fit 256+ bytes in.
fn stories() -> Vec<u8> {
    let mut random = 12345u64;
    (0..40)
        .flat_map(|_| {
            let mut story: Vec<u8> = (0..419)
                .map(|_| {
                    random = random.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    b"etaoin shrdlu"[(random >> 33) as usize % 13]
                })
                .collect();
            story.push(0x03);
            story
        })
        .collect()
}

#[test]
fn probe_gradients_equal_the_batched_wave_sum_and_leave_the_checkpoint_unchanged() -> Result<()> {
    let _guard = tuning::scoped(tuning::Knobs {
        connected: true,
        connected_fp32: true,
        ..tuning::Knobs::core(0.003, 7)
    });
    let geometry = Geometry { context: 64, ..Geometry::fixture() };
    let out = fresh("interference-probe")?;
    let text = stories();
    let mut trained = corpus(&out.join("corpus"), &text)?;
    trained.window = 64;
    let manifest = digest(&std::fs::read(out.join("corpus").join("manifest.json"))?);
    let index = out.join("corpus").join("mined.bin");
    let offsets: Vec<u64> = (4200..16000).step_by(37).collect();
    std::fs::write(&index, offsets.iter().flat_map(|o| o.to_le_bytes()).collect::<Vec<u8>>())?;
    std::fs::write(
        index.with_extension("json"),
        serde_json::to_vec(&json!({"kind":"mined-anchors","schema":1,
            "train_sha256":digest(&text),"count":offsets.len()}))?,
    )?;
    let options: Options = serde_json::from_value(json!({"precision":"fp32","lanes":2,
        "workers":2,"credit_mode":"anchor_exact","route_training":"sweep","wave_order":"tile",
        "anchor_batch":8,"tail_queries":8,"memory_lag":8,"history":false,"prefix_conv":true,
        "rope":true,"log_spans":true}))?;
    let run = out.join("run");
    std::fs::create_dir_all(&run)?;
    let mut config: Config = serde_json::from_value(json!({"schema":1,"out":run,
        "data":{"kind":"corpus","root":out.join("corpus"),"manifest_sha256":manifest,"window":64},
        "seed":7,"rate":0.003,"anchors":8,"wall_seconds":60,"checkpoint_every":8,"eval_every":8,
        "eval_cases":1,"resume":false,"connected":options,"tiles":TILES}))?;
    config.connected = Some(options);
    config.geometry = Some(geometry.into());
    let mut state = State::new(geometry, Topology::built(), 7, trained.cursor(0)?, &options)?;
    let mut store =
        Store::new_precision(&out.join("tiles"), geometry, Topology::built(), 7, 2, options.precision)?;
    store.set_paging(2, 0)?;
    super::super::super::connected_wave::unit_in(
        &mut state,
        &mut store,
        &trained,
        (options, options.wave_order),
        0.003,
        false,
    )?;
    let saved = connected_checkpoint::save(
        &run,
        &mut store,
        &config.identity()?,
        state.anchors,
        &state.payloads()?,
    )?;
    let name = saved.file_name().unwrap().to_str().unwrap().to_string();
    let hash = || super::super::io::checkpoint_hash(&saved, geometry, Topology::built());
    let before = hash()?;

    // Per tile, the per-position sum equals the batched wave sum the trainer applies, and the
    // adjoint handed to the next tile matches.
    tuning::set_connected(&state.options);
    let mut probe = scratch(&state, &store)?;
    let mut batch = prepare(&mut probe, &mut store, &trained, &[300, 1000])?;
    for depth in (0..TILES).rev() {
        let tile_id = batch.traces[0].frames[depth].tile;
        let chain = batch.upstream.clone();
        let (traces, windows) = (&batch.traces[..], &batch.windows[..]);
        store.read(tile_id, |tile| {
            let mut batched = TileGradients::zeros(geometry, Topology::built(), tile_id)?;
            let jobs = (0..traces.len())
                .map(|at| Reverse {
                    cache: &traces[at].frames[depth].cache,
                    memory: &windows[at].prefix.memory,
                    upstream: &chain[at],
                    prefix: None,
                    deep: None,
                })
                .collect();
            let adjoints = tile.backward_batch(jobs, Some(&mut batched))?;
            let mut each = TileGradients::zeros(geometry, Topology::built(), tile_id)?;
            let mut positions = 0;
            visit_tile(tile, depth, (traces, windows), &mut batch.upstream, |_, g| {
                positions += 1;
                add_into(&mut each, &g)
            })?;
            assert_eq!(positions, 2 * WAVE);
            let scale = batched.values.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
            assert!(scale > 0.0, "tile {depth} carries a gradient");
            for (x, y) in each.values.iter().flatten().zip(batched.values.iter().flatten()) {
                assert!((x - y).abs() <= 1e-4 * scale, "tile {depth}: {x} vs {y}");
            }
            for (at, (next, _)) in adjoints.iter().enumerate() {
                let top = next.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
                let gap = next
                    .iter()
                    .zip(&batch.upstream[at])
                    .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                assert!(gap <= 1e-4 * top, "tile {depth} position {at} adjoint");
            }
            Ok(())
        })?;
        batch.traces.iter_mut().for_each(|t| t.frames[depth].cache = Cache::released());
    }

    // The probe never opens the held-out file, and leaves the checkpoint byte-identical.
    std::fs::remove_file(out.join("corpus").join("heldout.txt"))?;
    let report = interference(&config, &name, (4, 1), &index, geometry)?;
    assert_eq!(hash()?, before);
    assert_eq!(report["tiles"].as_array().unwrap().len(), TILES);
    assert_eq!(report["average"][0]["summary"]["n"], 4);
    let seeded = &report["wave_pairs"][1];
    assert!(seeded["a"]["mined_positions"].as_u64().unwrap() >= 1);
    assert_ne!(seeded["a"]["story"], seeded["b"]["story"]);
    Ok(())
}
