//! Batched visits (`connected.batch_visits`) against the per-visit path: tile caches, outputs,
//! adjoints and gradient sums, then whole tile-order waves, all bitwise.

use super::super::attention_reverse::DeepSink;
use super::super::connected_bias_contracts::corpus;
use super::super::connected_lane_apply::Accumulator;
use super::super::connected_precision::{attach_tile, fresh as latents, View};
use super::super::connected_storage_contracts::fresh;
use super::super::connected_wave::unit_in;
use super::super::geometry::Geometry;
use super::super::tile::{Forward, Reverse, Tile, Visit};
use super::super::tile_gradients::TileGradients;
use super::super::tuning::{self, Knobs};
use super::*;
use crate::causal::geometry::Topology;
use crate::causal::geometry::TILES;
use serde_json::json;

/// Deterministic values in [-1, 1) scaled by `scale`.
fn values(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale
        })
        .collect()
}

fn forward_bits((forward, cache): &(Forward, super::super::tile::Cache)) -> Vec<u32> {
    let parts = [&forward.output, &forward.latent, &forward.heads];
    (parts.into_iter().flatten())
        .chain([forward.raw_rms, forward.knot_overflow].iter())
        .map(|v| v.to_bits())
        .chain(cache.bits())
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// One position's visit inputs: input, window rows, deep rows and history.
type Job = (Vec<f32>, Vec<f32>, (Vec<f32>, f32), Vec<f32>);

fn jobs(geometry: Geometry, count: usize, deep: bool, gate: f32) -> Vec<Job> {
    let d = geometry.width;
    (0..count as u64)
        .map(|p| {
            let rows = 1 + (p as usize * 5) % geometry.context;
            let deep_rows = if deep { (p as usize) % 3 } else { 0 };
            (
                values(10 + p, d, 1.5),
                values(400 + p, rows * d, 1.0),
                (values(800 + p, deep_rows * d, 1.0), gate),
                values(1200 + p, d, 0.2),
            )
        })
        .collect()
}

/// Forward, then backward into an exact tile sum; batched or one visit at a time. Returns the
/// adjoints, sinks and forward bits per position, and the mean gradient's bits.
fn visit(tile: &Tile, jobs: &[Job], batched: bool) -> Result<(Vec<Vec<u32>>, Vec<u32>)> {
    let forwards = if batched {
        let visits = (jobs.iter())
            .map(|(input, memory, deep, history)| Visit {
                input,
                memory,
                deep: deep.clone().into(),
                history,
            })
            .collect();
        tile.forward_batch(visits)?
    } else {
        (jobs.iter())
            .map(|(input, memory, deep, history)| {
                tile.forward_deep(input, memory, deep.clone(), history)
            })
            .collect::<Result<Vec<_>>>()?
    };
    let d = tile.geometry.width;
    let upstreams: Vec<Vec<f32>> = (0..jobs.len() as u64)
        .map(|p| values(1600 + p, d, 1.0))
        .collect();
    let mut prefixes: Vec<Vec<f32>> = jobs.iter().map(|job| vec![0.0; job.1.len()]).collect();
    let mut deeps: Vec<(Vec<f32>, f64)> = (jobs.iter())
        .map(|job| (vec![0.0; job.2 .0.len()], 0.0))
        .collect();
    let mut sum = Accumulator::default();
    let results = if batched {
        let parts = forwards
            .iter()
            .zip(jobs)
            .zip(&upstreams)
            .zip(prefixes.iter_mut())
            .zip(deeps.iter_mut());
        let reverse = parts
            .map(|((((forward, job), upstream), prefix), deep)| Reverse {
                cache: &forward.1,
                memory: &job.1,
                upstream,
                prefix: Some(prefix),
                deep: (!deep.0.is_empty()).then(|| DeepSink {
                    rows: &mut deep.0,
                    gate: &mut deep.1,
                }),
            })
            .collect();
        let total = sum.exact_sum(tile.id, (tile.geometry, tile.topology), jobs.len() as u32)?;
        tile.backward_batch(reverse, Some(total))?
    } else {
        let parts = forwards
            .iter()
            .zip(jobs)
            .zip(&upstreams)
            .zip(prefixes.iter_mut())
            .zip(deeps.iter_mut());
        let mut results = Vec::new();
        for ((((forward, job), upstream), prefix), deep) in parts {
            let mut gradient = TileGradients::zeros(tile.geometry, tile.topology, tile.id)?;
            let cache = &forward.1;
            results.push(if deep.0.is_empty() {
                tile.backward_with_cache(
                    cache,
                    &job.0,
                    &job.1,
                    &job.3,
                    upstream,
                    Some(prefix),
                    Some(&mut gradient),
                    None,
                )?
            } else {
                tile.backward_deep(
                    cache,
                    &job.1,
                    &job.3,
                    upstream,
                    Some(prefix),
                    (&mut deep.0, &mut deep.1),
                    Some(&mut gradient),
                )?
            });
            sum.add_exact(tile.id, gradient)?;
        }
        results
    };
    let (mean, count) = sum.take_mean_with_count(tile.id).expect("tile sum");
    assert_eq!(count as usize, jobs.len());
    let adjoints = (results.iter())
        .map(|(input, history)| [bits(input), bits(history)].concat())
        .chain(prefixes.iter().map(|sink| bits(sink)))
        .chain(deeps.iter().map(|(rows, gate)| {
            [
                bits(rows),
                vec![gate.to_bits() as u32, (gate.to_bits() >> 32) as u32],
            ]
            .concat()
        }))
        .chain(forwards.iter().map(forward_bits))
        .collect();
    let means = mean.values.iter().flat_map(|values| bits(values)).collect();
    Ok((adjoints, means))
}

#[test]
fn batched_visits_equal_per_visit_visits_bitwise() -> Result<()> {
    let geometry = Geometry::fixture();
    // (positions, deep rows, rope, mass gate): lane tails 1 and 7, one full lane group,
    // four groups; deep rows closed (g = 0) and open.
    for (n, deep, rope, gate) in [
        (1, false, true, 0.0),
        (7, true, true, 0.4),
        (8, false, false, 0.0),
        (32, true, true, 0.0),
        (32, true, false, 0.7),
        (32, false, false, 0.0),
    ] {
        let _guard = tuning::scoped(Knobs {
            connected: true,
            connected_fp32: true,
            rope,
            slice_mode: super::super::connected_config::SliceMode::Windowed,
            ..Knobs::core(0.003, 7)
        });
        let mut tile = Tile::new(geometry, Topology::built(), 3, 7)?;
        let masters = latents(&tile)?;
        attach_tile(&mut tile, &masters, View::Fp32)?;
        let jobs = jobs(geometry, n, deep, gate);
        let shown = format!("n {n} deep {deep} rope {rope} gate {gate}");
        assert!(tile.batched(true), "{shown}");
        assert_eq!(
            visit(&tile, &jobs, true)?,
            visit(&tile, &jobs, false)?,
            "{shown}"
        );
        if deep && gate == 0.0 {
            // A closed mass gate is exactly off through the batched path too.
            let bare: Vec<Job> = (jobs.iter().cloned())
                .map(|(input, memory, _, history)| (input, memory, (Vec::new(), 0.0), history))
                .collect();
            let outputs = |jobs: &[Job]| -> Result<Vec<Vec<u32>>> {
                let visits = (jobs.iter())
                    .map(|(input, memory, deep, history)| Visit {
                        input,
                        memory,
                        deep: deep.clone().into(),
                        history,
                    })
                    .collect();
                let forwards = tile.forward_batch(visits)?;
                Ok(forwards
                    .iter()
                    .map(|(forward, _)| bits(&forward.output))
                    .collect())
            };
            assert_eq!(outputs(&jobs)?, outputs(&bare)?, "{shown}");
        }
    }
    Ok(())
}

/// FP32 sweep tile-order waves of `n` with `changes` over a base option set.
fn options(n: u32, changes: serde_json::Value) -> Result<Options> {
    let mut base = json!({
        "precision":"fp32","lanes":2,"workers":2,"credit_mode":"anchor_exact",
        "route_training":"sweep","wave_order":"tile","anchor_batch":n,"memory_lag":n,
        "prefix_conv":true,"rope":true,"log_spans":true,"slice_mode":"windowed",
    });
    for (key, value) in changes.as_object().into_iter().flatten() {
        base[key] = value.clone();
    }
    Ok(serde_json::from_value(base)?)
}

#[test]
fn batched_tile_order_waves_equal_per_visit_waves_bitwise() -> Result<()> {
    let _guard = tuning::scoped(Knobs {
        connected: true,
        connected_fp32: true,
        ..Knobs::core(0.003, 7)
    });
    let out = fresh("tile-wave-batch")?;
    let text: Vec<u8> = b"the cat sat on the mat. a dog ran by; "
        .iter()
        .cycle()
        .take(1024)
        .copied()
        .collect();
    let corpus = corpus(&out.join("corpus"), &text)?;
    let mut first = None;
    // (wave size, option changes): records memory, deep rows, trace memory with deep rows.
    for (row, (n, changes)) in [
        (8, json!({})),
        // rope off with curriculum is refused at admission; each is covered on its own.
        (8, json!({"window_curriculum":true})),
        (8, json!({"rope":false,"log_spans":false})),
        // Working blobs without fsync: identical to the first row (results never depend on it).
        (8, json!({"sync_tiles":false})),
        (8, json!({"verify_tiles":false,"sync_tiles":false})),
        (32, json!({"history":false,"deep_rows":4})),
        (
            7,
            json!({"memory_kind":"trace","deep_rows":4,"slice_mode":"full"}),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let shown = format!("n {n} {changes}");
        let mut arms = Vec::new();
        for batch_visits in [false, true] {
            let options = Options {
                batch_visits,
                ..options(n, changes.clone())?
            };
            let root = out.join(format!("{row}-{batch_visits}"));
            let geometry = Geometry::fixture();
            let mut state =
                State::new(geometry, Topology::built(), 7, corpus.cursor(0)?, &options)?;
            let mut store =
                Store::new_precision(&root, geometry, Topology::built(), 7, 2, options.precision)?;
            store.set_paging(options.resident(), 0)?;
            store.sync = options.sync_tiles;
            store.verify = options.verify_tiles;
            let losses = (0..2)
                .map(|_| {
                    unit_in(
                        &mut state,
                        &mut store,
                        &corpus,
                        (options, WaveOrder::Tile),
                        0.003,
                        false,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            store.flush()?;
            let tiles: Vec<_> = store.slots.iter().map(|slot| slot.meta.clone()).collect();
            // Losses, every tile's content hash and version, and the whole training state
            // (shared weights, counters, memory, deep cache, restart signals, cursor).
            arms.push((losses, tiles, state.payloads()?));
        }
        assert_eq!(arms[0], arms[1], "{shown}");
        if changes.get("sync_tiles").is_some() || changes.get("verify_tiles").is_some() {
            assert_eq!(Some(&arms[0]), first.as_ref(), "{shown}");
        }
        first.get_or_insert(arms.swap_remove(0));
    }
    Ok(())
}

#[test]
fn batched_tile_major_evaluation_equals_per_visit_evaluation_bitwise() -> Result<()> {
    use super::super::connected_eval::replay::Replay;
    use super::super::core_corpus::window_before;
    let _guard = tuning::scoped(Knobs {
        connected: true,
        connected_fp32: true,
        ..Knobs::core(0.003, 7)
    });
    let out = fresh("tile-wave-batch-eval")?;
    let text: Vec<u8> = b"the cat sat on the mat. a dog ran by; ".repeat(16);
    let corpus = corpus(&out.join("corpus"), &text)?;
    let probe = b"a dog ran by the mat; the cat sat. a dog".to_vec();
    // (option changes): records memory with deep rows, trace memory.
    for changes in [
        json!({"history":false,"deep_rows":4}),
        json!({"memory_kind":"trace","slice_mode":"full"}),
    ] {
        let options = options(8, changes.clone())?;
        let geometry = Geometry::fixture();
        let mut state = State::new(geometry, Topology::built(), 7, corpus.cursor(0)?, &options)?;
        let mut store = Store::new_precision(
            &out.join(changes.to_string().len().to_string()),
            geometry,
            Topology::built(),
            7,
            2,
            options.precision,
        )?;
        store.set_paging(options.resident(), 0)?;
        unit_in(
            &mut state,
            &mut store,
            &corpus,
            (options, WaveOrder::Tile),
            0.003,
            false,
        )?;
        let items: Vec<(Vec<u8>, u8, u64)> = (1..17)
            .map(|t| (window_before(&probe, t, corpus.window), probe[t], t as u64))
            .collect();
        let mut arms = Vec::new();
        for batch_visits in [false, true] {
            state.options.batch_visits = batch_visits;
            let mut replay = Replay::new(&state, &mut store)?;
            let losses = items
                .chunks(8)
                .map(|chunk| replay.score_batch(chunk))
                .collect::<Result<Vec<_>>>()?;
            arms.push((format!("{losses:?}"), replay.published()?));
        }
        assert_eq!(arms[0], arms[1], "{changes}");
    }
    Ok(())
}

#[test]
fn candidate_gpu_waves_flush_and_store_alike_batched_or_not() -> Result<()> {
    // Runs only where a CUDA device initializes; elsewhere it returns early.
    super::super::gpu_live::reset_session(false);
    let flushes = || super::super::gpu_live::stats()["wave_gpu_flushes"].as_u64();
    if flushes().is_none() {
        eprintln!("skipped: no CUDA device");
        return Ok(());
    }
    let _guard = tuning::scoped(Knobs {
        connected: true,
        connected_fp32: true,
        ..Knobs::core(0.003, 7)
    });
    let out = fresh("tile-wave-batch-gpu")?;
    let text: Vec<u8> = b"the cat sat on the mat. a dog ran by; ".repeat(16);
    let corpus = corpus(&out.join("corpus"), &text)?;
    let mut arms = Vec::new();
    for batch_visits in [false, true] {
        let options = Options {
            batch_visits,
            ..options(4, json!({"history":false}))?
        };
        let geometry = Geometry::candidate();
        let mut state = State::new(geometry, Topology::built(), 7, corpus.cursor(0)?, &options)?;
        let root = out.join(format!("{batch_visits}"));
        let mut store =
            Store::new_precision(&root, geometry, Topology::built(), 7, 2, options.precision)?;
        store.set_paging(options.resident(), 0)?;
        let before = flushes();
        let loss = unit_in(
            &mut state,
            &mut store,
            &corpus,
            (options, WaveOrder::Tile),
            0.003,
            false,
        )?;
        let flushed = flushes().zip(before).map(|(after, before)| after - before);
        store.flush()?;
        let tiles: Vec<_> = store.slots.iter().map(|slot| slot.meta.clone()).collect();
        arms.push((loss.to_bits(), flushed, tiles, state.payloads()?));
    }
    // GPU live, rope on: one queue flush per tile in both arms and identical stored tiles.
    assert_eq!(arms[0].1, Some(TILES as u64));
    assert_eq!(arms[0], arms[1]);
    Ok(())
}
