//! Batched visits (`connected.batch_visits`) against the per-visit path: tile caches, outputs,
//! adjoints and gradient sums, then whole tile-order waves, all bitwise.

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
type Job = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

fn jobs(geometry: Geometry, count: usize, deep: bool) -> Vec<Job> {
    let d = geometry.width;
    (0..count as u64)
        .map(|p| {
            let rows = 1 + (p as usize * 5) % geometry.context;
            let deep_rows = if deep { (p as usize) % 3 } else { 0 };
            (
                values(10 + p, d, 1.5),
                values(400 + p, rows * d, 1.0),
                values(800 + p, deep_rows * d, 1.0),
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
                deep: deep.clone(),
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
    let mut deeps: Vec<Vec<f32>> = jobs.iter().map(|job| vec![0.0; job.2.len()]).collect();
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
                deep: (!deep.is_empty()).then_some(deep.as_mut_slice()),
            })
            .collect();
        let total = sum.exact_sum(tile.id, tile.geometry, jobs.len() as u32)?;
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
            let mut gradient = TileGradients::zeros(tile.geometry, tile.id)?;
            let cache = &forward.1;
            results.push(if deep.is_empty() {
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
                    deep,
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
        .chain(prefixes.iter().chain(&deeps).map(|sink| bits(sink)))
        .chain(forwards.iter().map(forward_bits))
        .collect();
    let means = mean.values.iter().flat_map(|values| bits(values)).collect();
    Ok((adjoints, means))
}

#[test]
fn batched_visits_equal_per_visit_visits_bitwise() -> Result<()> {
    let geometry = Geometry::fixture();
    // (positions, deep rows, rope): lane tails 1 and 7, one full lane group, four groups.
    for (n, deep, rope) in [
        (1, false, true),
        (7, true, true),
        (8, false, false),
        (32, true, true),
        (32, false, false),
    ] {
        let _guard = tuning::scoped(Knobs {
            connected: true,
            connected_fp32: true,
            rope,
            slice_mode: super::super::connected_config::SliceMode::Windowed,
            ..Knobs::core(0.003, 7)
        });
        let mut tile = Tile::new(geometry, 3, 7)?;
        let masters = latents(&tile)?;
        attach_tile(&mut tile, &masters, View::Fp32)?;
        let jobs = jobs(geometry, n, deep);
        let shown = format!("n {n} deep {deep} rope {rope}");
        assert!(tile.batched(true), "{shown}");
        assert_eq!(
            visit(&tile, &jobs, true)?,
            visit(&tile, &jobs, false)?,
            "{shown}"
        );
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
    // (wave size, option changes): records memory, deep rows, trace memory with deep rows.
    for (n, changes) in [
        (8, json!({})),
        (32, json!({"history":false,"deep_rows":4})),
        (7, json!({"memory_kind":"trace","deep_rows":4,"slice_mode":"full"})),
    ] {
        let shown = format!("n {n} {changes}");
        let mut arms = Vec::new();
        for batch_visits in [false, true] {
            let options = Options {
                batch_visits,
                ..options(n, changes.clone())?
            };
            let root = out.join(format!("{n}-{batch_visits}"));
            let geometry = Geometry::fixture();
            let mut state = State::new(geometry, 7, corpus.cursor(0)?, &options)?;
            let mut store = Store::new_precision(&root, geometry, 7, 2, options.precision)?;
            store.set_paging(options.resident(), 0)?;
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
    }
    Ok(())
}
