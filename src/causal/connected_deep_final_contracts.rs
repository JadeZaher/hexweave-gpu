//! Final-state deep rows (`deep_source: final`): the row is the last path tile's output at the
//! source position for every reading tile, absent unless that position is in an earlier wave,
//! exact gate/type gradients with no credit to the source, and a real run that trains,
//! round-trips and refuses a mismatched checkpoint.

use super::super::connected_state::State;
use super::super::connected_store::Store;
use super::super::connected_sweep::path;
use super::super::geometry::{Geometry, Topology, TILES};
use super::super::store_api::TileStore;
use super::super::tile::Tile;
use super::contracts::{options, text_corpus, train};
use super::far_contracts::{far_knobs, vector};
use super::*;
use serde_json::json;

/// Positions 0..40 each with `TILES` per-depth outputs, pushed into a cache of `rows` far rows.
fn filled(last: bool, rows: usize) -> (Cache, Vec<Vec<Vec<f32>>>) {
    let outputs: Vec<Vec<Vec<f32>>> = (0..40u64)
        .map(|p| {
            (0..TILES as u64)
                .map(|d| vector(1000 + p * 20 + d, 16))
                .collect()
        })
        .collect();
    let mut cache = Cache::sourced(rows, (true, last), TILES);
    for (key, position) in outputs.iter().enumerate() {
        let per_depth = position.iter().map(Vec::as_slice);
        cache.push(key as u64, key == 0, per_depth);
    }
    (cache, outputs)
}

#[test]
fn final_rows_are_the_last_tile_output_at_every_depth_with_exact_detached_gradients() -> Result<()>
{
    let _guard = far_knobs(false);
    let width = Geometry::fixture().width;
    let (cache, outputs) = filled(true, 4);
    let (batch, previous) = (
        Batch::windowed(&cache, vec![40], vec![false], &[500])?,
        Batch::windowed(&filled(false, 4).0, vec![40], vec![false], &[500])?,
    );
    // Offsets 34, 36, 38, 40 from position 40 read positions 6, 4, 2, 0: the same sources as
    // previous-tile rows, whatever the cache holds per position.
    let positions = [6, 4, 2, 0];
    assert_eq!(batch.sources, previous.sources);
    assert_eq!(batch.sources[0].len(), 4);
    let mut gate = Gate::new(width);
    gate.gate = 0.5;
    gate.kind = vector(7, width).iter().map(|v| 0.1 * v).collect();
    for depth in [0, 7, TILES - 1] {
        let rows = batch.rows(&cache, &[], (0, depth), &gate).0;
        for (row, position) in positions.iter().enumerate() {
            let last = &outputs[*position][TILES - 1];
            let want: Vec<f32> = last.iter().zip(&gate.kind).map(|(o, t)| o + t).collect();
            assert_eq!(
                &rows[row * width..(row + 1) * width],
                &want[..],
                "depth {depth}"
            );
        }
    }
    // A position's own wave has no final state yet: a batch past the first far offset is refused.
    let late = (40..75).collect();
    assert!(Batch::windowed(&cache, late, vec![false; 35], &[500; 35]).is_err());
    // Gate and type gradients are right with these rows; credit (off) reaches nothing.
    let tile = Tile::new(Geometry::fixture(), Topology::built(), 0, 7)?;
    let memory: Vec<f32> = (1..4).flat_map(|seed| vector(seed, width)).collect();
    let (input, history, upstream) = (vector(9, width), vec![0.0; width], vector(11, width));
    let loss = |gate: &Gate| -> Result<f64> {
        let rows = batch.rows(&cache, &[], (0, 0), gate);
        let output = tile.forward_deep(&input, &memory, rows, &history)?.0.output;
        Ok(output
            .iter()
            .zip(&upstream)
            .map(|(o, u)| f64::from(o * u))
            .sum())
    };
    let rows = batch.rows(&cache, &[], (0, 0), &gate);
    let mut sink = (vec![0.0; rows.0.len()], 0.0);
    let (_, frame) = tile.forward_deep(&input, &memory, rows, &history)?;
    let sinks = (&mut sink.0[..], &mut sink.1);
    tile.backward_deep(&frame, &memory, &history, &upstream, None, sinks, None)?;
    let mut credit = Credit::new(width);
    credit.add(&batch, (0, &gate), &sink.0, sink.1, false);
    assert!(credit.pending.is_empty());
    let gradient = credit.gradient.clone();
    let mut adjoints = vec![vec![0.0f32; width]];
    credit.settle(&mut adjoints, |a| a)?;
    assert!(adjoints[0].iter().all(|a| *a == 0.0));
    let eps = 1e-3f32;
    let central = |f: &dyn Fn(f32) -> Gate| {
        Ok::<f64, anyhow::Error>((loss(&f(eps))? - loss(&f(-eps))?) / f64::from(2.0 * eps))
    };
    let close = |analytic: f64, numeric: f64, what: String| {
        let tolerance = 2e-3 + 2e-2 * numeric.abs().max(analytic.abs());
        assert!(
            (analytic - numeric).abs() <= tolerance,
            "{what}: {analytic} vs {numeric}"
        );
    };
    let numeric = central(&|d| Gate {
        gate: gate.gate + d,
        ..gate.clone()
    })?;
    close(gradient[0], numeric, "dL/dgate".into());
    for c in (0..width).step_by(3) {
        let numeric = central(&|d| {
            let mut kind = gate.kind.clone();
            kind[c] += d;
            Gate {
                kind,
                ..gate.clone()
            }
        })?;
        close(gradient[1 + c], numeric, format!("dL/dtype[{c}]"));
    }
    Ok(())
}

#[test]
fn final_run_trains_with_a_depth_zero_gate_round_trips_and_refuses_a_mismatch() -> Result<()> {
    let _guard = far_knobs(true);
    let geometry = Geometry {
        context: 64,
        ..Geometry::fixture()
    };
    let out = super::super::connected_storage_contracts::fresh("deep-final-run")?;
    let mut corpus = text_corpus(&out)?;
    corpus.window = 64;
    let change = json!({"deep_rows": 4, "deep_far": true, "deep_source": "final",
        "deep_rows_credit": false});
    let options = options(change)?;
    options.validate()?;
    let mut state = State::new(geometry, Topology::built(), 7, corpus.cursor(0)?, &options)?;
    let tiles = out.join("tiles");
    let mut store =
        Store::new_precision(&tiles, geometry, Topology::built(), 7, 2, options.precision)?;
    store.set_paging(2, 0)?;
    train(&mut state, &mut store, &corpus, 8)?;
    // One vector per position, 40 positions deep; the first path tile also carries a gate.
    let cache = state.deep.as_ref().expect("deep cache");
    assert_eq!(
        (cache.len(), cache.reach(), cache.newest),
        (40, 40, Some(63))
    );
    assert_eq!(cache.bytes(), 40 * geometry.width * 4);
    let first = store.read(path()[0].tile, |tile| Ok(tile.deep.is_some()))?;
    assert!(first, "depth 0 reads final-state rows, so it trains a gate");
    let payloads = state.payloads()?;
    assert_eq!(
        State::restore(&payloads, geometry, Topology::built(), 7)?.payloads()?,
        payloads
    );
    // A final cache under previous options, and a previous cache under final options.
    for final_cache in [true, false] {
        let mut record: serde_json::Value = serde_json::from_slice(&payloads["connected.json"])?;
        if final_cache {
            record["options"]
                .as_object_mut()
                .unwrap()
                .remove("deep_source");
        } else {
            record["deep"].as_object_mut().unwrap().remove("last");
        }
        let mut forged = payloads.clone();
        forged.insert("connected.json".into(), serde_json::to_vec(&record)?);
        let error = State::restore(&forged, geometry, Topology::built(), 7)
            .err()
            .expect("refused");
        assert!(error.to_string().contains("deep-row cache"), "{error}");
    }
    Ok(())
}
