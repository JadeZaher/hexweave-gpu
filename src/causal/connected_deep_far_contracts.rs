//! Far deep rows: which positions are read, exact adjoints of the gate, type and same-wave far
//! sources, the span distance of a far row, and a real far run that trains, round-trips and
//! refuses a plain checkpoint.

use super::super::attention::forward_rows;
use super::super::attention_reverse::DeepSink;
use super::super::connected_landmark::log_spans;
use super::super::connected_state::State;
use super::super::connected_store::Store;
use super::super::geometry::{Geometry, Topology, TILES};
use super::super::tile::{Reverse, Tile, Visit};
use super::super::tuning::{self, Knobs};
use super::contracts::{options, text_corpus, train};
use super::*;
use serde_json::json;

/// Connected rope knobs with far deep rows; tile-level tests run the ternary tiles directly.
pub(super) fn far_knobs(fp32: bool) -> tuning::Scoped {
    tuning::scoped(Knobs {
        connected: true,
        connected_fp32: fp32,
        rope: true,
        deep_far: true,
        ..Knobs::core(0.003, 7)
    })
}

/// A deterministic vector in [-1, 1).
pub(super) fn vector(seed: u64, width: usize) -> Vec<f32> {
    (0..width as u64)
        .map(|i| ((seed * 31 + i * 17) % 13) as f32 / 6.5 - 1.0)
        .collect()
}

/// The offsets (positions back) `rows` deep rows read for stream position `t` with a window of
/// `n` bytes, every earlier position back to the stream start (key 0) cached.
fn chosen(far: bool, rows: usize, (t, n): (u64, usize)) -> Result<Vec<u64>> {
    let mut cache = Cache::with(rows, far, TILES);
    let output = [0.0f32; 2];
    for key in 0..t {
        cache.push(key, key == 0, std::iter::repeat_n(&output[..], TILES - 1))?;
    }
    let batch = Batch::windowed(&cache, vec![t], vec![false], &[n])?;
    Ok(batch.sources[0]
        .iter()
        .map(|source| match source {
            Source::Cached(back) => *back as u64 + 1,
            Source::Batch(_) => unreachable!("a batch of one has no same-wave rows"),
        })
        .collect())
}

#[test]
fn far_rows_are_the_nearest_log_spans_beyond_32_bytes_at_their_newest_byte() -> Result<()> {
    // (far, rows, (stream position, window bytes)): full windows, story starts (the window is
    // [START] plus t bytes), a window the curriculum cut short, and near rows ignoring it.
    for (far, rows, (t, n)) in [
        (true, 32, (5000, 4095)),
        (true, 48, (5000, 4095)),
        (true, 32, (100, 101)),
        (true, 32, (40, 41)),
        (true, 32, (20, 21)),
        (true, 32, (5000, 150)),
        (false, 4, (5000, 3)),
    ] {
        let offsets = chosen(far, rows, (t, n))?;
        let expected: Vec<u64> = if far {
            // Span `(start, end)` of the window's log spans has its newest byte `n - end` bytes
            // behind the window's newest, which is where position `t - (n - end)` ended.
            let mut ends: Vec<u64> = log_spans(n)
                .iter()
                .map(|&(_, end)| (n - end) as u64)
                .collect();
            ends.retain(|distance| *distance >= FAR_FROM as u64);
            ends.reverse();
            ends.truncate(rows);
            ends
        } else {
            (1..=rows as u64).collect()
        };
        assert_eq!(
            offsets, expected,
            "far {far} rows {rows} position {t} window {n}"
        );
        assert!(offsets.iter().all(|j| !far || (33..=t).contains(j)));
    }
    // The reach (positions a cache retains) at R = 32 and at the admitted maximum.
    assert_eq!(
        (offset(true, 0), reach(true, 32), reach(true, 48)),
        (34, 183, 471)
    );
    Ok(())
}

#[test]
fn far_gate_type_and_same_wave_source_gradients_match_finite_differences() -> Result<()> {
    let _guard = far_knobs(false);
    let width = Geometry::fixture().width;
    let tile = Tile::new(Geometry::fixture(), Topology::built(), 1, 7)?;
    let memory: Vec<f32> = (1..4).flat_map(|seed| vector(seed, width)).collect();
    let (input, history, upstream) = (vector(9, width), vec![0.0; width], vector(11, width));
    // A wave of 40 positions with 4 far rows; the last position reads offsets 34, 36 and 38.
    let (length, reader) = (40, 39);
    let outputs: Vec<Vec<f32>> = (0..length).map(|p| vector(100 + p as u64, width)).collect();
    let cache = Cache::with(4, true, TILES);
    let batch = Batch::windowed(
        &cache,
        (0..length as u64).collect(),
        vec![false; length],
        &[500; 40],
    )?;
    assert_eq!(
        batch.sources[reader],
        [Source::Batch(5), Source::Batch(3), Source::Batch(1)]
    );
    let loss = |outputs: &[Vec<f32>], gate: &Gate| -> Result<f64> {
        let refs: Vec<&[f32]> = outputs.iter().map(Vec::as_slice).collect();
        let rows = batch.rows(&cache, &refs, (reader, 1), gate);
        let output = tile.forward_deep(&input, &memory, rows, &history)?.0.output;
        Ok(output
            .iter()
            .zip(&upstream)
            .map(|(o, u)| f64::from(o * u))
            .sum())
    };
    let mut gate = Gate::new(width);
    gate.gate = 0.5;
    gate.kind = vector(7, width).iter().map(|v| 0.1 * v).collect();
    let refs: Vec<&[f32]> = outputs.iter().map(Vec::as_slice).collect();
    let rows = batch.rows(&cache, &refs, (reader, 1), &gate);
    let mut sink = (vec![0.0; rows.rows.len()], 0.0);
    let (_, frame) = tile.forward_deep(&input, &memory, rows, &history)?;
    tile.backward_deep(
        &frame,
        &memory,
        &history,
        &upstream,
        None,
        (&mut sink.0[..], &mut sink.1),
        None,
    )?;
    // The default batched visit forward and reverse (`batch_visits`) give the same row
    // adjoints and gate gradient bit for bit, so the finite differences below cover both.
    let rows = batch.rows(&cache, &refs, (reader, 1), &gate);
    let visit = Visit {
        input: &input,
        memory: &memory,
        deep: rows,
        history: &history,
    };
    let forwards = tile.forward_batch(vec![visit])?;
    let mut batched = (vec![0.0; sink.0.len()], 0.0);
    let deep = DeepSink {
        rows: &mut batched.0,
        gate: &mut batched.1,
    };
    let job = Reverse {
        cache: &forwards[0].1,
        memory: &memory,
        upstream: &upstream,
        prefix: None,
        deep: Some(deep),
    };
    tile.backward_batch(vec![job], None)?;
    assert_eq!((&batched.0, batched.1), (&sink.0, sink.1));
    let mut credit = Credit::new(width);
    credit.add(&batch, (reader, &gate), &sink.0, sink.1, true);
    let gradient = credit.gradient.clone();
    let mut adjoints = vec![vec![0.0f32; width]; length];
    credit.settle(&mut adjoints, |a| a)?;
    let eps = 1e-3f32;
    let central = |f: &dyn Fn(f32) -> Result<f64>| {
        Ok::<f64, anyhow::Error>((f(eps)? - f(-eps)?) / f64::from(2.0 * eps))
    };
    let close = |analytic: f64, numeric: f64, what: &str| {
        let tolerance = 2e-3 + 2e-2 * numeric.abs().max(analytic.abs());
        assert!(
            (analytic - numeric).abs() <= tolerance,
            "{what}: {analytic} vs {numeric}"
        );
    };
    let shifted = |d: f32| Gate {
        gate: gate.gate + d,
        ..gate.clone()
    };
    close(
        gradient[0],
        central(&|d| loss(&outputs, &shifted(d)))?,
        "dL/dgate",
    );
    for c in (0..width).step_by(3) {
        let numeric = central(&|d| {
            let mut kind = gate.kind.clone();
            kind[c] += d;
            loss(
                &outputs,
                &Gate {
                    kind,
                    ..gate.clone()
                },
            )
        })?;
        close(gradient[1 + c], numeric, &format!("dL/dtype[{c}]"));
    }
    // Credit reaches exactly the three far sources, with their finite-difference adjoint.
    for (position, adjoint) in adjoints.iter().enumerate() {
        let owed = matches!(position, 1 | 3 | 5);
        assert_eq!(
            adjoint.iter().any(|a| *a != 0.0),
            owed,
            "position {position}"
        );
        if !owed {
            continue;
        }
        for c in (0..width).step_by(5) {
            let numeric = central(&|d| {
                let mut moved = outputs.clone();
                moved[position][c] += d;
                loss(&moved, &gate)
            })?;
            close(
                f64::from(adjoint[c]),
                numeric,
                &format!("dL/d source {position}[{c}]"),
            );
        }
    }
    Ok(())
}

#[test]
fn far_rows_score_at_their_own_span_distances_not_a_wrong_mapping() -> Result<()> {
    let width = Geometry::fixture().width;
    let tile = Tile::new(Geometry::fixture(), Topology::built(), 2, 7)?;
    let shallow = 40;
    let memory: Vec<f32> = (1..=shallow as u64)
        .flat_map(|seed| vector(seed, width))
        .collect();
    let input = vector(9, width);
    // Window row i lies 39 - i bytes back: row 5 at 34 and row 3 at 36, the first two far offsets.
    let window_row = |i: usize| memory[i * width..(i + 1) * width].to_vec();
    let probabilities = |rows: [usize; 2]| -> Result<Vec<f32>> {
        let deep = [window_row(rows[0]), window_row(rows[1])].concat();
        Ok(forward_rows(&tile, &input, &memory, (deep, 1.0))?.probabilities)
    };
    let heads = Geometry::fixture().heads;
    let at = |p: &[f32], head: usize, row: usize| p[head * (shallow + 2) + row];
    {
        // Far: deep rows 0 and 1 copy window rows 5 and 3, so each takes that row's probability.
        let _far = far_knobs(false);
        let (right, wrong) = (probabilities([5, 3])?, probabilities([3, 5])?);
        for head in 0..heads {
            assert_eq!(
                at(&right, head, shallow),
                at(&right, head, 5),
                "head {head}"
            );
            assert_eq!(
                at(&right, head, shallow + 1),
                at(&right, head, 3),
                "head {head}"
            );
            // Swapped sources sit at the wrong distances, so they no longer match.
            assert_ne!(
                at(&wrong, head, shallow),
                at(&wrong, head, 3),
                "head {head}"
            );
        }
    }
    // Near mapping (distances 1 and 2) puts the same rows elsewhere: no match with row 5 / 3.
    let _near = tuning::scoped(Knobs {
        connected: true,
        rope: true,
        ..Knobs::core(0.003, 7)
    });
    let near = probabilities([5, 3])?;
    assert!((0..heads).all(|head| at(&near, head, shallow) != at(&near, head, 5)));
    Ok(())
}

#[test]
fn deep_weights_read_the_head_major_probability_layout() -> Result<()> {
    // Each head's probabilities (window rows then deep rows) sum to 1, and the deep rows' mean
    // weights add up to `deep_mass`, which slices the same layout independently.
    let _guard = far_knobs(false);
    let width = Geometry::fixture().width;
    let tile = Tile::new(Geometry::fixture(), Topology::built(), 2, 7)?;
    let shallow = 5;
    let memory: Vec<f32> = (1..=shallow as u64).flat_map(|seed| vector(seed, width)).collect();
    let deep: Vec<f32> = (10..13).flat_map(|seed| vector(seed, width)).collect();
    let (_, cache) = tile.forward_deep(&vector(9, width), &memory, (deep, 0.7), &vec![0.0; width])?;
    let weights = tile.deep_weights(&cache, shallow);
    assert_eq!(weights.len(), 3);
    let total: f64 = weights.iter().map(|w| f64::from(*w)).sum();
    assert!((total - tile.deep_mass(&cache, shallow)).abs() < 1e-6);
    assert!(total > 0.0 && total < 1.0);
    Ok(())
}

#[test]
fn far_run_trains_round_trips_and_refuses_a_plain_checkpoint() -> Result<()> {
    let _guard = far_knobs(true);
    // Windows of 64 bytes, so far offsets 34..=63 exist once a story is 34 bytes in.
    let geometry = Geometry {
        context: 64,
        ..Geometry::fixture()
    };
    let out = super::super::connected_storage_contracts::fresh("deep-far-run")?;
    let mut corpus = text_corpus(&out)?;
    corpus.window = 64;
    let options = options(json!({"deep_rows": 4, "deep_far": true}))?;
    options.validate()?;
    let mut state = State::new(geometry, Topology::built(), 7, corpus.cursor(0)?, &options)?;
    let mut store = Store::new_precision(
        &out.join("tiles"),
        geometry,
        Topology::built(),
        7,
        2,
        options.precision,
    )?;
    store.set_paging(2, 0)?;
    train(&mut state, &mut store, &corpus, 8)?;
    // 64 positions trained: the cache retains the farthest row's offset (40), not R = 4.
    let cache = state.deep.as_ref().expect("deep cache");
    assert_eq!(
        (cache.len(), cache.reach(), cache.newest),
        (40, 40, Some(63))
    );
    let payloads = state.payloads()?;
    assert_eq!(
        State::restore(&payloads, geometry, Topology::built(), 7)?.payloads()?,
        payloads
    );
    // A far cache under plain options is refused, and a plain cache under far options.
    for far_cache in [true, false] {
        let mut record: serde_json::Value = serde_json::from_slice(&payloads["connected.json"])?;
        if far_cache {
            record["options"]
                .as_object_mut()
                .unwrap()
                .remove("deep_far");
        } else {
            record["options"]["deep_far"] = json!(true);
            record["deep"].as_object_mut().unwrap().remove("far");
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
