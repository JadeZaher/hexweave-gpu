//! Deep-row attention and credit at one tile: finite-difference adjoints of the mass gate and
//! of an earlier position's output, detached credit, bitwise-off gate and rope distances.

use super::super::attention::{distance, forward_rows};
use super::super::geometry::Geometry;
use super::super::tile::Tile;
use super::contracts::knobs_with;
use super::*;
use crate::causal::geometry::Topology;

/// A deterministic vector in [-1, 1).
fn vector(seed: u64, width: usize) -> Vec<f32> {
    (0..width as u64)
        .map(|i| ((seed * 31 + i * 17) % 13) as f32 / 6.5 - 1.0)
        .collect()
}

fn close(analytic: f64, numeric: f64, what: &str) {
    let tolerance = 2e-3 + 2e-2 * numeric.abs().max(analytic.abs());
    assert!(
        (analytic - numeric).abs() <= tolerance,
        "{what}: {analytic} vs {numeric}"
    );
}

#[test]
fn deep_row_adjoints_match_finite_differences_and_detach_without_credit() -> Result<()> {
    let _guard = knobs_with(false);
    let width = Geometry::fixture().width;
    let tile = Tile::new(Geometry::fixture(), Topology::built(), 1, 7)?;
    let memory: Vec<f32> = (1..4).flat_map(|seed| vector(seed, width)).collect();
    let (input, history, upstream) = (vector(9, width), vec![0.0; width], vector(11, width));
    let outputs = [vector(5, width), vector(6, width)];
    // Position 1 at depth 1 reads position 0's depth-0 output (a same-wave source).
    let cache = Cache::new(2, crate::causal::geometry::TILES);
    let batch = Batch::new(&cache, vec![0, 1], vec![false, false])?;
    assert_eq!(batch.sources[1], vec![Source::Batch(0)]);
    let loss = |earlier: &[f32], gate: &Gate| -> Result<f64> {
        let rows = batch.rows(&cache, &[earlier, &outputs[1]], (1, 1), gate);
        let output = tile.forward_deep(&input, &memory, rows, &history)?.0.output;
        Ok(output
            .iter()
            .zip(&upstream)
            .map(|(o, u)| f64::from(o * u))
            .sum())
    };
    let eps = 1e-3f32;
    // The mass gate at 0 (closed, still trained) and open; credit on and detached.
    for (open, credit_on) in [(0.0, true), (0.5, true), (0.5, false)] {
        let mut gate = Gate::new(width);
        gate.gate = open;
        gate.kind = vector(7, width).iter().map(|v| 0.1 * v).collect();
        let rows = batch.rows(&cache, &[&outputs[0], &outputs[1]], (1, 1), &gate);
        let mut sink = (vec![0.0; rows.rows.len()], 0.0);
        let (_, frame) = tile.forward_deep(&input, &memory, rows, &history)?;
        let sinks = (&mut sink.0[..], &mut sink.1);
        tile.backward_deep(&frame, &memory, &history, &upstream, None, sinks, None)?;
        let mut credit = Credit::new(width);
        credit.add(&batch, (1, &gate), &sink.0, sink.1, credit_on);
        let gradient = credit.gradient[0];
        let mut adjoints = vec![vec![0.0f32; width]; 2];
        credit.settle(&mut adjoints, |a| a)?;
        let shifted = |delta: f32| Gate {
            gate: gate.gate + delta,
            ..gate.clone()
        };
        let numeric = (loss(&outputs[0], &shifted(eps))? - loss(&outputs[0], &shifted(-eps))?)
            / f64::from(2.0 * eps);
        close(gradient, numeric, "dL/dgate");
        assert!(gradient != 0.0, "the gate trains at {open}");
        assert!(adjoints[1].iter().all(|a| *a == 0.0));
        if !credit_on {
            // Detached: exactly nothing reaches the earlier position.
            assert!(adjoints[0].iter().all(|a| *a == 0.0));
            continue;
        }
        for c in 0..width {
            let moved = |delta: f32| {
                let mut earlier = outputs[0].clone();
                earlier[c] += delta;
                loss(&earlier, &gate)
            };
            let numeric = (moved(eps)? - moved(-eps)?) / f64::from(2.0 * eps);
            close(f64::from(adjoints[0][c]), numeric, "dL/d earlier output");
        }
    }
    Ok(())
}

#[test]
fn closed_gate_is_bitwise_off_and_deep_rows_take_their_byte_rope_distance() -> Result<()> {
    let _guard = knobs_with(false);
    let (width, heads) = (Geometry::fixture().width, Geometry::fixture().heads);
    let tile = Tile::new(Geometry::fixture(), Topology::built(), 2, 7)?;
    let shallow = 5;
    let memory: Vec<f32> = (1..=shallow as u64)
        .flat_map(|seed| vector(seed, width))
        .collect();
    let input = vector(9, width);
    let plain = forward_rows(&tile, &input, &memory, (Vec::new(), 0.0))?;
    // Gate 0: deep rows present, probabilities and output exactly those without them.
    let closed = forward_rows(&tile, &input, &memory, (vector(3, 2 * width), 0.0))?;
    assert_eq!(closed.probabilities, plain.probabilities);
    assert_eq!(closed.output, plain.output);
    // Deep row j (position t-j) copies window row t-j: same row and distance, so at g = 1 the
    // same probability.
    let deep: Vec<f32> = (1..=2)
        .flat_map(|j| memory[(shallow - 1 - j) * width..(shallow - j) * width].to_vec())
        .collect();
    let mixed = forward_rows(&tile, &input, &memory, (deep, 1.0))?.probabilities;
    for head in 0..heads {
        let p = &mixed[head * (shallow + 2)..(head + 1) * (shallow + 2)];
        for j in 1..=2 {
            assert_eq!(distance(shallow, shallow - 1 - j), j);
            assert_eq!(distance(shallow, shallow + j - 1), j);
            assert_eq!(
                p[shallow + j - 1],
                p[shallow - 1 - j],
                "head {head} row {j}"
            );
        }
    }
    Ok(())
}
