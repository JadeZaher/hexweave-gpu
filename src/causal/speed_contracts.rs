//! Bit-identity of the speed rewrites (CONNECTED.md §Speed notes) against the loops they replace.

use super::connected_adam::{propose, Betas};
use super::norm::{all_finite, odd_nonnegative};
use super::tuning::Latent;
use crate::ternary::TernaryMatrix;

/// Deterministic values with signed zeros and a spread of magnitudes.
fn values(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    (0..count)
        .map(|i| match i % 17 {
            3 => -0.0,
            _ => (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0,
        })
        .collect()
}

#[test]
fn block_scans_equal_the_reference_predicates() {
    let specials = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -1.0,
        f32::MIN_POSITIVE / 4.0,
    ];
    for length in [1, 63, 64, 65, 129, 300] {
        for position in [0, length / 2, length - 1] {
            for special in specials {
                let mut probe = values(length as u64, length)
                    .iter()
                    .map(|v| v.abs())
                    .collect::<Vec<_>>();
                probe[position] = special;
                assert_eq!(all_finite(&probe), probe.iter().all(|v| v.is_finite()));
                let reference = probe.iter().skip(1).step_by(2).all(|v| *v >= 0.0);
                assert_eq!(
                    odd_nonnegative(&probe),
                    reference,
                    "{length} {position} {special}"
                );
            }
        }
    }
}

#[test]
fn adam_propose_equals_the_flat_scalar_loop_bitwise() {
    for (length, used) in [(1, 1), (37, 37), (200, 133)] {
        let gradient = values(2, used);
        let moments = values(3, 2 * length)
            .iter()
            .map(|v| v.abs() * 0.01)
            .collect::<Vec<_>>();
        let latent = Latent {
            weights: values(1, length),
            moments: moments.clone(),
            step: 4,
        };
        let (rate, mut expected_moments) = (0.002, moments);
        let (b1, b2) = (1.0 - 0.9f64.powi(5), 1.0 - 0.999f64.powi(5));
        let mut expected = Vec::new();
        let mut opposed = 0;
        for (index, gradient) in gradient.iter().enumerate() {
            let g = f64::from(*gradient);
            let m = 0.9 * f64::from(expected_moments[2 * index]) + 0.1 * g;
            let v = 0.999 * f64::from(expected_moments[2 * index + 1]) + 0.001 * g * g;
            expected_moments[2 * index] = m as f32;
            expected_moments[2 * index + 1] = v as f32;
            let update = (-rate * (m / b1) / ((v / b2).sqrt() + 1e-8)) as f32;
            opposed += usize::from(f64::from(update) * g > 0.0);
            expected.push(update);
        }
        let mut got = latent;
        let (delta, got_opposed) = propose(&mut got, &gradient, rate, Betas::DEFAULT).unwrap();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            (bits(&delta), got_opposed),
            (bits(&expected), opposed),
            "{length}"
        );
        assert_eq!(bits(&got.moments), bits(&expected_moments), "{length}");
    }
}

#[test]
fn in_place_trit_writes_pack_like_a_rebuild() {
    for (rows, cols) in [(1, 1), (3, 7), (16, 33)] {
        let mut matrix = TernaryMatrix::new(rows, cols, 9).unwrap();
        let mut trits: Vec<i8> = (0..matrix.len())
            .map(|i| matrix.value(i).unwrap())
            .collect();
        for (i, value) in values(5, matrix.len()).iter().enumerate().step_by(3) {
            let trit = super::connected_adam::trit(*value);
            assert_eq!(matrix.replace(i, trit).unwrap(), trits[i] != trit);
            trits[i] = trit;
        }
        let rebuilt = TernaryMatrix::from_values(rows, cols, &trits).unwrap();
        assert_eq!(matrix.packed_bytes(), rebuilt.packed_bytes());
        let decoded = TernaryMatrix::from_packed(rows, cols, rebuilt.packed_bytes()).unwrap();
        assert_eq!(decoded.packed_bytes(), rebuilt.packed_bytes());
        let mut bad = rebuilt.packed_bytes().to_vec();
        bad[0] |= 0b11 << 2 * ((rows * cols).min(4) - 1);
        assert!(TernaryMatrix::from_packed(rows, cols, &bad).is_err());
    }
}

#[test]
fn commit_packs_like_the_old_decode_and_repack() {
    for (rows, cols, start, length) in [(3, 7, 2, 15), (3, 7, 0, 21), (1, 5, 1, 4)] {
        let mut matrix = TernaryMatrix::new(rows, cols, 4).unwrap();
        let weights = values(7, length);
        let mut latent = Latent {
            weights: weights.clone(),
            moments: vec![0.0; 2 * length],
            step: 1,
        };
        // Zero deltas keep some trits unchanged; large ones flip others (incl. the final byte).
        let delta: Vec<f32> = (0..length)
            .map(|i| if i % 3 == 0 { 0.0 } else { 1.5 * (i as f32 - 6.0).signum() })
            .collect();
        let mut trits: Vec<i8> = (0..matrix.len())
            .map(|i| matrix.value(i).unwrap())
            .collect();
        let (keep, cap) = (0.99, 100.0);
        let committed =
            super::connected_update_scale::commit(&mut matrix, &mut latent, start, &delta, keep, cap)
                .unwrap();
        let mut expected = 0;
        for (i, weight) in latent.weights.iter().enumerate() {
            let trit = super::connected_adam::trit(*weight);
            expected += usize::from(trits[start + i] != trit);
            trits[start + i] = trit;
        }
        let rebuilt = TernaryMatrix::from_values(rows, cols, &trits).unwrap();
        assert_eq!(matrix.packed_bytes(), rebuilt.packed_bytes());
        assert_eq!(committed.transitions, expected);
    }
}
