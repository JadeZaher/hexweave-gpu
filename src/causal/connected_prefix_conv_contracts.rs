use super::*;
use crate::causal::connected_config::{CreditMode, Options};
use crate::causal::connected_precision::{attach_shared, View};
use crate::causal::connected_sections::SharedOptions;
use crate::causal::cursor::Cursor;
use crate::causal::geometry::Topology;
use crate::causal::geometry::{Geometry, VOCAB};
use crate::causal::shared::Shared;
use crate::causal::tuning::Latent;

fn fp32_shared(geometry: Geometry, seed: u64) -> (Shared, Latent) {
    let mut shared = Shared::new(geometry, seed).unwrap();
    let latent =
        crate::causal::connected_adam::fresh(&shared.embedding, 0, shared.embedding.len()).unwrap();
    attach_shared(&mut shared, &latent, View::Fp32).unwrap();
    (shared, latent)
}

#[test]
fn zero_init_parity_and_strict_causality() {
    let geometry = Geometry::fixture();
    let (shared, _) = fp32_shared(geometry, 7);
    let bytes = b"the cats";
    let plain = shared.prefix(bytes).unwrap();
    let zeros = vec![0.0f32; NARROW_OFFSETS.len() * geometry.width];
    let with_zero = shared.prefix_with_conv(bytes, Some(&zeros)).unwrap();
    assert_eq!(plain.memory, with_zero.memory);
    assert_eq!(plain.inverse, with_zero.inverse);

    let weights: Vec<f32> = (0..NARROW_OFFSETS.len() * geometry.width)
        .map(|i| ((i as f32) * 0.13).sin() * 0.4)
        .collect();
    let before = shared.prefix_with_conv(bytes, Some(&weights)).unwrap();
    let mut mutated = bytes.to_vec();
    mutated[4] ^= 0x1f;
    let after = shared.prefix_with_conv(&mutated, Some(&weights)).unwrap();
    let prefix_len = 4 * geometry.width;
    assert_eq!(before.memory[..prefix_len], after.memory[..prefix_len]);
    assert_ne!(before.memory[prefix_len..], after.memory[prefix_len..]);
}

#[test]
fn prefix_conv_gradients_match_finite_differences() {
    let geometry = Geometry::fixture();
    let d = geometry.width;
    let (mut shared, mut latent) = fp32_shared(geometry, 11);
    let bytes = b"abracad";
    let mut weights: Vec<f32> = (0..NARROW_OFFSETS.len() * d)
        .map(|i| ((i as f32) * 0.21 + 0.5).cos() * 0.35)
        .collect();
    let prefix = shared.prefix_with_conv(bytes, Some(&weights)).unwrap();
    let adjoint: Vec<f32> = (0..prefix.memory.len())
        .map(|i| ((i as f32) * 0.17 - 0.3).sin())
        .collect();
    let objective = |s: &Shared, w: &[f32]| -> f64 {
        let p = s.prefix_with_conv(bytes, Some(w)).unwrap();
        p.memory
            .iter()
            .zip(&adjoint)
            .map(|(m, a)| f64::from(*m) * f64::from(*a))
            .sum()
    };

    let mut emb_grad = vec![0.0f32; shared.embedding.len()];
    let conv_grad = shared
        .add_prefix_gradient_with_conv(&prefix, &adjoint, &mut emb_grad)
        .unwrap()
        .expect("conv gradient");

    let eps = 1e-3f32;
    for idx in [0, 3, d - 1, d + 2, 2 * d + 5] {
        let orig = weights[idx];
        weights[idx] = orig + eps;
        let plus = objective(&shared, &weights);
        weights[idx] = orig - eps;
        let minus = objective(&shared, &weights);
        weights[idx] = orig;
        let fd = (plus - minus) / (2.0 * f64::from(eps));
        assert!(
            (fd - f64::from(conv_grad[idx])).abs() < 2e-2,
            "conv grad mismatch at {idx}: analytic={} fd={fd}",
            conv_grad[idx]
        );
    }

    for &(row, byte) in &[(0usize, b'a'), (3, b'b'), (7, b'r')] {
        let idx = row * VOCAB + usize::from(byte);
        let orig = latent.weights[idx];
        latent.weights[idx] = orig + eps;
        attach_shared(&mut shared, &latent, View::Fp32).unwrap();
        let plus = objective(&shared, &weights);
        latent.weights[idx] = orig - eps;
        attach_shared(&mut shared, &latent, View::Fp32).unwrap();
        let minus = objective(&shared, &weights);
        latent.weights[idx] = orig;
        attach_shared(&mut shared, &latent, View::Fp32).unwrap();
        let fd = (plus - minus) / (2.0 * f64::from(eps));
        assert!(
            (fd - f64::from(emb_grad[idx])).abs() < 2e-2,
            "E grad mismatch at ({row}, {byte}): analytic={} fd={fd}",
            emb_grad[idx]
        );
    }
}

#[test]
fn admission_and_checkpoint_roundtrip() {
    let default = Options::default();
    let encoded = serde_json::to_string(&default).unwrap();
    assert!(!encoded.contains("prefix_conv") && !encoded.contains("prefix_conv_wide"));

    let wide_only = Options {
        prefix_conv_wide: true,
        credit_mode: CreditMode::AnchorExact,
        ..Options::default()
    };
    assert!(wide_only.validate().is_err());

    let mut bad = Options {
        prefix_conv: true,
        ..Options::default()
    };
    assert!(bad.validate().is_err());

    bad.credit_mode = CreditMode::AnchorExact;
    assert!(bad.validate().is_ok());

    let with_context = Options {
        context_rows: true,
        ..bad
    };
    assert!(with_context.validate().is_err());

    let shared_opts: SharedOptions = serde_json::from_str(r#"{"sections":2,"wave":8}"#).unwrap();
    let with_shared = Options {
        shared: Some(shared_opts),
        ..bad
    };
    assert!(with_shared.validate().is_err());

    let geometry = Geometry::fixture();
    let fixture = crate::causal::data_tests::Fixture::new();
    let dataset = crate::causal::data::Dataset::open(
        &fixture.root,
        &fixture.pin,
        crate::causal::data_contracts::Split::Train,
    )
    .unwrap();
    let cursor = Cursor::start(&dataset).unwrap();
    let state = State::new(geometry, Topology::built(), 7, cursor, &bad).unwrap();
    let payloads = state.payloads().unwrap();
    let restored = State::restore(&payloads, geometry, Topology::built(), 7).unwrap();
    assert_eq!(restored.prefix_conv, state.prefix_conv);
    let spans = landmark_spans(b"the big dog sat", 4);
    assert_eq!(
        spans,
        vec![
            (0, 4),
            (4, 8),
            (8, 11),
            (11, 12),
            (12, 13),
            (13, 14),
            (14, 15)
        ]
    );
}
