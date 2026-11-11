use anyhow::{ensure, Result};
use std::sync::OnceLock;

struct Tables {
    w16: Vec<f32>,
    w128: Vec<f32>,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

fn build(width: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 1024 * width];
    for position in 0..1024 {
        let row = &mut out[position * width..(position + 1) * width];
        for j in 0..width / 2 {
            let phase = position as f64 * 10000_f64.powf(-2.0 * j as f64 / width as f64);
            row[2 * j] = phase.sin() as f32;
            row[2 * j + 1] = phase.cos() as f32;
        }
    }
    out
}

pub(super) fn add(position: usize, embedding: &mut [f32]) -> Result<()> {
    ensure!(
        matches!(embedding.len(), 16 | 128) && position < 1024,
        "invalid sinusoidal position shape"
    );
    let tables = TABLES.get_or_init(|| Tables {
        w16: build(16),
        w128: build(128),
    });
    let width = embedding.len();
    let table = if width == 128 {
        &tables.w128
    } else {
        &tables.w16
    };
    super::connected_simd::add_slice(embedding, &table[position * width..(position + 1) * width]);
    super::norm::finite(embedding)
}
