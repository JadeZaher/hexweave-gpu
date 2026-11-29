//! Wave-batched stacked per-tile queues with a 4-slot RTX 4060 VRAM LRU tile cache.

use super::connected_config::{Options, SliceMode};
use super::connected_precision::{self as precision, Precision};
use super::connected_simd as simd;
use super::connected_store::Store;
use super::connected_update::{self as update, Mode};
use super::ffn;
use super::geometry::Geometry;
use super::gpu_cuda::CudaContext;
use super::norm;
use super::tile::Tile;
use super::tile_gradients::{TileGradients, A, DOWN, G};
use super::tuning::{self, Knobs};
use anyhow::{Context, Result};
use serde_json::json;
use std::time::Instant;

pub(super) const VRAM_SLOT_CAP: usize = 4;

pub(super) struct VramSlot {
    pub(super) tile_id: usize,
    pub(super) version: u64,
    pub(super) mode: precision::View,
    pub(super) ptrs: [u64; 6],
    bytes: usize,
}

/// Bounded 4-slot GPU VRAM LRU cache for tile FFN matrices `[G, A, DOWN]` and gradients `[dG, dA, dDOWN]`.
pub(super) struct GpuTileCache {
    pub(super) slots: Vec<VramSlot>,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub peak_slots: usize,
    pub peak_vram_bytes: usize,
}

impl GpuTileCache {
    pub fn new() -> Self {
        Self {
            slots: Vec::with_capacity(VRAM_SLOT_CAP),
            hits: 0,
            misses: 0,
            evictions: 0,
            peak_slots: 0,
            peak_vram_bytes: 0,
        }
    }

    pub(super) fn checkout_slot(&mut self, cuda: &CudaContext, tile: &Tile) -> Result<[u64; 6]> {
        let elems = tile.geometry.width * tile.geometry.ffn;
        let mode = tile
            .weights
            .as_ref()
            .map_or(precision::View::Fp32, |w| w.mode);
        if let Some(pos) = self.slots.iter().position(|s| s.tile_id == tile.id) {
            self.hits += 1;
            if self.slots[pos].version != tile.version || self.slots[pos].mode != mode {
                sync_slot(cuda, tile, &mut self.slots[pos])?;
            }
            let slot = self.slots.remove(pos);
            let ptrs = slot.ptrs;
            self.slots.push(slot);
            return Ok(ptrs);
        }
        self.misses += 1;
        if self.slots.len() == VRAM_SLOT_CAP {
            self.slots
                .remove(0)
                .ptrs
                .into_iter()
                .for_each(|p| cuda.free(p));
            self.evictions += 1;
        }
        let mut slot = VramSlot {
            tile_id: tile.id,
            version: 0,
            mode,
            ptrs: [0u64; 6],
            bytes: 6 * elems * 4,
        };
        if let Err(err) = (|| -> Result<()> {
            for p in &mut slot.ptrs {
                *p = cuda.alloc(elems)?;
            }
            sync_slot(cuda, tile, &mut slot)
        })() {
            slot.ptrs.into_iter().for_each(|p| cuda.free(p));
            return Err(err);
        }
        let ptrs = slot.ptrs;
        self.slots.push(slot);
        self.peak_slots = self.peak_slots.max(self.slots.len());
        self.peak_vram_bytes = self
            .peak_vram_bytes
            .max(self.slots.iter().map(|s| s.bytes).sum());
        Ok(ptrs)
    }

    pub fn clear(&mut self, cuda: &CudaContext) {
        self.slots
            .drain(..)
            .flat_map(|s| s.ptrs)
            .for_each(|p| cuda.free(p));
    }
}

fn sync_slot(cuda: &CudaContext, tile: &Tile, slot: &mut VramSlot) -> Result<()> {
    // Packed MXFP4 VRAM upload (`tile.weights.packed`) plugs in here once `gpu_cuda::alloc_bytes` lands.
    for (i, mat) in [G, A, DOWN].into_iter().enumerate() {
        let w = precision::matrix(&tile.weights, mat, tile.version)?.context("missing FP32")?;
        cuda.copy_htod(slot.ptrs[i], w)?;
    }
    slot.version = tile.version;
    slot.mode = tile
        .weights
        .as_ref()
        .map_or(precision::View::Fp32, |w| w.mode);
    Ok(())
}

/// Executes a stacked queue of `batch` visits on `tile` using either RTX 4060 CUDA PTX or AVX2+FMA3.
pub(super) fn execute_stacked_tile_queue(
    tile: &Tile,
    inputs: &[f32],
    upstreams: &[f32],
    batch: usize,
    mut cuda: Option<(&CudaContext, &mut GpuTileCache)>,
) -> Result<(Vec<f32>, TileGradients)> {
    let (d, m) = (tile.geometry.width, tile.geometry.ffn);
    let scale_d = (d as f32).sqrt().recip();
    let (mut gate_pre, preact) = if let Some((ctx, cache)) = &mut cuda {
        let ptrs = cache.checkout_slot(ctx, tile)?;
        (
            ctx.batched_matvec_resident(ptrs[0], (m, d), inputs, batch, scale_d)?,
            ctx.batched_matvec_resident(ptrs[1], (m, d), inputs, batch, scale_d)?,
        )
    } else {
        let g_w = precision::matrix(&tile.weights, G, tile.version)?.context("missing FP32 G")?;
        let a_w = precision::matrix(&tile.weights, A, tile.version)?.context("missing FP32 A")?;
        (
            simd::batched_matvec_fma(g_w, m, d, inputs, batch, scale_d),
            simd::batched_matvec_fma(a_w, m, d, inputs, batch, scale_d),
        )
    };
    let (mut prod, mut g_adj, mut a_adj) = (
        vec![0.0; batch * m],
        vec![0.0; batch * m],
        vec![0.0; batch * m],
    );
    let d_w = precision::matrix(&tile.weights, DOWN, tile.version)?.context("missing FP32 DOWN")?;
    for b in 0..batch {
        let (x_b, up_b) = (&inputs[b * d..(b + 1) * d], &upstreams[b * d..(b + 1) * d]);
        let (mask, b_scale) = ffn::slice_mask(m, tile.id, ffn::seed(tile.id, d, x_b, x_b, x_b));
        let prod_adj = simd::rows_transpose(d_w, m, 0, d, up_b);
        for j in 0..m {
            let (idx, z) = (b * m + j, gate_pre[b * m + j]);
            let g = if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                z.exp() / (1.0 + z.exp())
            };
            gate_pre[idx] = g;
            let (curved, slope) = ffn::curve(tile, j, preact[idx], &[0.0; 3])?;
            prod[idx] = g * curved * mask[j] * b_scale;
            let pa = prod_adj[j] * b_scale * mask[j];
            g_adj[idx] = pa * curved * g * (1.0 - g);
            a_adj[idx] = pa * g * slope;
        }
    }
    let mut grads = TileGradients::zeros(tile.geometry, tile.topology, tile.id)?;
    let (s_m, s_d) = (1.0 / batch as f32, scale_d / batch as f32);
    let outputs = if let Some((ctx, cache)) = &mut cuda {
        let ptrs = cache.slots.last().context("missing VRAM slot")?.ptrs;
        let out = ctx.batched_matvec_resident(ptrs[2], (d, m), &prod, batch, 1.0)?;
        ctx.batched_outer_resident(ptrs[5], (d, m), upstreams, &prod, batch, s_m)?;
        ctx.batched_outer_resident(ptrs[3], (m, d), &g_adj, inputs, batch, s_d)?;
        ctx.batched_outer_resident(ptrs[4], (m, d), &a_adj, inputs, batch, s_d)?;
        for (mat, slot_idx) in [(DOWN, 5), (G, 3), (A, 4)] {
            ctx.copy_dtoh(&mut grads.values[mat], ptrs[slot_idx])?;
        }
        out
    } else {
        let out = simd::batched_matvec_fma(d_w, d, m, &prod, batch, 1.0);
        for b in 0..batch {
            let (x_b, up_b) = (&inputs[b * d..(b + 1) * d], &upstreams[b * d..(b + 1) * d]);
            simd::add_outer(
                &mut grads.values[DOWN],
                up_b,
                &prod[b * m..(b + 1) * m],
                s_m,
            );
            simd::add_outer(&mut grads.values[G], &g_adj[b * m..(b + 1) * m], x_b, s_d);
            simd::add_outer(&mut grads.values[A], &a_adj[b * m..(b + 1) * m], x_b, s_d);
        }
        out
    };
    Ok((outputs, grads))
}

fn run_cpu_waves(
    store: &mut Store,
    inputs: &[f32],
    upstreams: &[f32],
    waves: usize,
    wave_size: usize,
) -> Result<(f64, Vec<f32>, f32)> {
    let start = Instant::now();
    let (mut first_out, mut first_grad) = (Vec::new(), 0.0f32);
    for w in 0..waves {
        let lease = store.checkout(w % store.topology.tiles())?;
        let (out, grads) =
            execute_stacked_tile_queue(lease.tile(), inputs, upstreams, wave_size, None)?;
        if w == 0 {
            (first_out, first_grad) = (out, grads.values[DOWN][0]);
        }
        store.return_read(lease)?;
    }
    Ok((
        start.elapsed().as_secs_f64() * 1000.0,
        first_out,
        first_grad,
    ))
}

/// Head-to-head benchmark of stacked per-tile queues on CPU AVX2+FMA3 vs RTX 4060 CUDA PTX.
pub fn gpu_bench(
    waves: usize,
    wave_size: usize,
    slice_mode: SliceMode,
) -> Result<serde_json::Value> {
    let geometry = Geometry::candidate();
    let d = geometry.width;
    tuning::install(Knobs {
        connected: true,
        connected_fp32: true,
        slice_mode,
        ..Knobs::core(0.002, 7)
    });
    let root = std::path::PathBuf::from("work").join(format!("gpu-bench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    // The bench runs the default 7-tile mesh.
    let topology = super::geometry::Topology::of(1)?;
    let mut store =
        Store::new_precision(&root, geometry, topology, 7, VRAM_SLOT_CAP, Precision::Fp32)?;
    let options = Options {
        precision: Precision::Fp32,
        slice_mode,
        ..Options::default()
    };
    let inputs: Vec<f32> = (0..wave_size * d)
        .map(|i| ((i as f32 * 0.13).sin()) * 0.5)
        .collect();
    let upstreams: Vec<f32> = (0..wave_size * d)
        .map(|i| ((i as f32 * 0.29).cos()) * 0.1)
        .collect();
    let (cpu_ms, cpu_out, cpu_grad) =
        run_cpu_waves(&mut store, &inputs, &upstreams, waves, wave_size)?;
    let (cuda, mut vram) = (CudaContext::try_new()?, GpuTileCache::new());
    for id in 0..VRAM_SLOT_CAP {
        let lease = store.checkout(id)?;
        let (t, ws) = (lease.tile(), wave_size);
        let _ = execute_stacked_tile_queue(t, &inputs, &upstreams, ws, Some((&cuda, &mut vram)))?;
        store.return_read(lease)?;
    }
    let gpu_start = Instant::now();
    let (mut gpu_queue_ms, mut gpu_out, mut gpu_grad) = (0.0f64, Vec::new(), 0.0f32);
    for w in 0..waves {
        let (mut lease, q0) = (store.checkout(w % store.topology.tiles())?, Instant::now());
        let (t, ws) = (lease.tile(), wave_size);
        let (out, grads) =
            execute_stacked_tile_queue(t, &inputs, &upstreams, ws, Some((&cuda, &mut vram)))?;
        gpu_queue_ms += q0.elapsed().as_secs_f64() * 1000.0;
        if w == 0 {
            (gpu_out, gpu_grad) = (out, grads.values[DOWN][0]);
        }
        let (tile, latents) = lease.parts_mut()?;
        let _ = update::apply(tile, latents, &grads, 0.002, 1.0, &options, Mode::Local)?;
        store.commit(lease)?;
    }
    let gpu_ms = gpu_start.elapsed().as_secs_f64() * 1000.0;
    let max_diff = cpu_out
        .iter()
        .zip(&gpu_out)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    norm::finite(&gpu_out)?;
    let res = json!({
        "gpu_device": cuda.device_name, "total_vram_mib": cuda.total_vram_bytes / (1024 * 1024),
        "simd_kernel": crate::ternary::kernel_name()?, "fma_enabled": simd::fma_available(),
        "waves": waves, "wave_queue_batch": wave_size, "total_queued_visits": waves * wave_size,
        "total_tiles_on_disk": store.topology.tiles(), "vram_slot_cap": VRAM_SLOT_CAP,
        "peak_resident_vram_slots": vram.peak_slots, "peak_vram_tile_bytes": vram.peak_vram_bytes,
        "vram_cache_hits": vram.hits, "vram_cache_misses": vram.misses, "vram_cache_evictions": vram.evictions,
        "cpu_avx2_fma_ms": cpu_ms, "gpu_cuda_ptx_queue_ms": gpu_queue_ms, "gpu_cuda_ptx_with_step_ms": gpu_ms,
        "forward_max_abs_diff": max_diff, "down_grad_0_cpu_vs_gpu": [cpu_grad, gpu_grad],
    });
    vram.clear(&cuda);
    let _ = std::fs::remove_dir_all(&root);
    Ok(res)
}
