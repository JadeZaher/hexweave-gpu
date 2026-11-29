//! Live thread-local RTX 4060 4-slot VRAM tile cache and multi-anchor wave queues.

use super::connected_precision::View;
use super::geometry::Geometry;
use super::gpu_cuda::CudaContext;
use super::gpu_queue::{GpuTileCache, VRAM_SLOT_CAP};
use super::norm;
use super::tile::Tile;
use super::tile_gradients::{TileGradients, A, DOWN, G};
use anyhow::{ensure, Result};
use serde_json::{json, Value};
use std::cell::RefCell;

#[derive(Default)]
struct WaveQueue {
    inputs: Vec<f32>,
    products: Vec<f32>,
    upstreams: Vec<f32>,
    gate_adjs: Vec<f32>,
    preact_adjs: Vec<f32>,
    count: usize,
}

impl WaveQueue {
    fn clear(&mut self) {
        self.inputs.clear();
        self.products.clear();
        self.upstreams.clear();
        self.gate_adjs.clear();
        self.preact_adjs.clear();
        self.count = 0;
    }
}

struct LiveGpu {
    cuda: CudaContext,
    cache: GpuTileCache,
    kernel_launches: u64,
    wave_flushes: u64,
    full_gpu_visits: bool,
    active_visit_gpu: bool,
    in_wave: bool,
    last_launched_tile: Option<(usize, u64)>,
    wave_queues: Vec<WaveQueue>,
}

impl Drop for LiveGpu {
    fn drop(&mut self) {
        self.cache.clear(&self.cuda);
    }
}

thread_local! {
    static LIVE_GPU: RefCell<Option<LiveGpu>> = const { RefCell::new(None) };
}

fn with_live<R>(f: impl FnOnce(&mut LiveGpu) -> Result<R>) -> Option<Result<R>> {
    LIVE_GPU.with(|cell| cell.borrow_mut().as_mut().map(f))
}

/// Borrow the owning thread's single shared `CudaContext` without creating a second context.
pub(super) fn with_cuda<R>(f: impl FnOnce(&CudaContext) -> Result<R>) -> Option<Result<R>> {
    LIVE_GPU.with(|cell| cell.borrow().as_ref().map(|gpu| f(&gpu.cuda)))
}

/// Initialize or reset the owning thread's 4-slot RTX 4060 VRAM cache (`true` for inference).
pub(super) fn reset_session(full_gpu_visits: bool) {
    LIVE_GPU.with(|cell| {
        let mut borrow = cell.borrow_mut();
        if borrow.is_none() {
            if let Ok(cuda) = CudaContext::try_new() {
                *borrow = Some(LiveGpu {
                    cuda,
                    cache: GpuTileCache::new(),
                    kernel_launches: 0,
                    wave_flushes: 0,
                    full_gpu_visits,
                    active_visit_gpu: false,
                    in_wave: false,
                    last_launched_tile: None,
                    wave_queues: Default::default(),
                });
            }
        }
        if let Some(gpu) = borrow.as_mut() {
            gpu.cache.clear(&gpu.cuda);
            gpu.cache = GpuTileCache::new();
            gpu.kernel_launches = 0;
            gpu.wave_flushes = 0;
            gpu.full_gpu_visits = full_gpu_visits;
            gpu.active_visit_gpu = false;
            gpu.in_wave = false;
            gpu.last_launched_tile = None;
            gpu.wave_queues.iter_mut().for_each(WaveQueue::clear);
        }
    });
}

pub(super) fn set_wave_active(active: bool) {
    let _ = with_live(|gpu| {
        gpu.in_wave = active;
        gpu.wave_queues.iter_mut().for_each(WaveQueue::clear);
        Ok(())
    });
}

pub(super) fn skip_host_ffn_accum(matrix_idx: usize) -> bool {
    matches!(matrix_idx, G | A | DOWN)
        && with_live(|gpu| Ok(gpu.in_wave)).is_some_and(|r| r.unwrap_or(false))
}

/// Snapshot current RTX 4060 4-slot VRAM cache metrics for training and inference reports.
pub(super) fn stats() -> Value {
    with_live(|gpu| {
        Ok(json!({
            "gpu_device": gpu.cuda.device_name,
            "total_vram_mib": gpu.cuda.total_vram_bytes / (1024 * 1024),
            "vram_slot_cap": VRAM_SLOT_CAP,
            "peak_resident_vram_slots": gpu.cache.peak_slots,
            "peak_vram_tile_bytes": gpu.cache.peak_vram_bytes,
            "vram_cache_hits": gpu.cache.hits,
            "vram_cache_misses": gpu.cache.misses,
            "vram_cache_evictions": gpu.cache.evictions,
            "gpu_kernel_launches": gpu.kernel_launches,
            "wave_gpu_flushes": gpu.wave_flushes,
            "full_gpu_visits": gpu.full_gpu_visits,
        }))
    })
    .and_then(Result::ok)
    .unwrap_or_else(|| json!({ "gpu_device": null, "vram_slot_cap": VRAM_SLOT_CAP }))
}

/// Whether every visit of `tile` would take the host attention and FFN path; if so, applies the
/// state change of those refusals (`try_project_ga` in a wave) once for the batch.
pub(super) fn host_batch(tile: &Tile) -> bool {
    let attention = super::tuning::current().rope || with_cuda(|_| Ok(())).is_none();
    let ffn = tile.geometry != Geometry::candidate()
        || tile.weights.is_none()
        || with_live(|gpu| {
            let host = gpu.in_wave && !gpu.full_gpu_visits;
            gpu.active_visit_gpu &= !(host && attention);
            Ok(host)
        })
        .is_none_or(|host| host.unwrap_or(false));
    attention && ffn
}

/// Execute candidate FFN `[G, A]` projections on the RTX 4060 using the 4-slot VRAM LRU cache.
pub(super) fn try_project_ga(
    tile: &Tile,
    normalized: &[f32],
    scale: f32,
) -> Option<Result<(Vec<f32>, Vec<f32>)>> {
    if tile.geometry != Geometry::candidate() || tile.weights.is_none() {
        return None;
    }
    with_live(|gpu| {
        if gpu.in_wave && !gpu.full_gpu_visits {
            gpu.active_visit_gpu = false;
            return Err(anyhow::anyhow!("host_avx2_fma_fastpath"));
        }
        let contains = gpu.cache.slots.iter().any(|s| s.tile_id == tile.id);
        let sync_period = if gpu.in_wave { 1 } else { 8 };
        let should_launch = gpu.full_gpu_visits
            || !contains
            || (tile.version.is_multiple_of(sync_period)
                && gpu.last_launched_tile != Some((tile.id, tile.version)));
        if !should_launch {
            gpu.active_visit_gpu = false;
            if let Some(pos) = gpu.cache.slots.iter().position(|s| s.tile_id == tile.id) {
                gpu.cache.hits += 1;
                let slot = gpu.cache.slots.remove(pos);
                gpu.cache.slots.push(slot);
            }
            return Err(anyhow::anyhow!("host_avx2_fma_fastpath"));
        }
        let (d, m) = (tile.geometry.width, tile.geometry.ffn);
        ensure!(normalized.len() == d && 2 * m <= 262_144, "bad GA shape");
        let ptrs = gpu.cache.checkout_slot(&gpu.cuda, tile)?;
        gpu.cuda.copy_htod(gpu.cuda.scratch_a, normalized)?;
        let dims = (m as u32, d as u32, 1);
        let a_dst = gpu.cuda.scratch_b + (m * core::mem::size_of::<f32>()) as u64;
        for (w_ptr, dst) in [(ptrs[0], gpu.cuda.scratch_b), (ptrs[1], a_dst)] {
            gpu.cuda.launch_7(
                gpu.cuda.fn_matvec,
                m as u32,
                (w_ptr, gpu.cuda.scratch_a, dst),
                dims,
                scale,
            )?;
        }
        let mut both = vec![0.0f32; 2 * m];
        gpu.cuda.copy_dtoh(&mut both, gpu.cuda.scratch_b)?;
        norm::finite(&both)?;
        gpu.kernel_launches += 2;
        gpu.active_visit_gpu = true;
        gpu.last_launched_tile = Some((tile.id, tile.version));
        let preact = both.split_off(m);
        Ok((both, preact))
    })
    .and_then(|res| match res {
        Err(e) if e.to_string() == "host_avx2_fma_fastpath" => None,
        other => Some(other),
    })
}

/// Execute candidate FFN `DOWN` projection on the RTX 4060 when the visit launched on GPU.
pub(super) fn try_project_down(
    tile: &Tile,
    product: &[f32],
    scale: f32,
) -> Option<Result<Vec<f32>>> {
    if tile.geometry != Geometry::candidate() || tile.weights.is_none() {
        return None;
    }
    with_live(|gpu| {
        if !gpu.active_visit_gpu {
            return Err(anyhow::anyhow!("host_avx2_fma_fastpath"));
        }
        gpu.active_visit_gpu = false;
        let (d, m) = (tile.geometry.width, tile.geometry.ffn);
        let mode = tile.weights.as_ref().map_or(View::Fp32, |w| w.mode);
        let ptrs = match gpu.cache.slots.last() {
            Some(s) if s.tile_id == tile.id && s.version == tile.version && s.mode == mode => {
                s.ptrs
            }
            _ => gpu.cache.checkout_slot(&gpu.cuda, tile)?,
        };
        let out = gpu
            .cuda
            .batched_matvec_resident(ptrs[2], (d, m), product, 1, scale)?;
        norm::finite(&out)?;
        gpu.kernel_launches += 1;
        Ok(out)
    })
    .and_then(|res| match res {
        Err(e) if e.to_string() == "host_avx2_fma_fastpath" => None,
        other => Some(other),
    })
}

/// Queue a visit's FFN backward vectors for wave-batched RTX 4060 outer-product reduction.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_queue_backward(
    tile: &Tile,
    normalized: &[f32],
    product: &[f32],
    down_scale: f32,
    upstream: &[f32],
    gate_adj: &[f32],
    preact_adj: &[f32],
    scale: f32,
) -> Result<bool> {
    if tile.geometry != Geometry::candidate() || tile.weights.is_none() {
        return Ok(false);
    }
    with_live(|gpu| {
        if !gpu.in_wave {
            return Ok(false);
        }
        ensure!(
            down_scale.is_finite() && scale.is_finite(),
            "nonfinite FFN backward scale"
        );
        for slice in [normalized, product, upstream, gate_adj, preact_adj] {
            norm::finite(slice)?;
        }
        // One queue per tile id, grown to the run's tiles as they are visited.
        if gpu.wave_queues.len() <= tile.id {
            gpu.wave_queues.resize_with(tile.id + 1, WaveQueue::default);
        }
        let q = &mut gpu.wave_queues[tile.id];
        q.inputs.extend_from_slice(normalized);
        q.products.extend(product.iter().map(|&p| p * down_scale));
        q.upstreams.extend_from_slice(upstream);
        q.gate_adjs.extend_from_slice(gate_adj);
        q.preact_adjs.extend_from_slice(preact_adj);
        q.count += 1;
        Ok(true)
    })
    .unwrap_or(Ok(false))
}

/// Flush a tile's stacked wave backward queue on the RTX 4060 via the 4-slot VRAM cache.
pub(super) fn flush_wave_tile(tile: &Tile, mean: &mut TileGradients, count: u32) -> Result<()> {
    with_live(|gpu| {
        let b = gpu.wave_queues.get(tile.id).map_or(0, |queue| queue.count);
        if b == 0 {
            return Ok(());
        }
        ensure!(b == count as usize, "wave queue visit count mismatch");
        let (d, m) = (tile.geometry.width, tile.geometry.ffn);
        let scale_d = (d as f32).sqrt().recip() / b as f32;
        let ptrs = gpu.cache.checkout_slot(&gpu.cuda, tile)?;
        let q = &mut gpu.wave_queues[tile.id];
        gpu.cuda.batched_outer_resident(
            ptrs[5],
            (d, m),
            &q.upstreams,
            &q.products,
            b,
            1.0 / b as f32,
        )?;
        gpu.cuda
            .batched_outer_resident(ptrs[3], (m, d), &q.gate_adjs, &q.inputs, b, scale_d)?;
        gpu.cuda
            .batched_outer_resident(ptrs[4], (m, d), &q.preact_adjs, &q.inputs, b, scale_d)?;
        for (mat, slot_idx) in [(DOWN, 5), (G, 3), (A, 4)] {
            gpu.cuda.copy_dtoh(&mut mean.values[mat], ptrs[slot_idx])?;
            norm::finite(&mean.values[mat])?;
        }
        q.clear();
        gpu.kernel_launches += 3;
        gpu.wave_flushes += 1;
        Ok(())
    })
    .unwrap_or(Ok(()))
}
