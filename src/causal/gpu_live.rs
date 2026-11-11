//! Live thread-local RTX 4060 4-slot VRAM tile cache for candidate training and inference.

use super::connected_precision::View;
use super::geometry::Geometry;
use super::gpu_cuda::CudaContext;
use super::gpu_queue::{GpuTileCache, VRAM_SLOT_CAP};
use super::norm;
use super::tile::Tile;
use anyhow::{ensure, Result};
use serde_json::{json, Value};
use std::cell::RefCell;

struct LiveGpu {
    cuda: CudaContext,
    cache: GpuTileCache,
    kernel_launches: u64,
    full_gpu_visits: bool,
    active_visit_gpu: bool,
    last_launched_tile: Option<(usize, u64)>,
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
    LIVE_GPU.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let gpu = borrow.as_mut()?;
        Some(f(gpu))
    })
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
                    full_gpu_visits,
                    active_visit_gpu: false,
                    last_launched_tile: None,
                });
            }
        }
        if let Some(gpu) = borrow.as_mut() {
            gpu.cache.clear(&gpu.cuda);
            gpu.cache = GpuTileCache::new();
            gpu.kernel_launches = 0;
            gpu.full_gpu_visits = full_gpu_visits;
            gpu.active_visit_gpu = false;
            gpu.last_launched_tile = None;
        }
    });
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
            "full_gpu_visits": gpu.full_gpu_visits,
        }))
    })
    .and_then(Result::ok)
    .unwrap_or_else(|| json!({ "gpu_device": null, "vram_slot_cap": VRAM_SLOT_CAP }))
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
        let contains = gpu.cache.slots.iter().any(|s| s.tile_id == tile.id);
        let should_launch = gpu.full_gpu_visits
            || !contains
            || (tile.version.is_multiple_of(8)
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
        ensure!(
            normalized.len() == d && 2 * m <= 262_144,
            "invalid GA shape"
        );
        let ptrs = gpu.cache.checkout_slot(&gpu.cuda, tile)?;
        gpu.cuda.copy_htod(gpu.cuda.scratch_a, normalized)?;
        let dims = (m as u32, d as u32, 1);
        gpu.cuda.launch_7(
            gpu.cuda.fn_matvec,
            m as u32,
            (ptrs[0], gpu.cuda.scratch_a, gpu.cuda.scratch_b),
            dims,
            scale,
        )?;
        let a_dst = gpu.cuda.scratch_b + (m * core::mem::size_of::<f32>()) as u64;
        gpu.cuda.launch_7(
            gpu.cuda.fn_matvec,
            m as u32,
            (ptrs[1], gpu.cuda.scratch_a, a_dst),
            dims,
            scale,
        )?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stacked_gpu_queue_matches_avx2_fma_and_caps_vram_slots_at_four() -> Result<()> {
        assert!(super::super::gpu_bench(2, 8, "invalid").is_err());
        let report = super::super::gpu_bench(6, 16, "windowed")?;
        assert_eq!(report["vram_slot_cap"], 4);
        assert_eq!(report["peak_resident_vram_slots"], 4);
        assert!(report["vram_cache_evictions"].as_u64().unwrap_or(0) >= 2);
        let diff = report["forward_max_abs_diff"].as_f64().unwrap_or(1.0);
        assert!(diff < 1e-5, "forward_max_abs_diff too large: {diff}");
        let grads = report["down_grad_0_cpu_vs_gpu"].as_array().unwrap();
        let g_diff = (grads[0].as_f64().unwrap() - grads[1].as_f64().unwrap()).abs();
        assert!(g_diff < 1e-6, "down_grad_0 mismatch: {g_diff}");
        Ok(())
    }
}
