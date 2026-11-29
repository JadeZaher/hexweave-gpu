//! Direct Windows CUDA Driver (`nvcuda.dll`) context and kernel launcher for RTX 4060 tile queues.
#![allow(clippy::manual_c_str_literals)]

#[cfg(not(target_os = "windows"))]
use anyhow::bail;
use anyhow::{ensure, Result};
use core::ffi::c_void;

#[path = "gpu_ptx.rs"]
mod ptx;

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(name: *const u8) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
}

type CuInit = unsafe extern "system" fn(u32) -> i32;
type CuDeviceGet = unsafe extern "system" fn(*mut i32, i32) -> i32;
type CuDeviceGetName = unsafe extern "system" fn(*mut u8, i32, i32) -> i32;
type CuDeviceTotalMem = unsafe extern "system" fn(*mut usize, i32) -> i32;
type CuCtxCreate = unsafe extern "system" fn(*mut *mut c_void, u32, i32) -> i32;
type CuCtxSetCurrent = unsafe extern "system" fn(*mut c_void) -> i32;
type CuCtxSynchronize = unsafe extern "system" fn() -> i32;
type CuCtxDestroy = unsafe extern "system" fn(*mut c_void) -> i32;
type CuMemAlloc = unsafe extern "system" fn(*mut u64, usize) -> i32;
type CuMemFree = unsafe extern "system" fn(u64) -> i32;
type CuMemcpyHtoD = unsafe extern "system" fn(u64, *const c_void, usize) -> i32;
type CuMemcpyDtoH = unsafe extern "system" fn(*mut c_void, u64, usize) -> i32;
type CuModuleLoadData = unsafe extern "system" fn(*mut *mut c_void, *const c_void) -> i32;
type CuModuleGetFunction =
    unsafe extern "system" fn(*mut *mut c_void, *mut c_void, *const u8) -> i32;
type CuLaunchKernel = unsafe extern "system" fn(
    *mut c_void, u32, u32, u32, u32, u32, u32, u32, *mut c_void, *mut *mut c_void, *mut *mut c_void,
) -> i32;

pub(super) const ATTN_SCRATCH_ELEMS: usize = 524_288;

pub(super) struct CudaContext {
    pub device_name: String,
    pub total_vram_bytes: usize,
    ctx: *mut c_void,
    pub(super) fn_matvec: *mut c_void,
    pub(super) fn_matvec_mxfp4: *mut c_void,
    fn_outer: *mut c_void,
    pub(super) fn_attn_sum: *mut c_void,
    pub(super) scratch_a: u64,
    pub(super) scratch_b: u64,
    pub(super) scratch_c: u64,
    cu_ctx_set: CuCtxSetCurrent,
    cu_sync: CuCtxSynchronize,
    cu_destroy: CuCtxDestroy,
    cu_alloc: CuMemAlloc,
    cu_free: CuMemFree,
    cu_htod: CuMemcpyHtoD,
    cu_dtoh: CuMemcpyDtoH,
    cu_launch: CuLaunchKernel,
}

unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

#[cfg(target_os = "windows")]
unsafe fn load_sym<T: Copy>(module: *mut c_void, name: &[u8]) -> Result<T> {
    let ptr = GetProcAddress(module, name.as_ptr());
    ensure!(!ptr.is_null(), "missing CUDA driver symbol");
    Ok(core::mem::transmute_copy(&ptr))
}

impl CudaContext {
    /// Dynamically loads `nvcuda.dll`, initializes the primary RTX GPU, and JIT-compiles PTX.
    pub fn try_new() -> Result<Self> {
        #[cfg(not(target_os = "windows"))]
        bail!("direct nvcuda.dll driver loader is Windows-only");
        #[cfg(target_os = "windows")]
        unsafe {
            let m = LoadLibraryA(b"nvcuda.dll\0".as_ptr());
            ensure!(!m.is_null(), "nvcuda.dll not found");
            let cu_init: CuInit = load_sym(m, b"cuInit\0")?;
            let cu_dev_get: CuDeviceGet = load_sym(m, b"cuDeviceGet\0")?;
            let cu_dev_name: CuDeviceGetName = load_sym(m, b"cuDeviceGetName\0")?;
            let cu_dev_mem: CuDeviceTotalMem = load_sym(m, b"cuDeviceTotalMem_v2\0")?;
            let cu_ctx_create: CuCtxCreate = load_sym(m, b"cuCtxCreate_v2\0")?;
            let cu_ctx_set: CuCtxSetCurrent = load_sym(m, b"cuCtxSetCurrent\0")?;
            let cu_sync: CuCtxSynchronize = load_sym(m, b"cuCtxSynchronize\0")?;
            let cu_destroy: CuCtxDestroy = load_sym(m, b"cuCtxDestroy_v2\0")?;
            let cu_alloc: CuMemAlloc = load_sym(m, b"cuMemAlloc_v2\0")?;
            let cu_free: CuMemFree = load_sym(m, b"cuMemFree_v2\0")?;
            let cu_htod: CuMemcpyHtoD = load_sym(m, b"cuMemcpyHtoD_v2\0")?;
            let cu_dtoh: CuMemcpyDtoH = load_sym(m, b"cuMemcpyDtoH_v2\0")?;
            let cu_mod_load: CuModuleLoadData = load_sym(m, b"cuModuleLoadData\0")?;
            let cu_mod_fn: CuModuleGetFunction = load_sym(m, b"cuModuleGetFunction\0")?;
            let cu_launch: CuLaunchKernel = load_sym(m, b"cuLaunchKernel\0")?;
            let (mut dev, mut total_vram_bytes, mut raw) = (0, 0usize, [0u8; 128]);
            ensure!(
                cu_init(0) == 0
                    && cu_dev_get(&mut dev, 0) == 0
                    && cu_dev_name(raw.as_mut_ptr(), 128, dev) == 0
                    && cu_dev_mem(&mut total_vram_bytes, dev) == 0,
                "CUDA device query failed"
            );
            let len = raw.iter().position(|&b| b == 0).unwrap_or(128);
            let device_name = String::from_utf8_lossy(&raw[..len]).into_owned();
            let (mut ctx, mut ptx_mod) = (core::ptr::null_mut(), core::ptr::null_mut());
            ensure!(cu_ctx_create(&mut ctx, 0, dev) == 0, "cuCtxCreate failed");
            let mut out = Self {
                device_name,
                total_vram_bytes,
                ctx,
                fn_matvec: core::ptr::null_mut(),
                fn_matvec_mxfp4: core::ptr::null_mut(),
                fn_outer: core::ptr::null_mut(),
                fn_attn_sum: core::ptr::null_mut(),
                scratch_a: 0,
                scratch_b: 0,
                scratch_c: 0,
                cu_ctx_set,
                cu_sync,
                cu_destroy,
                cu_alloc,
                cu_free,
                cu_htod,
                cu_dtoh,
                cu_launch,
            };
            ensure!(
                cu_mod_load(&mut ptx_mod, ptx::PTX_SOURCE.as_ptr().cast()) == 0
                    && cu_mod_fn(&mut out.fn_matvec, ptx_mod, b"batched_matvec_f32\0".as_ptr()) == 0
                    && cu_mod_fn(
                        &mut out.fn_matvec_mxfp4,
                        ptx_mod,
                        b"batched_matvec_mxfp4_f32\0".as_ptr()
                    ) == 0
                    && cu_mod_fn(&mut out.fn_outer, ptx_mod, b"batched_outer_f32\0".as_ptr()) == 0
                    && cu_mod_fn(
                        &mut out.fn_attn_sum,
                        ptx_mod,
                        b"attn_weighted_sum_f32\0".as_ptr()
                    ) == 0,
                "CUDA PTX module init failed"
            );
            out.scratch_a = out.alloc(262_144)?;
            out.scratch_b = out.alloc(262_144)?;
            out.scratch_c = out.alloc(ATTN_SCRATCH_ELEMS)?;
            Ok(out)
        }
    }

    pub fn alloc(&self, count: usize) -> Result<u64> {
        self.alloc_bytes(count.max(1) * core::mem::size_of::<f32>())
    }

    pub fn alloc_bytes(&self, bytes: usize) -> Result<u64> {
        unsafe {
            let mut dptr = 0u64;
            ensure!(
                (self.cu_ctx_set)(self.ctx) == 0 && (self.cu_alloc)(&mut dptr, bytes.max(1)) == 0,
                "cuMemAlloc_v2 failed"
            );
            Ok(dptr)
        }
    }

    pub fn free(&self, dptr: u64) {
        if dptr != 0 {
            unsafe {
                let _ = (self.cu_ctx_set)(self.ctx);
                let _ = (self.cu_free)(dptr);
            }
        }
    }

    pub fn copy_htod(&self, dst: u64, src: &[f32]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        unsafe {
            ensure!(
                (self.cu_ctx_set)(self.ctx) == 0
                    && (self.cu_htod)(dst, src.as_ptr().cast(), core::mem::size_of_val(src)) == 0,
                "cuMemcpyHtoD failed"
            );
            Ok(())
        }
    }

    pub fn copy_htod_bytes(&self, dst: u64, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        unsafe {
            ensure!(
                (self.cu_ctx_set)(self.ctx) == 0
                    && (self.cu_htod)(dst, src.as_ptr().cast(), src.len()) == 0,
                "cuMemcpyHtoD failed"
            );
            Ok(())
        }
    }

    pub fn copy_dtoh(&self, dst: &mut [f32], src: u64) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        unsafe {
            ensure!(
                (self.cu_ctx_set)(self.ctx) == 0
                    && (self.cu_dtoh)(dst.as_mut_ptr().cast(), src, core::mem::size_of_val(dst))
                        == 0,
                "cuMemcpyDtoH failed"
            );
            Ok(())
        }
    }

    pub(super) fn launch_7(
        &self,
        func: *mut c_void,
        threads: u32,
        mut ptrs: (u64, u64, u64),
        mut dims: (u32, u32, u32),
        mut scale: f32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 7] = [
            (&mut ptrs.0 as *mut u64).cast(),
            (&mut ptrs.1 as *mut u64).cast(),
            (&mut ptrs.2 as *mut u64).cast(),
            (&mut dims.0 as *mut u32).cast(),
            (&mut dims.1 as *mut u32).cast(),
            (&mut dims.2 as *mut u32).cast(),
            (&mut scale as *mut f32).cast(),
        ];
        let grid = threads.div_ceil(256).max(1);
        let (s, e) = (core::ptr::null_mut(), core::ptr::null_mut());
        unsafe {
            ensure!(
                (self.cu_ctx_set)(self.ctx) == 0
                    && (self.cu_launch)(func, grid, 1, 1, 256, 1, 1, 0, s, params.as_mut_ptr(), e)
                        == 0,
                "cuLaunchKernel failed"
            );
        }
        Ok(())
    }

    pub(super) fn launch_8(
        &self,
        func: *mut c_void,
        threads: u32,
        mut ptrs: (u64, u64, u64, u64),
        mut dims: (u32, u32, u32),
        mut scale: f32,
    ) -> Result<()> {
        let mut params: [*mut c_void; 8] = [
            (&mut ptrs.0 as *mut u64).cast(),
            (&mut ptrs.1 as *mut u64).cast(),
            (&mut ptrs.2 as *mut u64).cast(),
            (&mut ptrs.3 as *mut u64).cast(),
            (&mut dims.0 as *mut u32).cast(),
            (&mut dims.1 as *mut u32).cast(),
            (&mut dims.2 as *mut u32).cast(),
            (&mut scale as *mut f32).cast(),
        ];
        let grid = threads.div_ceil(256).max(1);
        let (s, e) = (core::ptr::null_mut(), core::ptr::null_mut());
        unsafe {
            ensure!(
                (self.cu_ctx_set)(self.ctx) == 0
                    && (self.cu_launch)(func, grid, 1, 1, 256, 1, 1, 0, s, params.as_mut_ptr(), e)
                        == 0,
                "cuLaunchKernel failed"
            );
        }
        Ok(())
    }

    /// Launches `batched_matvec_f32` (`Y[b, r] = scale * sum_c X[b, c] * W[r, c]`) on a resident VRAM matrix.
    pub fn batched_matvec_resident(
        &self,
        w: u64,
        shape: (usize, usize),
        inputs: &[f32],
        b: usize,
        scale: f32,
    ) -> Result<Vec<f32>> {
        let (r, c) = shape;
        ensure!(
            inputs.len() == b * c && b * c <= 262_144 && b * r <= 262_144,
            "invalid matvec batch or scratch bound"
        );
        self.copy_htod(self.scratch_a, inputs)?;
        let (ptrs, dims) = (
            (w, self.scratch_a, self.scratch_b),
            (r as u32, c as u32, b as u32),
        );
        self.launch_7(self.fn_matvec, (b * r) as u32, ptrs, dims, scale)?;
        let mut out = vec![0.0f32; b * r];
        self.copy_dtoh(&mut out, self.scratch_b)?;
        Ok(out)
    }

    /// Launches `batched_matvec_mxfp4_f32` on a resident packed MXFP4 matrix and exponent table.
    pub fn batched_matvec_mxfp4_resident(
        &self,
        packed_w: u64,
        exps: u64,
        shape: (usize, usize),
        inputs: &[f32],
        b: usize,
        scale: f32,
    ) -> Result<Vec<f32>> {
        let (r, c) = shape;
        ensure!(
            inputs.len() == b * c && b * c <= 262_144 && b * r <= 262_144,
            "invalid mxfp4 matvec batch or scratch bound"
        );
        self.copy_htod(self.scratch_a, inputs)?;
        let ptrs = (packed_w, exps, self.scratch_a, self.scratch_b);
        let dims = (r as u32, c as u32, b as u32);
        self.launch_8(self.fn_matvec_mxfp4, (b * r) as u32, ptrs, dims, scale)?;
        let mut out = vec![0.0f32; b * r];
        self.copy_dtoh(&mut out, self.scratch_b)?;
        Ok(out)
    }

    /// Launches `batched_outer_f32` (`DW[r, c] = scale * sum_b L[b, r] * R[b, c]`) on a resident VRAM gradient slot.
    pub fn batched_outer_resident(
        &self,
        dw: u64,
        shape: (usize, usize),
        left: &[f32],
        right: &[f32],
        b: usize,
        scale: f32,
    ) -> Result<()> {
        let (r, c) = shape;
        ensure!(
            left.len() == b * r && right.len() == b * c && b * r <= 262_144 && b * c <= 262_144,
            "invalid outer batch or scratch bound"
        );
        self.copy_htod(self.scratch_a, left)?;
        self.copy_htod(self.scratch_b, right)?;
        let (ptrs, dims) = (
            (dw, self.scratch_a, self.scratch_b),
            (r as u32, c as u32, b as u32),
        );
        self.launch_7(self.fn_outer, (r * c) as u32, ptrs, dims, scale)
    }

    /// Uploads `memory` to `scratch_c` and computes per-head prefix scores `S[h, pos] = M[pos] · V[h]`.
    pub fn attn_prefix_scores(
        &self, memory: &[f32], score_vectors: &[f32], length: usize, d: usize, heads: usize,
    ) -> Result<Vec<f32>> {
        ensure!(
            memory.len() == length * d && memory.len() <= ATTN_SCRATCH_ELEMS
                && score_vectors.len() == heads * d && heads * d <= 262_144 && heads * length <= 262_144,
            "invalid attention score shape or scratch bound"
        );
        self.copy_htod(self.scratch_c, memory)?;
        self.copy_htod(self.scratch_a, score_vectors)?;
        let (ptrs, dims) = ((self.scratch_c, self.scratch_a, self.scratch_b), (length as u32, d as u32, heads as u32));
        self.launch_7(self.fn_matvec, (heads * length) as u32, ptrs, dims, 1.0)?;
        let mut out = vec![0.0f32; heads * length];
        self.copy_dtoh(&mut out, self.scratch_b)?;
        Ok(out)
    }

    /// Computes per-head weighted summaries `sum_pos P[h, pos] * M[pos]` (uploads `memory` if `Some`).
    pub fn attn_weighted_summaries(
        &self, memory: Option<&[f32]>, probs: &[f32], length: usize, d: usize, heads: usize,
    ) -> Result<Vec<f32>> {
        if let Some(mem) = memory {
            ensure!(mem.len() == length * d && mem.len() <= ATTN_SCRATCH_ELEMS, "invalid memory bound");
            self.copy_htod(self.scratch_c, mem)?;
        }
        ensure!(probs.len() == heads * length && heads * length <= 262_144 && heads * d <= 262_144, "invalid summary bound");
        self.copy_htod(self.scratch_a, probs)?;
        let (ptrs, dims) = ((self.scratch_c, self.scratch_a, self.scratch_b), (length as u32, d as u32, heads as u32));
        self.launch_7(self.fn_attn_sum, (heads * d) as u32, ptrs, dims, 1.0)?;
        let mut out = vec![0.0f32; heads * d];
        self.copy_dtoh(&mut out, self.scratch_b)?;
        Ok(out)
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                let _ = (self.cu_ctx_set)(self.ctx);
                let _ = (self.cu_sync)();
                self.free(self.scratch_a);
                self.free(self.scratch_b);
                self.free(self.scratch_c);
                let _ = (self.cu_destroy)(self.ctx);
            }
        }
    }
}
