//! GPU backend: OpenCL, loaded at run time by `csrc/zx_gpu.c`.
//!
//! No SDK is needed to build; any installed OpenCL driver (NVIDIA, AMD, Intel including
//! integrated GPUs, Apple) is used. With no driver, [`devices`] is empty and the engine runs
//! on the CPU. Handles keep their device alive (`Arc`), and every call on one device is
//! serialized by a mutex, so the types are safe to share.
use crate::bail;
use crate::error::{Error, Result};
use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::{Arc, Mutex, MutexGuard};

/// The kernel source, compiled by the driver for each device at load time.
pub const KERNELS: &str = include_str!("../csrc/zx_gpu_kernels.cl");

extern "C" {
    fn zx_gpu_runtime(msg: *mut c_char, len: usize) -> c_int;
    fn zx_gpu_count() -> c_int;
    fn zx_gpu_info(
        idx: c_int,
        name: *mut c_char,
        name_len: usize,
        global_mem: *mut u64,
        max_alloc: *mut u64,
        unified: *mut c_int,
        compute_units: *mut c_int,
    ) -> c_int;
    fn zx_gpu_open(idx: c_int, source: *const c_char, err: *mut c_char, errlen: usize) -> *mut c_void;
    fn zx_gpu_close(g: *mut c_void);
    fn zx_gpu_upload(g: *mut c_void, data: *const c_void, bytes: usize) -> *mut c_void;
    fn zx_gpu_free(g: *mut c_void, buf: *mut c_void);
    fn zx_gpu_matmul_multi(
        g: *mut c_void,
        x: *const f32,
        n: i64,
        cols: i64,
        count: c_int,
        w: *const *mut c_void,
        types: *const c_int,
        rows: *const i64,
        y: *const *mut f32,
    ) -> c_int;
    fn zx_gpu_ffn_submit(
        g: *mut c_void,
        wg: *mut c_void,
        wu: *mut c_void,
        wd: *mut c_void,
        tg: c_int,
        tu: c_int,
        td: c_int,
        x: *const f32,
        y: *mut f32,
        n: i64,
        d: i64,
        ff: i64,
    ) -> *mut c_void;
    fn zx_gpu_job_wait(job: *mut c_void) -> c_int;
}

fn c_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// Whether an OpenCL runtime loaded, and a one-line description (library and device count, or
/// why not).
pub fn runtime_status() -> (bool, String) {
    let mut buf = [0u8; 256];
    let ok = unsafe { zx_gpu_runtime(buf.as_mut_ptr() as *mut c_char, buf.len()) } != 0;
    (ok, c_string(&buf))
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuDevice {
    pub index: usize,
    pub name: String,
    pub global_mem: u64,
    /// Largest single buffer the device accepts.
    pub max_alloc: u64,
    /// Shares system RAM (integrated GPU, Apple Silicon).
    pub unified_memory: bool,
    pub compute_units: u32,
}

fn device_info(index: usize) -> Option<GpuDevice> {
    let mut name = [0u8; 256];
    let (mut gm, mut ma, mut um, mut cu) = (0u64, 0u64, 0 as c_int, 0 as c_int);
    let rc = unsafe {
        zx_gpu_info(index as c_int, name.as_mut_ptr() as *mut c_char, name.len(), &mut gm, &mut ma, &mut um, &mut cu)
    };
    (rc == 0).then(|| GpuDevice {
        index,
        name: c_string(&name).trim().to_string(),
        global_mem: gm,
        max_alloc: if ma == 0 { gm } else { ma },
        unified_memory: um != 0,
        compute_units: cu.max(0) as u32,
    })
}

/// Every GPU / accelerator the installed OpenCL drivers expose.
pub fn devices() -> Vec<GpuDevice> {
    let n = unsafe { zx_gpu_count() }.max(0) as usize;
    (0..n).filter_map(device_info).collect()
}

struct Inner {
    raw: *mut c_void,
    lock: Mutex<()>,
}
// SAFETY: the raw device handle is only used while holding `lock`.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

impl Inner {
    fn guard(&self) -> MutexGuard<'_, ()> {
        self.lock.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        unsafe { zx_gpu_close(self.raw) }
    }
}

/// An open device with the kernels built.
pub struct Gpu {
    inner: Arc<Inner>,
    pub device: GpuDevice,
}

/// A device buffer of weights. Keeps its device alive.
pub struct GBuf {
    raw: *mut c_void,
    inner: Arc<Inner>,
    pub bytes: u64,
}
// SAFETY: OpenCL memory objects may be released from any thread.
unsafe impl Send for GBuf {}
unsafe impl Sync for GBuf {}

impl Drop for GBuf {
    fn drop(&mut self) {
        let _g = self.inner.guard();
        unsafe { zx_gpu_free(self.inner.raw, self.raw) }
    }
}

/// A row-major weight matrix in device memory, in its GGUF block format.
pub struct GMat {
    pub buf: GBuf,
    pub ty: u32,
    pub rows: usize,
    pub cols: usize,
}

/// FFN work in flight on a device. Waiting returns the output; dropping waits too, so the
/// device never writes into freed memory.
pub struct GpuJob {
    raw: *mut c_void,
    inner: Arc<Inner>,
    y: Vec<f32>,
    done: bool,
}
unsafe impl Send for GpuJob {}

impl GpuJob {
    pub fn wait(mut self) -> Result<Vec<f32>> {
        let rc = {
            let _g = self.inner.guard();
            unsafe { zx_gpu_job_wait(self.raw) }
        };
        self.done = true;
        if rc != 0 {
            bail!("GPU job failed (code {rc})");
        }
        Ok(std::mem::take(&mut self.y))
    }
}

impl Drop for GpuJob {
    fn drop(&mut self) {
        if !self.done {
            let _g = self.inner.guard();
            unsafe { zx_gpu_job_wait(self.raw) };
        }
    }
}

impl Gpu {
    /// Opens OpenCL device `index` and builds the kernels for it.
    pub fn open(index: usize) -> Result<Gpu> {
        let device = device_info(index).ok_or_else(|| Error(format!("no GPU device {index}")))?;
        let src = CString::new(KERNELS).map_err(|_| Error("kernel source contains NUL".into()))?;
        let mut err = [0u8; 2048];
        let raw = unsafe { zx_gpu_open(index as c_int, src.as_ptr(), err.as_mut_ptr() as *mut c_char, err.len()) };
        if raw.is_null() {
            bail!("cannot use GPU {} ({}): {}", index, device.name, c_string(&err));
        }
        Ok(Gpu { inner: Arc::new(Inner { raw, lock: Mutex::new(()) }), device })
    }

    /// Copies weights into device memory; fails (instead of crashing) when the device is full.
    pub fn upload(&self, bytes: &[u8]) -> Result<GBuf> {
        let _g = self.inner.guard();
        let raw = unsafe { zx_gpu_upload(self.inner.raw, bytes.as_ptr() as *const c_void, bytes.len()) };
        if raw.is_null() {
            bail!("GPU {} could not allocate {} bytes", self.device.name, bytes.len());
        }
        Ok(GBuf { raw, inner: self.inner.clone(), bytes: bytes.len() as u64 })
    }

    pub fn upload_mat(&self, bytes: &[u8], ty: u32, rows: usize, cols: usize) -> Result<GMat> {
        let need = rows * crate::ffi::row_bytes(ty, cols);
        if need == 0 || bytes.len() < need {
            bail!("upload_mat: bad matrix buffer");
        }
        Ok(GMat { buf: self.upload(&bytes[..need])?, ty, rows, cols })
    }

    fn owns(&self, m: &GMat) -> bool {
        Arc::ptr_eq(&self.inner, &m.buf.inner)
    }

    /// outs[i][t*rows_i + r] = mats[i] row r . x[t], for n inputs of `cols` values; x is
    /// uploaded once for all matrices.
    pub fn matmul_multi(&self, x: &[f32], n: usize, cols: usize, mats: &[&GMat], outs: &mut [&mut [f32]]) -> Result<()> {
        if mats.is_empty() || mats.len() > 8 || mats.len() != outs.len() || x.len() < n * cols {
            bail!("matmul_multi: bad arguments");
        }
        for (m, o) in mats.iter().zip(outs.iter()) {
            if m.cols != cols || o.len() < n * m.rows || !self.owns(m) {
                bail!("matmul_multi: matrix/output mismatch");
            }
        }
        let w: Vec<*mut c_void> = mats.iter().map(|m| m.buf.raw).collect();
        let types: Vec<c_int> = mats.iter().map(|m| m.ty as c_int).collect();
        let rows: Vec<i64> = mats.iter().map(|m| m.rows as i64).collect();
        let y: Vec<*mut f32> = outs.iter_mut().map(|o| o.as_mut_ptr()).collect();
        let rc = {
            let _g = self.inner.guard();
            unsafe {
                zx_gpu_matmul_multi(
                    self.inner.raw,
                    x.as_ptr(),
                    n as i64,
                    cols as i64,
                    mats.len() as c_int,
                    w.as_ptr(),
                    types.as_ptr(),
                    rows.as_ptr(),
                    y.as_ptr(),
                )
            }
        };
        if rc != 0 {
            bail!("GPU {} matmul failed (code {rc})", self.device.name);
        }
        Ok(())
    }

    /// Starts a SwiGLU FFN (down(silu(gate x) * up x)) for n inputs; returns immediately.
    pub fn ffn_submit(&self, gate: &GMat, up: &GMat, down: &GMat, x: &[f32], n: usize) -> Result<GpuJob> {
        let (d, ff) = (gate.cols, gate.rows);
        if up.rows != ff || up.cols != d || down.rows != d || down.cols != ff || x.len() < n * d {
            bail!("ffn_submit: shape mismatch");
        }
        if !(self.owns(gate) && self.owns(up) && self.owns(down)) {
            bail!("ffn_submit: weights belong to another device");
        }
        let mut y = vec![0f32; n * d];
        let raw = {
            let _g = self.inner.guard();
            unsafe {
                zx_gpu_ffn_submit(
                    self.inner.raw,
                    gate.buf.raw,
                    up.buf.raw,
                    down.buf.raw,
                    gate.ty as c_int,
                    up.ty as c_int,
                    down.ty as c_int,
                    x.as_ptr(),
                    y.as_mut_ptr(),
                    n as i64,
                    d as i64,
                    ff as i64,
                )
            }
        };
        if raw.is_null() {
            bail!("GPU {} FFN submit failed", self.device.name);
        }
        // y's heap buffer does not move when the Vec moves into the job.
        Ok(GpuJob { raw, inner: self.inner.clone(), y, done: false })
    }
}
