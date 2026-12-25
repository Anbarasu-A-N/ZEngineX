//! Bindings to the C kernels in `csrc/`. Safe wrappers check lengths; the `*_raw` functions
//! exist for the multi-threaded paths, where several threads write disjoint ranges of one
//! output buffer and the caller upholds that invariant.
use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_void};

pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q4_0: u32 = 2;
pub const Q8_0: u32 = 8;

extern "C" {
    fn zx_type_supported(t: c_int) -> c_int;
    fn zx_row_bytes(t: c_int, cols: i64) -> usize;
    fn zx_simd_name() -> *const c_char;
    fn zx_dequant_row(src: *const c_void, t: c_int, dst: *mut f32, cols: i64);
    fn zx_quantize_row(src: *const f32, t: c_int, dst: *mut c_void, cols: i64) -> usize;
    fn zx_matmul(
        w: *const c_void,
        t: c_int,
        x: *const f32,
        y: *mut f32,
        cols: i64,
        ldy: i64,
        r0: i64,
        r1: i64,
        n: i64,
    ) -> c_int;
    fn zx_rmsnorm(out: *mut f32, x: *const f32, w: *const f32, n: i64, eps: f32);
    fn zx_rope_norm(v: *mut f32, n_heads: i64, head_dim: i64, n_rot: i64, pos: i64, base: f32);
    fn zx_attention(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        n_pos: i64,
        head_dim: i64,
        stride: i64,
        scale: f32,
    );
    fn zx_softmax(x: *mut f32, n: i64);
    fn zx_swiglu(gate: *mut f32, up: *const f32, n: i64);
    fn zx_axpy(y: *mut f32, x: *const f32, a: f32, n: i64);
}

/// True if the C kernels can compute with this ggml type.
pub fn type_supported(t: u32) -> bool {
    unsafe { zx_type_supported(t as c_int) != 0 }
}

/// Bytes in one row of `cols` values (0 if unsupported or misaligned).
pub fn row_bytes(t: u32, cols: usize) -> usize {
    unsafe { zx_row_bytes(t as c_int, cols as i64) }
}

/// Which SIMD path the kernels were compiled with.
pub fn simd_name() -> String {
    unsafe { CStr::from_ptr(zx_simd_name()) }.to_string_lossy().into_owned()
}

pub fn dequant_row(src: &[u8], t: u32, dst: &mut [f32]) {
    let need = row_bytes(t, dst.len());
    assert!(need > 0 && src.len() >= need, "dequant_row: bad type or short input");
    unsafe { zx_dequant_row(src.as_ptr() as *const c_void, t as c_int, dst.as_mut_ptr(), dst.len() as i64) }
}

pub fn quantize_row(src: &[f32], t: u32, dst: &mut [u8]) -> usize {
    let need = row_bytes(t, src.len());
    assert!(need > 0 && dst.len() >= need, "quantize_row: bad type or short output");
    unsafe { zx_quantize_row(src.as_ptr(), t as c_int, dst.as_mut_ptr() as *mut c_void, src.len() as i64) }
}

/// Y[t*ldy + r] = dot(W row r, X[t*cols..]) for r in [r0, r1), t in [0, n).
///
/// # Safety
/// `w` must hold at least `r1` rows, `x` at least `n*cols` floats, `y` at least
/// `(n-1)*ldy + r1` floats, and no other thread may write the same `y` entries concurrently.
#[allow(clippy::too_many_arguments)]
pub unsafe fn matmul_raw(
    w: *const u8,
    t: u32,
    x: *const f32,
    y: *mut f32,
    cols: usize,
    ldy: usize,
    r0: usize,
    r1: usize,
    n: usize,
) -> bool {
    zx_matmul(w as *const c_void, t as c_int, x, y, cols as i64, ldy as i64, r0 as i64, r1 as i64, n as i64) == 0
}

pub fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    assert!(x.len() == out.len() && w.len() == out.len());
    unsafe { zx_rmsnorm(out.as_mut_ptr(), x.as_ptr(), w.as_ptr(), out.len() as i64, eps) }
}

pub fn rope(v: &mut [f32], n_heads: usize, head_dim: usize, n_rot: usize, pos: usize, base: f32) {
    assert!(v.len() >= n_heads * head_dim && n_rot <= head_dim);
    unsafe { zx_rope_norm(v.as_mut_ptr(), n_heads as i64, head_dim as i64, n_rot as i64, pos as i64, base) }
}

/// One head, one query, over cached positions [0, n_pos).
///
/// # Safety
/// `k` and `v` must be valid for `(n_pos-1)*stride + head_dim` floats; `q`/`out` for
/// `head_dim` floats; `head_dim <= 512`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn attention_raw(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    n_pos: usize,
    head_dim: usize,
    stride: usize,
    scale: f32,
) {
    zx_attention(q, k, v, out, n_pos as i64, head_dim as i64, stride as i64, scale)
}

pub fn softmax(x: &mut [f32]) {
    unsafe { zx_softmax(x.as_mut_ptr(), x.len() as i64) }
}

pub fn swiglu(gate: &mut [f32], up: &[f32]) {
    assert!(up.len() >= gate.len());
    unsafe { zx_swiglu(gate.as_mut_ptr(), up.as_ptr(), gate.len() as i64) }
}

pub fn axpy(y: &mut [f32], x: &[f32], a: f32) {
    assert!(x.len() >= y.len());
    unsafe { zx_axpy(y.as_mut_ptr(), x.as_ptr(), a, y.len() as i64) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_roundtrip_q8() {
        let src: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) / 7.0).collect();
        let mut q = vec![0u8; row_bytes(Q8_0, 64)];
        assert_eq!(quantize_row(&src, Q8_0, &mut q), 68);
        let mut back = vec![0f32; 64];
        dequant_row(&q, Q8_0, &mut back);
        for (a, b) in src.iter().zip(&back) {
            assert!((a - b).abs() < 0.04, "{a} vs {b}");
        }
    }

    #[test]
    fn row_bytes_rejects_misaligned_blocks() {
        assert_eq!(row_bytes(Q4_0, 33), 0);
        assert_eq!(row_bytes(Q4_0, 64), 36);
        assert_eq!(row_bytes(F16, 3), 6);
        assert!(!type_supported(12)); // Q4_K: roadmap
    }
}
