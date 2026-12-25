/*
 * ZEngineX GPU kernels, OpenCL C 1.2.
 *
 * This file is also compiled as plain C by tests/gpu_emu (with ZX_EMULATE defined) so the
 * math is verified against the oracle on machines without a GPU. Keep to the shared subset:
 * no local memory, no barriers, no vector types, no static.
 *
 * Matmul uses two passes so that neither needs a barrier:
 *   zx_gk_mm_partial: work-item (r*ZX_P + p, t) sums the 32-value chunks p, p+ZX_P, ... of row r
 *                  against token t. Adjacent work-items read adjacent chunks of the same row,
 *                  so memory reads coalesce.
 *   zx_gk_mm_reduce:  work-item (r, t) adds the ZX_P partials in a fixed order.
 * Every sum has a fixed order, so results are identical from run to run.
 */
#define ZX_P 32

#ifndef ZX_EMULATE
typedef char zx_i8;
#endif

float zx_gk_scale(__global const uchar *b) {
    return vload_half(0, (__global const half *)b);
}

__kernel void zx_gk_mm_partial(__global const uchar *W, int type, __global const float *X,
                            __global float *part, int rows, int cols, int row_bytes) {
    const int rp = (int)get_global_id(0);
    const int t = (int)get_global_id(1);
    const int r = rp / ZX_P;
    const int p = rp % ZX_P;
    if (r >= rows) return;
    __global const uchar *w = W + (size_t)r * (size_t)row_bytes;
    __global const float *x = X + (size_t)t * (size_t)cols;
    const int nchunks = (cols + 31) / 32;
    float s = 0.0f;
    for (int c = p; c < nchunks; c += ZX_P) {
        const int base = c * 32;
        if (type == 0) {
            __global const float *wf = (__global const float *)w;
            const int end = min(base + 32, cols);
            for (int i = base; i < end; i++) s += wf[i] * x[i];
        } else if (type == 1) {
            __global const half *wh = (__global const half *)w;
            const int end = min(base + 32, cols);
            for (int i = base; i < end; i++) s += vload_half(i, wh) * x[i];
        } else if (type == 8) {
            __global const uchar *b = w + (size_t)c * 34;
            __global const zx_i8 *q = (__global const zx_i8 *)(b + 2);
            float bs = 0.0f;
            for (int j = 0; j < 32; j++) bs += (float)q[j] * x[base + j];
            s += zx_gk_scale(b) * bs;
        } else if (type == 2) {
            __global const uchar *b = w + (size_t)c * 18;
            float bs = 0.0f;
            for (int j = 0; j < 16; j++) {
                const int q = (int)b[2 + j];
                bs += (float)((q & 15) - 8) * x[base + j];
                bs += (float)((q >> 4) - 8) * x[base + j + 16];
            }
            s += zx_gk_scale(b) * bs;
        }
    }
    part[((size_t)t * (size_t)rows + (size_t)r) * ZX_P + p] = s;
}

__kernel void zx_gk_mm_reduce(__global const float *part, __global float *Y, int rows) {
    const int r = (int)get_global_id(0);
    const int t = (int)get_global_id(1);
    if (r >= rows) return;
    __global const float *pp = part + ((size_t)t * (size_t)rows + (size_t)r) * ZX_P;
    float s = 0.0f;
    for (int p = 0; p < ZX_P; p++) s += pp[p];
    Y[(size_t)t * (size_t)rows + (size_t)r] = s;
}

__kernel void zx_gk_swiglu(__global float *g, __global const float *u) {
    const size_t i = get_global_id(0);
    const float v = g[i];
    g[i] = v / (1.0f + exp(-v)) * u[i];
}
