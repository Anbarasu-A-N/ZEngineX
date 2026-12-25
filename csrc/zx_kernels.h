/*
 * ZEngineX C kernels — the performance-critical, stateless math.
 *
 * Contract: every function is pure (no globals, no allocation except where noted),
 * thread-safe, and takes raw pointers. The Rust runtime owns memory, threading and
 * scheduling; it splits work into disjoint row/head ranges and calls these kernels.
 *
 * Weight layouts follow GGUF/ggml exactly so model files are used as published:
 *   a matrix of `rows` x `cols` is stored row-major, each row `zx_row_bytes(type, cols)` bytes.
 */
#ifndef ZX_KERNELS_H
#define ZX_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ggml type ids (identical numbering to GGUF files). */
enum {
    ZX_F32  = 0,
    ZX_F16  = 1,
    ZX_Q4_0 = 2,
    ZX_Q8_0 = 8,
};

#define ZX_QK 32 /* block size of Q4_0 / Q8_0 */

/* 1 if this kernel library can compute with `type`. */
int zx_type_supported(int type);
/* Bytes of one row of `cols` values; 0 if unsupported or cols not a multiple of the block size. */
size_t zx_row_bytes(int type, int64_t cols);
/* Which SIMD path was compiled in ("avx2+fma", "neon", "scalar"). */
const char *zx_simd_name(void);

float    zx_f16_to_f32(uint16_t h);
uint16_t zx_f32_to_f16(float f);

/* dst[0..cols) = dequantized row. */
void zx_dequant_row(const void *src, int type, float *dst, int64_t cols);
/* Quantize one row (cols % 32 == 0 for block types). Matches ggml's reference quantizers
 * bit-for-bit. Returns bytes written. */
size_t zx_quantize_row(const float *src, int type, void *dst, int64_t cols);

/*
 * Batched matrix-vector product over a row range:
 *   for t in 0..n, r in [r0, r1):  Y[t*ldy + r] = dot(W_row(r), X[t*cols .. +cols])
 * W points at row 0. n == 1 uses fused dequant-dot; n > 1 dequantizes each row once
 * (into an internal heap buffer) and reuses it for all n inputs, so a prefill of n tokens
 * reads every weight once instead of n times. Each output is computed by exactly one
 * call, in a fixed order: results do not depend on how rows are split across threads.
 * Returns 0 on success, -1 on unsupported type / allocation failure.
 */
int zx_matmul(const void *W, int type, const float *X, float *Y,
              int64_t cols, int64_t ldy, int64_t r0, int64_t r1, int64_t n);

/* out = x / rms(x) * w */
void zx_rmsnorm(float *out, const float *x, const float *w, int64_t n, float eps);

/* In-place rotary embedding, ggml "NORM" mode (adjacent pairs), used by the llama arch in GGUF.
 * v holds n_heads consecutive heads of head_dim floats; the first n_rot dims of each head rotate. */
void zx_rope_norm(float *v, int64_t n_heads, int64_t head_dim, int64_t n_rot,
                  int64_t pos, float freq_base);

/*
 * One attention head for one query, single pass (online softmax), no scratch buffer.
 *   q:        head_dim floats
 *   k, v:     cache pointers already offset to this kv-head; position p's vector starts at
 *             k + p*stride
 *   n_pos:    attend to positions [0, n_pos)
 *   out:      head_dim floats
 * head_dim must be <= 512.
 */
void zx_attention(const float *q, const float *k, const float *v, float *out,
                  int64_t n_pos, int64_t head_dim, int64_t stride, float scale);

void zx_softmax(float *x, int64_t n);
/* gate[i] = silu(gate[i]) * up[i] */
void zx_swiglu(float *gate, const float *up, int64_t n);
/* y += a * x */
void zx_axpy(float *y, const float *x, float a, int64_t n);

#ifdef __cplusplus
}
#endif
#endif
