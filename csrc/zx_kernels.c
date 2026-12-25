/*
 * ZEngineX C kernels. See zx_kernels.h for the contract.
 *
 * SIMD: AVX2+FMA(+F16C) paths are compiled when the compiler targets them
 * (-march=native or -mavx2 -mfma -mf16c; /arch:AVX2 on MSVC). Everything else uses
 * portable scalar code written so compilers auto-vectorize it (NEON on aarch64 at -O3).
 * Never build this file with -ffast-math: the fp16 converters depend on IEEE semantics.
 */
#include "zx_kernels.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* MSVC's /arch:AVX2 defines __AVX2__ only, but guarantees FMA3 and F16C with it. */
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#define ZX_AVX2 1
#if defined(__F16C__) || defined(_MSC_VER)
#define ZX_F16C 1
#endif
#endif

/* ------------------------------------------------------------------ fp16 */

static inline float bits_f32(uint32_t w) { float f; memcpy(&f, &w, 4); return f; }
static inline uint32_t f32_bits(float f) { uint32_t w; memcpy(&w, &f, 4); return w; }

/* Branch-light IEEE half conversions (round-to-nearest-even), same algorithm as ggml's
 * portable path, so quantized blocks are bit-identical to files written by ggml tools. */
float zx_f16_to_f32(uint16_t h) {
    const uint32_t w = (uint32_t)h << 16;
    const uint32_t sign = w & 0x80000000u;
    const uint32_t two_w = w + w;
    const uint32_t exp_offset = 0xE0u << 23;
    const float exp_scale = bits_f32(0x07800000u); /* 2^-112 */
    const float normalized = bits_f32((two_w >> 4) + exp_offset) * exp_scale;
    const uint32_t magic_mask = 126u << 23;
    const float denormalized = bits_f32((two_w >> 17) | magic_mask) - 0.5f;
    const uint32_t cutoff = 1u << 27;
    const uint32_t result = sign | (two_w < cutoff ? f32_bits(denormalized) : f32_bits(normalized));
    return bits_f32(result);
}

uint16_t zx_f32_to_f16(float f) {
    const float scale_to_inf = bits_f32(0x77800000u);
    const float scale_to_zero = bits_f32(0x08800000u);
    float base = (fabsf(f) * scale_to_inf) * scale_to_zero;
    const uint32_t w = f32_bits(f);
    const uint32_t shl1_w = w + w;
    const uint32_t sign = w & 0x80000000u;
    uint32_t bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) bias = 0x71000000u;
    base = bits_f32((bias >> 1) + 0x07800000u) + base;
    const uint32_t bits = f32_bits(base);
    const uint32_t exp_bits = (bits >> 13) & 0x00007C00u;
    const uint32_t mantissa_bits = bits & 0x00000FFFu;
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return (uint16_t)((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

/* ------------------------------------------------------------- metadata */

int zx_type_supported(int type) {
    return type == ZX_F32 || type == ZX_F16 || type == ZX_Q4_0 || type == ZX_Q8_0;
}

size_t zx_row_bytes(int type, int64_t cols) {
    if (cols <= 0) return 0;
    switch (type) {
    case ZX_F32: return (size_t)cols * 4;
    case ZX_F16: return (size_t)cols * 2;
    case ZX_Q4_0: return (cols % ZX_QK) ? 0 : (size_t)(cols / ZX_QK) * (2 + ZX_QK / 2);
    case ZX_Q8_0: return (cols % ZX_QK) ? 0 : (size_t)(cols / ZX_QK) * (2 + ZX_QK);
    default: return 0;
    }
}

const char *zx_simd_name(void) {
#if defined(ZX_F16C)
    return "avx2+fma+f16c";
#elif defined(ZX_AVX2)
    return "avx2+fma";
#elif defined(__aarch64__)
    return "scalar (auto-vectorized, aarch64)";
#else
    return "scalar";
#endif
}

static inline uint16_t rd_u16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }

/* ---------------------------------------------------------- dequant/quant */

void zx_dequant_row(const void *src, int type, float *dst, int64_t cols) {
    const uint8_t *p = (const uint8_t *)src;
    switch (type) {
    case ZX_F32: memcpy(dst, p, (size_t)cols * 4); break;
    case ZX_F16:
        for (int64_t i = 0; i < cols; i++) dst[i] = zx_f16_to_f32(rd_u16(p + 2 * i));
        break;
    case ZX_Q8_0:
        for (int64_t b = 0; b < cols / ZX_QK; b++, p += 34) {
            const float d = zx_f16_to_f32(rd_u16(p));
            const int8_t *q = (const int8_t *)(p + 2);
            for (int j = 0; j < ZX_QK; j++) dst[b * ZX_QK + j] = d * (float)q[j];
        }
        break;
    case ZX_Q4_0:
        for (int64_t b = 0; b < cols / ZX_QK; b++, p += 18) {
            const float d = zx_f16_to_f32(rd_u16(p));
            const uint8_t *q = p + 2;
            for (int j = 0; j < ZX_QK / 2; j++) {
                dst[b * ZX_QK + j] = d * (float)((int)(q[j] & 0x0F) - 8);
                dst[b * ZX_QK + j + 16] = d * (float)((int)(q[j] >> 4) - 8);
            }
        }
        break;
    default: break;
    }
}

size_t zx_quantize_row(const float *src, int type, void *dst, int64_t cols) {
    uint8_t *p = (uint8_t *)dst;
    const size_t nbytes = zx_row_bytes(type, cols);
    if (nbytes == 0) return 0;
    switch (type) {
    case ZX_F32: memcpy(p, src, nbytes); break;
    case ZX_F16:
        for (int64_t i = 0; i < cols; i++) {
            uint16_t h = zx_f32_to_f16(src[i]);
            memcpy(p + 2 * i, &h, 2);
        }
        break;
    case ZX_Q8_0:
        for (int64_t b = 0; b < cols / ZX_QK; b++, p += 34) {
            const float *x = src + b * ZX_QK;
            float amax = 0.0f;
            for (int j = 0; j < ZX_QK; j++) amax = fmaxf(amax, fabsf(x[j]));
            const float d = amax / 127.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            uint16_t h = zx_f32_to_f16(d);
            memcpy(p, &h, 2);
            int8_t *q = (int8_t *)(p + 2);
            for (int j = 0; j < ZX_QK; j++) q[j] = (int8_t)roundf(x[j] * id);
        }
        break;
    case ZX_Q4_0:
        for (int64_t b = 0; b < cols / ZX_QK; b++, p += 18) {
            const float *x = src + b * ZX_QK;
            float amax = 0.0f, max = 0.0f;
            for (int j = 0; j < ZX_QK; j++) {
                if (amax < fabsf(x[j])) { amax = fabsf(x[j]); max = x[j]; }
            }
            const float d = max / -8.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            uint16_t h = zx_f32_to_f16(d);
            memcpy(p, &h, 2);
            uint8_t *q = p + 2;
            for (int j = 0; j < ZX_QK / 2; j++) {
                int xi0 = (int)(int8_t)(x[j] * id + 8.5f);
                int xi1 = (int)(int8_t)(x[j + 16] * id + 8.5f);
                if (xi0 > 15) xi0 = 15;
                if (xi1 > 15) xi1 = 15;
                q[j] = (uint8_t)(xi0 | (xi1 << 4));
            }
        }
        break;
    default: return 0;
    }
    return nbytes;
}

/* ------------------------------------------------------------------ dots */

#ifdef ZX_AVX2
static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    __m128 s = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}
#endif

static float dot_f32(const float *a, const float *b, int64_t n) {
    int64_t i = 0;
    float sum = 0.0f;
#ifdef ZX_AVX2
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    sum = hsum256(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
#else
    float acc[8] = {0};
    for (; i + 8 <= n; i += 8)
        for (int j = 0; j < 8; j++) acc[j] += a[i + j] * b[i + j];
    for (int j = 0; j < 8; j++) sum += acc[j];
#endif
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

/* One weight row against 4 inputs: each weight load feeds 4 FMAs instead of 1, which lifts the
 * load-bound batched (prefill) path. Two row steps per iteration keep 8 FMA chains in flight. */
static void dot4_f32(const float *w, const float *x0, const float *x1, const float *x2,
                     const float *x3, int64_t n, float *out) {
    int64_t i = 0;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#ifdef ZX_AVX2
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        const __m256 wa = _mm256_loadu_ps(w + i), wb = _mm256_loadu_ps(w + i + 8);
        a0 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(x0 + i), a0);
        a1 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(x1 + i), a1);
        a2 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(x2 + i), a2);
        a3 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(x3 + i), a3);
        b0 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(x0 + i + 8), b0);
        b1 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(x1 + i + 8), b1);
        b2 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(x2 + i + 8), b2);
        b3 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(x3 + i + 8), b3);
    }
    s0 = hsum256(_mm256_add_ps(a0, b0));
    s1 = hsum256(_mm256_add_ps(a1, b1));
    s2 = hsum256(_mm256_add_ps(a2, b2));
    s3 = hsum256(_mm256_add_ps(a3, b3));
#endif
    for (; i < n; i++) {
        s0 += w[i] * x0[i];
        s1 += w[i] * x1[i];
        s2 += w[i] * x2[i];
        s3 += w[i] * x3[i];
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static float dot_f16(const uint8_t *w, const float *x, int64_t n) {
    int64_t i = 0;
    float sum = 0.0f;
#if defined(ZX_F16C)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + 2 * i)));
        __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + 2 * i + 16)));
        s0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), s0);
        s1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8), s1);
    }
    sum = hsum256(_mm256_add_ps(s0, s1));
#endif
    for (; i < n; i++) sum += zx_f16_to_f32(rd_u16(w + 2 * i)) * x[i];
    return sum;
}

static float dot_q8_0(const uint8_t *w, const float *x, int64_t n) {
    const int64_t nb = n / ZX_QK;
#ifdef ZX_AVX2
    __m256 acc = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; b++, w += 34, x += ZX_QK) {
        const __m256 d = _mm256_set1_ps(zx_f16_to_f32(rd_u16(w)));
        const int8_t *q = (const int8_t *)(w + 2);
        __m256 s = _mm256_setzero_ps();
        for (int k = 0; k < 4; k++) {
            __m256i qi = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 8 * k)));
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(qi), _mm256_loadu_ps(x + 8 * k), s);
        }
        acc = _mm256_fmadd_ps(d, s, acc);
    }
    return hsum256(acc);
#else
    float sum = 0.0f;
    for (int64_t b = 0; b < nb; b++, w += 34, x += ZX_QK) {
        const float d = zx_f16_to_f32(rd_u16(w));
        const int8_t *q = (const int8_t *)(w + 2);
        float s = 0.0f;
        for (int j = 0; j < ZX_QK; j++) s += (float)q[j] * x[j];
        sum += d * s;
    }
    return sum;
#endif
}

static float dot_q4_0(const uint8_t *w, const float *x, int64_t n) {
    const int64_t nb = n / ZX_QK;
#ifdef ZX_AVX2
    __m256 acc = _mm256_setzero_ps();
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i eight = _mm_set1_epi8(8);
    for (int64_t b = 0; b < nb; b++, w += 18, x += ZX_QK) {
        const __m256 d = _mm256_set1_ps(zx_f16_to_f32(rd_u16(w)));
        const __m128i raw = _mm_loadu_si128((const __m128i *)(w + 2));
        const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, mask), eight);                    /* 0..15  */
        const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), eight); /* 16..31 */
        __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(x));
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))),
                            _mm256_loadu_ps(x + 8), s);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(x + 16), s);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))),
                            _mm256_loadu_ps(x + 24), s);
        acc = _mm256_fmadd_ps(d, s, acc);
    }
    return hsum256(acc);
#else
    float sum = 0.0f;
    for (int64_t b = 0; b < nb; b++, w += 18, x += ZX_QK) {
        const float d = zx_f16_to_f32(rd_u16(w));
        const uint8_t *q = w + 2;
        float s = 0.0f;
        for (int j = 0; j < ZX_QK / 2; j++) {
            s += (float)((int)(q[j] & 0x0F) - 8) * x[j];
            s += (float)((int)(q[j] >> 4) - 8) * x[j + 16];
        }
        sum += d * s;
    }
    return sum;
#endif
}

static float dot_row(const uint8_t *w, int type, const float *x, int64_t cols) {
    switch (type) {
    case ZX_F32: return dot_f32((const float *)(const void *)w, x, cols);
    case ZX_F16: return dot_f16(w, x, cols);
    case ZX_Q8_0: return dot_q8_0(w, x, cols);
    case ZX_Q4_0: return dot_q4_0(w, x, cols);
    default: return 0.0f;
    }
}

int zx_matmul(const void *W, int type, const float *X, float *Y,
              int64_t cols, int64_t ldy, int64_t r0, int64_t r1, int64_t n) {
    const size_t rb = zx_row_bytes(type, cols);
    if (rb == 0 || !zx_type_supported(type)) return -1;
    const uint8_t *base = (const uint8_t *)W;
    if (n == 1) {
        for (int64_t r = r0; r < r1; r++) {
            const uint8_t *row = base + (size_t)r * rb;
            for (int64_t t = 0; t < n; t++) Y[t * ldy + r] = dot_row(row, type, X + t * cols, cols);
        }
        return 0;
    }
    float *buf = NULL;
    if (type != ZX_F32) {
        buf = (float *)malloc((size_t)cols * sizeof(float));
        if (!buf) return -1;
    }
    for (int64_t r = r0; r < r1; r++) {
        const float *row = (const float *)(const void *)(base + (size_t)r * rb);
        if (buf) {
            zx_dequant_row(base + (size_t)r * rb, type, buf, cols);
            row = buf;
        }
        int64_t t = 0;
        float o[4];
        for (; t + 4 <= n; t += 4) {
            dot4_f32(row, X + t * cols, X + (t + 1) * cols, X + (t + 2) * cols, X + (t + 3) * cols, cols, o);
            Y[t * ldy + r] = o[0];
            Y[(t + 1) * ldy + r] = o[1];
            Y[(t + 2) * ldy + r] = o[2];
            Y[(t + 3) * ldy + r] = o[3];
        }
        for (; t < n; t++) Y[t * ldy + r] = dot_f32(row, X + t * cols, cols);
    }
    free(buf);
    return 0;
}

/* ------------------------------------------------------------ elementwise */

void zx_rmsnorm(float *out, const float *x, const float *w, int64_t n, float eps) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    const float scale = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    for (int64_t i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
}

void zx_rope_norm(float *v, int64_t n_heads, int64_t head_dim, int64_t n_rot,
                  int64_t pos, float freq_base) {
    for (int64_t h = 0; h < n_heads; h++) {
        float *x = v + h * head_dim;
        for (int64_t i = 0; i + 1 < n_rot; i += 2) {
            const double theta = (double)pos * pow((double)freq_base, -(double)i / (double)n_rot);
            const float c = (float)cos(theta), s = (float)sin(theta);
            const float x0 = x[i], x1 = x[i + 1];
            x[i] = x0 * c - x1 * s;
            x[i + 1] = x0 * s + x1 * c;
        }
    }
}

void zx_attention(const float *q, const float *k, const float *v, float *out,
                  int64_t n_pos, int64_t head_dim, int64_t stride, float scale) {
    float acc[512];
    float m = -INFINITY, l = 0.0f;
    for (int64_t d = 0; d < head_dim; d++) acc[d] = 0.0f;
    for (int64_t p = 0; p < n_pos; p++) {
        const float s = dot_f32(q, k + p * stride, head_dim) * scale;
        if (s > m) {
            const float c = expf(m - s); /* 0 on the first position */
            l *= c;
            for (int64_t d = 0; d < head_dim; d++) acc[d] *= c;
            m = s;
        }
        const float wgt = expf(s - m);
        l += wgt;
        const float *vp = v + p * stride;
        for (int64_t d = 0; d < head_dim; d++) acc[d] += wgt * vp[d];
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    for (int64_t d = 0; d < head_dim; d++) out[d] = acc[d] * inv;
}

void zx_softmax(float *x, int64_t n) {
    float m = -INFINITY;
    for (int64_t i = 0; i < n; i++) m = fmaxf(m, x[i]);
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) { x[i] = expf(x[i] - m); sum += x[i]; }
    const float inv = (float)(1.0 / sum);
    for (int64_t i = 0; i < n; i++) x[i] *= inv;
}

void zx_swiglu(float *gate, const float *up, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        const float g = gate[i];
        gate[i] = g / (1.0f + expf(-g)) * up[i];
    }
}

void zx_axpy(float *y, const float *x, float a, int64_t n) {
    for (int64_t i = 0; i < n; i++) y[i] += a * x[i];
}
