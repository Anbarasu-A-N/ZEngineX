/*
 * ZEngineX GPU backend: OpenCL loaded at run time.
 *
 * No GPU SDK is needed to build. At run time the vendor's OpenCL driver (NVIDIA, AMD, Intel
 * including integrated GPUs, Apple) is found through the system's OpenCL loader; when there is
 * none, zx_gpu_count() returns 0 and the engine runs on the CPU.
 *
 * Every entry point returns an error code or NULL instead of aborting. Handles from one
 * device must only be used with that device; calls on one device must not run concurrently.
 */
#ifndef ZX_GPU_H
#define ZX_GPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 if an OpenCL runtime was loaded; msg receives the library name or the reason it was not. */
int zx_gpu_runtime(char *msg, size_t len);
/* Number of usable GPU / accelerator devices across all OpenCL platforms (0 if none). */
int zx_gpu_count(void);
/* Description of device idx. Returns 0 on success. */
int zx_gpu_info(int idx, char *name, size_t name_len, uint64_t *global_mem, uint64_t *max_alloc,
                int *unified_memory, int *compute_units);

/* Creates a context and queue on device idx and builds `source` (zx_gpu_kernels.cl).
 * Returns NULL and fills err on failure. */
void *zx_gpu_open(int idx, const char *source, char *err, size_t errlen);
void zx_gpu_close(void *gpu);

/* Copies `bytes` of host memory into a new device buffer; NULL on failure (e.g. out of memory). */
void *zx_gpu_upload(void *gpu, const void *data, size_t bytes);
void zx_gpu_free(void *gpu, void *buf);

/* For i in 0..count: y[i][t*rows[i] + r] = dot(W_i row r, x[t]), t in 0..n. One upload of x,
 * count matmuls, blocking reads. Returns 0 on success. */
int zx_gpu_matmul_multi(void *gpu, const float *x, int64_t n, int64_t cols, int count,
                        void *const *w, const int *types, const int64_t *rows, float *const *y);

/* SwiGLU FFN entirely on the device: y = Wd (silu(Wg x) * (Wu x)), for n inputs of d values,
 * hidden size ff. Returns a job; y must stay valid until zx_gpu_job_wait returns. NULL on error. */
void *zx_gpu_ffn_submit(void *gpu, void *wg, void *wu, void *wd, int tg, int tu, int td,
                        const float *x, float *y, int64_t n, int64_t d, int64_t ff);
/* Waits for a job, frees it. Returns 0 on success. */
int zx_gpu_job_wait(void *job);

#ifdef __cplusplus
}
#endif
#endif
