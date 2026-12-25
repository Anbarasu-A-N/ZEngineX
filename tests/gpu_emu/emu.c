/* Runs csrc/zx_gpu_kernels.cl as plain C: each OpenCL work-item becomes one loop iteration.
 * Lets CI and GPU-less machines verify the GPU kernels' math against the oracle. */
#include <stdlib.h>

#include "cl_shim.h"

int emu_matmul(const void *W, int type, const float *X, float *Y, int rows, int cols, int n) {
    const int rb = (int)zx_row_bytes(type, cols);
    if (rb == 0) return -1;
    float *part = (float *)malloc(sizeof(float) * (size_t)rows * ZX_P * (size_t)n);
    if (!part) return -2;
    for (int t = 0; t < n; t++)
        for (int rp = 0; rp < rows * ZX_P; rp++) {
            zx_gid[0] = (size_t)rp;
            zx_gid[1] = (size_t)t;
            zx_gk_mm_partial((const uchar *)W, type, X, part, rows, cols, rb);
        }
    for (int t = 0; t < n; t++)
        for (int r = 0; r < rows; r++) {
            zx_gid[0] = (size_t)r;
            zx_gid[1] = (size_t)t;
            zx_gk_mm_reduce(part, Y, rows);
        }
    free(part);
    return 0;
}

void emu_swiglu(float *g, const float *u, int count) {
    for (int i = 0; i < count; i++) {
        zx_gid[0] = (size_t)i;
        zx_gk_swiglu(g, u);
    }
}
