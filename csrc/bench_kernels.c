/* Single-thread kernel throughput: decode-shaped GEMV (n=1) and prefill-shaped batched matmul.
 *   cc -O3 -march=native -ffp-contract=off csrc/bench_kernels.c csrc/zx_kernels.c -lm -o bench && ./bench */
#include "zx_kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(void) {
    const int rows = 4096, cols = 4096;
    const int types[] = {ZX_F32, ZX_F16, ZX_Q8_0, ZX_Q4_0};
    const char *names[] = {"f32", "f16", "q8_0", "q4_0"};
    float *src = malloc(sizeof(float) * cols), *X = malloc(sizeof(float) * cols * 64), *Y = malloc(sizeof(float) * rows * 64);
    for (int i = 0; i < cols * 64; i++) X[i] = (float)((i * 2654435761u) % 1000) / 1000.0f - 0.5f;
    printf("kernels: %s   matrix %dx%d, single thread\n", zx_simd_name(), rows, cols);
    printf("%-6s %10s %12s %14s %16s\n", "type", "MiB", "GEMV ms", "GEMV GB/s", "batch64 tok/s*");
    for (int k = 0; k < 4; k++) {
        size_t rb = zx_row_bytes(types[k], cols);
        unsigned char *W = malloc(rb * rows);
        for (int r = 0; r < rows; r++) {
            for (int i = 0; i < cols; i++) src[i] = (float)(((r * 31 + i * 17) % 199) - 99) / 99.0f;
            zx_quantize_row(src, types[k], W + rb * r, cols);
        }
        int reps = 20;
        double t0 = now();
        for (int i = 0; i < reps; i++) zx_matmul(W, types[k], X, Y, cols, rows, 0, rows, 1);
        double gemv = (now() - t0) / reps;
        t0 = now();
        zx_matmul(W, types[k], X, Y, cols, rows, 0, rows, 64);
        double batch = now() - t0;
        printf("%-6s %10.1f %12.2f %14.2f %16.1f\n", names[k], rb * rows / 1048576.0, gemv * 1e3,
               rb * rows / gemv / 1e9, 64 / batch);
        free(W);
    }
    printf("* tokens per second through this one matrix when 64 prompt tokens share each weight read\n");
    return 0;
}
