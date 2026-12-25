/*
 * A mock OpenCL driver for testing ZEngineX's GPU backend without a GPU.
 *
 * It implements the OpenCL 1.2 entry points csrc/zx_gpu.c uses, and runs launches by executing
 * the real kernel source (csrc/zx_gpu_kernels.cl, compiled as C through cl_shim.h). Every launch
 * checks that it stays inside its buffers, so host-side size or argument mistakes fail loudly.
 *
 * Environment:
 *   ZX_MOCK_DEVICES     number of GPUs to expose (default 1; 0 = none)
 *   ZX_MOCK_VRAM        bytes of memory per device (default 1 GiB); allocations beyond fail
 *   ZX_MOCK_UNIFIED     1 = report host-unified memory (integrated GPU)
 *   ZX_MOCK_FAIL_AFTER  launches after which every launch fails (simulates a lost device)
 *
 * Build: cc -O2 -fPIC -shared tests/gpu_emu/mock_opencl.c csrc/zx_kernels.c -lm -o libmockcl.so
 * Use:   ZX_OPENCL_LIB=$PWD/libmockcl.so zx info
 */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cl_shim.h"

typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef cl_ulong cl_bitfield;

#define MAX_DEV 8
#define CL_SUCCESS 0
#define CL_DEVICE_NOT_FOUND -1
#define CL_MEM_OBJECT_ALLOCATION_FAILURE -4
#define CL_OUT_OF_RESOURCES -5
#define CL_INVALID_VALUE -30
#define CL_INVALID_KERNEL_NAME -46
#define CL_INVALID_KERNEL_ARGS -52
#define CL_INVALID_WORK_DIMENSION -53

typedef struct { int index; size_t used; } Device;
typedef struct { Device *dev; } Ctx;
typedef struct { Device *dev; unsigned char *data; size_t size; } Buf;
typedef struct { int kind; unsigned char args[8][8]; size_t argsz[8]; int set; } Kern;

static Device devices[MAX_DEV];
static int platform_obj, program_obj, queue_obj;
static long launches; /* atomic */
static pthread_mutex_t mem_lock = PTHREAD_MUTEX_INITIALIZER;

static long env_long(const char *k, long d) {
    const char *v = getenv(k);
    return (v && *v) ? strtol(v, NULL, 10) : d;
}
static int ndev(void) {
    long n = env_long("ZX_MOCK_DEVICES", 1);
    return (int)(n < 0 ? 0 : n > MAX_DEV ? MAX_DEV : n);
}
static size_t vram(void) { return (size_t)env_long("ZX_MOCK_VRAM", 1L << 30); }

cl_int clGetPlatformIDs(cl_uint n, void **plats, cl_uint *np) {
    if (np) *np = 1;
    if (plats && n > 0) plats[0] = &platform_obj;
    return CL_SUCCESS;
}

cl_int clGetDeviceIDs(void *plat, cl_bitfield type, cl_uint n, void **devs, cl_uint *nd) {
    (void)plat;
    int count = (type & (1u << 2)) ? ndev() : 0;
    if (nd) *nd = (cl_uint)count;
    if (count == 0) return CL_DEVICE_NOT_FOUND;
    for (int i = 0; i < count && (cl_uint)i < n && devs; i++) {
        devices[i].index = i;
        devs[i] = &devices[i];
    }
    return CL_SUCCESS;
}

static cl_int put(void *dst, size_t cap, size_t *ret, const void *src, size_t n) {
    if (ret) *ret = n;
    if (dst) {
        if (cap < n) return CL_INVALID_VALUE;
        memcpy(dst, src, n);
    }
    return CL_SUCCESS;
}

cl_int clGetDeviceInfo(void *dev, cl_uint param, size_t size, void *value, size_t *ret) {
    Device *d = (Device *)dev;
    cl_ulong mem = vram();
    cl_uint u;
    char name[64];
    switch (param) {
    case 0x102B: snprintf(name, sizeof name, "ZX Mock GPU %d", d->index); return put(value, size, ret, name, strlen(name) + 1);
    case 0x101F: return put(value, size, ret, &mem, sizeof mem);
    case 0x1010: return put(value, size, ret, &mem, sizeof mem);
    case 0x1035: u = (cl_uint)env_long("ZX_MOCK_UNIFIED", 0); return put(value, size, ret, &u, sizeof u);
    case 0x1002: u = 8; return put(value, size, ret, &u, sizeof u);
    default: return CL_INVALID_VALUE;
    }
}

void *clCreateContext(const intptr_t *props, cl_uint n, void **devs, void *cb, void *ud, cl_int *err) {
    (void)props; (void)cb; (void)ud;
    if (n != 1 || !devs) { if (err) *err = CL_INVALID_VALUE; return NULL; }
    Ctx *c = calloc(1, sizeof *c);
    c->dev = (Device *)devs[0];
    if (err) *err = CL_SUCCESS;
    return c;
}
void *clCreateCommandQueue(void *ctx, void *dev, cl_bitfield p, cl_int *err) {
    (void)ctx; (void)dev; (void)p;
    if (err) *err = CL_SUCCESS;
    return &queue_obj;
}
void *clCreateProgramWithSource(void *ctx, cl_uint n, const char **src, const size_t *len, cl_int *err) {
    (void)ctx; (void)len;
    /* the mock runs the kernels it was compiled with; insist the host passes that source */
    int ok = n == 1 && src && src[0] && strstr(src[0], "zx_gk_mm_partial") && strstr(src[0], "zx_gk_swiglu");
    if (err) *err = ok ? CL_SUCCESS : CL_INVALID_VALUE;
    return ok ? &program_obj : NULL;
}
cl_int clBuildProgram(void *p, cl_uint n, void **d, const char *o, void *cb, void *ud) {
    (void)p; (void)n; (void)d; (void)o; (void)cb; (void)ud;
    return CL_SUCCESS;
}
cl_int clGetProgramBuildInfo(void *p, void *d, cl_uint param, size_t size, void *v, size_t *ret) {
    (void)p; (void)d; (void)param;
    return put(v, size, ret, "", 1);
}
void *clCreateKernel(void *prog, const char *name, cl_int *err) {
    (void)prog;
    int kind = !strcmp(name, "zx_gk_mm_partial") ? 0 : !strcmp(name, "zx_gk_mm_reduce") ? 1 : !strcmp(name, "zx_gk_swiglu") ? 2 : -1;
    if (kind < 0) { if (err) *err = CL_INVALID_KERNEL_NAME; return NULL; }
    Kern *k = calloc(1, sizeof *k);
    k->kind = kind;
    if (err) *err = CL_SUCCESS;
    return k;
}
void *clCreateBuffer(void *ctx, cl_bitfield flags, size_t size, void *host, cl_int *err) {
    Device *d = ((Ctx *)ctx)->dev;
    pthread_mutex_lock(&mem_lock);
    int ok = size > 0 && d->used + size <= vram();
    if (ok) d->used += size;
    pthread_mutex_unlock(&mem_lock);
    if (!ok) { if (err) *err = CL_MEM_OBJECT_ALLOCATION_FAILURE; return NULL; }
    Buf *b = calloc(1, sizeof *b);
    b->data = malloc(size);
    b->size = size;
    b->dev = d;
    if ((flags & (1u << 5)) && host) memcpy(b->data, host, size);
    else memset(b->data, 0x7f, size); /* garbage, like real device memory: reads of unwritten data show up */
    if (err) *err = CL_SUCCESS;
    return b;
}
cl_int clSetKernelArg(void *kern, cl_uint i, size_t size, const void *v) {
    Kern *k = (Kern *)kern;
    if (i >= 8 || size > 8 || !v) return CL_INVALID_VALUE;
    memcpy(k->args[i], v, size);
    k->argsz[i] = size;
    k->set |= 1 << i;
    return CL_SUCCESS;
}
static Buf *mem_arg(Kern *k, int i) { Buf *b; memcpy(&b, k->args[i], sizeof b); return b; }
static int int_arg(Kern *k, int i) { int v; memcpy(&v, k->args[i], sizeof v); return v; }
static int fits(Buf *b, size_t need) {
    if (b && b->size >= need) return 1;
    fprintf(stderr, "mock OpenCL: launch would access %zu bytes of a %zu-byte buffer\n", need, b ? b->size : 0);
    return 0;
}

cl_int clEnqueueNDRangeKernel(void *q, void *kern, cl_uint dim, const size_t *off, const size_t *g, const size_t *l,
                              cl_uint ne, const void *ev, void *e) {
    (void)q; (void)off; (void)l; (void)ne; (void)ev; (void)e;
    Kern *k = (Kern *)kern;
    long fail_after = env_long("ZX_MOCK_FAIL_AFTER", -1);
    if (fail_after >= 0 && __atomic_fetch_add(&launches, 1, __ATOMIC_SEQ_CST) >= fail_after) return CL_OUT_OF_RESOURCES;
    if (dim < 1 || dim > 2) return CL_INVALID_WORK_DIMENSION;
    size_t g0 = g[0], g1 = dim > 1 ? g[1] : 1;
    if (k->kind == 0) {
        if (k->set != 0x7f) return CL_INVALID_KERNEL_ARGS;
        Buf *W = mem_arg(k, 0), *X = mem_arg(k, 2), *P = mem_arg(k, 3);
        int type = int_arg(k, 1), rows = int_arg(k, 4), cols = int_arg(k, 5), rb = int_arg(k, 6);
        if ((size_t)rb != zx_row_bytes(type, cols) || g0 != (size_t)rows * ZX_P) return CL_INVALID_VALUE;
        if (!fits(W, (size_t)rows * rb) || !fits(X, g1 * cols * 4) || !fits(P, g1 * rows * ZX_P * 4)) return CL_INVALID_VALUE;
        for (size_t t = 0; t < g1; t++)
            for (size_t i = 0; i < g0; i++) {
                zx_gid[0] = i; zx_gid[1] = t;
                zx_gk_mm_partial(W->data, type, (const float *)X->data, (float *)P->data, rows, cols, rb);
            }
    } else if (k->kind == 1) {
        if (k->set != 0x7) return CL_INVALID_KERNEL_ARGS;
        Buf *P = mem_arg(k, 0), *Y = mem_arg(k, 1);
        int rows = int_arg(k, 2);
        if (g0 != (size_t)rows || !fits(P, g1 * rows * ZX_P * 4) || !fits(Y, g1 * rows * 4)) return CL_INVALID_VALUE;
        for (size_t t = 0; t < g1; t++)
            for (size_t i = 0; i < g0; i++) {
                zx_gid[0] = i; zx_gid[1] = t;
                zx_gk_mm_reduce((const float *)P->data, (float *)Y->data, rows);
            }
    } else {
        if (k->set != 0x3) return CL_INVALID_KERNEL_ARGS;
        Buf *G = mem_arg(k, 0), *U = mem_arg(k, 1);
        if (dim != 1 || !fits(G, g0 * 4) || !fits(U, g0 * 4)) return CL_INVALID_VALUE;
        for (size_t i = 0; i < g0; i++) {
            zx_gid[0] = i;
            zx_gk_swiglu((float *)G->data, (const float *)U->data);
        }
    }
    return CL_SUCCESS;
}

cl_int clEnqueueReadBuffer(void *q, void *mem, cl_uint blocking, size_t off, size_t size, void *ptr, cl_uint ne,
                           const void *ev, void *e) {
    (void)q; (void)blocking; (void)ne; (void)ev; (void)e;
    Buf *b = (Buf *)mem;
    if (!fits(b, off + size)) return CL_INVALID_VALUE;
    memcpy(ptr, b->data + off, size);
    return CL_SUCCESS;
}
cl_int clFinish(void *q) { (void)q; return CL_SUCCESS; }
cl_int clFlush(void *q) { (void)q; return CL_SUCCESS; }
cl_int clReleaseMemObject(void *m) {
    Buf *b = (Buf *)m;
    pthread_mutex_lock(&mem_lock);
    b->dev->used -= b->size;
    pthread_mutex_unlock(&mem_lock);
    free(b->data);
    free(b);
    return CL_SUCCESS;
}
cl_int clReleaseKernel(void *k) { free(k); return CL_SUCCESS; }
cl_int clReleaseProgram(void *p) { (void)p; return CL_SUCCESS; }
cl_int clReleaseCommandQueue(void *q) { (void)q; return CL_SUCCESS; }
cl_int clReleaseContext(void *c) { free(c); return CL_SUCCESS; }

/* Test hook: bytes currently allocated on a device (leak checks). */
size_t zx_mock_used(int dev) {
    pthread_mutex_lock(&mem_lock);
    size_t u = dev >= 0 && dev < MAX_DEV ? devices[dev].used : 0;
    pthread_mutex_unlock(&mem_lock);
    return u;
}
