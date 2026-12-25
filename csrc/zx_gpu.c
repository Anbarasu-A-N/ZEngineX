/* ZEngineX GPU backend: OpenCL 1.2 host code, loaded dynamically. See zx_gpu.h. */
#include "zx_gpu.h"
#include "zx_kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#define ZX_CLAPI __stdcall
#else
#include <dlfcn.h>
#define ZX_CLAPI
#endif

/* ---- the slice of the OpenCL 1.2 API we use, declared here so no SDK headers are needed ---- */
typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef cl_ulong cl_bitfield;
typedef struct zx_cl_obj *cl_platform_id, *cl_device_id, *cl_context, *cl_command_queue, *cl_program,
    *cl_kernel, *cl_mem, *cl_event;

#define CL_SUCCESS 0
#define CL_DEVICE_TYPE_CPU (1u << 1)
#define CL_DEVICE_TYPE_GPU (1u << 2)
#define CL_DEVICE_TYPE_ACCELERATOR (1u << 3)
#define CL_DEVICE_MAX_COMPUTE_UNITS 0x1002
#define CL_DEVICE_MAX_MEM_ALLOC_SIZE 0x1010
#define CL_DEVICE_GLOBAL_MEM_SIZE 0x101F
#define CL_DEVICE_NAME 0x102B
#define CL_DEVICE_HOST_UNIFIED_MEMORY 0x1035
#define CL_PROGRAM_BUILD_LOG 0x1183
#define CL_MEM_READ_WRITE (1u << 0)
#define CL_MEM_READ_ONLY (1u << 2)
#define CL_MEM_COPY_HOST_PTR (1u << 5)
#define CL_TRUE 1
#define CL_FALSE 0

typedef cl_int(ZX_CLAPI *pGetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
typedef cl_int(ZX_CLAPI *pGetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *);
typedef cl_int(ZX_CLAPI *pGetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *);
typedef cl_context(ZX_CLAPI *pCreateContext)(const intptr_t *, cl_uint, const cl_device_id *, void *, void *, cl_int *);
typedef cl_command_queue(ZX_CLAPI *pCreateCommandQueue)(cl_context, cl_device_id, cl_bitfield, cl_int *);
typedef cl_program(ZX_CLAPI *pCreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
typedef cl_int(ZX_CLAPI *pBuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *);
typedef cl_int(ZX_CLAPI *pGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
typedef cl_kernel(ZX_CLAPI *pCreateKernel)(cl_program, const char *, cl_int *);
typedef cl_mem(ZX_CLAPI *pCreateBuffer)(cl_context, cl_bitfield, size_t, void *, cl_int *);
typedef cl_int(ZX_CLAPI *pEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint,
                                              const cl_event *, cl_event *);
typedef cl_int(ZX_CLAPI *pSetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
typedef cl_int(ZX_CLAPI *pEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *,
                                                 const size_t *, cl_uint, const cl_event *, cl_event *);
typedef cl_int(ZX_CLAPI *pFinish)(cl_command_queue);
typedef cl_int(ZX_CLAPI *pRelease)(void *);

static struct {
    int tried, ok;
    char msg[256];
    pGetPlatformIDs GetPlatformIDs;
    pGetDeviceIDs GetDeviceIDs;
    pGetDeviceInfo GetDeviceInfo;
    pCreateContext CreateContext;
    pCreateCommandQueue CreateCommandQueue;
    pCreateProgramWithSource CreateProgramWithSource;
    pBuildProgram BuildProgram;
    pGetProgramBuildInfo GetProgramBuildInfo;
    pCreateKernel CreateKernel;
    pCreateBuffer CreateBuffer;
    pEnqueueReadBuffer EnqueueReadBuffer;
    pSetKernelArg SetKernelArg;
    pEnqueueNDRangeKernel EnqueueNDRangeKernel;
    pFinish Finish, Flush;
    pRelease ReleaseMemObject, ReleaseKernel, ReleaseProgram, ReleaseCommandQueue, ReleaseContext;
    int ndev;
    cl_device_id dev[16];
} CL;

static void *load_sym(void *lib, const char *name) {
#ifdef _WIN32
    return (void *)GetProcAddress((HMODULE)lib, name);
#else
    return dlsym(lib, name);
#endif
}

static int cl_load(void) {
    if (CL.tried) return CL.ok;
    CL.tried = 1;
#ifdef _WIN32
    const char *names[] = {"OpenCL.dll", NULL};
#elif defined(__APPLE__)
    const char *names[] = {"/System/Library/Frameworks/OpenCL.framework/OpenCL", NULL};
#else
    const char *names[] = {"libOpenCL.so.1", "libOpenCL.so", NULL};
#endif
    void *lib = NULL;
    const char *used = NULL;
    /* ZX_OPENCL_LIB selects a specific OpenCL library (a vendor ICD, PoCL, or the test driver). */
    const char *forced = getenv("ZX_OPENCL_LIB");
    if (forced && *forced) {
#ifdef _WIN32
        lib = (void *)LoadLibraryA(forced);
#else
        lib = dlopen(forced, RTLD_NOW | RTLD_LOCAL);
#endif
        used = forced;
        if (!lib) {
            snprintf(CL.msg, sizeof CL.msg, "ZX_OPENCL_LIB=%s could not be loaded", forced);
            return 0;
        }
    }
    for (int i = 0; names[i] && !lib; i++) {
#ifdef _WIN32
        lib = (void *)LoadLibraryA(names[i]);
#else
        lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
#endif
        used = names[i];
    }
    if (!lib) {
        snprintf(CL.msg, sizeof CL.msg, "no OpenCL runtime found (install your GPU vendor's driver)");
        return 0;
    }
#define ZX_SYM(field, name)                                                                   \
    do {                                                                                      \
        void *f_ = load_sym(lib, name);                                                       \
        if (!f_) {                                                                            \
            snprintf(CL.msg, sizeof CL.msg, "%s lacks %s (OpenCL 1.2 required)", used, name); \
            return 0;                                                                         \
        }                                                                                     \
        memcpy(&CL.field, &f_, sizeof f_);                                                    \
    } while (0)
    ZX_SYM(GetPlatformIDs, "clGetPlatformIDs");
    ZX_SYM(GetDeviceIDs, "clGetDeviceIDs");
    ZX_SYM(GetDeviceInfo, "clGetDeviceInfo");
    ZX_SYM(CreateContext, "clCreateContext");
    ZX_SYM(CreateCommandQueue, "clCreateCommandQueue");
    ZX_SYM(CreateProgramWithSource, "clCreateProgramWithSource");
    ZX_SYM(BuildProgram, "clBuildProgram");
    ZX_SYM(GetProgramBuildInfo, "clGetProgramBuildInfo");
    ZX_SYM(CreateKernel, "clCreateKernel");
    ZX_SYM(CreateBuffer, "clCreateBuffer");
    ZX_SYM(EnqueueReadBuffer, "clEnqueueReadBuffer");
    ZX_SYM(SetKernelArg, "clSetKernelArg");
    ZX_SYM(EnqueueNDRangeKernel, "clEnqueueNDRangeKernel");
    ZX_SYM(Finish, "clFinish");
    ZX_SYM(Flush, "clFlush");
    ZX_SYM(ReleaseMemObject, "clReleaseMemObject");
    ZX_SYM(ReleaseKernel, "clReleaseKernel");
    ZX_SYM(ReleaseProgram, "clReleaseProgram");
    ZX_SYM(ReleaseCommandQueue, "clReleaseCommandQueue");
    ZX_SYM(ReleaseContext, "clReleaseContext");
#undef ZX_SYM
    cl_platform_id plats[8];
    cl_uint np = 0;
    if (CL.GetPlatformIDs(8, plats, &np) != CL_SUCCESS) np = 0;
    if (np > 8) np = 8;
    /* GPUs and accelerators. ZX_GPU_INCLUDE_CPU=1 also admits CPU OpenCL devices (e.g. PoCL),
     * which exercises this whole backend on machines without a GPU; it is for testing. */
    cl_bitfield types = CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_ACCELERATOR;
    const char *inc = getenv("ZX_GPU_INCLUDE_CPU");
    if (inc && inc[0] == '1') types |= CL_DEVICE_TYPE_CPU;
    for (cl_uint i = 0; i < np && CL.ndev < 16; i++) {
        cl_uint nd = 0;
        cl_device_id d[16];
        if (CL.GetDeviceIDs(plats[i], types, 16, d, &nd) != CL_SUCCESS)
            continue;
        if (nd > 16) nd = 16;
        for (cl_uint j = 0; j < nd && CL.ndev < 16; j++) CL.dev[CL.ndev++] = d[j];
    }
    snprintf(CL.msg, sizeof CL.msg, "OpenCL via %s: %u platform(s), %d GPU device(s)", used, np, CL.ndev);
    CL.ok = 1;
    return 1;
}

int zx_gpu_runtime(char *msg, size_t len) {
    int ok = cl_load();
    if (msg && len) snprintf(msg, len, "%s", CL.msg);
    return ok;
}

int zx_gpu_count(void) { return cl_load() ? CL.ndev : 0; }

int zx_gpu_info(int idx, char *name, size_t name_len, uint64_t *global_mem, uint64_t *max_alloc,
                int *unified_memory, int *compute_units) {
    if (!cl_load() || idx < 0 || idx >= CL.ndev) return -1;
    cl_device_id d = CL.dev[idx];
    cl_ulong gm = 0, ma = 0;
    cl_uint um = 0, cu = 0;
    if (name && name_len) {
        name[0] = 0;
        if (CL.GetDeviceInfo(d, CL_DEVICE_NAME, name_len, name, NULL) != CL_SUCCESS) snprintf(name, name_len, "GPU");
        name[name_len - 1] = 0;
    }
    CL.GetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof gm, &gm, NULL);
    CL.GetDeviceInfo(d, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof ma, &ma, NULL);
    CL.GetDeviceInfo(d, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof um, &um, NULL);
    CL.GetDeviceInfo(d, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cu, &cu, NULL);
    if (global_mem) *global_mem = gm;
    if (max_alloc) *max_alloc = ma;
    if (unified_memory) *unified_memory = (int)um;
    if (compute_units) *compute_units = (int)cu;
    return 0;
}

/* ------------------------------------------------------------------ devices */

typedef struct {
    cl_device_id dev;
    cl_context ctx;
    cl_command_queue q;
    cl_program prog;
    cl_kernel k_partial, k_reduce, k_swiglu;
    cl_mem part;
    size_t part_bytes;
} G;

#define ZX_P 32

void zx_gpu_close(void *gpu) {
    G *g = (G *)gpu;
    if (!g) return;
    if (g->q) CL.Finish(g->q);
    if (g->part) CL.ReleaseMemObject(g->part);
    if (g->k_partial) CL.ReleaseKernel(g->k_partial);
    if (g->k_reduce) CL.ReleaseKernel(g->k_reduce);
    if (g->k_swiglu) CL.ReleaseKernel(g->k_swiglu);
    if (g->prog) CL.ReleaseProgram(g->prog);
    if (g->q) CL.ReleaseCommandQueue(g->q);
    if (g->ctx) CL.ReleaseContext(g->ctx);
    free(g);
}

void *zx_gpu_open(int idx, const char *source, char *err, size_t errlen) {
    if (err && errlen) err[0] = 0;
    if (!cl_load()) {
        if (err) snprintf(err, errlen, "%s", CL.msg);
        return NULL;
    }
    if (idx < 0 || idx >= CL.ndev) {
        if (err) snprintf(err, errlen, "no GPU device %d (found %d)", idx, CL.ndev);
        return NULL;
    }
    G *g = (G *)calloc(1, sizeof(G));
    if (!g) return NULL;
    cl_int e = 0;
    g->dev = CL.dev[idx];
    g->ctx = CL.CreateContext(NULL, 1, &g->dev, NULL, NULL, &e);
    if (!g->ctx || e != CL_SUCCESS) goto fail;
    g->q = CL.CreateCommandQueue(g->ctx, g->dev, 0, &e);
    if (!g->q || e != CL_SUCCESS) goto fail;
    g->prog = CL.CreateProgramWithSource(g->ctx, 1, &source, NULL, &e);
    if (!g->prog || e != CL_SUCCESS) goto fail;
    e = CL.BuildProgram(g->prog, 1, &g->dev, "-cl-std=CL1.2", NULL, NULL);
    if (e != CL_SUCCESS) {
        char log[2048] = {0};
        CL.GetProgramBuildInfo(g->prog, g->dev, CL_PROGRAM_BUILD_LOG, sizeof log - 1, log, NULL);
        if (err) snprintf(err, errlen, "kernel build failed (%d): %s", (int)e, log);
        zx_gpu_close(g);
        return NULL;
    }
    g->k_partial = CL.CreateKernel(g->prog, "zx_gk_mm_partial", &e);
    if (!g->k_partial || e != CL_SUCCESS) goto fail;
    g->k_reduce = CL.CreateKernel(g->prog, "zx_gk_mm_reduce", &e);
    if (!g->k_reduce || e != CL_SUCCESS) goto fail;
    g->k_swiglu = CL.CreateKernel(g->prog, "zx_gk_swiglu", &e);
    if (!g->k_swiglu || e != CL_SUCCESS) goto fail;
    return g;
fail:
    if (err) snprintf(err, errlen, "OpenCL setup failed on device %d (error %d)", idx, (int)e);
    zx_gpu_close(g);
    return NULL;
}

void *zx_gpu_upload(void *gpu, const void *data, size_t bytes) {
    G *g = (G *)gpu;
    cl_int e = 0;
    cl_mem m = CL.CreateBuffer(g->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, (void *)data, &e);
    return e == CL_SUCCESS ? (void *)m : NULL;
}

void zx_gpu_free(void *gpu, void *buf) {
    (void)gpu;
    if (buf) CL.ReleaseMemObject(buf);
}

static cl_mem new_buf(G *g, size_t bytes, const void *init) {
    cl_int e = 0;
    cl_bitfield flags = CL_MEM_READ_WRITE | (init ? CL_MEM_COPY_HOST_PTR : 0);
    cl_mem m = CL.CreateBuffer(g->ctx, flags, bytes, (void *)init, &e);
    return e == CL_SUCCESS ? m : NULL;
}

/* Y[t*rows + r] = W[r] . X[t]; enqueued, not waited for. */
static int mm(G *g, cl_mem W, int type, cl_mem X, cl_mem Y, int64_t cols, int64_t rows, int64_t n) {
    const size_t rb = zx_row_bytes(type, cols);
    if (rb == 0 || rows <= 0 || n <= 0 || rows * ZX_P > 0x7fffffff) return -1;
    const size_t need = (size_t)rows * ZX_P * (size_t)n * sizeof(float);
    if (g->part_bytes < need) {
        if (g->part) CL.ReleaseMemObject(g->part); /* freed once queued work using it completes */
        g->part = new_buf(g, need, NULL);
        g->part_bytes = g->part ? need : 0;
        if (!g->part) return -2;
    }
    cl_int ty = type, r = (cl_int)rows, c = (cl_int)cols, rbi = (cl_int)rb;
    cl_int e = 0;
    e |= CL.SetKernelArg(g->k_partial, 0, sizeof(cl_mem), &W);
    e |= CL.SetKernelArg(g->k_partial, 1, sizeof(cl_int), &ty);
    e |= CL.SetKernelArg(g->k_partial, 2, sizeof(cl_mem), &X);
    e |= CL.SetKernelArg(g->k_partial, 3, sizeof(cl_mem), &g->part);
    e |= CL.SetKernelArg(g->k_partial, 4, sizeof(cl_int), &r);
    e |= CL.SetKernelArg(g->k_partial, 5, sizeof(cl_int), &c);
    e |= CL.SetKernelArg(g->k_partial, 6, sizeof(cl_int), &rbi);
    size_t gp[2] = {(size_t)rows * ZX_P, (size_t)n};
    e |= CL.EnqueueNDRangeKernel(g->q, g->k_partial, 2, NULL, gp, NULL, 0, NULL, NULL);
    e |= CL.SetKernelArg(g->k_reduce, 0, sizeof(cl_mem), &g->part);
    e |= CL.SetKernelArg(g->k_reduce, 1, sizeof(cl_mem), &Y);
    e |= CL.SetKernelArg(g->k_reduce, 2, sizeof(cl_int), &r);
    size_t gr[2] = {(size_t)rows, (size_t)n};
    e |= CL.EnqueueNDRangeKernel(g->q, g->k_reduce, 2, NULL, gr, NULL, 0, NULL, NULL);
    return e == CL_SUCCESS ? 0 : -3;
}

int zx_gpu_matmul_multi(void *gpu, const float *x, int64_t n, int64_t cols, int count,
                        void *const *w, const int *types, const int64_t *rows, float *const *y) {
    G *g = (G *)gpu;
    if (count <= 0 || count > 8) return -1;
    cl_mem X = new_buf(g, (size_t)(n * cols) * sizeof(float), x);
    if (!X) return -2;
    cl_mem Y[8] = {0};
    int rc = 0;
    for (int i = 0; i < count && rc == 0; i++) {
        Y[i] = new_buf(g, (size_t)(n * rows[i]) * sizeof(float), NULL);
        rc = Y[i] ? mm(g, (cl_mem)w[i], types[i], X, Y[i], cols, rows[i], n) : -2;
    }
    for (int i = 0; i < count && rc == 0; i++) {
        if (CL.EnqueueReadBuffer(g->q, Y[i], CL_TRUE, 0, (size_t)(n * rows[i]) * sizeof(float), y[i], 0, NULL, NULL) !=
            CL_SUCCESS)
            rc = -3;
    }
    if (rc != 0) CL.Finish(g->q);
    for (int i = 0; i < count; i++)
        if (Y[i]) CL.ReleaseMemObject(Y[i]);
    CL.ReleaseMemObject(X);
    return rc;
}

typedef struct {
    G *g;
    cl_mem x, gb, ub, yb;
    int rc;
} Job;

void *zx_gpu_ffn_submit(void *gpu, void *wg, void *wu, void *wd, int tg, int tu, int td,
                        const float *x, float *y, int64_t n, int64_t d, int64_t ff) {
    G *g = (G *)gpu;
    Job *j = (Job *)calloc(1, sizeof(Job));
    if (!j) return NULL;
    j->g = g;
    j->x = new_buf(g, (size_t)(n * d) * sizeof(float), x);
    j->gb = new_buf(g, (size_t)(n * ff) * sizeof(float), NULL);
    j->ub = new_buf(g, (size_t)(n * ff) * sizeof(float), NULL);
    j->yb = new_buf(g, (size_t)(n * d) * sizeof(float), NULL);
    int rc = (j->x && j->gb && j->ub && j->yb) ? 0 : -2;
    if (rc == 0) rc = mm(g, (cl_mem)wg, tg, j->x, j->gb, d, ff, n);
    if (rc == 0) rc = mm(g, (cl_mem)wu, tu, j->x, j->ub, d, ff, n);
    if (rc == 0) {
        cl_int e = CL.SetKernelArg(g->k_swiglu, 0, sizeof(cl_mem), &j->gb);
        e |= CL.SetKernelArg(g->k_swiglu, 1, sizeof(cl_mem), &j->ub);
        size_t gs = (size_t)(n * ff);
        e |= CL.EnqueueNDRangeKernel(g->q, g->k_swiglu, 1, NULL, &gs, NULL, 0, NULL, NULL);
        rc = e == CL_SUCCESS ? 0 : -3;
    }
    if (rc == 0) rc = mm(g, (cl_mem)wd, td, j->gb, j->yb, ff, d, n);
    if (rc == 0 &&
        CL.EnqueueReadBuffer(g->q, j->yb, CL_FALSE, 0, (size_t)(n * d) * sizeof(float), y, 0, NULL, NULL) != CL_SUCCESS)
        rc = -3;
    if (rc == 0) CL.Flush(g->q); /* start the device now; the CPU works on other experts meanwhile */
    j->rc = rc;
    if (rc != 0) {
        zx_gpu_job_wait(j);
        return NULL;
    }
    return j;
}

int zx_gpu_job_wait(void *job) {
    Job *j = (Job *)job;
    if (!j) return -1;
    int rc = j->rc;
    if (CL.Finish(j->g->q) != CL_SUCCESS) rc = -3;
    cl_mem bufs[4] = {j->x, j->gb, j->ub, j->yb};
    for (int i = 0; i < 4; i++)
        if (bufs[i]) CL.ReleaseMemObject(bufs[i]);
    free(j);
    return rc;
}
