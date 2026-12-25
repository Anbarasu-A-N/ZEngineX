/* Compiles csrc/zx_gpu_kernels.cl as plain C: an OpenCL work-item becomes a function call with
 * its global id in zx_gid. Valid for the barrier-free kernel subset that file promises. */
#ifndef ZX_CL_SHIM_H
#define ZX_CL_SHIM_H
#define ZX_EMULATE 1
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "../../csrc/zx_kernels.h"

typedef unsigned char uchar;
typedef uint16_t half;
typedef int8_t zx_i8;
#define __kernel
#define __global
/* per thread: several host threads may run launches at once */
static _Thread_local size_t zx_gid[2];
#define get_global_id(d) (zx_gid[(d)])
#define vload_half(i, p) zx_f16_to_f32(((const uint16_t *)(p))[(i)])
static inline int zx_imin(int a, int b) { return a < b ? a : b; }
#define min(a, b) zx_imin((a), (b))

#include "../../csrc/zx_gpu_kernels.cl"
#endif
