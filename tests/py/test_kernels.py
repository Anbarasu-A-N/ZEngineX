#!/usr/bin/env python3
"""C kernels vs the NumPy oracle. Builds csrc/ into a shared library and checks every kernel.

    python3 tests/py/test_kernels.py            # native SIMD build
    ZX_CFLAGS="-O2" python3 tests/py/test_kernels.py   # scalar build (no AVX2)
"""
import ctypes as C
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import zxref as R  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        FAILS.append(name)


def build() -> C.CDLL:
    flags = os.environ.get("ZX_CFLAGS", "-O3 -march=native").split()
    so = Path(tempfile.mkdtemp()) / "libzx.so"
    cmd = ["cc", *flags, "-ffp-contract=off", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror",
           str(ROOT / "csrc/zx_kernels.c"), "-o", str(so), "-lm"]
    subprocess.run(cmd, check=True)
    return bind(C.CDLL(str(so)))


def bind(lib: C.CDLL) -> C.CDLL:
    """Declares the C kernel signatures on a loaded library."""
    P, I64, F = C.c_void_p, C.c_int64, C.c_float
    lib.zx_simd_name.restype = C.c_char_p
    lib.zx_row_bytes.argtypes = [C.c_int, I64]
    lib.zx_row_bytes.restype = C.c_size_t
    lib.zx_quantize_row.argtypes = [P, C.c_int, P, I64]
    lib.zx_quantize_row.restype = C.c_size_t
    lib.zx_dequant_row.argtypes = [P, C.c_int, P, I64]
    lib.zx_matmul.argtypes = [P, C.c_int, P, P, I64, I64, I64, I64, I64]
    lib.zx_rmsnorm.argtypes = [P, P, P, I64, F]
    lib.zx_rope_norm.argtypes = [P, I64, I64, I64, I64, F]
    lib.zx_attention.argtypes = [P, P, P, P, I64, I64, I64, F]
    lib.zx_softmax.argtypes = [P, I64]
    lib.zx_swiglu.argtypes = [P, P, I64]
    lib.zx_axpy.argtypes = [P, P, F, I64]
    lib.zx_f32_to_f16.argtypes = [F]
    lib.zx_f32_to_f16.restype = C.c_uint16
    lib.zx_f16_to_f32.argtypes = [C.c_uint16]
    lib.zx_f16_to_f32.restype = F
    return lib


def ptr(a: np.ndarray):
    return a.ctypes.data_as(C.c_void_p)


def main():
    lib = build()
    print(f"kernels built: simd = {lib.zx_simd_name().decode()}")
    rng = np.random.default_rng(0)

    # fp16 conversions: exhaustive over all 65536 halves, and RNE on random floats
    halves = np.arange(65536, dtype=np.uint16)
    want = halves.view(np.float16).astype(np.float32)
    got = np.array([lib.zx_f16_to_f32(int(h)) for h in halves], dtype=np.float32)
    nan = np.isnan(want)
    check("f16->f32 exhaustive", np.array_equal(got[~nan], want[~nan]) and np.isnan(got[nan]).all())
    xs = np.concatenate([rng.standard_normal(20000).astype(np.float32) * 10.0 ** rng.integers(-8, 6, 20000),
                         np.array([0.0, -0.0, 65504, 65520, 1e9, -1e9, 6e-8, 3e-8], dtype=np.float32)])
    got = np.array([lib.zx_f32_to_f16(float(x)) for x in xs], dtype=np.uint16)
    check("f32->f16 round-to-nearest-even", np.array_equal(got, xs.astype(np.float16).view(np.uint16)))

    # quantizers: bit-exact with the oracle (which mirrors ggml's reference quantizers)
    for t in (R.F16, R.Q8_0, R.Q4_0):
        m = (rng.standard_normal((7, 256)) * rng.uniform(0.01, 4, (7, 1))).astype(np.float32)
        m[0, :32] = 0.0  # all-zero block
        rb = lib.zx_row_bytes(t, 256)
        buf = np.zeros(7 * rb, dtype=np.uint8)
        for r in range(7):
            row = np.ascontiguousarray(m[r])
            n = lib.zx_quantize_row(ptr(row), t, C.c_void_p(buf.ctypes.data + r * rb), 256)
            assert n == rb
        check(f"quantize {R.TYPE_NAMES[t]} bit-exact", buf.tobytes() == R.quantize_rows(m, t))
        deq = np.zeros(256, dtype=np.float32)
        lib.zx_dequant_row(C.c_void_p(buf.ctypes.data + 3 * rb), t, ptr(deq), 256)
        check(f"dequant {R.TYPE_NAMES[t]}", np.array_equal(deq, R.dequantize_rows(buf.tobytes(), t, 7, 256)[3]))

    # matmul: every type, n=1 (fused) and n>1 (dequant-once), row sub-ranges, odd cols for float types
    for t in (R.F32, R.F16, R.Q8_0, R.Q4_0):
        for cols in ((256, 4096) if t in (R.Q8_0, R.Q4_0) else (256, 100, 4097)):
            rows = 37
            Wf = rng.standard_normal((rows, cols)).astype(np.float32)
            data = np.frombuffer(R.quantize_rows(Wf, t), dtype=np.uint8).copy()
            Wd = R.dequantize_rows(data.tobytes(), t, rows, cols).astype(np.float64)
            for n in (1, 5):
                X = rng.standard_normal((n, cols)).astype(np.float32)
                Y = np.full((n, rows), np.nan, dtype=np.float32)
                assert lib.zx_matmul(ptr(data), t, ptr(X), ptr(Y), cols, rows, 0, 20, n) == 0
                assert lib.zx_matmul(ptr(data), t, ptr(X), ptr(Y), cols, rows, 20, rows, n) == 0
                ref = X.astype(np.float64) @ Wd.T
                err = np.abs(Y - ref).max() / (np.abs(ref).max() + 1e-9)
                check(f"matmul {R.TYPE_NAMES[t]} cols={cols} n={n}", err < 2e-5, f"rel_err={err:.2e}")
    Y = np.zeros(4, dtype=np.float32)
    bad = np.zeros(64, dtype=np.uint8)
    check("matmul rejects cols%32 for q4_0", lib.zx_matmul(ptr(bad), R.Q4_0, ptr(Y), ptr(Y), 33, 1, 0, 1, 1) == -1)

    # rmsnorm
    x = rng.standard_normal(300).astype(np.float32)
    w = rng.standard_normal(300).astype(np.float32)
    out = np.zeros_like(x)
    lib.zx_rmsnorm(ptr(out), ptr(x), ptr(w), 300, 1e-5)
    check("rmsnorm", np.allclose(out, R.rmsnorm(x.astype(np.float64), w, 1e-5), rtol=1e-5, atol=1e-6))

    # rope
    v = rng.standard_normal(4 * 64).astype(np.float32)
    ref = R.rope(v.astype(np.float64), 4, 64, 1234, 10000.0)
    lib.zx_rope_norm(ptr(v), 4, 64, 64, 1234, 10000.0)
    check("rope (norm mode)", np.allclose(v, ref, rtol=1e-5, atol=1e-5))

    # attention: GQA-style strided cache, long context
    hd, npos, stride = 64, 300, 3 * 64
    q = rng.standard_normal(hd).astype(np.float32)
    K = rng.standard_normal((npos, stride)).astype(np.float32)
    V = rng.standard_normal((npos, stride)).astype(np.float32)
    o = np.zeros(hd, dtype=np.float32)
    off = 64 * 4  # kv-head 1
    lib.zx_attention(ptr(q), C.c_void_p(K.ctypes.data + off), C.c_void_p(V.ctypes.data + off), ptr(o),
                     npos, hd, stride, 1 / np.sqrt(hd))
    s = K[:, 64:128].astype(np.float64) @ q / np.sqrt(hd)
    p = np.exp(s - s.max())
    p /= p.sum()
    check("attention (online softmax)", np.allclose(o, p @ V[:, 64:128], rtol=1e-4, atol=1e-5))

    # softmax / swiglu / axpy
    a = (rng.standard_normal(50) * 30).astype(np.float32)
    e = np.exp(a.astype(np.float64) - a.max())
    lib.zx_softmax(ptr(a), 50)
    check("softmax", np.allclose(a, e / e.sum(), rtol=1e-5, atol=1e-7))
    g = rng.standard_normal(100).astype(np.float32)
    u = rng.standard_normal(100).astype(np.float32)
    ref = R.silu(g.astype(np.float64)) * u
    lib.zx_swiglu(ptr(g), ptr(u), 100)
    check("swiglu", np.allclose(g, ref, rtol=1e-5, atol=1e-6))
    y = np.ones(10, dtype=np.float32)
    lib.zx_axpy(ptr(y), ptr(np.arange(10, dtype=np.float32)), 0.5, 10)
    check("axpy", np.allclose(y, 1 + 0.5 * np.arange(10)))

    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
