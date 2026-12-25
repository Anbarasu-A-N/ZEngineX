#!/usr/bin/env python3
"""GPU backend checks that run on any machine:
  1. the OpenCL kernels (csrc/zx_gpu_kernels.cl), compiled as C, vs the NumPy oracle;
  2. the runtime loader (csrc/zx_gpu.c): finds OpenCL or reports why not, never crashes,
     and refuses to open a device that does not exist.
On a machine with a GPU driver, tests/engine.rs also runs the real kernels end to end."""
import ctypes as C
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


def so(sources, extra=()):
    out = Path(tempfile.mkdtemp()) / "lib.so"
    cmd = ["cc", "-O2", "-ffp-contract=off", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror",
           *[str(ROOT / s) for s in sources], "-o", str(out), "-lm", *extra]
    subprocess.run(cmd, check=True)
    return C.CDLL(str(out))


def ptr(a):
    return a.ctypes.data_as(C.c_void_p)


def main():
    emu = so(["tests/gpu_emu/emu.c", "csrc/zx_kernels.c"])
    emu.emu_matmul.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int]
    emu.emu_swiglu.argtypes = [C.c_void_p, C.c_void_p, C.c_int]
    rng = np.random.default_rng(3)
    print("GPU kernels (emulated as C):")
    for t in (R.F32, R.F16, R.Q8_0, R.Q4_0):
        for cols in ((64, 2048) if t in (R.Q8_0, R.Q4_0) else (64, 100, 2049)):
            rows = 45
            Wf = rng.standard_normal((rows, cols)).astype(np.float32)
            data = np.frombuffer(R.quantize_rows(Wf, t), dtype=np.uint8).copy()
            Wd = R.dequantize_rows(data.tobytes(), t, rows, cols).astype(np.float64)
            for n in (1, 3):
                X = rng.standard_normal((n, cols)).astype(np.float32)
                Y = np.full((n, rows), np.nan, dtype=np.float32)
                assert emu.emu_matmul(ptr(data), t, ptr(X), ptr(Y), rows, cols, n) == 0
                ref = X.astype(np.float64) @ Wd.T
                err = np.abs(Y - ref).max() / np.abs(ref).max()
                check(f"matmul {R.TYPE_NAMES[t]} cols={cols} n={n}", err < 2e-6, f"rel_err={err:.1e}")
    g = rng.standard_normal(500).astype(np.float32)
    u = rng.standard_normal(500).astype(np.float32)
    ref = R.silu(g.astype(np.float64)) * u
    emu.emu_swiglu(ptr(g), ptr(u), 500)
    check("swiglu", np.allclose(g, ref, rtol=1e-5, atol=1e-6))

    print("GPU runtime loader:")
    lib = so(["csrc/zx_gpu.c", "csrc/zx_kernels.c"], ["-ldl"])
    lib.zx_gpu_runtime.argtypes = [C.c_char_p, C.c_size_t]
    lib.zx_gpu_open.restype = C.c_void_p
    lib.zx_gpu_open.argtypes = [C.c_int, C.c_char_p, C.c_char_p, C.c_size_t]
    msg = C.create_string_buffer(256)
    loaded = lib.zx_gpu_runtime(msg, 256)
    count = lib.zx_gpu_count()
    check("runtime probe returns a status", len(msg.value) > 0, f"-> loaded={loaded}, devices={count}: {msg.value.decode()}")
    err = C.create_string_buffer(256)
    h = lib.zx_gpu_open(count + 5, b"", err, 256)
    check("opening a missing device fails cleanly", h is None and len(err.value) > 0, f"-> {err.value.decode()}")
    if count:
        src = (ROOT / "csrc/zx_gpu_kernels.cl").read_bytes()
        h = lib.zx_gpu_open(0, src, err, 256)
        check("device 0 builds the kernels", h is not None, err.value.decode())
    print("ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
