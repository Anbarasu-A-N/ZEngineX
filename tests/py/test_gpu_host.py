#!/usr/bin/env python3
"""The GPU backend's host code (csrc/zx_gpu.c) end to end, through a mock OpenCL driver
(tests/gpu_emu/mock_opencl.c) that runs the real kernel source and bounds-checks every launch.

Scenarios run in separate processes because the OpenCL probe happens once per process:
  basic   two devices; every weight type; multi-matmul; async FFN; a full forward pass on every
          fixture with all matmuls on the GPU, vs the oracle; no device memory leaked
  vram    a device with 1 MiB: oversized uploads and launches fail cleanly
  fail    the device fails after two launches: errors are reported, nothing crashes
  threads concurrent host threads on two devices
  none    a driver with no devices
  badlib  ZX_OPENCL_LIB pointing at a missing library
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
sys.path.insert(0, str(Path(__file__).parent))
import zxref as R  # noqa: E402
from test_kernels import bind  # noqa: E402

P, I64 = C.c_void_p, C.c_int64
FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        FAILS.append(name)


def build():
    d = Path(tempfile.mkdtemp())
    flags = ["-O2", "-ffp-contract=off", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror"]
    subprocess.run(["cc", *flags, str(ROOT / "tests/gpu_emu/mock_opencl.c"), str(ROOT / "csrc/zx_kernels.c"),
                    "-lm", "-lpthread", "-o", str(d / "libmockcl.so")], check=True)
    subprocess.run(["cc", *flags, f"-I{ROOT / 'csrc'}", str(ROOT / "csrc/zx_gpu.c"), str(ROOT / "csrc/zx_kernels.c"),
                    "-lm", "-ldl", "-o", str(d / "libzx.so")], check=True)
    return d


def load(d):
    lib = bind(C.CDLL(str(d / "libzx.so")))
    lib.zx_gpu_runtime.argtypes = [C.c_char_p, C.c_size_t]
    lib.zx_gpu_info.argtypes = [C.c_int, C.c_char_p, C.c_size_t, C.POINTER(C.c_uint64), C.POINTER(C.c_uint64),
                                C.POINTER(C.c_int), C.POINTER(C.c_int)]
    lib.zx_gpu_open.restype = P
    lib.zx_gpu_open.argtypes = [C.c_int, C.c_char_p, C.c_char_p, C.c_size_t]
    lib.zx_gpu_close.argtypes = [P]
    lib.zx_gpu_upload.restype = P
    lib.zx_gpu_upload.argtypes = [P, P, C.c_size_t]
    lib.zx_gpu_free.argtypes = [P, P]
    lib.zx_gpu_matmul_multi.argtypes = [P, P, I64, I64, C.c_int, P, P, P, P]
    lib.zx_gpu_ffn_submit.restype = P
    lib.zx_gpu_ffn_submit.argtypes = [P, P, P, P, C.c_int, C.c_int, C.c_int, P, P, I64, I64, I64]
    lib.zx_gpu_job_wait.argtypes = [P]
    return lib


def ptr(a):
    return a.ctypes.data_as(P)


def open_dev(lib, idx):
    err = C.create_string_buffer(512)
    h = lib.zx_gpu_open(idx, (ROOT / "csrc/zx_gpu_kernels.cl").read_bytes(), err, 512)
    return h, err.value.decode()


def gpu_matmul(lib, dev, mats, X, n, cols):
    """mats: list of (uint8 array, type, rows). Returns (rc, list of outputs)."""
    bufs = [lib.zx_gpu_upload(dev, ptr(m), m.nbytes) for m, _, _ in mats]
    if not all(bufs):
        return -100, None
    outs = [np.full((n, r), np.nan, dtype=np.float32) for _, _, r in mats]
    w = (P * len(mats))(*bufs)
    types = (C.c_int * len(mats))(*[t for _, t, _ in mats])
    rows = (C.c_int64 * len(mats))(*[r for _, _, r in mats])
    ys = (P * len(mats))(*[o.ctypes.data for o in outs])
    rc = lib.zx_gpu_matmul_multi(dev, ptr(X), n, cols, len(mats), w, types, rows, ys)
    for b in bufs:
        lib.zx_gpu_free(dev, b)
    return rc, outs


def quantized(rng, t, rows, cols):
    Wf = rng.standard_normal((rows, cols)).astype(np.float32)
    data = np.frombuffer(R.quantize_rows(Wf, t), dtype=np.uint8).copy()
    return data, R.dequantize_rows(data.tobytes(), t, rows, cols).astype(np.float64)


def scenario_basic(lib, mock):
    msg = C.create_string_buffer(256)
    check("runtime loads the configured driver", lib.zx_gpu_runtime(msg, 256) == 1, msg.value.decode())
    check("two devices", lib.zx_gpu_count() == 2)
    name = C.create_string_buffer(64)
    gm, ma, um, cu = C.c_uint64(), C.c_uint64(), C.c_int(), C.c_int()
    lib.zx_gpu_info(1, name, 64, C.byref(gm), C.byref(ma), C.byref(um), C.byref(cu))
    check("device info", name.value == b"ZX Mock GPU 1" and gm.value == 1 << 30 and um.value == 0 and cu.value == 8)
    rng = np.random.default_rng(5)
    for idx in (0, 1):
        dev, err = open_dev(lib, idx)
        check(f"device {idx} opens and builds the kernels", bool(dev), err)
        for t in (R.F32, R.F16, R.Q8_0, R.Q4_0):
            cols = 96 if t in (R.Q8_0, R.Q4_0) else 70
            mats = [quantized(rng, t, r, cols) for r in (33, 7, 64)]
            for n in (1, 4):
                X = rng.standard_normal((n, cols)).astype(np.float32)
                rc, outs = gpu_matmul(lib, dev, [(m, t, Wd.shape[0]) for m, Wd in mats], X, n, cols)
                err = max(np.abs(o - X.astype(np.float64) @ Wd.T).max() / np.abs(X @ Wd.T).max()
                          for o, (_, Wd) in zip(outs, mats)) if rc == 0 else float("inf")
                check(f"dev{idx} matmul_multi {R.TYPE_NAMES[t]} x3 n={n}", rc == 0 and err < 1e-5, f"rc={rc} rel_err={err:.1e}")
        # async FFN: y = down(silu(gate x) * up x)
        d, ff, n = 64, 96, 3
        (g, Wg), (u, Wu), (dn, Wd) = quantized(rng, R.Q8_0, ff, d), quantized(rng, R.Q4_0, ff, d), quantized(rng, R.F16, d, ff)
        bg, bu, bd = (lib.zx_gpu_upload(dev, ptr(a), a.nbytes) for a in (g, u, dn))
        X = rng.standard_normal((n, d)).astype(np.float32)
        Y = np.zeros((n, d), dtype=np.float32)
        job = lib.zx_gpu_ffn_submit(dev, bg, bu, bd, R.Q8_0, R.Q4_0, R.F16, ptr(X), ptr(Y), n, d, ff)
        rc = lib.zx_gpu_job_wait(job) if job else -100
        x64 = X.astype(np.float64)
        ref = (R.silu(x64 @ Wg.T) * (x64 @ Wu.T)) @ Wd.T
        err = np.abs(Y - ref).max() / np.abs(ref).max()
        check(f"dev{idx} async SwiGLU FFN (mixed types)", rc == 0 and err < 1e-5, f"rc={rc} rel_err={err:.1e}")
        for b in (bg, bu, bd):
            lib.zx_gpu_free(dev, b)
        lib.zx_gpu_close(dev)
        mock.zx_mock_used.restype = C.c_size_t
        check(f"dev{idx} has no memory left allocated after close", mock.zx_mock_used(idx) == 0, f"{mock.zx_mock_used(idx)} bytes")

    # full forward passes with every matmul on the GPU, vs the oracle
    import test_forward_composition as tfc
    dev, _ = open_dev(lib, 0)

    def matmul_on_gpu(_lib, w, X, n):
        buf, t, rows, cols = w
        rc, outs = gpu_matmul(lib, dev, [(np.ascontiguousarray(buf), t, rows)], np.ascontiguousarray(X, dtype=np.float32), n, cols)
        assert rc == 0, rc
        return outs[0]

    tfc.matmul = matmul_on_gpu
    fx = ROOT / "tests/fixtures"
    lines = (fx / "manifest.txt").read_text().splitlines()
    seq = [int(v) for v in lines[0].split()[1:]]
    for line in (l for l in lines if l.startswith("model ")):
        _, f, logits, npos, nv, _ = line.split()
        meta, T = R.read_gguf(fx / f)
        got = tfc.forward(lib, meta, T, seq)
        want = np.fromfile(fx / logits, dtype=np.float32).reshape(int(npos), int(nv))
        err = np.abs(got - want).max()
        check(f"forward on GPU {f}", err < 1e-4, f"max|logit - oracle| = {err:.1e}")
    lib.zx_gpu_close(dev)


def scenario_vram(lib, mock):
    dev, err = open_dev(lib, 0)
    check("device opens", bool(dev), err)
    big = np.zeros(2 << 20, dtype=np.uint8)
    check("upload larger than VRAM fails cleanly", lib.zx_gpu_upload(dev, ptr(big), big.nbytes) is None)
    w = np.frombuffer(R.quantize_rows(np.ones((256, 512), np.float32), R.F32), dtype=np.uint8).copy()  # 512 KiB
    b = lib.zx_gpu_upload(dev, ptr(w), w.nbytes)
    check("upload that fits succeeds", b is not None)
    X = np.ones((64, 512), dtype=np.float32)  # scratch for 64 tokens exceeds what is left
    Y = np.zeros((64, 256), dtype=np.float32)
    rc = lib.zx_gpu_matmul_multi(dev, ptr(X), 64, 512, 1, (P * 1)(b), (C.c_int * 1)(R.F32), (C.c_int64 * 1)(256), (P * 1)(Y.ctypes.data))
    check("launch without memory for scratch fails cleanly", rc != 0, f"rc={rc}")
    rc = lib.zx_gpu_matmul_multi(dev, ptr(X), 1, 512, 1, (P * 1)(b), (C.c_int * 1)(R.F32), (C.c_int64 * 1)(256), (P * 1)(Y.ctypes.data))
    check("device still works for a launch that fits", rc == 0 and np.allclose(Y[0], 512.0), f"rc={rc}")
    rc = lib.zx_gpu_matmul_multi(dev, ptr(X), 1, 512, 0, None, None, None, None)
    check("bad argument count rejected", rc != 0)
    lib.zx_gpu_free(dev, b)
    lib.zx_gpu_close(dev)


def scenario_fail(lib, mock):
    dev, _ = open_dev(lib, 0)
    rng = np.random.default_rng(1)
    m, _ = quantized(rng, R.Q8_0, 16, 64)
    X = rng.standard_normal((1, 64)).astype(np.float32)
    rc1, _ = gpu_matmul(lib, dev, [(m, R.Q8_0, 16)], X, 1, 64)
    rc2, _ = gpu_matmul(lib, dev, [(m, R.Q8_0, 16)], X, 1, 64)
    check("works before the failure", rc1 == 0)
    check("a failed launch is reported, not ignored", rc2 != 0, f"rc={rc2}")
    b = lib.zx_gpu_upload(dev, ptr(m), m.nbytes)
    Y = np.zeros(64, dtype=np.float32)
    f, _ = quantized(rng, R.Q8_0, 64, 64)
    bd = lib.zx_gpu_upload(dev, ptr(f), f.nbytes)
    job = lib.zx_gpu_ffn_submit(dev, b, b, bd, R.Q8_0, R.Q8_0, R.Q8_0, ptr(X), ptr(Y), 1, 64, 16)
    check("a failed FFN submit returns no job", job is None)
    lib.zx_gpu_close(dev)


def scenario_threads(lib, mock):
    """Several host threads, each with its own handle, on two devices at once (as parallel Rust
    tests or multiple models do): results stay exact and memory is fully returned."""
    import threading
    rng = np.random.default_rng(9)
    m, Wd = quantized(rng, R.Q4_0, 40, 128)
    results = []

    def worker(i):
        dev, _ = open_dev(lib, i % 2)
        worst = 0.0
        for _ in range(15):
            X = np.random.default_rng(i).standard_normal((2, 128)).astype(np.float32)
            rc, outs = gpu_matmul(lib, dev, [(m, R.Q4_0, 40)], X, 2, 128)
            ref = X.astype(np.float64) @ Wd.T
            worst = max(worst, np.inf if rc else np.abs(outs[0] - ref).max() / np.abs(ref).max())
        lib.zx_gpu_close(dev)
        results.append(worst)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    check("4 threads x 15 launches on 2 devices are exact", len(results) == 4 and max(results) < 1e-5, f"worst={max(results):.1e}")
    mock.zx_mock_used.restype = C.c_size_t
    check("all device memory returned", mock.zx_mock_used(0) == 0 and mock.zx_mock_used(1) == 0)


def scenario_none(lib, mock):
    check("no devices", lib.zx_gpu_count() == 0)
    dev, err = open_dev(lib, 0)
    check("open fails with a reason", dev is None and "no GPU device" in err, err)


def scenario_badlib(lib, mock):
    msg = C.create_string_buffer(256)
    ok = lib.zx_gpu_runtime(msg, 256)
    check("missing ZX_OPENCL_LIB is reported", ok == 0 and "could not be loaded" in msg.value.decode(), msg.value.decode())
    check("and no devices are offered", lib.zx_gpu_count() == 0)


SCENARIOS = {
    "basic": {"ZX_MOCK_DEVICES": "2"},
    "vram": {"ZX_MOCK_VRAM": str(1 << 20)},
    "fail": {"ZX_MOCK_FAIL_AFTER": "2"},
    "threads": {"ZX_MOCK_DEVICES": "2"},
    "none": {"ZX_MOCK_DEVICES": "0"},
    "badlib": {},
}


def main():
    if len(sys.argv) == 3:  # child: run one scenario
        name, d = sys.argv[1], Path(sys.argv[2])
        mock = C.CDLL(str(d / "libmockcl.so"))
        globals()[f"scenario_{name}"](load(d), mock)
        return 1 if FAILS else 0
    d = build()
    failed = []
    for name, env in SCENARIOS.items():
        print(f"{name}:", flush=True)
        e = {**os.environ, **env, "ZX_OPENCL_LIB": str(d / "libmockcl.so")}
        if name == "badlib":
            e["ZX_OPENCL_LIB"] = str(d / "missing.so")
        if subprocess.run([sys.executable, __file__, name, str(d)], env=e).returncode:
            failed.append(name)
    print("ALL PASSED" if not failed else f"FAILED scenarios: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
