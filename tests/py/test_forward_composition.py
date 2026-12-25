#!/usr/bin/env python3
"""Replays src/model.rs's forward pass step for step, calling the real compiled C kernels
through ctypes, on every fixture, and compares against the float64 oracle logits.

This pins the kernel *composition* (GQA cache layout and strides, RoPE on KV heads, batched
matmul semantics, MoE grouping and fixed-order combination) independently of the Rust
toolchain. The Rust tests (tests/engine.rs) then pin the Rust code itself.
"""
import ctypes as C
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).parent))
import zxref as R  # noqa: E402
from test_kernels import build, ptr  # noqa: E402


def mat(lib, tensors, name):
    ne, t, data = tensors[name]
    buf = np.frombuffer(data, dtype=np.uint8).copy()
    return buf, t, int(np.prod(ne[1:])), ne[0]


def matmul(lib, w, X, n):
    buf, t, rows, cols = w
    Y = np.zeros((n, rows), dtype=np.float32)
    assert lib.zx_matmul(ptr(buf), t, ptr(X), ptr(Y), cols, rows, 0, rows, n) == 0
    return Y


def rmsnorm(lib, X, w, eps):
    out = np.zeros_like(X)
    for t in range(X.shape[0]):
        lib.zx_rmsnorm(C.c_void_p(out.ctypes.data + t * X.shape[1] * 4), C.c_void_p(X.ctypes.data + t * X.shape[1] * 4),
                       ptr(w), X.shape[1], eps)
    return out


def forward(lib, meta, T, tokens, ctx=64):
    D = meta["llama.embedding_length"]; L = meta["llama.block_count"]
    H = meta["llama.attention.head_count"]; KV = meta["llama.attention.head_count_kv"]
    hd = D // H; kvd = KV * hd; eps = meta["llama.attention.layer_norm_rms_epsilon"]
    base = meta["llama.rope.freq_base"]; NE = meta.get("llama.expert_count", 0); K = meta.get("llama.expert_used_count", 0)
    vec = lambda n: np.frombuffer(T[n][2], dtype=np.float32).copy()
    n = len(tokens)
    emb = mat(lib, T, "token_embd.weight")
    rb = len(emb[0]) // emb[2]
    x = np.zeros((n, D), dtype=np.float32)
    for i, tok in enumerate(tokens):
        lib.zx_dequant_row(C.c_void_p(emb[0].ctypes.data + tok * rb), emb[1], C.c_void_p(x.ctypes.data + i * D * 4), D)
    kc = [np.zeros((ctx, kvd), dtype=np.float32) for _ in range(L)]
    vc = [np.zeros((ctx, kvd), dtype=np.float32) for _ in range(L)]
    for l in range(L):
        p = f"blk.{l}."
        h = rmsnorm(lib, x, vec(p + "attn_norm.weight"), eps)
        q = matmul(lib, mat(lib, T, p + "attn_q.weight"), h, n)
        k = matmul(lib, mat(lib, T, p + "attn_k.weight"), h, n)
        v = matmul(lib, mat(lib, T, p + "attn_v.weight"), h, n)
        for t in range(n):
            lib.zx_rope_norm(C.c_void_p(q.ctypes.data + t * D * 4), H, hd, hd, t, base)
            lib.zx_rope_norm(C.c_void_p(k.ctypes.data + t * kvd * 4), KV, hd, hd, t, base)
        kc[l][:n] = k
        vc[l][:n] = v
        att = np.zeros((n, D), dtype=np.float32)
        for t in range(n):
            for hh in range(H):
                g = hh // (H // KV)
                lib.zx_attention(C.c_void_p(q.ctypes.data + (t * D + hh * hd) * 4),
                                 C.c_void_p(kc[l].ctypes.data + g * hd * 4), C.c_void_p(vc[l].ctypes.data + g * hd * 4),
                                 C.c_void_p(att.ctypes.data + (t * D + hh * hd) * 4), t + 1, hd, kvd, 1 / np.sqrt(hd))
        x = x + matmul(lib, mat(lib, T, p + "attn_output.weight"), att, n)
        h = rmsnorm(lib, x, vec(p + "ffn_norm.weight"), eps)
        if NE:
            lg = matmul(lib, mat(lib, T, p + "ffn_gate_inp.weight"), h, n)
            sel = []
            for t in range(n):
                pr = lg[t].copy()
                lib.zx_softmax(ptr(pr), NE)
                top = sorted(range(NE), key=lambda e: (-pr[e], e))[:K]
                s = sum(pr[e] for e in top)
                sel.append([(e, np.float32(pr[e] / s)) for e in top])
            res = np.zeros((n, K, D), dtype=np.float32)
            for e in range(NE):
                members = [(t, r) for t in range(n) for r, (ee, _) in enumerate(sel[t]) if ee == e]
                if not members:
                    continue
                xs = np.stack([h[t] for t, _ in members]).astype(np.float32)
                m = len(members)
                def sub(kind, rows, cols):
                    buf, t, _, _ = mat(lib, T, p + f"ffn_{kind}_exps.weight")
                    per = len(buf) // NE  # bytes of one expert's matrix
                    return np.ascontiguousarray(buf[e * per:(e + 1) * per]), t, rows, cols

                ff = T[p + "ffn_gate_exps.weight"][0][1]
                g = matmul(lib, sub("gate", ff, D), xs, m)
                u = matmul(lib, sub("up", ff, D), xs, m)
                lib.zx_swiglu(ptr(g), ptr(u), g.size)
                y = matmul(lib, sub("down", D, ff), g, m)
                for i, (t, r) in enumerate(members):
                    res[t, r] = y[i]
            out = np.zeros((n, D), dtype=np.float32)
            for t in range(n):
                for r, (_, w) in enumerate(sel[t]):
                    lib.zx_axpy(C.c_void_p(out.ctypes.data + t * D * 4), ptr(np.ascontiguousarray(res[t, r])), float(w), D)
            x = x + out
        else:
            g = matmul(lib, mat(lib, T, p + "ffn_gate.weight"), h, n)
            u = matmul(lib, mat(lib, T, p + "ffn_up.weight"), h, n)
            lib.zx_swiglu(ptr(g), ptr(u), g.size)
            x = x + matmul(lib, mat(lib, T, p + "ffn_down.weight"), g, n)
    hn = rmsnorm(lib, x.astype(np.float32), vec("output_norm.weight"), eps)
    return matmul(lib, mat(lib, T, "output.weight"), hn, n)


def main():
    lib = build()
    fx = ROOT / "tests/fixtures"
    lines = (fx / "manifest.txt").read_text().splitlines()
    seq = [int(v) for v in lines[0].split()[1:]]
    fails = 0
    for line in lines:
        if not line.startswith("model "):
            continue
        _, f, logits, npos, nv, _moe = line.split()
        meta, T = R.read_gguf(fx / f)
        got = forward(lib, meta, T, seq)
        want = np.fromfile(fx / logits, dtype=np.float32).reshape(int(npos), int(nv))
        err = np.abs(got - want).max()
        ok = err < 2e-3
        fails += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {f:24s} max|logit - oracle| = {err:.2e}")
    print("ALL PASSED" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
