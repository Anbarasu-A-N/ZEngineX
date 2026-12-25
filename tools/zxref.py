#!/usr/bin/env python3
"""ZEngineX reference oracle (NumPy only).

Defines the exact semantics the Rust/C engine must reproduce:
  * GGUF v3 reading/writing (subset used by the engine)
  * ggml-compatible Q8_0 / Q4_0 / F16 quantizers (bit-exact with csrc/zx_kernels.c)
  * a float64 reference forward pass for the GGUF "llama" architecture, dense and MoE
    (Mixtral-style: softmax router, top-k, renormalized weights, SwiGLU experts)
  * the SentencePiece-style (SPM) tokenizer used by llama-family GGUF files

`python3 tools/zxref.py fixtures tests/fixtures` regenerates the committed test fixtures;
`python3 tools/zxref.py verify tests/fixtures` recomputes their reference logits from the files.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------- types
F32, F16, Q4_0, Q8_0 = 0, 1, 2, 8
QK = 32
TYPE_NAMES = {F32: "f32", F16: "f16", Q4_0: "q4_0", Q8_0: "q8_0"}

# GGUF metadata value types
GU8, GI8, GU16, GI16, GU32, GI32, GF32, GBOOL, GSTR, GARR, GU64, GI64, GF64 = range(13)
ALIGN = 32


def row_bytes(t: int, cols: int) -> int:
    return {F32: cols * 4, F16: cols * 2, Q4_0: cols // QK * 18, Q8_0: cols // QK * 34}[t]


# ------------------------------------------------------------ quantizers
def _roundf(v: np.ndarray) -> np.ndarray:
    """C roundf: half away from zero, float32 in."""
    return np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))


def quantize_rows(m: np.ndarray, t: int) -> bytes:
    m = np.ascontiguousarray(m, dtype=np.float32)
    rows, cols = m.shape
    if t == F32:
        return m.tobytes()
    if t == F16:
        return m.astype(np.float16).tobytes()
    assert cols % QK == 0, "block types need cols % 32 == 0"
    blocks = m.reshape(rows, cols // QK, QK)
    out = bytearray()
    if t == Q8_0:
        amax = np.abs(blocks).max(axis=2)
        d = (amax / np.float32(127.0)).astype(np.float32)
        with np.errstate(divide="ignore"):
            idv = np.where(d != 0, np.float32(1.0) / d, np.float32(0.0)).astype(np.float32)
        q = _roundf(blocks * idv[..., None]).astype(np.int8)
        dh = d.astype(np.float16)
        for r in range(rows):
            for b in range(cols // QK):
                out += dh[r, b].tobytes() + q[r, b].tobytes()
        return bytes(out)
    if t == Q4_0:
        idx = np.abs(blocks).argmax(axis=2)  # first index of max |x|, same as the C loop
        mx = np.take_along_axis(blocks, idx[..., None], axis=2)[..., 0]
        d = (mx / np.float32(-8.0)).astype(np.float32)
        with np.errstate(divide="ignore"):
            idv = np.where(d != 0, np.float32(1.0) / d, np.float32(0.0)).astype(np.float32)
        v = blocks * idv[..., None] + np.float32(8.5)
        qi = np.minimum(np.trunc(v).astype(np.int64), 15)
        dh = d.astype(np.float16)
        for r in range(rows):
            for b in range(cols // QK):
                lo, hi = qi[r, b, :16], qi[r, b, 16:]
                out += dh[r, b].tobytes() + (lo | (hi << 4)).astype(np.uint8).tobytes()
        return bytes(out)
    raise ValueError(t)


def dequantize_rows(data: bytes, t: int, rows: int, cols: int) -> np.ndarray:
    if t == F32:
        return np.frombuffer(data, dtype=np.float32, count=rows * cols).reshape(rows, cols).copy()
    if t == F16:
        return np.frombuffer(data, dtype=np.float16, count=rows * cols).reshape(rows, cols).astype(np.float32)
    nb = cols // QK
    bs = 34 if t == Q8_0 else 18
    raw = np.frombuffer(data, dtype=np.uint8, count=rows * nb * bs).reshape(rows, nb, bs)
    d = raw[:, :, :2].copy().view(np.float16)[..., 0].astype(np.float32)
    if t == Q8_0:
        q = raw[:, :, 2:].view(np.int8).astype(np.float32)
    else:
        b = raw[:, :, 2:]
        q = np.concatenate([(b & 0x0F).astype(np.int32) - 8, (b >> 4).astype(np.int32) - 8], axis=2).astype(np.float32)
    return (q * d[..., None]).reshape(rows, cols)


# ------------------------------------------------------------------ GGUF
def _wstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _wval(v) -> bytes:
    if isinstance(v, bool):
        return struct.pack("<I?", GBOOL, v)
    if isinstance(v, int):
        return struct.pack("<Ii", GI32, v) if -2**31 <= v < 2**31 else struct.pack("<Iq", GI64, v)
    if isinstance(v, float):
        return struct.pack("<If", GF32, v)
    if isinstance(v, str):
        return struct.pack("<I", GSTR) + _wstr(v)
    if isinstance(v, tuple) and v[0] == "u32":
        return struct.pack("<II", GU32, v[1])
    if isinstance(v, list):
        if all(isinstance(x, str) for x in v):
            return struct.pack("<IIQ", GARR, GSTR, len(v)) + b"".join(_wstr(x) for x in v)
        if all(isinstance(x, float) for x in v):
            return struct.pack("<IIQ", GARR, GF32, len(v)) + struct.pack(f"<{len(v)}f", *v)
        return struct.pack("<IIQ", GARR, GI32, len(v)) + struct.pack(f"<{len(v)}i", *v)
    raise TypeError(type(v))


def write_gguf(path: Path, meta: dict, tensors: list[tuple[str, list[int], int, bytes]]) -> None:
    """tensors: (name, ne (innermost first), ggml type, raw bytes)."""
    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)))
    for k, v in meta.items():
        head += _wstr(k) + _wval(v)
    off = 0
    offsets = []
    for name, ne, t, data in tensors:
        offsets.append(off)
        head += _wstr(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne)
        head += struct.pack("<IQ", t, off)
        off += (len(data) + ALIGN - 1) // ALIGN * ALIGN
    pad = (-len(head)) % ALIGN
    body = bytearray()
    for (_, _, _, data), o in zip(tensors, offsets):
        body += b"\0" * (o - len(body)) + data
    path.write_bytes(bytes(head) + b"\0" * pad + bytes(body))


def read_gguf(path: Path):
    b = path.read_bytes()
    pos = 0

    def rd(fmt):
        nonlocal pos
        v = struct.unpack_from(fmt, b, pos)
        pos += struct.calcsize(fmt)
        return v

    def rstr():
        (n,) = rd("<Q")
        nonlocal pos
        s = b[pos:pos + n].decode("utf-8")
        pos += n
        return s

    scal = {GU8: "<B", GI8: "<b", GU16: "<H", GI16: "<h", GU32: "<I", GI32: "<i", GF32: "<f",
            GBOOL: "<?", GU64: "<Q", GI64: "<q", GF64: "<d"}

    def rval(t):
        if t in scal:
            return rd(scal[t])[0]
        if t == GSTR:
            return rstr()
        et, n = rd("<IQ")
        return [rval(et) for _ in range(n)]

    assert b[:4] == b"GGUF"
    pos = 4
    ver, nt, nk = rd("<IQQ")
    meta = {}
    for _ in range(nk):
        k = rstr()
        (t,) = rd("<I")
        meta[k] = rval(t)
    infos = []
    for _ in range(nt):
        name = rstr()
        (nd,) = rd("<I")
        ne = list(rd(f"<{nd}Q"))
        t, off = rd("<IQ")
        infos.append((name, ne, t, off))
    align = int(meta.get("general.alignment", ALIGN))
    data0 = (pos + align - 1) // align * align
    tensors = {}
    for name, ne, t, off in infos:
        cols = ne[0]
        rows = int(np.prod(ne[1:])) if len(ne) > 1 else 1
        n = rows * row_bytes(t, cols)
        tensors[name] = (ne, t, b[data0 + off:data0 + off + n])
    return meta, tensors


# ------------------------------------------------------------- tokenizer
SPACE = "\u2581"


def spm_encode(text: str, vocab: dict[str, int], scores: list[float], byte_ids: dict[int, int]) -> list[int]:
    text = SPACE + text.replace(" ", SPACE)
    syms = list(text)
    while True:
        best, best_i = None, -1
        for i in range(len(syms) - 1):
            cand = syms[i] + syms[i + 1]
            tid = vocab.get(cand)
            if tid is not None and (best is None or scores[tid] > best):
                best, best_i = scores[tid], i
        if best_i < 0:
            break
        syms[best_i:best_i + 2] = [syms[best_i] + syms[best_i + 1]]
    out = []
    for s in syms:
        if s in vocab:
            out.append(vocab[s])
        else:
            out.extend(byte_ids[c] for c in s.encode("utf-8"))
    return out


def tiny_vocab():
    tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)]
    types = [2, 3, 3] + [6] * 256
    pieces = [SPACE, "h", "e", "l", "o", "w", "r", "d", "t", "a", "n", "i", "s",
              "he", "ll", "llo", SPACE + "t", SPACE + "the", "th", SPACE + "w", "or", "ld",
              SPACE + "h", SPACE + "hello", SPACE + "world", "in", SPACE + "a", "an", "and",
              SPACE + "and", "é", "ré"]
    scores = [0.0] * len(tokens)
    for i, p in enumerate(pieces):
        tokens.append(p)
        types.append(1)
        scores.append(float(-len(pieces) + i) if len(p) > 1 else -100.0 - i)
    return tokens, scores, types


# ------------------------------------------------------- reference model
def rmsnorm(x, w, eps):
    return x / np.sqrt(np.mean(x * x) + eps) * w


def rope(v, n_heads, hd, pos, base):
    v = v.reshape(n_heads, hd).copy()
    for i in range(0, hd, 2):
        th = pos * base ** (-i / hd)
        c, s = np.cos(th), np.sin(th)
        x0, x1 = v[:, i].copy(), v[:, i + 1].copy()
        v[:, i] = x0 * c - x1 * s
        v[:, i + 1] = x0 * s + x1 * c
    return v.reshape(-1)


def silu(x):
    return x / (1.0 + np.exp(-x))


def reference_logits(cfg: dict, W: dict, tokens: list[int]) -> np.ndarray:
    """float64 forward over all positions; W holds dequantized float matrices."""
    D, H, KV, L = cfg["dim"], cfg["heads"], cfg["kv_heads"], cfg["layers"]
    hd = D // H
    eps, base = cfg["eps"], cfg["rope_base"]
    kc = [[] for _ in range(L)]
    vc = [[] for _ in range(L)]
    out = []
    for pos, tok in enumerate(tokens):
        x = W["token_embd"][tok].astype(np.float64)
        for l in range(L):
            p = f"blk.{l}."
            h = rmsnorm(x, W[p + "attn_norm"], eps)
            q = rope(W[p + "attn_q"] @ h, H, hd, pos, base)
            k = rope(W[p + "attn_k"] @ h, KV, hd, pos, base)
            v = W[p + "attn_v"] @ h
            kc[l].append(k.reshape(KV, hd))
            vc[l].append(v.reshape(KV, hd))
            K, V = np.stack(kc[l]), np.stack(vc[l])  # [pos+1, KV, hd]
            att = np.zeros(D)
            for hh in range(H):
                g = hh // (H // KV)
                sc = K[:, g, :] @ q[hh * hd:(hh + 1) * hd] / np.sqrt(hd)
                sc = np.exp(sc - sc.max())
                sc /= sc.sum()
                att[hh * hd:(hh + 1) * hd] = sc @ V[:, g, :]
            x = x + W[p + "attn_output"] @ att
            h = rmsnorm(x, W[p + "ffn_norm"], eps)
            if cfg.get("experts", 0):
                r = W[p + "ffn_gate_inp"] @ h
                pr = np.exp(r - r.max())
                pr /= pr.sum()
                top = np.argsort(-pr, kind="stable")[:cfg["experts_used"]]
                wts = pr[top] / pr[top].sum()
                y = np.zeros(D)
                for e, we in zip(top, wts):
                    g = W[p + "ffn_gate_exps"][e] @ h
                    u = W[p + "ffn_up_exps"][e] @ h
                    y += we * (W[p + "ffn_down_exps"][e] @ (silu(g) * u))
                x = x + y
            else:
                g = W[p + "ffn_gate"] @ h
                u = W[p + "ffn_up"] @ h
                x = x + W[p + "ffn_down"] @ (silu(g) * u)
        out.append(W["output"] @ rmsnorm(x, W["output_norm"], eps))
    return np.stack(out)


# --------------------------------------------------------------- fixtures
def make_model(path: Path, cfg: dict, wtype: int, seed: int):
    rng = np.random.default_rng(seed)
    tokens, scores, types = tiny_vocab()
    nv = len(tokens)
    D, H, KV, L, FF = cfg["dim"], cfg["heads"], cfg["kv_heads"], cfg["layers"], cfg["ff"]
    hd = D // H
    NE = cfg.get("experts", 0)

    def mat(r, c, scale=None):
        return (rng.standard_normal((r, c)) * (scale or 1.0 / np.sqrt(c))).astype(np.float32)

    raw = {"token_embd": mat(nv, D, 1.0), "output_norm": (1 + 0.1 * rng.standard_normal(D)).astype(np.float32),
           "output": mat(nv, D)}
    for l in range(L):
        p = f"blk.{l}."
        raw[p + "attn_norm"] = (1 + 0.1 * rng.standard_normal(D)).astype(np.float32)
        raw[p + "ffn_norm"] = (1 + 0.1 * rng.standard_normal(D)).astype(np.float32)
        raw[p + "attn_q"] = mat(D, D)
        raw[p + "attn_k"] = mat(KV * hd, D)
        raw[p + "attn_v"] = mat(KV * hd, D)
        raw[p + "attn_output"] = mat(D, D)
        if NE:
            raw[p + "ffn_gate_inp"] = mat(NE, D, 1.0)
            raw[p + "ffn_gate_exps"] = np.stack([mat(FF, D) for _ in range(NE)])
            raw[p + "ffn_up_exps"] = np.stack([mat(FF, D) for _ in range(NE)])
            raw[p + "ffn_down_exps"] = np.stack([mat(D, FF) for _ in range(NE)])
        else:
            raw[p + "ffn_gate"] = mat(FF, D)
            raw[p + "ffn_up"] = mat(FF, D)
            raw[p + "ffn_down"] = mat(D, FF)

    keep_f32 = lambda n: n.endswith("_norm") or n.endswith("ffn_gate_inp")
    tensors, W = [], {}
    for name, a in raw.items():
        t = F32 if keep_f32(name) else wtype
        if a.ndim == 1:
            tensors.append((name + ".weight", [a.shape[0]], F32, a.tobytes()))
            W[name] = a.astype(np.float64)
        elif a.ndim == 2:
            data = quantize_rows(a, t)
            tensors.append((name + ".weight", [a.shape[1], a.shape[0]], t, data))
            W[name] = dequantize_rows(data, t, *a.shape).astype(np.float64)
        else:
            ne_, r, c = a.shape
            data = quantize_rows(a.reshape(ne_ * r, c), t)
            tensors.append((name + ".weight", [c, r, ne_], t, data))
            W[name] = dequantize_rows(data, t, ne_ * r, c).reshape(ne_, r, c).astype(np.float64)

    meta = {"general.architecture": "llama", "general.name": path.stem,
            "general.alignment": ("u32", ALIGN),
            "llama.context_length": ("u32", cfg["ctx"]), "llama.embedding_length": ("u32", D),
            "llama.block_count": ("u32", L), "llama.feed_forward_length": ("u32", FF),
            "llama.attention.head_count": ("u32", H), "llama.attention.head_count_kv": ("u32", KV),
            "llama.rope.freq_base": cfg["rope_base"], "llama.rope.dimension_count": ("u32", hd),
            "llama.attention.layer_norm_rms_epsilon": cfg["eps"],
            "tokenizer.ggml.model": "llama", "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.scores": scores, "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.bos_token_id": ("u32", 1), "tokenizer.ggml.eos_token_id": ("u32", 2)}
    if NE:
        meta["llama.expert_count"] = ("u32", NE)
        meta["llama.expert_used_count"] = ("u32", cfg["experts_used"])
    write_gguf(path, meta, tensors)
    return W


def make_fixtures(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    seq = [1, 280, 17, 288, 42, 255, 3, 271, 99, 290, 5, 260]
    dense = dict(dim=64, heads=4, kv_heads=2, layers=2, ff=96, ctx=64, eps=1e-5, rope_base=10000.0)
    moe = dict(dense, ff=64, experts=4, experts_used=2)
    manifest = {"sequence": seq, "models": []}
    for cfg_name, cfg in (("dense", dense), ("moe", moe)):
        for t in (F32, F16, Q8_0, Q4_0):
            name = f"tiny_{cfg_name}_{TYPE_NAMES[t]}.gguf"
            W = make_model(outdir / name, cfg, t, seed=7 if cfg_name == "dense" else 11)
            logits = reference_logits(cfg, W, seq)
            ref = name.replace(".gguf", ".logits.bin")
            logits.astype(np.float32).tofile(outdir / ref)
            manifest["models"].append({"file": name, "logits": ref, "positions": len(seq),
                                       "vocab": int(logits.shape[1]), "moe": bool(cfg.get("experts"))})
    tokens, scores, _ = tiny_vocab()
    vocab = {t: i for i, t in enumerate(tokens)}
    byte_ids = {i: 3 + i for i in range(256)}
    cases = ["hello world", "the and a", "Hello, World!", "  spaced  out ", "café ré", "日本"]
    manifest["tokenizer"] = [{"text": c, "ids": spm_encode(c, vocab, scores, byte_ids)} for c in cases]
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    # the same, in a line format the Rust tests parse without a JSON dependency
    lines = ["sequence " + " ".join(map(str, seq))]
    for m in manifest["models"]:
        lines.append(f"model {m['file']} {m['logits']} {m['positions']} {m['vocab']} {int(m['moe'])}")
    for t in manifest["tokenizer"]:
        lines.append("tok " + ",".join(map(str, t["ids"])) + "\t" + t["text"])
    (outdir / "manifest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(manifest['models'])} models + manifest to {outdir}")


def verify_fixtures(fxdir: Path) -> int:
    """Recomputes the oracle logits from the committed GGUF files (independent of how they were
    generated or of NumPy's random streams) and compares them with the committed logits."""
    lines = (fxdir / "manifest.txt").read_text(encoding="utf-8").splitlines()
    seq = [int(v) for v in lines[0].split()[1:]]
    bad = 0
    for line in lines:
        if not line.startswith("model "):
            continue
        _, f, logits, npos, nv, _ = line.split()
        meta, T = read_gguf(fxdir / f)
        a = meta["general.architecture"]
        cfg = dict(dim=meta[f"{a}.embedding_length"], heads=meta[f"{a}.attention.head_count"],
                   kv_heads=meta[f"{a}.attention.head_count_kv"], layers=meta[f"{a}.block_count"],
                   eps=meta[f"{a}.attention.layer_norm_rms_epsilon"], rope_base=meta[f"{a}.rope.freq_base"],
                   experts=meta.get(f"{a}.expert_count", 0), experts_used=meta.get(f"{a}.expert_used_count", 0))
        W = {}
        for name, (ne, t, data) in T.items():
            key = name[:-len(".weight")]
            rows = int(np.prod(ne[1:])) if len(ne) > 1 else 1
            m = dequantize_rows(data, t, rows, ne[0]).astype(np.float64)
            W[key] = m[0] if len(ne) == 1 else (m.reshape(ne[2], ne[1], ne[0]) if len(ne) == 3 else m)
        got = reference_logits(cfg, W, seq)
        want = np.fromfile(fxdir / logits, dtype=np.float32).reshape(int(npos), int(nv))
        err = float(np.abs(got - want).max())
        bad += err > 1e-5
        print(f"  {'ok  ' if err <= 1e-5 else 'FAIL'} {f:24s} oracle recomputed from file, max diff {err:.1e}")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "fixtures":
        make_fixtures(Path(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == "verify":
        sys.exit(verify_fixtures(Path(sys.argv[2])))
    else:
        print(__doc__)
