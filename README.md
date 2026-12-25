# ZEngineX — Zennox Engine Expert

An adaptive inference engine for running language models, dense and Mixture-of-Experts, on the hardware you already own. The runtime (planning, memory tiers, expert streaming, scheduling, threading) is Rust; the arithmetic is C with AVX2/FMA/F16C paths and portable fallbacks.

Inspired by [Colibri](https://github.com/JustVugg/colibri)'s core idea: a MoE model does not need to *fit* in fast memory, it needs to be *placed*. ZEngineX is an original implementation of that idea with a different split of responsibilities (a Rust runtime over stateless C kernels) and a planner that adapts every run to the machine.

## Status (v0.1)

| Area | State |
|---|---|
| Architecture | `llama` GGUFs: Llama 1/2, TinyLlama, Mistral, **Mixtral-style MoE** (merged and legacy expert tensors) |
| Weight types | F32, F16, Q8_0, Q4_0 (computed directly from the file's blocks) |
| CPU backend | Batched forward pass (prefill reads each weight once), persistent worker pool, AVX2+FMA+F16C kernels, scalar/auto-vectorized fallback |
| Adaptive planning | RAM/cores/GPU detection on Linux, macOS, Windows → tier, threads, context, residency, expert streaming |
| MoE streaming | Bounded RAM expert cache, LRU + pinned hot set learned from usage, async loader pool, in-flight dedup, next-layer prefetch |
| Quantization | `zx quantize` to F16/Q8_0/Q4_0, bit-exact with ggml's reference quantizers, streaming (bounded memory) |
| Quality measurement | `zx ppl`, `zx compare` (perplexity, KL divergence, top-1 agreement) |
| Benchmarking | `zx bench`: TTFT, prefill/decode tok/s, peak RSS, storage bytes read, expert hit rate, JSON output |
| GPUs | **Used by default when detected.** OpenCL backend loaded at run time (no SDK needed): NVIDIA, AMD, Intel (incl. integrated) and Apple GPUs through their installed drivers. Every GPU is granted; the strongest is filled first (discrete before integrated, larger first) with the output head, then layers, then the most-used MoE experts, spilling to the next device. GPU experts run concurrently with CPU experts. A GPU that fails mid-run is retired and its work continues on the CPU. No driver → CPU, with a note |
| Resource control | **Default mode `all`** uses every resource detected: all CPU threads, the available RAM, every usable GPU with its memory, and one parallel storage read per CPU thread. **Custom mode** caps any of them (`--max-threads`, `--max-ram`, `--gpus`/`--no-gpu`, `--max-vram`, `--max-io-threads`); a limit can only reduce, so a value above what was detected is clamped, with a note |
| CUDA/Vulkan/Metal-native backends, attention on GPU, K-quants, GPT-2 BPE tokenizer, RoPE scaling | Not yet. Files that need them are rejected with a clear message rather than run incorrectly |

### What has been verified, and how

ZEngineX's semantics are defined by a NumPy oracle (`tools/zxref.py`): a float64 reference forward pass for dense and MoE llama models, ggml-exact quantizers, and the SPM tokenizer. It generates the tiny GGUF fixtures committed in `tests/fixtures/`.

| Check | Where | Result at time of writing |
|---|---|---|
| Every C kernel vs the oracle, AVX2 and scalar builds (fp16 conversion exhaustive over all 65,536 halves; Q8_0/Q4_0/F16 quantizers **bit-exact**) | `tests/py/test_kernels.py` | all pass |
| `model.rs`'s exact kernel orchestration replayed through the compiled C library on all 8 fixtures (dense + MoE × F32/F16/Q8_0/Q4_0) | `tests/py/test_forward_composition.py` | all pass, max logit error ≤ 1.8e-6 |
| GPU kernels compiled as C (each work-item a loop iteration) vs the oracle, all four weight types; the system's real OpenCL loader probed (0 platforms here: clean CPU fallback) | `tests/py/test_gpu_kernels.py` | all pass |
| GPU **host code** end to end through a mock OpenCL driver that runs the real kernel source and bounds-checks every launch: 2 devices, every weight type, multi-matmul, async FFN, **full forward passes on all 8 fixtures with every matmul on the GPU**, no leaked device memory, out-of-VRAM, device failure mid-run, 4 host threads on 2 devices at once, no devices, missing driver | `tests/py/test_gpu_host.py` | all pass; forward logits within 2.2e-6 of the oracle |
| Rust runtime end to end: logits vs oracle, decode == prefill, thread-count invariance, **bit-exact logits across every expert placement** (cache sizes, I/O threads, prefetch), usage pinning, quantizer bit-exactness, tokenizer, error handling; GPU offload vs oracle, a model split across two GPUs, a GPU failing mid-run; default grants everything and limits only reduce, for every resource | `tests/engine.rs` + unit tests | written against the same fixtures; **run them with `cargo test`** (see note). CI runs them with no GPU, with two mock GPUs, with a failing mock GPU, and on PoCL (a real OpenCL compiler and runtime) |

> **Note.** This version was written in an environment with a C compiler and Python but no Rust toolchain and no GPU, so the C kernels, the GPU host code (through the mock driver) and the oracle were executed, and the Rust crate was not compiled there. No real GPU has run these kernels yet: that, and measured GPU speedups, come next (see ROADMAP). The CI workflow (`.github/workflows/ci.yml`) builds and tests the Rust code on Linux, macOS and Windows; run `scripts/test_all.sh` locally. If anything fails to compile, that is the first bug to fix.

## Build

Requirements: Rust 1.74+ ([rustup.rs](https://rustup.rs)) and a C compiler (gcc, clang, or MSVC). Python 3 + NumPy only for the oracle tests.

```sh
cargo build --release              # tuned for this machine (-march=native / /arch:AVX2)
ZX_PORTABLE=1 cargo build --release  # for binaries copied to other machines
./target/release/zx info
scripts/test_all.sh                # kernels, composition, and Rust tests
```

## Use

```sh
zx info                                   # what this machine has
zx inspect model.gguf                     # tensor types, dense vs expert bytes, runnable or not
zx plan model.gguf                        # what the planner would do here, and why
zx run model.gguf -p "Once upon a time" -n 128
zx bench model.gguf --prompt-tokens 128 --gen 32 --json result.json
zx quantize model-f16.gguf model-q4_0.gguf --type q4_0
zx compare model-f16.gguf model-q4_0.gguf --text-file sample.txt
```

### Resources: everything by default, limits only reduce

| Resource | Default mode (`all`) | Custom-mode limit |
|---|---|---|
| CPU threads | all logical CPUs | `--max-threads N` |
| RAM | available RAM minus an OS reserve (5%, 256 MiB–1 GiB) | `--max-ram GIB` |
| GPUs | every GPU an OpenCL driver exposes | `--gpus 0,2` or `--no-gpu` |
| GPU memory | each GPU's memory minus a driver reserve (5%, ≥128 MiB) | `--max-vram GIB` (per GPU) |
| Storage I/O | one parallel read per CPU thread (streamed experts) | `--max-io-threads N` |

```sh
zx run model.gguf -p "..."                               # default: everything above
zx run model.gguf -p "..." --max-threads 4 --max-ram 6   # custom: at most 4 threads, 6 GiB RAM
zx run model.gguf -p "..." --gpus 1 --max-vram 8         # only GPU #1, at most 8 GiB of it
zx run model.gguf -p "..." --no-gpu --max-io-threads 2   # CPU only, gentle on the disk
zx plan model.gguf --max-threads 999                     # clamped to what exists, with a note
```

Any limit switches to custom mode (or say `--resources custom`). `zx plan` prints each resource as "granted of detected". The reserves keep the machine usable; they are the only thing "all" holds back. Other options: `--ctx N`, `--mode auto|resident|stream`, `--expert-cache-mb MB` (a share of the RAM grant, also clamped), `--no-prefetch`.

**GPU speed, honestly.** The OpenCL kernels are written for correctness and portability first; attention and the KV cache still run on the CPU, so each GPU layer makes a few host↔device round trips per token. Expect the biggest gains from discrete GPUs holding most of the model, and smaller or no gains on some integrated GPUs (use `--no-gpu` and `zx bench` to compare on yours). Native CUDA/Metal/Vulkan paths and on-GPU attention are on the roadmap.

### Getting a model that runs

Published "Q4_0" GGUFs from llama.cpp usually store `output.weight` as Q6_K, which v0.1 cannot compute yet. Use an **F16 or Q8_0** GGUF, and quantize further yourself if you want:

```sh
# e.g. TinyLlama-1.1B (any llama-architecture F16/Q8_0 GGUF works the same way)
zx inspect tinyllama-1.1b-chat.Q8_0.gguf
zx run tinyllama-1.1b-chat.Q8_0.gguf -p "The capital of France is" --temp 0
zx quantize tinyllama-1.1b-chat.Q8_0.gguf tinyllama-q4.gguf --type q4_0   # re-quantizing compounds error:
zx compare tinyllama-1.1b-chat.Q8_0.gguf tinyllama-q4.gguf --text-file sample.txt  # measure it
```

For Mixtral-8x7B, a Q8_0 GGUF (~50 GB) runs on a 16 GB machine by streaming experts; expect speed bounded by your disk (see [BENCHMARKING](docs/BENCHMARKING.md)).

## How it adapts

`zx plan` shows the decisions. In short: the planner grants resources (everything detected, or less under custom limits), puts the output head and as many layers as fit on the GPUs, filling them in order, uses leftover GPU memory for the most-used MoE experts, sizes the context so the KV cache takes at most a quarter of the RAM grant, keeps dense weights resident if they fit (prefaulting them on machines that can afford it), and for MoE models keeps all experts resident if they fit or otherwise streams them through a bounded cache. A low-end laptop gets the smallest footprint that runs reliably; a workstation gets everything resident. The plan never changes weights, precision or routing: **placement only changes speed**. The tests check that bit for bit across RAM and storage placements, and to float rounding (logits within 1e-4) for GPU placements, where sums run in a different order.

What it will not do: promise that weaker hardware is faster than stronger hardware, or that every model runs everywhere. A dense model larger than RAM still runs (memory-mapped, paged from storage) but at disk speed, and `zx plan` says so.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — layers, a token's path, memory tiers, determinism, verification
- [docs/BENCHMARKING.md](docs/BENCHMARKING.md) — protocol, measured kernel numbers, how to report results
- [docs/ROADMAP.md](docs/ROADMAP.md) — next optimizations, each with an acceptance check

## License

Apache-2.0 (add the full license text from apache.org before publishing). Models keep their own licenses.
