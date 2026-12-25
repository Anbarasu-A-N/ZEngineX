# Roadmap

Ordered by how much each item widens the set of models and machines that work well, per unit of risk. Every item ships with an acceptance check; none ships on a microbenchmark alone.

## Phase 0 — prove v0.1 on real machines (now)

1. **Green CI on Linux, macOS, Windows** (`cargo test --release`, kernel and composition tests).
   *Accept:* all jobs pass; fix any compile issues first (v0.1's Rust was written without a local toolchain).
2. **First real-model runs**: TinyLlama-1.1B and Mistral-7B (F16/Q8_0), Mixtral-8x7B Q8_0 with streamed experts on a 16 GB machine.
   *Accept:* greedy output matches llama.cpp's on 5 prompts for 64 tokens; `zx bench` JSON published for each, cold and warm.

## Phase 1 — compatibility and CPU speed

1. **K-quant kernels (Q4_K, Q5_K, Q6_K)** on CPU and GPU: dequant + dot, ggml-exact. Unlocks the GGUFs people actually download (including Q4_0 files, whose `output.weight` is Q6_K).
   *Accept:* bit-exact dequantization vs the oracle (extend `zxref.py`), logits within 1e-4 on new fixtures.
2. **Integer dot products**: quantize activations to Q8 blocks per row-batch, `maddubs`/AVX-VNNI on x86, `sdot` on ARMv8.2+.
   *Accept:* ≥1.5× single-thread GEMV on Q4_0/Q8_0 vs the baseline in BENCHMARKING.md, `zx compare` KL < 1e-4 vs the f32-activation path on a real model.
3. **Cache-blocked GEMM micro-kernel for prefill** (tiles of rows × tokens in registers).
   *Accept:* ≥2× prefill tok/s at 128 prompt tokens; TTFT improvement reported by `zx bench`.
4. **GPT-2-style BPE tokenizer** (Llama 3, Qwen, Mistral Nemo) and **RoPE scaling** (linear, YaRN, Llama 3.1 `rope_freqs`).
   *Accept:* token ids identical to the reference tokenizer on a 10k-sentence multilingual corpus.
5. **NEON intrinsics** for the hot loops on aarch64 (Apple Silicon, Raspberry Pi, Graviton), currently auto-vectorized.
   *Accept:* measured gain on at least two ARM machines.

## Phase 2 — memory and I/O

1. **KV cache in F16 (then Q8)** with the planner choosing it on low-end tiers.
   *Accept:* 2× longer context in the same budget; perplexity change < 0.5% at 4k tokens.
2. **`zx repack`**: rewrite a MoE GGUF so each expert's gate/up/down are contiguous → one read per expert instead of three; optional O_DIRECT path.
   *Accept:* fewer syscalls and higher streamed decode tok/s on NVMe and SATA SSDs; identical logits.
3. **Smarter placement**: compare LRU vs usage-pinned vs frequency-decayed policies on held-out workloads (coding, chat, multilingual).
   *Accept:* hit-rate and tok/s gains that hold across sessions, not just on the training prompt.
4. **Router lookahead quality**: measure prefetch precision per model (`prefetch_used / prefetches` is already reported) and gate prefetch off where it wastes bandwidth.
5. `madvise`/`PrefetchVirtualMemory` hints for dense weights; NUMA-aware placement on multi-socket hosts.

## Phase 3 — GPUs (OpenCL backend shipped in 0.1; next steps)

Done: runtime-loaded OpenCL backend, used by default on every detected GPU; strongest device filled first, then spill-over; output head, layers and hot experts placed across devices; GPU experts overlapped with CPU experts; a device failing mid-run is retired and the CPU finishes; default/custom modes for CPU threads, RAM, GPUs, VRAM and storage I/O, where custom limits can only reduce. Verified through a mock OpenCL driver and PoCL, not yet on physical GPUs.

1. **Run the GPU tests on real hardware** (`gpu_offload_matches_oracle`) on NVIDIA, AMD, Intel iGPU and Apple, via self-hosted CI runners.
   *Accept:* logits within 1e-4 of the oracle on every fixture and device.
2. **Attention and the KV cache on the GPU**, so a GPU layer runs as one chain with one upload and one download per token instead of four round trips.
   *Accept:* decode tok/s gain on a discrete GPU with all layers resident; logits within 1e-4.
3. **Faster GPU matmul**: work-group reductions in local memory and int8 dot products, chosen per device by a startup micro-benchmark.
   *Accept:* ≥70% of the device's memory bandwidth on decode GEMV.
4. **Native backends where they pay**: CUDA (NVIDIA), Metal (Apple), Vulkan (cross-vendor, also where OpenCL drivers are missing), behind the same `gpu.rs` interface.
   *Accept:* measured gain over OpenCL on the same card, or a device OpenCL cannot reach.
5. **Split layers across GPU and CPU concurrently** for models that do not fit, instead of sequentially, where profiles show idle time.
6. **Decide integrated-GPU use by measurement**: on some iGPUs the CPU path is faster; a short calibration at first load can drop the iGPU from the default grant when it is slower, and say so.

## Phase 4 — breadth

- Architectures: Qwen2/Qwen3 (dense and MoE with normalized top-k and shared experts), OLMoE, DeepSeek-style MLA attention.
- Speculative decoding (draft model or MTP heads) with a gate that disables it when acceptance is too low.
- An OpenAI-compatible HTTP server with multiple sessions.
- Chat templates from GGUF metadata.

## Non-goals

- Promising that weaker hardware outperforms stronger hardware, or that a model larger than storage bandwidth allows will be interactive.
- Lossy changes that are on by default without a `zx compare` measurement.
