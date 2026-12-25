# Architecture

## Layers

```
            zx (src/main.rs)  info · inspect · plan · run · bench · quantize · ppl · compare
                                            │
   ┌────────────────────────────────────────┴───────────────────────────────────────┐
   │ Rust runtime                                                                    │
   │  hw.rs        detect CPU cores/features, RAM, GPUs; process RSS and I/O counters │
   │  planner.rs   footprint + hardware → Plan (tier, threads, ctx, residency, cache) │
   │  model.rs     llama forward pass, batched; MoE routing, grouping, combination    │
   │  experts.rs   expert tier: bounded cache, LRU + pinned hot set, loader threads   │
   │  gpu.rs       GPU handles: devices, weight buffers, matmul, async FFN jobs       │
   │  pool.rs      persistent worker pool; work split by index, never by arrival      │
   │  gguf.rs      bounds-checked GGUF v2/v3 reader + writer                          │
   │  tokenizer.rs · sampler.rs · quantize.rs · quality.rs · bench.rs                 │
   └────────────────────────────────────────┬───────────────────────────────────────┘
                                 ffi.rs (length-checked wrappers)
   ┌────────────────────────────────────────┴───────────────────────────────────────┐
   │ C kernels (csrc/zx_kernels.c): stateless, thread-safe, no globals               │
   │  matmul (fused dequant-dot for decode; dequant-once + 4-token tile for prefill)  │
   │  quantize/dequantize (ggml-exact) · rmsnorm · rope · attention (online softmax)  │
   │  softmax · swiglu · axpy · fp16 conversion                                       │
   │ csrc/zx_gpu.c: OpenCL 1.2 host code, loaded at run time (dlopen / LoadLibrary)   │
   │ csrc/zx_gpu_kernels.cl: two-pass matmul (partial + reduce, no barriers), swiglu  │
   └─────────────────────────────────────────────────────────────────────────────────┘
```

The boundary is deliberate: C owns arithmetic on raw pointers and nothing else; Rust owns every allocation, every thread and every decision. A kernel call is always "compute rows `[r0, r1)`" or "compute this head", so the scheduler can split work without the kernels knowing.

## A token's path

1. **Embed**: dequantize the token's row of `token_embd` (any supported type).
2. **Per layer**: RMSNorm → Q/K/V matmuls (batched over the n new tokens) → RoPE (ggml NORM mode, adjacent pairs) → append K/V to the session cache → attention per (token, head) in parallel, GQA heads sharing a KV head → output projection → residual.
3. **FFN**: dense SwiGLU, or MoE:
   - **route**: router logits → softmax → top-k → renormalize (Mixtral semantics);
   - **union**: group the batch's tokens by expert, so each selected expert is read and run once;
   - **place**: resident experts are addressed in the memory map; streamed experts are requested from the expert store, which answers from RAM or schedules reads;
   - **overlap**: experts are computed in arrival order, cached ones first, while loader threads read the rest; the next layer's likely experts are prefetched from the current hidden state;
   - **combine**: outputs are summed in fixed (token, rank) order, so arrival order never changes the result;
   - **learn**: routing counts are persisted to `<model>.zxusage`; the next run pins the hottest experts.
4. **Head**: final RMSNorm and the output projection for the last token (or all tokens for evaluation).

Prefill and decode are the same function with n > 1 and n = 1.

## Memory tiers

| Tier | Holds | Managed by |
|---|---|---|
| RAM, resident | dense weights (mmap, optionally prefaulted), KV cache, pinned and recently used experts | planner budget; expert store's byte budget |
| Storage | everything else, in the original GGUF | OS page cache for mmap'd dense weights; explicit positional reads for experts |
| VRAM (every granted GPU) | output head, then layers (attention + dense FFN matrices) in order, then the most-used routed experts | planner (`place_gpus`); a device that cannot open or fills early keeps what it has and the rest runs on the CPU |

Experts are read with `pread`-style calls rather than page faults so that the cache has a hard byte budget, eviction is under the engine's control, and bytes read are counted.

## Resources and GPUs

`planner::grant` runs before any placement. Default `Resources::All` grants every resource detected: every logical CPU thread, the available RAM minus a small OS reserve, every GPU an OpenCL driver exposes (minus a small driver reserve), and one parallel storage read per CPU thread for streamed experts. `Resources::Custom(Limits)` takes `min(limit, detected)` for each of those five resources, so a limit can lower but never raise the grant; clamps are reported as notes. Everything after that (context size, what goes on which GPU, what stays in RAM, what streams, how many loader threads read) only ever uses the grant.

Devices are filled strongest first: discrete before integrated, then by memory. A model that fits on the first device stays there (splitting it further adds transfers, not speed); the rest spills to the next. If a device fails at run time (a launch or transfer errors), the model retires it for the rest of the run and recomputes that step on the CPU from the memory-mapped weights, so generation continues with the same results.

On a GPU layer, the Q/K/V projections share one upload of the activations, the output projection is one call, and a dense FFN runs entirely on the device (gate, up, SwiGLU, down) with one download. Attention and the KV cache stay on the CPU in v0.1. For MoE layers, experts held in VRAM are submitted first and run on the GPU while the CPU computes the experts held in RAM or streamed from storage; outputs are combined in the same fixed order as on the CPU. Integrated GPUs share system RAM, so their budget is capped by the RAM grant and their weights still count against it.

The GPU kernels use a two-pass matmul that needs no barriers or local memory: the first pass has each work-item sum every 32nd block of one row (so neighbouring work-items read neighbouring memory), the second adds the 32 partials in a fixed order. That keeps results deterministic run to run, and lets the same source be compiled as plain C to test the math on machines without a GPU.

## Determinism guarantees (tested)

- **Thread count**: every output element is computed by one thread in a fixed order → identical logits for any thread count.
- **Placement**: an expert's bytes are identical from RAM or storage, and outputs are combined in a fixed order → identical logits for any cache size, I/O parallelism or prefetch setting.
- **Batching**: prefill and token-by-token decode agree to < 1e-4 (different but fixed summation order in the batched path).
- **GPUs**: a GPU placement agrees with the CPU to < 1e-4 in the logits (different summation order) and is deterministic run to run.

## Verification strategy

1. `tools/zxref.py` is the specification: float64 reference forward, ggml-exact quantizers, SPM tokenizer, fixture generator. `zxref.py verify` (run in CI) recomputes the committed reference logits from the committed model files.
2. `tests/py/test_kernels.py` builds the C library and compares each kernel with the oracle, in SIMD and scalar builds.
3. `tests/py/test_forward_composition.py` replays `model.rs`'s orchestration through the compiled kernels on every fixture, so a layout or stride mistake shows up without Rust.
4. `tests/py/test_gpu_kernels.py` runs the OpenCL kernel source compiled as C; `tests/py/test_gpu_host.py` drives `csrc/zx_gpu.c` through a mock OpenCL driver (`tests/gpu_emu/mock_opencl.c`) that executes the same kernel source, bounds-checks every launch, limits memory and can fail on demand. CI also runs the Rust suite on PoCL, a real OpenCL implementation.
5. `tests/engine.rs` pins the Rust runtime against the same fixtures, plus the determinism guarantees above.

## Key decisions

| Decision | Why | Revisit when |
|---|---|---|
| Rust runtime, C kernels, one FFI boundary of stateless functions | safe concurrency and memory ownership where bugs are subtle; plain C where intrinsics and auto-vectorization are mature | a kernel needs runtime state (e.g. GPU streams), which then lives behind a Rust `Backend` trait |
| GGUF as the only input format, used as published | the widest set of public weights; no conversion step on low-disk machines | a format needs an expert-colocated layout (`zx repack`, roadmap) |
| Dequantize-to-f32 dot products, not int8 activation quantization | preserves accuracy, simpler to verify; one less lossy step | the integer kernels on the roadmap measure faster with KL ≈ 0 on `zx compare` |
| Explicit reads + byte-budgeted cache for experts; mmap for dense weights | dense weights are touched every token (page cache is ideal); experts are sparse and need a policy | the profiler shows dense paging dominating on low-RAM machines |
| No external crates beyond `memmap2` (runtime) and `cc` (build) | small supply chain, fast builds, easy audits | a dependency replaces substantial, risky code |

## Credit

The route → union → place → overlap → learn structure and the principle that placement must never change results come from studying Colibri. Quantization block layouts follow ggml/llama.cpp so that published GGUF files run unchanged.
