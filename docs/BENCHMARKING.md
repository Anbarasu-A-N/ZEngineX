# Benchmarking

An optimization is accepted when it shows a reproducible end-to-end gain **and** `zx compare` shows it did not change the output (KL ≈ 0, top-1 agreement 100%) or quantifies the change if it is lossy by design.

## Protocol

1. Record: CPU model, cores, RAM, storage type, OS, `zx info` output, git commit, model file and its checksum.
2. Use a fixed workload: `zx bench MODEL --prompt-tokens 128 --gen 32 --json out.json` (the prompt is a deterministic pseudo-random sequence, identical on every machine).
3. Report both cache states:
   - **cold**: drop the page cache first (Linux: `sync; echo 3 | sudo tee /proc/sys/vm/drop_caches`; macOS: `sudo purge`) and delete `MODEL.gguf.zxusage`;
   - **warm**: run the same command again.
4. Repeat 3 times, report the median and the spread.
5. Change one variable at a time (`--threads`, `--mode`, `--expert-cache-mb`, `--no-prefetch`, `ZX_PORTABLE=1`) and attach the JSON files.

`zx bench` reports time to first token, prefill and decode tok/s, peak RSS (Linux), bytes the process read from storage (Linux), and for streamed MoE: expert hit rate, bytes read, read time, prefetches issued/used, evictions.

## Quality

```sh
zx ppl     MODEL.gguf --text-file wiki.txt --max-tokens 1024
zx compare REF.gguf TEST.gguf --text-file wiki.txt --max-tokens 1024
```

`compare` runs both models teacher-forced on the same tokens and reports both perplexities, their ratio, mean and max KL(ref‖test) and top-1 agreement. Use it for every lossy change (quantization) and as a regression check for lossless ones (which must give KL ≈ 0).

On the tiny random fixtures, the oracle already shows why measuring matters: F16 keeps 100% top-1 agreement with F32, Q8_0 92–100%, Q4_0 only 50–75%. Random weights are a worst case; real models degrade far less, which is exactly what `zx compare` is for.

### Cross-engine reference

To check ZEngineX against another implementation, compare greedy continuations (`--temp 0`) and per-token log-probabilities on the same GGUF with llama.cpp, or against a Hugging Face `transformers` forward pass of the original checkpoint. Note that `llama-perplexity` scores chunked windows (only the second half of each chunk), so its number is not directly comparable to `zx ppl`, which scores every token of one window. A scripted cross-engine logit comparison is on the roadmap.

## Measured kernel baseline

`csrc/bench_kernels.c`: one 4096×4096 matrix, **single thread**, in the (1 vCPU, AVX2/AVX-512-capable x86-64) environment where v0.1 was written. Numbers vary by ±20% run to run there; treat them as a baseline to beat, not a hardware claim.

```sh
cc -O3 -march=native -ffp-contract=off csrc/bench_kernels.c csrc/zx_kernels.c -lm -o bench && ./bench
```

| type | weight MiB | decode GEMV (ms) | effective GB/s | prefill, 64 tokens sharing each weight read (tok/s per matrix) |
|---|---|---|---|---|
| F32  | 64.0 | 2.8 – 4.0 | 17 – 24 | 700 – 740 |
| F16  | 32.0 | 2.0 – 2.5 | 13 – 17 | 780 – 805 |
| Q8_0 | 17.0 | 1.6 – 1.7 | 10 – 11 | 815 – 834 |
| Q4_0 |  9.0 | 1.7       | 5.5     | 760 – 773 |

What this says:

- **Single-threaded, the quantized GEMV is compute-bound**, not memory-bound: Q4_0 moves half the bytes of Q8_0 in the same time. The win from smaller weights appears when several cores share the memory bus (decode on a laptop with 4–8 cores) and when weights come from storage. Integer dot-product kernels (roadmap, item 2) attack the compute side.
- **The 4-token register tile** in the batched path raised prefill throughput by about 15–20% over a per-token dot loop (for example Q8_0: 681 → 834 tok/s per matrix in the same session). A cache-blocked GEMM micro-kernel (roadmap, item 3) is the next step.

## End-to-end numbers

None are published yet: v0.1 needs `zx bench` runs on real models and real machines following the protocol above. Please contribute them with the JSON attached, including negative results.
