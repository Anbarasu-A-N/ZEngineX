#!/usr/bin/env sh
# Every check, in order of how little they need: C + NumPy first, then the Rust runtime.
set -e
cd "$(dirname "$0")/.."
python3 tests/py/test_kernels.py
python3 tests/py/test_forward_composition.py
python3 tests/py/test_gpu_kernels.py
python3 tests/py/test_gpu_host.py
if command -v cargo >/dev/null 2>&1; then
  cargo test --release
  # the same suite with two (mock) GPUs, so the GPU paths run even without a GPU
  mock="$(mktemp -d)/libmockcl.so"
  cc -O2 -fPIC -shared tests/gpu_emu/mock_opencl.c csrc/zx_kernels.c -lm -lpthread -o "$mock"
  ZX_OPENCL_LIB="$mock" ZX_MOCK_DEVICES=2 cargo test --release
  ZX_OPENCL_LIB="$mock" ZX_MOCK_FAIL_AFTER=40 cargo test --release --test engine gpu_
else
  echo "cargo not found: skipped the Rust tests (install from https://rustup.rs)"
fi
