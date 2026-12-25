//! Compiles the C kernels and the GPU backend host code (csrc/) into a static library linked
//! into the Rust runtime. No GPU SDK is needed: OpenCL is loaded at run time.
//!
//! Default: tuned for the build machine (`-march=native`; `/arch:AVX2` with MSVC on x86-64).
//! Set `ZX_PORTABLE=1` for binaries you will copy to other machines (scalar + auto-vectorized).
fn main() {
    println!("cargo:rerun-if-changed=csrc/zx_kernels.c");
    println!("cargo:rerun-if-changed=csrc/zx_kernels.h");
    println!("cargo:rerun-if-changed=csrc/zx_gpu.c");
    println!("cargo:rerun-if-changed=csrc/zx_gpu.h");
    println!("cargo:rerun-if-env-changed=ZX_PORTABLE");

    let target = std::env::var("TARGET").unwrap_or_default();
    let host = std::env::var("HOST").unwrap_or_default();
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let portable = std::env::var("ZX_PORTABLE").map(|v| v == "1").unwrap_or(false);

    let mut b = cc::Build::new();
    b.file("csrc/zx_kernels.c").file("csrc/zx_gpu.c").include("csrc").opt_level(3).warnings(true);
    if target.contains("msvc") {
        // MSVC does not contract a*b+c into FMA by default (/fp:precise).
        if !portable && arch == "x86_64" {
            b.flag("/arch:AVX2");
        }
    } else {
        // The quantizers must be bit-exact with ggml: no implicit FMA contraction.
        b.flag("-ffp-contract=off");
        if !portable && host == target {
            b.flag_if_supported("-march=native");
        }
    }
    b.compile("zx_kernels");
    // The GPU backend loads OpenCL at run time with dlopen (in libc on macOS and newer glibc).
    if std::env::var("CARGO_CFG_TARGET_OS").map(|o| o == "linux").unwrap_or(false) {
        println!("cargo:rustc-link-lib=dl");
    }
}
