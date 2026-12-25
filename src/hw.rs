//! Hardware detection. Every probe is best-effort and never fails: an unknown value is
//! reported as unknown, and the planner falls back to conservative choices.
#[cfg(target_os = "linux")]
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub vendor: String,
    pub name: String,
    pub vram_bytes: Option<u64>,
    /// Shares system RAM (integrated GPU or Apple Silicon).
    pub unified_memory: bool,
}

#[derive(Debug, Clone)]
pub struct HwInfo {
    pub os: &'static str,
    pub arch: &'static str,
    pub logical_cpus: usize,
    pub physical_cpus: usize,
    pub cpu_features: Vec<&'static str>,
    pub kernel_simd: String,
    pub total_ram: u64,
    pub available_ram: u64,
    /// GPUs the operating system reports (informational).
    pub gpus: Vec<GpuInfo>,
    /// GPUs the engine can compute on (exposed by an OpenCL driver).
    pub compute_gpus: Vec<crate::gpu::GpuDevice>,
    /// OpenCL runtime status line.
    pub gpu_runtime: String,
}

pub const GIB: u64 = 1 << 30;
pub const MIB: u64 = 1 << 20;

pub fn detect() -> HwInfo {
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let (total, avail) = memory();
    HwInfo {
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        logical_cpus: logical,
        physical_cpus: physical_cpus().unwrap_or(logical).clamp(1, logical),
        cpu_features: cpu_features(),
        kernel_simd: crate::ffi::simd_name(),
        total_ram: total,
        available_ram: avail,
        gpus: gpus(),
        compute_gpus: crate::gpu::devices(),
        gpu_runtime: crate::gpu::runtime_status().1,
    }
}

fn cpu_features() -> Vec<&'static str> {
    #[allow(unused_mut)]
    let mut f = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            f.push("avx2");
        }
        if std::arch::is_x86_feature_detected!("fma") {
            f.push("fma");
        }
        if std::arch::is_x86_feature_detected!("f16c") {
            f.push("f16c");
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            f.push("avx512f");
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            f.push("neon");
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            f.push("dotprod");
        }
    }
    f
}

#[allow(dead_code)]
fn run(cmd: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd).args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

// ------------------------------------------------------------------ memory

#[cfg(target_os = "linux")]
fn memory() -> (u64, u64) {
    let s = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let field = |name: &str| {
        s.lines()
            .find(|l| l.starts_with(name))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .map(|kb| kb * 1024)
    };
    let total = field("MemTotal:").unwrap_or(0);
    let avail = field("MemAvailable:").or_else(|| field("MemFree:")).unwrap_or(total / 2);
    (total, avail.min(total))
}

#[cfg(target_os = "macos")]
fn memory() -> (u64, u64) {
    let total = run("sysctl", &["-n", "hw.memsize"]).and_then(|s| s.trim().parse().ok()).unwrap_or(0);
    // free + inactive + speculative + purgeable pages can be handed to us without swapping
    let avail = run("vm_stat", &[]).map(|s| {
        let page = s
            .lines()
            .next()
            .and_then(|l| l.split("page size of ").nth(1))
            .and_then(|r| r.split_whitespace().next())
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(4096);
        let pages = |name: &str| {
            s.lines()
                .find(|l| l.starts_with(name))
                .and_then(|l| l.split(':').nth(1))
                .and_then(|v| v.trim().trim_end_matches('.').parse::<u64>().ok())
                .unwrap_or(0)
        };
        (pages("Pages free") + pages("Pages inactive") + pages("Pages speculative") + pages("Pages purgeable")) * page
    });
    (total, avail.unwrap_or(total / 2).min(total))
}

#[cfg(windows)]
fn memory() -> (u64, u64) {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
    }
    let mut m = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
        (m.total_phys, m.avail_phys)
    } else {
        (0, 0)
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn memory() -> (u64, u64) {
    (0, 0)
}

// --------------------------------------------------------------------- cpus

#[cfg(target_os = "linux")]
fn physical_cpus() -> Option<usize> {
    let s = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let mut set = std::collections::HashSet::new();
    let (mut pkg, mut core) = (None::<String>, None::<String>);
    for line in s.lines().chain(std::iter::once("")) {
        if line.trim().is_empty() {
            if let (Some(p), Some(c)) = (pkg.take(), core.take()) {
                set.insert((p, c));
            }
            continue;
        }
        let mut kv = line.splitn(2, ':');
        let (k, v) = (kv.next().unwrap_or("").trim(), kv.next().unwrap_or("").trim().to_string());
        match k {
            "physical id" => pkg = Some(v),
            "core id" => core = Some(v),
            _ => {}
        }
    }
    (!set.is_empty()).then_some(set.len())
}

#[cfg(target_os = "macos")]
fn physical_cpus() -> Option<usize> {
    run("sysctl", &["-n", "hw.physicalcpu"]).and_then(|s| s.trim().parse().ok())
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn physical_cpus() -> Option<usize> {
    None
}

// --------------------------------------------------------------------- gpus

fn gpus() -> Vec<GpuInfo> {
    let mut v = Vec::new();
    if let Some(s) = run("nvidia-smi", &["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]) {
        for line in s.lines().filter(|l| !l.trim().is_empty()) {
            let mut it = line.rsplitn(2, ',');
            let mib = it.next().and_then(|m| m.trim().parse::<u64>().ok());
            let name = it.next().unwrap_or("NVIDIA GPU").trim().to_string();
            v.push(GpuInfo { vendor: "NVIDIA".into(), name, vram_bytes: mib.map(|m| m * MIB), unified_memory: false });
        }
    }
    v.extend(platform_gpus(!v.is_empty()));
    v
}

#[cfg(target_os = "linux")]
fn platform_gpus(have_nvidia: bool) -> Vec<GpuInfo> {
    let mut v = Vec::new();
    let Ok(rd) = std::fs::read_dir("/sys/class/drm") else { return v };
    let mut cards: Vec<_> = rd
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("card") && !n.contains('-'))
        .collect();
    cards.sort();
    for card in cards {
        let dev = Path::new("/sys/class/drm").join(&card).join("device");
        let vendor = std::fs::read_to_string(dev.join("vendor")).unwrap_or_default();
        let vram = std::fs::read_to_string(dev.join("mem_info_vram_total")).ok().and_then(|s| s.trim().parse().ok());
        let (name, unified) = match vendor.trim() {
            "0x10de" if have_nvidia => continue, // already listed by nvidia-smi
            "0x10de" => ("NVIDIA GPU (driver tools not found)", false),
            "0x1002" => ("AMD GPU", vram.map_or(true, |b: u64| b < 2 * GIB)),
            "0x8086" => ("Intel GPU", true),
            _ => continue,
        };
        let vendor = name.split(' ').next().unwrap_or("").to_string();
        v.push(GpuInfo { vendor, name: format!("{name} [{card}]"), vram_bytes: vram, unified_memory: unified });
    }
    v
}

#[cfg(target_os = "macos")]
fn platform_gpus(_: bool) -> Vec<GpuInfo> {
    if cfg!(target_arch = "aarch64") {
        vec![GpuInfo { vendor: "Apple".into(), name: "Apple Silicon GPU (Metal)".into(), vram_bytes: None, unified_memory: true }]
    } else {
        Vec::new()
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn platform_gpus(_: bool) -> Vec<GpuInfo> {
    Vec::new()
}

// ------------------------------------------------------------ process stats

/// Peak resident set size of this process, where the OS reports it (Linux).
pub fn peak_rss_bytes() -> Option<u64> {
    proc_status_kb("VmHWM:")
}

/// Current resident set size (Linux).
pub fn rss_bytes() -> Option<u64> {
    proc_status_kb("VmRSS:")
}

fn proc_status_kb(field: &str) -> Option<u64> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: u64 = s.lines().find(|l| l.starts_with(field))?.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

/// Bytes this process caused to be read from storage (not page-cache hits), Linux only.
pub fn storage_read_bytes() -> Option<u64> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let s = std::fs::read_to_string("/proc/self/io").ok()?;
    s.lines().find(|l| l.starts_with("read_bytes:"))?.split_whitespace().nth(1)?.parse().ok()
}

pub fn fmt_bytes(b: u64) -> String {
    if b >= GIB {
        format!("{:.2} GiB", b as f64 / GIB as f64)
    } else if b >= MIB {
        format!("{:.1} MiB", b as f64 / MIB as f64)
    } else {
        format!("{b} B")
    }
}

impl HwInfo {
    pub fn report(&self) -> String {
        let mut s = format!(
            "OS / arch       : {} / {}\nCPU             : {} logical, {} physical cores; features [{}]\nKernels         : {}\nRAM             : {} total, {} available\n",
            self.os,
            self.arch,
            self.logical_cpus,
            self.physical_cpus,
            self.cpu_features.join(", "),
            self.kernel_simd,
            fmt_bytes(self.total_ram),
            fmt_bytes(self.available_ram)
        );
        for g in &self.gpus {
            s += &format!(
                "GPU (system)    : {} ({}{})\n",
                g.name,
                g.vram_bytes.map(fmt_bytes).unwrap_or_else(|| "VRAM unknown".into()),
                if g.unified_memory { ", shares system RAM" } else { "" }
            );
        }
        s += &format!("GPU runtime     : {}\n", self.gpu_runtime);
        if self.compute_gpus.is_empty() {
            s += "GPU (compute)   : none usable; running on the CPU";
            s += if self.gpus.is_empty() { "\n" } else { " (install the GPU vendor's OpenCL driver to use it)\n" };
        }
        for g in &self.compute_gpus {
            s += &format!(
                "GPU (compute) #{}: {} ({}, {} compute units{})\n",
                g.index,
                g.name,
                fmt_bytes(g.global_mem),
                g.compute_units,
                if g.unified_memory { ", shares system RAM" } else { "" }
            );
        }
        s
    }
}
