//! The adaptive planner: hardware + model footprint -> an execution plan.
//!
//! Two steps:
//!   1. **Grant resources.** Default (`Resources::All`): every CPU thread, the available RAM,
//!      every usable GPU with its memory, and one storage I/O thread per CPU thread.
//!      `Resources::Custom(limits)` lowers any of these; a limit above what the machine has is
//!      clamped to it, so limits can only reduce.
//!   2. **Place the model** inside the grant: the output head and as many layers as fit go to
//!      the GPUs (filling them in order), leftover VRAM holds routed MoE experts, the rest stays
//!      in RAM, and what does not fit in RAM is streamed from storage. The context shrinks
//!      before anything would exceed the grant.
//!
//! Placement never changes weights, precision or routing; it only changes speed.
use crate::gguf::Gguf;
use crate::hw::{fmt_bytes, HwInfo, GIB, MIB};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    LowEnd,
    Standard,
    HighEnd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Auto,
    Resident,
    Stream,
}

/// Upper bounds on what ZEngineX may use. `None` means "no limit" (everything detected).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Limits {
    pub threads: Option<usize>,
    pub ram: Option<u64>,
    /// Per GPU.
    pub vram: Option<u64>,
    /// Which GPUs (by `zx info` index) may be used.
    pub gpus: Option<Vec<usize>>,
    pub no_gpu: bool,
    /// Parallel reads from storage (streamed experts).
    pub io_threads: Option<usize>,
}

impl Limits {
    pub fn is_empty(&self) -> bool {
        *self == Limits::default()
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub enum Resources {
    /// Use everything detected: all CPU threads, available RAM, every usable GPU, and as many
    /// parallel storage reads as CPU threads.
    #[default]
    All,
    /// Use at most these limits; each is clamped to what was detected.
    Custom(Limits),
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuGrant {
    pub index: usize,
    pub name: String,
    pub budget: u64,
    pub max_alloc: u64,
    pub unified: bool,
}

/// What this run may use.
#[derive(Debug, Clone, PartialEq)]
pub struct Granted {
    pub custom: bool,
    pub threads: usize,
    pub ram: u64,
    pub gpus: Vec<GpuGrant>,
    pub io_threads: usize,
}

/// RAM kept for the OS so the machine does not swap: 5% of available, 256 MiB to 1 GiB.
pub fn ram_reserve(available: u64) -> u64 {
    (available / 20).clamp(256 * MIB, GIB)
}

/// VRAM kept for the driver and display: 5% of the device, at least 128 MiB.
pub fn vram_reserve(global: u64) -> u64 {
    (global / 20).max(128 * MIB)
}

fn clamp_note(notes: &mut Vec<String>, what: &str, asked: String, have: String) {
    notes.push(format!("{what} limit {asked} exceeds what this machine has ({have}); limits can only reduce, using {have}"));
}

/// Step 1: decide what this run may use.
pub fn grant(hw: &HwInfo, res: &Resources, notes: &mut Vec<String>) -> Granted {
    let all_threads = hw.logical_cpus.max(1);
    let all_ram = hw.available_ram.saturating_sub(ram_reserve(hw.available_ram)).max((256 * MIB).min(hw.available_ram));
    let all_gpus: Vec<GpuGrant> = hw
        .compute_gpus
        .iter()
        .map(|g| GpuGrant {
            index: g.index,
            name: g.name.clone(),
            budget: g.global_mem.saturating_sub(vram_reserve(g.global_mem)),
            max_alloc: g.max_alloc,
            unified: g.unified_memory,
        })
        .collect();
    let all_io = all_threads;
    let l = match res {
        Resources::All => {
            return Granted { custom: false, threads: all_threads, ram: all_ram, gpus: all_gpus, io_threads: all_io }
        }
        Resources::Custom(l) => l,
    };

    let threads = match l.threads {
        Some(t) if t > all_threads => {
            clamp_note(notes, "thread", t.to_string(), all_threads.to_string());
            all_threads
        }
        Some(t) => t.max(1),
        None => all_threads,
    };
    let io_threads = match l.io_threads {
        Some(t) if t > all_io => {
            clamp_note(notes, "storage I/O thread", t.to_string(), all_io.to_string());
            all_io
        }
        Some(t) => t.max(1),
        None => all_io,
    };
    let ram = match l.ram {
        Some(r) if r > all_ram => {
            clamp_note(notes, "RAM", fmt_bytes(r), fmt_bytes(all_ram));
            all_ram
        }
        Some(r) => r,
        None => all_ram,
    };
    let mut gpus = Vec::new();
    if !l.no_gpu {
        if let Some(allowed) = &l.gpus {
            for i in allowed.iter().filter(|i| !all_gpus.iter().any(|g| g.index == **i)) {
                notes.push(format!("GPU #{i} was requested but is not available; ignoring it"));
            }
        }
        for g in &all_gpus {
            if l.gpus.as_ref().is_some_and(|a| !a.contains(&g.index)) {
                continue;
            }
            let budget = match l.vram {
                Some(v) if v > g.budget => {
                    clamp_note(notes, &format!("VRAM (GPU #{})", g.index), fmt_bytes(v), fmt_bytes(g.budget));
                    g.budget
                }
                Some(v) => v,
                None => g.budget,
            };
            gpus.push(GpuGrant { budget, ..g.clone() });
        }
    }
    Granted { custom: true, threads, ram, gpus, io_threads }
}

/// What the model needs, computed from the GGUF header alone (nothing loaded).
#[derive(Debug, Clone, Default)]
pub struct Footprint {
    pub dense_bytes: u64,
    pub expert_bytes: u64,
    pub n_layers: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub kv_bytes_per_token: u64,
    pub train_ctx: usize,
    /// Weight-matrix bytes of each layer that can run on a GPU (attention and dense FFN;
    /// routed experts, routers and norms excluded).
    pub layer_bytes: Vec<u64>,
    /// Largest single matrix of each layer (must fit the device's max allocation).
    pub layer_max_tensor: Vec<u64>,
    /// The output projection (or the tied embedding).
    pub output_bytes: u64,
}

fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

impl Footprint {
    pub fn from_gguf(g: &Gguf) -> Footprint {
        let arch = g.architecture().to_string();
        let k = |s: &str| g.get_u64(&format!("{arch}.{s}")).unwrap_or(0) as usize;
        let n_layers = k("block_count");
        let dim = k("embedding_length");
        let heads = k("attention.head_count").max(1);
        let kv_heads = g.get_u64(&format!("{arch}.attention.head_count_kv")).map(|v| v as usize).unwrap_or(heads);
        let head_dim = dim / heads;
        let mut fp = Footprint {
            n_layers,
            n_experts: k("expert_count"),
            n_experts_used: k("expert_used_count"),
            kv_bytes_per_token: (2 * n_layers * kv_heads * head_dim * 4) as u64,
            train_ctx: k("context_length").max(1),
            layer_bytes: vec![0; n_layers],
            layer_max_tensor: vec![0; n_layers],
            ..Default::default()
        };
        for t in &g.tensors {
            if is_expert_tensor(&t.name) {
                fp.expert_bytes += t.nbytes;
                continue;
            }
            fp.dense_bytes += t.nbytes;
            if t.dims.len() >= 2 && !t.name.contains("ffn_gate_inp") {
                if let Some(l) = layer_of(&t.name).filter(|&l| l < n_layers) {
                    fp.layer_bytes[l] += t.nbytes;
                    fp.layer_max_tensor[l] = fp.layer_max_tensor[l].max(t.nbytes);
                }
            }
        }
        fp.output_bytes = g.tensor("output.weight").or_else(|| g.tensor("token_embd.weight")).map_or(0, |t| t.nbytes);
        fp
    }

    pub fn is_moe(&self) -> bool {
        self.n_experts > 0 && self.expert_bytes > 0
    }

    /// Bytes of one expert (gate+up+down of one layer).
    pub fn expert_unit_bytes(&self) -> u64 {
        if self.is_moe() {
            self.expert_bytes / (self.n_layers * self.n_experts) as u64
        } else {
            0
        }
    }

    /// Weight bytes touched to generate one token (dense + the experts a token activates).
    pub fn active_bytes_per_token(&self) -> u64 {
        self.dense_bytes + self.expert_unit_bytes() * (self.n_layers * self.n_experts_used) as u64
    }
}

/// Routed-expert tensors: merged `ffn_{gate,up,down}_exps` or legacy `ffn_{gate,up,down}.<e>`.
pub fn is_expert_tensor(name: &str) -> bool {
    if name.contains("_exps.") {
        return true;
    }
    ["ffn_gate.", "ffn_up.", "ffn_down."].iter().any(|p| {
        name.split(p).nth(1).and_then(|rest| rest.split('.').next()).is_some_and(|e| e.parse::<u32>().is_ok())
    })
}

#[derive(Debug, Clone, PartialEq)]
pub enum ExpertPlacement {
    /// No experts in this model.
    None,
    /// All experts not on a GPU are addressed through the memory map.
    Resident,
    /// Experts not on a GPU are read on demand with explicit I/O into a bounded cache.
    Streamed { cache_bytes: u64, pin_bytes: u64, io_threads: usize, prefetch: bool },
}

/// What one GPU will hold.
#[derive(Debug, Clone, PartialEq)]
pub struct DevicePlacement {
    pub index: usize,
    pub name: String,
    pub budget: u64,
    pub max_alloc: u64,
    pub unified: bool,
    pub output_head: bool,
    pub layers: Vec<usize>,
    /// Number of routed experts (MoE) to keep on this device.
    pub expert_slots: usize,
    pub used: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Request {
    pub ctx: Option<usize>,
    pub mode: Option<Mode>,
    pub expert_cache: Option<u64>,
    pub no_prefetch: bool,
    pub resources: Resources,
}

#[derive(Debug, Clone)]
pub struct Plan {
    pub tier: Tier,
    pub granted: Granted,
    pub budget: u64,
    pub threads: usize,
    pub ctx: usize,
    pub kv_bytes: u64,
    pub dense_resident: bool,
    pub prefault_dense: bool,
    pub experts: ExpertPlacement,
    pub gpu: Vec<DevicePlacement>,
    pub active_bytes_per_token: u64,
    pub notes: Vec<String>,
}

/// The machine class, judged on what this run was granted.
pub fn classify(g: &Granted) -> Tier {
    let discrete_vram: u64 = g.gpus.iter().filter(|d| !d.unified).map(|d| d.budget).sum();
    if discrete_vram >= 12 * GIB || (g.ram >= 40 * GIB && g.threads >= 16) {
        Tier::HighEnd
    } else if g.ram < 10 * GIB || g.threads <= 4 {
        Tier::LowEnd
    } else {
        Tier::Standard
    }
}

/// Step 2 (GPU part): every granted GPU is available; the strongest is filled first (discrete
/// before integrated, then by memory). Output head first, then layers in order across the
/// devices, then leftover memory for routed experts. A model that fits on the first device
/// stays there: splitting it further would add transfers without adding speed.
fn place_gpus(granted: &Granted, fp: &Footprint, ram_room: u64) -> Vec<DevicePlacement> {
    let mut devs: Vec<DevicePlacement> = granted
        .gpus
        .iter()
        .map(|g| DevicePlacement {
            index: g.index,
            name: g.name.clone(),
            // an integrated GPU's memory is system RAM: it cannot hold more than the RAM grant
            budget: if g.unified { g.budget.min(ram_room) } else { g.budget },
            max_alloc: g.max_alloc,
            unified: g.unified,
            output_head: false,
            layers: Vec::new(),
            expert_slots: 0,
            used: 0,
        })
        .collect();
    devs.sort_by(|a, b| a.unified.cmp(&b.unified).then(b.budget.cmp(&a.budget)));
    let fits = |d: &DevicePlacement, bytes: u64, largest: u64| d.used + bytes <= d.budget && largest <= d.max_alloc;

    if fp.output_bytes > 0 {
        if let Some(d) = devs.iter_mut().find(|d| fits(d, fp.output_bytes, fp.output_bytes)) {
            d.output_head = true;
            d.used += fp.output_bytes;
        }
    }
    let mut di = 0;
    for l in 0..fp.n_layers {
        let (b, mx) = (fp.layer_bytes[l], fp.layer_max_tensor[l]);
        if b == 0 {
            continue;
        }
        while di < devs.len() && !fits(&devs[di], b, mx) {
            di += 1;
        }
        if di == devs.len() {
            break;
        }
        devs[di].layers.push(l);
        devs[di].used += b;
    }
    let unit = fp.expert_unit_bytes(); // 0 for dense models: no expert slots
    let mut left = fp.n_layers * fp.n_experts;
    for d in devs.iter_mut() {
        let free = d.budget.saturating_sub(d.used);
        let slots = free.checked_div(unit).map_or(0, |s| s as usize).min(left);
        d.expert_slots = slots;
        d.used += slots as u64 * unit;
        left -= slots;
    }
    devs.retain(|d| d.output_head || !d.layers.is_empty() || d.expert_slots > 0);
    devs
}

pub fn plan(hw: &HwInfo, fp: &Footprint, req: &Request) -> Plan {
    let mut notes = Vec::new();
    let granted = grant(hw, &req.resources, &mut notes);
    let tier = classify(&granted);
    let (budget, threads) = (granted.ram, granted.threads);

    // Context: the tier's default, capped by training length, then shrunk until the KV cache
    // takes at most a quarter of the RAM grant (it grows with every token; weights do not).
    let tier_ctx = match tier {
        Tier::LowEnd => 2048,
        Tier::Standard => 4096,
        Tier::HighEnd => 8192,
    };
    let mut ctx = req.ctx.unwrap_or(tier_ctx).min(fp.train_ctx).max(16);
    let kv_cap = budget / 4;
    if fp.kv_bytes_per_token > 0 && fp.kv_bytes_per_token * ctx as u64 > kv_cap {
        let new_ctx = ((kv_cap / fp.kv_bytes_per_token) as usize).max(256).min(ctx);
        notes.push(format!("context reduced from {ctx} to {new_ctx} tokens so the KV cache fits the RAM grant"));
        ctx = new_ctx;
    }
    let kv_bytes = fp.kv_bytes_per_token * ctx as u64;
    let room = budget.saturating_sub(kv_bytes + 64 * MIB);

    let gpu = place_gpus(&granted, fp, room);
    // Weights on a discrete GPU leave RAM; on a unified one they still occupy it.
    let unit = fp.expert_unit_bytes();
    let on_discrete = |experts: bool| -> u64 {
        gpu.iter()
            .filter(|d| !d.unified)
            .map(|d| if experts { d.expert_slots as u64 * unit } else { d.used - d.expert_slots as u64 * unit })
            .sum()
    };
    let unified_experts: u64 = gpu.iter().filter(|d| d.unified).map(|d| d.expert_slots as u64 * unit).sum();
    let dense_ram = fp.dense_bytes.saturating_sub(on_discrete(false));
    let experts_ram = fp.expert_bytes.saturating_sub(on_discrete(true));

    let dense_resident = dense_ram <= room;
    if !dense_resident {
        notes.push(format!(
            "dense weights left for RAM ({}) exceed the {} available for them: they stay memory-mapped and are \
             paged from storage, so speed is bounded by disk read bandwidth",
            fmt_bytes(dense_ram),
            fmt_bytes(room)
        ));
    }
    let prefault_dense = dense_resident && tier != Tier::LowEnd && dense_ram <= room / 2;

    let mode = req.mode.unwrap_or(Mode::Auto);
    let experts = if !fp.is_moe() {
        if mode == Mode::Stream {
            notes.push("--mode stream ignored: the model has no routed experts".into());
        }
        ExpertPlacement::None
    } else if experts_ram == 0 && mode != Mode::Stream {
        ExpertPlacement::Resident // every expert is on a GPU
    } else {
        // experts_ram already counts experts held by an integrated GPU (their copy lives in RAM)
        let all_fit = dense_ram + experts_ram <= room;
        let stream = match mode {
            Mode::Resident => false,
            Mode::Stream => true,
            Mode::Auto => !all_fit,
        };
        if !stream {
            if !all_fit {
                notes.push("--mode resident on a model larger than the RAM grant: the OS will page experts in and out".into());
            }
            ExpertPlacement::Resident
        } else {
            // One token's experts for every layer would avoid re-reading within a token, but the
            // grant always wins: below that the cache still works, experts are just re-read.
            let floor = unit * (fp.n_layers * fp.n_experts_used.max(1)) as u64;
            let available = room.saturating_sub(dense_ram + unified_experts);
            let cache = match req.expert_cache {
                Some(c) if c > available => {
                    clamp_note(&mut notes, "expert cache", fmt_bytes(c), fmt_bytes(available));
                    available
                }
                Some(c) => c,
                None => available,
            };
            if cache < floor {
                notes.push(format!(
                    "expert cache {} is below one token's experts ({}): every token will read experts from disk",
                    fmt_bytes(cache),
                    fmt_bytes(floor)
                ));
            }
            ExpertPlacement::Streamed {
                cache_bytes: cache,
                pin_bytes: cache / 2,
                io_threads: granted.io_threads,
                prefetch: !req.no_prefetch,
            }
        }
    };

    if granted.gpus.is_empty() && !hw.compute_gpus.is_empty() {
        notes.push("GPUs are available but excluded by the resource limits; running on the CPU".into());
    } else if hw.compute_gpus.is_empty() && !hw.gpus.is_empty() {
        notes.push(
            "a GPU is present but no OpenCL driver exposes it, so it cannot be used; install the vendor's \
             OpenCL driver (NVIDIA driver, AMD ROCm/Adrenalin, Intel compute-runtime, Mesa rusticl)"
                .into(),
        );
    }
    let gpu_layers = fp.layer_bytes.iter().filter(|&&b| b > 0).count();
    let placed: usize = gpu.iter().map(|d| d.layers.len()).sum();
    if !gpu.is_empty() && placed < gpu_layers {
        notes.push(format!("{placed} of {gpu_layers} layers fit in GPU memory; the others run on the CPU"));
    }
    if tier == Tier::LowEnd {
        notes.push("low-end grant: minimal memory first, speed second".into());
    }

    Plan {
        tier,
        granted,
        budget,
        threads,
        ctx,
        kv_bytes,
        dense_resident,
        prefault_dense,
        experts,
        gpu,
        active_bytes_per_token: fp.active_bytes_per_token(),
        notes,
    }
}

impl Plan {
    pub fn report(&self, fp: &Footprint, hw: &HwInfo) -> String {
        let g = &self.granted;
        let mut s = format!(
            "Resources       : {}\nCPU threads     : {} of {}\nRAM             : {} of {} available\nGPUs            : {} of {}{}\nStorage I/O     : {} parallel reads of {}\n",
            if g.custom { "custom (limits can only reduce)" } else { "all detected (default)" },
            g.threads,
            hw.logical_cpus,
            fmt_bytes(g.ram),
            fmt_bytes(hw.available_ram),
            g.gpus.len(),
            hw.compute_gpus.len(),
            g.gpus.iter().map(|d| format!(", #{} {} of VRAM", d.index, fmt_bytes(d.budget))).collect::<String>(),
            g.io_threads,
            hw.logical_cpus,
        );
        s += &format!(
            "Tier            : {:?}\nContext         : {} tokens (KV cache {})\nDense in RAM    : {}\n",
            self.tier,
            self.ctx,
            fmt_bytes(self.kv_bytes),
            if self.dense_resident {
                if self.prefault_dense {
                    "resident via mmap, prefaulted at load"
                } else {
                    "resident via mmap"
                }
            } else {
                "paged from storage via mmap"
            },
        );
        for d in &self.gpu {
            s += &format!(
                "GPU #{} {}: {} of {} VRAM{}; {}{} layers{}\n",
                d.index,
                d.name,
                fmt_bytes(d.used),
                fmt_bytes(d.budget),
                if d.unified { " (shared RAM)" } else { "" },
                if d.output_head { "output head + " } else { "" },
                d.layers.len(),
                if d.expert_slots > 0 { format!(" + {} experts", d.expert_slots) } else { String::new() }
            );
        }
        s += &match &self.experts {
            ExpertPlacement::None => "Experts         : dense model\n".to_string(),
            ExpertPlacement::Resident => format!(
                "Experts         : {} x {} layers, {} total, resident (GPU / mmap)\n",
                fp.n_experts,
                fp.n_layers,
                fmt_bytes(fp.expert_bytes)
            ),
            ExpertPlacement::Streamed { cache_bytes, pin_bytes, io_threads, prefetch } => format!(
                "Experts         : {} x {} layers, {} total; those not on a GPU are STREAMED: cache {} (up to {} \
                 pinned from usage history), {} I/O threads, prefetch {}\n",
                fp.n_experts,
                fp.n_layers,
                fmt_bytes(fp.expert_bytes),
                fmt_bytes(*cache_bytes),
                fmt_bytes(*pin_bytes),
                io_threads,
                if *prefetch { "on" } else { "off" }
            ),
        };
        s += &format!("Bytes per token : {} of weights touched per generated token\n", fmt_bytes(self.active_bytes_per_token));
        for n in &self.notes {
            s += &format!("note: {n}\n");
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::GpuDevice;

    fn hw(ram_gib: u64, cores: usize) -> HwInfo {
        HwInfo {
            os: "linux",
            arch: "x86_64",
            logical_cpus: cores * 2,
            physical_cpus: cores,
            cpu_features: vec![],
            kernel_simd: "scalar".into(),
            total_ram: ram_gib * GIB,
            available_ram: ram_gib * GIB * 3 / 4,
            gpus: vec![],
            compute_gpus: vec![],
            gpu_runtime: String::new(),
        }
    }

    fn gpu(index: usize, gib: u64, unified: bool) -> GpuDevice {
        GpuDevice {
            index,
            name: format!("gpu{index}"),
            global_mem: gib * GIB,
            max_alloc: gib * GIB / 2,
            unified_memory: unified,
            compute_units: 32,
        }
    }

    fn dense(layers: usize, layer_mib: u64, out_mib: u64) -> Footprint {
        Footprint {
            dense_bytes: (layers as u64 * layer_mib + 2 * out_mib) * MIB,
            n_layers: layers,
            kv_bytes_per_token: 64 * 1024,
            train_ctx: 4096,
            layer_bytes: vec![layer_mib * MIB; layers],
            layer_max_tensor: vec![layer_mib * MIB / 3; layers],
            output_bytes: out_mib * MIB,
            ..Default::default()
        }
    }

    fn moe(dense_gib: u64, expert_gib: u64) -> Footprint {
        Footprint {
            dense_bytes: dense_gib * GIB,
            expert_bytes: expert_gib * GIB,
            n_layers: 32,
            n_experts: 8,
            n_experts_used: 2,
            kv_bytes_per_token: 128 * 1024,
            train_ctx: 32768,
            layer_bytes: vec![dense_gib * GIB / 40; 32],
            layer_max_tensor: vec![dense_gib * GIB / 160; 32],
            output_bytes: dense_gib * GIB / 20,
        }
    }

    fn custom(l: Limits) -> Request {
        Request { resources: Resources::Custom(l), ..Default::default() }
    }

    #[test]
    fn default_grant_uses_everything_detected() {
        let mut h = hw(16, 8);
        h.compute_gpus = vec![gpu(0, 8, false), gpu(1, 4, false)];
        let mut notes = vec![];
        let g = grant(&h, &Resources::All, &mut notes);
        assert!(!g.custom);
        assert_eq!(g.threads, 16, "all logical CPUs");
        assert_eq!(g.ram, h.available_ram - ram_reserve(h.available_ram));
        assert_eq!(g.gpus.len(), 2, "every GPU");
        assert_eq!(g.gpus[0].budget, 8 * GIB - vram_reserve(8 * GIB));
        assert_eq!(g.io_threads, 16, "one storage read per CPU thread");
        assert!(notes.is_empty());
    }

    #[test]
    fn custom_limits_only_reduce() {
        let mut h = hw(16, 8);
        h.compute_gpus = vec![gpu(0, 8, false), gpu(1, 4, false)];
        let all = grant(&h, &Resources::All, &mut vec![]);
        // more than the machine has: clamped to the default, with a note per clamp
        let mut notes = vec![];
        let big = Limits {
            threads: Some(1000),
            ram: Some(1 << 50),
            vram: Some(1 << 50),
            io_threads: Some(1000),
            ..Default::default()
        };
        let g = grant(&h, &Resources::Custom(big), &mut notes);
        assert_eq!((g.threads, g.ram, g.io_threads), (all.threads, all.ram, all.io_threads));
        assert_eq!(g.gpus, all.gpus);
        assert_eq!(notes.len(), 5, "{notes:?}");
        // less: honoured
        let small = Limits {
            threads: Some(2),
            ram: Some(3 * GIB),
            vram: Some(GIB),
            gpus: Some(vec![1, 7]),
            no_gpu: false,
            io_threads: Some(1),
        };
        let mut notes = vec![];
        let g = grant(&h, &Resources::Custom(small), &mut notes);
        assert_eq!((g.threads, g.ram, g.io_threads), (2, 3 * GIB, 1));
        assert_eq!(g.gpus.len(), 1);
        assert_eq!((g.gpus[0].index, g.gpus[0].budget), (1, GIB));
        assert!(notes.iter().any(|n| n.contains("#7")));
        // none
        let g = grant(&h, &Resources::Custom(Limits { no_gpu: true, ..Default::default() }), &mut vec![]);
        assert!(g.gpus.is_empty());
    }

    #[test]
    fn every_custom_grant_is_within_the_default() {
        let mut h = hw(32, 8);
        h.compute_gpus = vec![gpu(0, 12, false)];
        let all = grant(&h, &Resources::All, &mut vec![]);
        for t in [None, Some(1), Some(8), Some(64)] {
            for r in [None, Some(GIB), Some(1u64 << 45)] {
                for v in [None, Some(GIB), Some(1u64 << 45)] {
                    let l = Limits { threads: t, ram: r, vram: v, io_threads: t, ..Default::default() };
                    let g = grant(&h, &Resources::Custom(l), &mut vec![]);
                    assert!(g.threads <= all.threads && g.ram <= all.ram && g.io_threads <= all.io_threads);
                    assert!(g.gpus.iter().zip(&all.gpus).all(|(a, b)| a.budget <= b.budget));
                }
            }
        }
    }

    #[test]
    fn gpus_are_used_by_default_and_filled_in_order() {
        let mut h = hw(32, 8);
        h.compute_gpus = vec![gpu(0, 2, false), gpu(1, 2, false)];
        let fp = dense(40, 100, 200);
        let p = plan(&h, &fp, &Request::default());
        assert_eq!(p.gpu.len(), 2);
        assert!(p.gpu[0].output_head);
        let layers: Vec<usize> = p.gpu.iter().flat_map(|d| d.layers.clone()).collect();
        assert_eq!(layers, (0..layers.len()).collect::<Vec<_>>(), "contiguous, in order");
        assert!(layers.len() >= 30 && layers.len() < 40, "{}", layers.len());
        assert!(p.gpu.iter().all(|d| d.used <= d.budget));
        assert!(p.notes.iter().any(|n| n.contains("layers fit in GPU memory")));
    }

    #[test]
    fn strongest_gpu_is_filled_first() {
        let mut h = hw(32, 8);
        // enumeration order: integrated, small discrete, big discrete
        h.compute_gpus = vec![gpu(0, 16, true), gpu(1, 4, false), gpu(2, 8, false)];
        let p = plan(&h, &dense(64, 200, 300), &Request::default());
        let order: Vec<usize> = p.gpu.iter().map(|d| d.index).collect();
        assert_eq!(order, vec![2, 1, 0], "discrete by size, then integrated");
        assert!(p.gpu[0].output_head && p.gpu[0].layers[0] == 0);
    }

    #[test]
    fn whole_model_on_a_big_gpu_and_none_when_excluded() {
        let mut h = hw(32, 8);
        h.compute_gpus = vec![gpu(0, 24, false)];
        let fp = dense(32, 100, 250);
        let p = plan(&h, &fp, &Request::default());
        assert_eq!(p.gpu[0].layers.len(), 32);
        assert!(p.gpu[0].output_head);
        let p = plan(&h, &fp, &custom(Limits { no_gpu: true, ..Default::default() }));
        assert!(p.gpu.is_empty());
        assert!(p.notes.iter().any(|n| n.contains("excluded by the resource limits")));
        // a VRAM limit moves layers back to the CPU, never the other way
        let p = plan(&h, &fp, &custom(Limits { vram: Some(GIB), ..Default::default() }));
        assert!(p.gpu[0].used <= GIB && p.gpu[0].layers.len() < 32);
    }

    #[test]
    fn gpu_holds_experts_and_relieves_ram() {
        let mut h = hw(16, 8);
        let fp = moe(2, 40);
        assert!(matches!(plan(&h, &fp, &Request::default()).experts, ExpertPlacement::Streamed { .. }));
        h.compute_gpus = vec![gpu(0, 24, false)];
        let p = plan(&h, &fp, &Request::default());
        assert_eq!(p.gpu[0].layers.len(), 32);
        assert!(p.gpu[0].expert_slots > 100, "{}", p.gpu[0].expert_slots);
        assert!(p.gpu[0].used <= p.gpu[0].budget);
    }

    #[test]
    fn big_moe_on_small_laptop_streams_within_budget() {
        let p = plan(&hw(16, 8), &moe(2, 85), &Request::default());
        match p.experts {
            ExpertPlacement::Streamed { cache_bytes, .. } => assert!(cache_bytes + p.kv_bytes + 2 * GIB <= p.budget, "{p:?}"),
            other => panic!("expected streaming, got {other:?}"),
        }
        assert!(p.dense_resident);
    }

    #[test]
    fn plans_never_exceed_the_ram_grant() {
        // Sweep machines x models x limits: whatever is planned to live in RAM (KV cache, dense
        // weights when resident, expert cache, resident experts) fits the grant.
        for (ram, cores) in [(4, 2), (8, 4), (16, 8), (32, 8), (64, 16)] {
            for (dense_gib, expert_gib) in [(1, 0), (2, 20), (2, 85), (4, 200), (8, 400)] {
                for limit in [None, Some(GIB), Some(3 * GIB)] {
                    let mut fp = moe(dense_gib, expert_gib);
                    if expert_gib == 0 {
                        fp.n_experts = 0;
                    }
                    let req = match limit {
                        Some(r) => custom(Limits { ram: Some(r), ..Default::default() }),
                        None => Request::default(),
                    };
                    let p = plan(&hw(ram, cores), &fp, &req);
                    let dense = if p.dense_resident { fp.dense_bytes } else { 0 };
                    let cache = match p.experts {
                        ExpertPlacement::Streamed { cache_bytes, .. } => cache_bytes,
                        _ => 0,
                    };
                    let resident_experts = if p.experts == ExpertPlacement::Resident { fp.expert_bytes } else { 0 };
                    let total = p.kv_bytes + dense + cache + resident_experts;
                    assert!(
                        total <= p.budget,
                        "{ram} GiB / {cores} cores, model {dense_gib}+{expert_gib} GiB, limit {limit:?}: \
                         plans {total} bytes in a {} byte grant\n{p:?}",
                        p.budget
                    );
                    assert!(cache + p.kv_bytes <= p.budget, "expert cache alone exceeds the grant: {p:?}");
                }
            }
        }
    }

    #[test]
    fn ram_limit_forces_streaming_that_the_default_would_not() {
        let h = hw(64, 16);
        let fp = moe(2, 20);
        assert_eq!(plan(&h, &fp, &Request::default()).experts, ExpertPlacement::Resident);
        let p = plan(&h, &fp, &custom(Limits { ram: Some(8 * GIB), ..Default::default() }));
        assert!(matches!(p.experts, ExpertPlacement::Streamed { .. }));
        assert_eq!(p.budget, 8 * GIB);
    }

    #[test]
    fn storage_io_follows_the_grant() {
        let fp = moe(2, 85);
        let io = |req: &Request| match plan(&hw(16, 8), &fp, req).experts {
            ExpertPlacement::Streamed { io_threads, .. } => io_threads,
            other => panic!("expected streaming, got {other:?}"),
        };
        assert_eq!(io(&Request::default()), 16, "all of it by default");
        assert_eq!(io(&custom(Limits { io_threads: Some(3), ..Default::default() })), 3);
        assert_eq!(io(&custom(Limits { io_threads: Some(500), ..Default::default() })), 16, "clamped");
    }

    #[test]
    fn integrated_gpu_experts_are_counted_once() {
        // 14 GiB of experts on an integrated GPU in a ~22 GiB grant: counted once they fit,
        // counted twice (GPU copy + RAM) they would not
        let mut h = hw(32, 8);
        h.compute_gpus = vec![gpu(0, 32, true)];
        let fp = moe(1, 14);
        let p = plan(&h, &fp, &Request::default());
        assert!(p.gpu[0].expert_slots > 0);
        assert_eq!(p.experts, ExpertPlacement::Resident, "{:?}", p.notes);
    }

    #[test]
    fn context_shrinks_before_failing() {
        let mut fp = moe(1, 0);
        fp.n_experts = 0;
        fp.kv_bytes_per_token = 1 << 20;
        let p = plan(&hw(8, 4), &fp, &Request { ctx: Some(32768), ..Default::default() });
        assert!(p.kv_bytes <= p.budget / 4 || p.ctx == 256);
        assert!(p.notes.iter().any(|n| n.contains("context reduced")));
    }

    #[test]
    fn expert_tensor_names() {
        assert!(is_expert_tensor("blk.3.ffn_up_exps.weight"));
        assert!(is_expert_tensor("blk.3.ffn_down.7.weight"));
        assert!(!is_expert_tensor("blk.3.ffn_down.weight"));
        assert!(!is_expert_tensor("blk.3.ffn_gate_inp.weight"));
        assert_eq!(layer_of("blk.12.attn_q.weight"), Some(12));
        assert_eq!(layer_of("output.weight"), None);
    }
}
