//! The llama-architecture model (Llama 1/2, TinyLlama, Mistral, Mixtral and other GGUF files
//! with `general.architecture = llama`), dense or Mixture-of-Experts.
//!
//! One forward path serves prefill and decode: `forward` takes a batch of consecutive tokens,
//! so a prompt of n tokens reads every weight once instead of n times, and a decode step is
//! the n = 1 case of the same code. Correctness is pinned by the fixture tests against the
//! NumPy oracle in tools/zxref.py.
use crate::bail;
use crate::error::{Error, Result};
use crate::experts::{rank_by_usage, read_usage, ExpertMat, LayerExperts, StatsSnapshot, StreamConfig, StreamStore};
use crate::ffi;
use crate::gguf::{type_name, Gguf};
use crate::gpu::{GMat, Gpu, GpuJob};
use crate::planner::{is_expert_tensor, DevicePlacement, ExpertPlacement};
use crate::pool::{split, SendConstPtr, SendPtr, ThreadPool};
use memmap2::Mmap;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct Config {
    pub arch: String,
    pub n_vocab: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub ff: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub train_ctx: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Config> {
        let arch = g.architecture().to_string();
        if arch != "llama" {
            bail!(
                "architecture '{arch}' is not supported yet. Supported: 'llama' (Llama 1/2, TinyLlama, Mistral, \
                 Mixtral and other llama-architecture GGUFs). See docs/ROADMAP.md"
            );
        }
        let key = |k: &str| format!("{arch}.{k}");
        let req = |k: &str| {
            g.get_u64(&key(k)).map(|v| v as usize).ok_or_else(|| Error(format!("GGUF metadata is missing {}", key(k))))
        };
        let dim = req("embedding_length")?;
        let n_layers = req("block_count")?;
        let n_heads = req("attention.head_count")?;
        let n_kv_heads = g.get_u64(&key("attention.head_count_kv")).map(|v| v as usize).unwrap_or(n_heads);
        if n_heads == 0 || n_kv_heads == 0 || dim % n_heads != 0 || n_heads % n_kv_heads != 0 {
            bail!("inconsistent attention shape: dim {dim}, {n_heads} heads, {n_kv_heads} kv heads");
        }
        let head_dim = dim / n_heads;
        if head_dim > 512 || head_dim % 2 != 0 {
            bail!("head dimension {head_dim} not supported (must be even and <= 512)");
        }
        if let Some(t) = g.get_str(&key("rope.scaling.type")) {
            if t != "none" {
                bail!("RoPE scaling '{t}' is not implemented yet; refusing to run with silently wrong positions");
            }
        }
        if g.tensor("rope_freqs.weight").is_some() {
            bail!("per-dimension RoPE frequencies (Llama 3.1 style) are not implemented yet");
        }
        let n_vocab = g
            .tensor("token_embd.weight")
            .map(|t| t.rows())
            .ok_or_else(|| Error("GGUF has no token_embd.weight".into()))?;
        Ok(Config {
            n_vocab,
            dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            n_rot: g.get_u64(&key("rope.dimension_count")).map(|v| v as usize).unwrap_or(head_dim).min(head_dim),
            ff: req("feed_forward_length")?,
            eps: g.get_f64(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-5) as f32,
            rope_base: g.get_f64(&key("rope.freq_base")).unwrap_or(10000.0) as f32,
            train_ctx: g.get_u64(&key("context_length")).map(|v| v as usize).unwrap_or(2048),
            n_experts: g.get_u64(&key("expert_count")).unwrap_or(0) as usize,
            n_experts_used: g.get_u64(&key("expert_used_count")).unwrap_or(0) as usize,
            arch,
        })
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

/// A row-major matrix inside the memory map (or another buffer that outlives its use).
#[derive(Clone, Copy)]
struct MatRef {
    ptr: *const u8,
    ty: u32,
    rows: usize,
    cols: usize,
}
// SAFETY: points into read-only memory (the mmap or an Arc'd buffer) that outlives every use.
unsafe impl Send for MatRef {}
unsafe impl Sync for MatRef {}

impl MatRef {
    fn from_slice(b: &[u8], ty: u32, rows: usize, cols: usize) -> MatRef {
        assert!(b.len() >= rows * ffi::row_bytes(ty, cols), "matrix buffer too short");
        MatRef { ptr: b.as_ptr(), ty, rows, cols }
    }
    /// The whole matrix.
    fn bytes(&self) -> &[u8] {
        // SAFETY: from_slice / bind checked that rows * row_bytes bytes are valid.
        unsafe { std::slice::from_raw_parts(self.ptr, self.rows * ffi::row_bytes(self.ty, self.cols)) }
    }
    fn row(&self, r: usize) -> &[u8] {
        assert!(r < self.rows);
        let rb = ffi::row_bytes(self.ty, self.cols);
        // SAFETY: from_slice / bind checked that rows * rb bytes are valid.
        unsafe { std::slice::from_raw_parts(self.ptr.add(r * rb), rb) }
    }
}

enum Ffn {
    Dense { gate: MatRef, up: MatRef, down: MatRef },
    Moe { router: MatRef, ex: LayerExperts },
}

struct Layer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    wq: MatRef,
    wk: MatRef,
    wv: MatRef,
    wo: MatRef,
    ffn: Ffn,
    /// Copies of this layer's matrices in GPU memory, when the plan put the layer on a GPU.
    gpu: Option<GpuLayer>,
}

struct GpuLayer {
    dev: usize,
    wq: GMat,
    wk: GMat,
    wv: GMat,
    wo: GMat,
    /// gate, up, down (dense FFN layers only)
    ffn: Option<[GMat; 3]>,
}

enum ExpertSource {
    Mapped,
    Streamed(StreamStore),
}

#[derive(Debug, Clone)]
pub struct LoadOptions {
    pub placement: ExpertPlacement,
    pub prefault_dense: bool,
    /// Where routing usage is persisted (streamed experts only).
    pub usage_file: Option<PathBuf>,
    /// What each GPU holds (from the plan). Empty: CPU only.
    pub gpu: Vec<DevicePlacement>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions { placement: ExpertPlacement::Resident, prefault_dense: false, usage_file: None, gpu: Vec::new() }
    }
}

pub struct Model {
    pub cfg: Config,
    pub path: PathBuf,
    map: Arc<Mmap>,
    embd: MatRef,
    out_norm: Vec<f32>,
    output: MatRef,
    layers: Vec<Layer>,
    experts: ExpertSource,
    prefetch: bool,
    gpus: Vec<Gpu>,
    gpu_out: Option<(usize, GMat)>,
    /// (layer, expert) -> (device, [gate, up, down])
    gpu_experts: HashMap<(usize, usize), (usize, [GMat; 3])>,
    /// Cleared when a device fails at run time; from then on its work runs on the CPU, which
    /// can always reach every weight through the memory map.
    gpu_ok: Vec<AtomicBool>,
    /// What happened while loading (e.g. a GPU that could not be used).
    pub notes: Vec<String>,
}

/// KV cache and position of one conversation.
pub struct Session {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    pub pos: usize,
    pub ctx: usize,
}

impl Session {
    pub fn reset(&mut self) {
        self.pos = 0;
    }
}

fn unsupported(name: &str, ty: u32) -> Error {
    Error(format!(
        "tensor {name} is {}, which the kernels cannot compute with yet (supported: F32, F16, Q8_0, Q4_0). \
         Convert an F16/F32 GGUF with `zx quantize`, or see docs/ROADMAP.md for K-quants",
        type_name(ty)
    ))
}

fn bind(g: &Gguf, map: &Mmap, name: &str, rows: usize, cols: usize) -> Result<MatRef> {
    let t = g.tensor(name).ok_or_else(|| Error(format!("GGUF is missing tensor {name}")))?;
    if t.cols() != cols || t.rows() != rows {
        bail!("tensor {name} has shape {:?}, expected [{cols}, {rows}]", t.dims);
    }
    if !ffi::type_supported(t.ty) {
        return Err(unsupported(name, t.ty));
    }
    Ok(MatRef { ptr: map[t.offset as usize..].as_ptr(), ty: t.ty, rows, cols })
}

fn bind_vec(g: &Gguf, map: &Mmap, name: &str, n: usize) -> Result<Vec<f32>> {
    let t = g.tensor(name).ok_or_else(|| Error(format!("GGUF is missing tensor {name}")))?;
    if t.n_elems() != n as u64 || !(t.ty == ffi::F32 || t.ty == ffi::F16) {
        bail!("tensor {name}: expected {n} F32/F16 values, found {:?} {}", t.dims, type_name(t.ty));
    }
    let mut v = vec![0f32; n];
    ffi::dequant_row(&map[t.offset as usize..(t.offset + t.nbytes) as usize], t.ty, &mut v);
    Ok(v)
}

fn bind_experts(g: &Gguf, l: usize, kind: &str, ne: usize, rows: usize, cols: usize) -> Result<ExpertMat> {
    let merged = format!("blk.{l}.ffn_{kind}_exps.weight");
    let check_ty = |name: &str, ty: u32| if ffi::type_supported(ty) { Ok(()) } else { Err(unsupported(name, ty)) };
    if let Some(t) = g.tensor(&merged) {
        if t.dims != [cols as u64, rows as u64, ne as u64] {
            bail!("tensor {merged} has shape {:?}, expected [{cols}, {rows}, {ne}]", t.dims);
        }
        check_ty(&merged, t.ty)?;
        let bytes = (rows * ffi::row_bytes(t.ty, cols)) as u64;
        let offsets = (0..ne as u64).map(|e| t.offset + e * bytes).collect();
        return Ok(ExpertMat { offsets, ty: t.ty, rows, cols, bytes });
    }
    // legacy layout: one tensor per expert
    let mut offsets = Vec::with_capacity(ne);
    let mut ty = None;
    for e in 0..ne {
        let name = format!("blk.{l}.ffn_{kind}.{e}.weight");
        let t = g.tensor(&name).ok_or_else(|| Error(format!("GGUF is missing {merged} (or legacy {name})")))?;
        if t.cols() != cols || t.rows() != rows {
            bail!("tensor {name} has shape {:?}, expected [{cols}, {rows}]", t.dims);
        }
        check_ty(&name, t.ty)?;
        if ty.is_some_and(|x| x != t.ty) {
            bail!("experts of layer {l} mix tensor types");
        }
        ty = Some(t.ty);
        offsets.push(t.offset);
    }
    let ty = ty.unwrap_or(ffi::F32);
    Ok(ExpertMat { offsets, ty, rows, cols, bytes: (rows * ffi::row_bytes(ty, cols)) as u64 })
}

impl Model {
    /// Maps and loads a GGUF file with explicit options (see `crate::load` for planned loading).
    pub fn load(path: &Path, opts: &LoadOptions) -> Result<Model> {
        let (map, g) = open_gguf(path)?;
        Model::from_parts(path, map, &g, opts)
    }

    pub fn from_parts(path: &Path, map: Arc<Mmap>, g: &Gguf, opts: &LoadOptions) -> Result<Model> {
        let cfg = Config::from_gguf(g)?;
        let (d, kvd, ff) = (cfg.dim, cfg.kv_dim(), cfg.ff);
        let embd = bind(g, &map, "token_embd.weight", cfg.n_vocab, d)?;
        let output = if g.tensor("output.weight").is_some() {
            bind(g, &map, "output.weight", cfg.n_vocab, d)?
        } else {
            embd // tied embeddings
        };
        let out_norm = bind_vec(g, &map, "output_norm.weight", d)?;
        let is_moe = cfg.n_experts > 0;
        if is_moe && (cfg.n_experts_used == 0 || cfg.n_experts_used > cfg.n_experts) {
            bail!("MoE model with {} experts but {} used per token", cfg.n_experts, cfg.n_experts_used);
        }
        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut all_experts = Vec::new();
        for l in 0..cfg.n_layers {
            let p = |s: &str| format!("blk.{l}.{s}.weight");
            let ffn = if is_moe {
                let ne = cfg.n_experts;
                let ex = LayerExperts {
                    gate: bind_experts(g, l, "gate", ne, ff, d)?,
                    up: bind_experts(g, l, "up", ne, ff, d)?,
                    down: bind_experts(g, l, "down", ne, d, ff)?,
                };
                all_experts.push(ex.clone());
                Ffn::Moe { router: bind(g, &map, &p("ffn_gate_inp"), ne, d)?, ex }
            } else {
                Ffn::Dense {
                    gate: bind(g, &map, &p("ffn_gate"), ff, d)?,
                    up: bind(g, &map, &p("ffn_up"), ff, d)?,
                    down: bind(g, &map, &p("ffn_down"), d, ff)?,
                }
            };
            layers.push(Layer {
                attn_norm: bind_vec(g, &map, &p("attn_norm"), d)?,
                ffn_norm: bind_vec(g, &map, &p("ffn_norm"), d)?,
                wq: bind(g, &map, &p("attn_q"), d, d)?,
                wk: bind(g, &map, &p("attn_k"), kvd, d)?,
                wv: bind(g, &map, &p("attn_v"), kvd, d)?,
                wo: bind(g, &map, &p("attn_output"), d, d)?,
                ffn,
                gpu: None,
            });
        }

        // GPUs: upload what the plan assigned. A device that cannot be opened, or runs out of
        // memory, keeps whatever it already holds; everything else stays on the CPU.
        let mut notes = Vec::new();
        let mut gpus: Vec<Gpu> = Vec::new();
        let mut gpu_out = None;
        let mut gpu_experts = HashMap::new();
        let ranked = if is_moe && opts.gpu.iter().any(|d| d.expert_slots > 0) {
            let usage = opts
                .usage_file
                .as_deref()
                .map(|u| read_usage(u, cfg.n_layers, cfg.n_experts))
                .unwrap_or_else(|| vec![0; cfg.n_layers * cfg.n_experts]);
            rank_by_usage(&usage, cfg.n_layers, cfg.n_experts)
        } else {
            Vec::new()
        };
        let mut next_expert = 0;
        for dp in &opts.gpu {
            let dev = match Gpu::open(dp.index) {
                Ok(dev) => dev,
                Err(e) => {
                    notes.push(format!("{e}; its share of the model runs on the CPU"));
                    continue;
                }
            };
            let di = gpus.len();
            let up = |m: &MatRef| dev.upload_mat(m.bytes(), m.ty, m.rows, m.cols);
            let mut failed: Option<String> = None;
            if dp.output_head {
                match up(&output) {
                    Ok(m) => gpu_out = Some((di, m)),
                    Err(e) => failed = Some(e.0),
                }
            }
            let mut n_layers = 0;
            for &l in &dp.layers {
                if failed.is_some() || l >= layers.len() {
                    break;
                }
                let ly = &layers[l];
                let uploaded = (|| -> Result<GpuLayer> {
                    let ffn = match &ly.ffn {
                        Ffn::Dense { gate, up: u, down } => Some([up(gate)?, up(u)?, up(down)?]),
                        Ffn::Moe { .. } => None,
                    };
                    Ok(GpuLayer { dev: di, wq: up(&ly.wq)?, wk: up(&ly.wk)?, wv: up(&ly.wv)?, wo: up(&ly.wo)?, ffn })
                })();
                match uploaded {
                    Ok(gl) => {
                        layers[l].gpu = Some(gl);
                        n_layers += 1;
                    }
                    Err(e) => failed = Some(e.0),
                }
            }
            let mut n_experts = 0;
            while n_experts < dp.expert_slots && next_expert < ranked.len() && failed.is_none() {
                let (l, e) = ranked[next_expert];
                next_expert += 1;
                let Ffn::Moe { ex, .. } = &layers[l].ffn else { continue };
                let mat = |m: &ExpertMat| {
                    let off = m.offsets[e] as usize;
                    dev.upload_mat(&map[off..off + m.bytes as usize], m.ty, m.rows, m.cols)
                };
                match (mat(&ex.gate), mat(&ex.up), mat(&ex.down)) {
                    (Ok(a), Ok(b), Ok(c)) => {
                        gpu_experts.insert((l, e), (di, [a, b, c]));
                        n_experts += 1;
                    }
                    (Err(err), _, _) | (_, Err(err), _) | (_, _, Err(err)) => failed = Some(err.0),
                }
            }
            if let Some(why) = failed {
                notes.push(format!(
                    "GPU #{} {} filled up earlier than planned ({why}); it holds {n_layers} layers and {n_experts} experts; the rest runs on the CPU",
                    dp.index, dev.device.name
                ));
            }
            gpus.push(dev);
        }
        let on_gpu: HashSet<(usize, usize)> = gpu_experts.keys().copied().collect();

        let (experts, prefetch) = match (&opts.placement, is_moe) {
            (ExpertPlacement::Streamed { cache_bytes, pin_bytes, io_threads, prefetch }, true) => (
                ExpertSource::Streamed(StreamStore::open(
                    path,
                    all_experts,
                    cfg.n_experts,
                    StreamConfig {
                        cache_bytes: *cache_bytes,
                        pin_bytes: *pin_bytes,
                        io_threads: *io_threads,
                        usage_path: opts.usage_file.clone(),
                    },
                    &on_gpu,
                )?),
                *prefetch,
            ),
            _ => (ExpertSource::Mapped, false),
        };

        if opts.prefault_dense {
            // Touch one byte per page of the dense weights so the first token does not pay for
            // page faults. Experts are left alone: their placement is the expert store's job.
            let mut sum = 0u8;
            for t in g.tensors.iter().filter(|t| !is_expert_tensor(&t.name)) {
                let s = &map[t.offset as usize..(t.offset + t.nbytes) as usize];
                for i in (0..s.len()).step_by(4096) {
                    sum = sum.wrapping_add(s[i]);
                }
            }
            std::hint::black_box(sum);
        }

        let gpu_ok = (0..gpus.len()).map(|_| AtomicBool::new(true)).collect();
        Ok(Model {
            gpu_ok,
            cfg,
            path: path.to_path_buf(),
            map,
            embd,
            out_norm,
            output,
            layers,
            experts,
            prefetch,
            gpus,
            gpu_out,
            gpu_experts,
            notes,
        })
    }

    pub fn new_session(&self, ctx: usize) -> Session {
        let n = ctx * self.cfg.kv_dim();
        Session {
            k: (0..self.cfg.n_layers).map(|_| vec![0f32; n]).collect(),
            v: (0..self.cfg.n_layers).map(|_| vec![0f32; n]).collect(),
            pos: 0,
            ctx,
        }
    }

    pub fn is_streaming(&self) -> bool {
        matches!(self.experts, ExpertSource::Streamed(_))
    }

    pub fn expert_stats(&self) -> Option<StatsSnapshot> {
        match &self.experts {
            ExpertSource::Streamed(s) => Some(s.stats()),
            ExpertSource::Mapped => None,
        }
    }

    /// One line per GPU in use: what it holds.
    pub fn gpu_summary(&self) -> Vec<String> {
        (0..self.gpus.len())
            .map(|di| {
                let layers = self.layers.iter().filter(|l| l.gpu.as_ref().is_some_and(|g| g.dev == di)).count();
                let experts = self.gpu_experts.values().filter(|(d, _)| *d == di).count();
                let head = matches!(&self.gpu_out, Some((d, _)) if *d == di);
                format!(
                    "GPU #{} {}: {}{} layers{}",
                    self.gpus[di].device.index,
                    self.gpus[di].device.name,
                    if head { "output head + " } else { "" },
                    layers,
                    if experts > 0 { format!(" + {experts} experts") } else { String::new() }
                )
            })
            .collect()
    }

    /// True if any GPU holds part of the model.
    pub fn uses_gpu(&self) -> bool {
        !self.gpus.is_empty()
    }

    /// GPUs still working (a device that failed at run time is no longer counted).
    pub fn healthy_gpus(&self) -> usize {
        self.gpu_ok.iter().filter(|b| b.load(Ordering::Relaxed)).count()
    }

    fn live(&self, dev: Option<usize>) -> Option<usize> {
        dev.filter(|&d| self.gpu_ok[d].load(Ordering::Relaxed))
    }

    fn gpu_failed(&self, d: usize, e: &Error) {
        if self.gpu_ok[d].swap(false, Ordering::Relaxed) {
            let dev = &self.gpus[d].device;
            eprintln!("[zx] GPU #{} {} failed ({e}); its share of the model continues on the CPU", dev.index, dev.name);
        }
    }

    /// Runs `f` on device `dev` if it is healthy. `false` means the caller must do the work on
    /// the CPU (no device, or the device just failed and has been retired).
    fn on_gpu(&self, dev: Option<usize>, f: impl FnOnce(&Gpu) -> Result<()>) -> bool {
        let Some(d) = self.live(dev) else { return false };
        match f(&self.gpus[d]) {
            Ok(()) => true,
            Err(e) => {
                self.gpu_failed(d, &e);
                false
            }
        }
    }

    pub fn save_usage(&self) -> Result<()> {
        match &self.experts {
            ExpertSource::Streamed(s) => s.save_usage(),
            ExpertSource::Mapped => Ok(()),
        }
    }

    /// Runs `tokens` (consecutive positions starting at `s.pos`) through the model and
    /// appends them to the session's KV cache. Returns the logits of the last token, or of
    /// every token (`n * n_vocab`) when `all_logits` is set.
    pub fn forward(&self, pool: &ThreadPool, s: &mut Session, tokens: &[u32], all_logits: bool) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let n = tokens.len();
        if n == 0 {
            bail!("forward called with no tokens");
        }
        if s.pos + n > s.ctx {
            bail!("context full: {} cached + {} new tokens exceeds the context of {}", s.pos, n, s.ctx);
        }
        let (d, hd, kvd, start) = (c.dim, c.head_dim, c.kv_dim(), s.pos);
        let mut x = vec![0f32; n * d];
        for (t, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            if tok >= c.n_vocab {
                bail!("token id {tok} is out of range (vocabulary of {})", c.n_vocab);
            }
            ffi::dequant_row(self.embd.row(tok), self.embd.ty, &mut x[t * d..(t + 1) * d]);
        }
        let mut h = vec![0f32; n * d];
        let mut q = vec![0f32; n * d];
        let mut k = vec![0f32; n * kvd];
        let mut v = vec![0f32; n * kvd];
        let mut att = vec![0f32; n * d];
        let mut tmp = vec![0f32; n * d];

        for (l, layer) in self.layers.iter().enumerate() {
            rmsnorm_rows(&mut h, &x, &layer.attn_norm, d, c.eps);
            let dev = layer.gpu.as_ref().map(|gl| gl.dev);
            let done = self.on_gpu(dev, |g| {
                let gl = layer.gpu.as_ref().expect("a device implies GPU weights");
                g.matmul_multi(&h, n, d, &[&gl.wq, &gl.wk, &gl.wv], &mut [&mut q[..], &mut k[..], &mut v[..]])
            });
            if !done {
                matmul(pool, layer.wq, &h, &mut q, n)?;
                matmul(pool, layer.wk, &h, &mut k, n)?;
                matmul(pool, layer.wv, &h, &mut v, n)?;
            }
            for t in 0..n {
                ffi::rope(&mut q[t * d..(t + 1) * d], c.n_heads, hd, c.n_rot, start + t, c.rope_base);
                ffi::rope(&mut k[t * kvd..(t + 1) * kvd], c.n_kv_heads, hd, c.n_rot, start + t, c.rope_base);
            }
            let base = start * kvd;
            s.k[l][base..base + n * kvd].copy_from_slice(&k);
            s.v[l][base..base + n * kvd].copy_from_slice(&v);
            self.attention(pool, &q, &s.k[l], &s.v[l], &mut att, start, n);
            let done = self.on_gpu(dev, |g| {
                let gl = layer.gpu.as_ref().expect("a device implies GPU weights");
                g.matmul_multi(&att, n, d, &[&gl.wo], &mut [&mut tmp[..]])
            });
            if !done {
                matmul(pool, layer.wo, &att, &mut tmp, n)?;
            }
            add(&mut x, &tmp);

            rmsnorm_rows(&mut h, &x, &layer.ffn_norm, d, c.eps);
            match &layer.ffn {
                Ffn::Dense { gate, up, down } => {
                    let fdev = layer.gpu.as_ref().filter(|gl| gl.ffn.is_some()).map(|gl| gl.dev);
                    let done = self.on_gpu(fdev, |g| {
                        let f = layer.gpu.as_ref().and_then(|gl| gl.ffn.as_ref()).expect("checked above");
                        let y = g.ffn_submit(&f[0], &f[1], &f[2], &h, n)?.wait()?;
                        tmp[..n * d].copy_from_slice(&y);
                        Ok(())
                    });
                    if !done {
                        let mut g = vec![0f32; n * c.ff];
                        let mut u = vec![0f32; n * c.ff];
                        matmul(pool, *gate, &h, &mut g, n)?;
                        matmul(pool, *up, &h, &mut u, n)?;
                        ffi::swiglu(&mut g, &u);
                        matmul(pool, *down, &g, &mut tmp, n)?;
                    }
                }
                Ffn::Moe { router, ex } => self.moe(pool, l, *router, ex, &h, &mut tmp, n)?,
            }
            add(&mut x, &tmp);
        }
        s.pos += n;

        let (first, count) = if all_logits { (0, n) } else { (n - 1, 1) };
        let mut hn = vec![0f32; count * d];
        rmsnorm_rows(&mut hn, &x[first * d..], &self.out_norm, d, c.eps);
        let mut logits = vec![0f32; count * c.n_vocab];
        let odev = self.gpu_out.as_ref().map(|(di, _)| *di);
        let done = self.on_gpu(odev, |g| {
            let (_, m) = self.gpu_out.as_ref().expect("a device implies GPU weights");
            g.matmul_multi(&hn, count, d, &[m], &mut [&mut logits[..]])
        });
        if !done {
            matmul(pool, self.output, &hn, &mut logits, count)?;
        }
        Ok(logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(&self, pool: &ThreadPool, q: &[f32], kc: &[f32], vc: &[f32], out: &mut [f32], start: usize, n: usize) {
        let c = &self.cfg;
        let (d, hd, kvd, heads) = (c.dim, c.head_dim, c.kv_dim(), c.n_heads);
        let group = c.n_heads / c.n_kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        assert!(kc.len() >= (start + n) * kvd && vc.len() >= (start + n) * kvd && out.len() >= n * d);
        let (qp, kp, vp, op) = (SendConstPtr(q.as_ptr()), SendConstPtr(kc.as_ptr()), SendConstPtr(vc.as_ptr()), SendPtr(out.as_mut_ptr()));
        let total = n * heads;
        let task = |i: usize, nt: usize| {
            let (a, b) = split(total, i, nt);
            for j in a..b {
                let (t, hh) = (j / heads, j % heads);
                let g = hh / group;
                // SAFETY: bounds asserted above; each (t, head) writes its own disjoint slice.
                unsafe {
                    ffi::attention_raw(
                        qp.get().add(t * d + hh * hd),
                        kp.get().add(g * hd),
                        vp.get().add(g * hd),
                        op.get().add(t * d + hh * hd),
                        start + t + 1,
                        hd,
                        kvd,
                        scale,
                    );
                }
            }
        };
        if total * (start + n) * hd < (1 << 15) {
            task(0, 1);
        } else {
            pool.run(task);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn moe(&self, pool: &ThreadPool, l: usize, router: MatRef, ex: &LayerExperts, h: &[f32], out: &mut [f32], n: usize) -> Result<()> {
        let c = &self.cfg;
        let (d, ne, k) = (c.dim, c.n_experts, c.n_experts_used);
        let mut logits = vec![0f32; n * ne];
        matmul(pool, router, h, &mut logits, n)?;
        let sel: Vec<Vec<(usize, f32)>> = (0..n).map(|t| top_k(&logits[t * ne..(t + 1) * ne], k)).collect();

        // Speculative I/O: guess the next layer's experts from this layer's input and start
        // reading them now. A wrong guess costs bandwidth, never correctness.
        if let ExpertSource::Streamed(store) = &self.experts {
            if self.prefetch {
                if let Some(Ffn::Moe { router: next, .. }) = self.layers.get(l + 1).map(|x| &x.ffn) {
                    let mut lg = vec![0f32; n * ne];
                    matmul(pool, *next, h, &mut lg, n)?;
                    let mut want: Vec<usize> =
                        (0..n).flat_map(|t| top_k(&lg[t * ne..(t + 1) * ne], k).into_iter().map(|(e, _)| e)).collect();
                    want.sort_unstable();
                    want.dedup();
                    want.retain(|&e| self.live(self.gpu_experts.get(&(l + 1, e)).map(|(di, _)| *di)).is_none());
                    store.prefetch(l + 1, &want);
                }
            }
        }

        // Group tokens by expert: a batch reads and runs each selected expert once.
        let mut groups: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ne];
        for (t, s) in sel.iter().enumerate() {
            for (rank, &(e, _)) in s.iter().enumerate() {
                groups[e].push((t, rank));
            }
        }
        let union: Vec<usize> = (0..ne).filter(|&e| !groups[e].is_empty()).collect();
        let gpu_of = |e: usize| self.live(self.gpu_experts.get(&(l, e)).map(|(di, _)| *di));
        let (on_gpu, on_cpu): (Vec<usize>, Vec<usize>) = union.iter().partition(|&&e| gpu_of(e).is_some());
        let ff = ex.gate.rows;
        let gather = |e: usize| -> Vec<f32> {
            let members = &groups[e];
            let mut xs = vec![0f32; members.len() * d];
            for (i, &(t, _)) in members.iter().enumerate() {
                xs[i * d..(i + 1) * d].copy_from_slice(&h[t * d..(t + 1) * d]);
            }
            xs
        };

        // Experts held by a GPU start first and run there while the CPU computes the others.
        // A device that fails here hands its experts back to the CPU (`fallback`).
        let mut jobs: Vec<(usize, usize, GpuJob)> = Vec::with_capacity(on_gpu.len());
        let mut fallback: Vec<usize> = Vec::new();
        for &e in &on_gpu {
            let (di, w) = &self.gpu_experts[&(l, e)];
            match self.live(Some(*di)).map(|di| self.gpus[di].ffn_submit(&w[0], &w[1], &w[2], &gather(e), groups[e].len())) {
                Some(Ok(job)) => jobs.push((e, *di, job)),
                Some(Err(err)) => {
                    self.gpu_failed(*di, &err);
                    fallback.push(e);
                }
                None => fallback.push(e),
            }
        }
        let cpu_expert = |e: usize, gate: &[u8], up: &[u8], down: &[u8]| -> Result<Vec<f32>> {
            let m = groups[e].len();
            let xs = gather(e);
            let mut g = vec![0f32; m * ff];
            let mut u = vec![0f32; m * ff];
            matmul(pool, MatRef::from_slice(gate, ex.gate.ty, ff, d), &xs, &mut g, m)?;
            matmul(pool, MatRef::from_slice(up, ex.up.ty, ff, d), &xs, &mut u, m)?;
            ffi::swiglu(&mut g, &u);
            let mut y = vec![0f32; m * d];
            matmul(pool, MatRef::from_slice(down, ex.down.ty, d, ff), &g, &mut y, m)?;
            Ok(y)
        };
        let mut outs: Vec<(usize, Vec<f32>)> = Vec::with_capacity(union.len());
        match &self.experts {
            ExpertSource::Streamed(store) => {
                store.note_use(l, &on_gpu);
                // Compute each expert as soon as it is available: cached ones immediately,
                // the rest while the loader threads are still reading.
                let rx = store.fetch(l, &on_cpu);
                for _ in 0..on_cpu.len() {
                    let msg = rx.recv().map_err(|_| Error("expert loader stopped unexpectedly".into()))?;
                    let (e, buf) = msg.map_err(Error)?;
                    outs.push((e, cpu_expert(e, &buf.gate[..], &buf.up[..], &buf.down[..])?));
                }
            }
            ExpertSource::Mapped => {
                for &e in &on_cpu {
                    outs.push((e, cpu_expert(e, self.mapped(&ex.gate, e), self.mapped(&ex.up, e), self.mapped(&ex.down, e))?));
                }
            }
        }
        for (e, di, job) in jobs {
            match job.wait() {
                Ok(y) => outs.push((e, y)),
                Err(err) => {
                    self.gpu_failed(di, &err);
                    fallback.push(e);
                }
            }
        }
        for e in fallback {
            outs.push((e, cpu_expert(e, self.mapped(&ex.gate, e), self.mapped(&ex.up, e), self.mapped(&ex.down, e))?));
        }
        let mut res = vec![0f32; n * k * d];
        for (e, y) in &outs {
            for (i, &(t, rank)) in groups[*e].iter().enumerate() {
                let o = (t * k + rank) * d;
                res[o..o + d].copy_from_slice(&y[i * d..(i + 1) * d]);
            }
        }
        // Combine in a fixed order (token, rank), independent of arrival order, so results are
        // bit-identical whether experts came from RAM or storage (a GPU sums in a different order, so
        // GPU-held experts agree with the CPU to float rounding, ~1e-6 relative).
        out[..n * d].fill(0.0);
        for (t, s) in sel.iter().enumerate() {
            for (rank, &(_, w)) in s.iter().enumerate() {
                let o = (t * k + rank) * d;
                ffi::axpy(&mut out[t * d..(t + 1) * d], &res[o..o + d], w);
            }
        }
        Ok(())
    }

    fn mapped(&self, m: &ExpertMat, e: usize) -> &[u8] {
        let off = m.offsets[e] as usize;
        &self.map[off..off + m.bytes as usize]
    }
}

pub fn open_gguf(path: &Path) -> Result<(Arc<Mmap>, Gguf)> {
    let file = std::fs::File::open(path).map_err(|e| Error(format!("cannot open {}: {e}", path.display())))?;
    // SAFETY: the file is opened read-only; modifying it while ZEngineX runs is unsupported,
    // as with every mmap-based inference engine.
    let map = unsafe { Mmap::map(&file) }.map_err(|e| Error(format!("cannot map {}: {e}", path.display())))?;
    let g = Gguf::parse(&map)?;
    Ok((Arc::new(map), g))
}

/// Router: softmax over all experts, keep the top `k`, renormalize (Mixtral semantics).
fn top_k(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut p = logits.to_vec();
    ffi::softmax(&mut p);
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    idx.truncate(k);
    let sum: f32 = idx.iter().map(|&i| p[i]).sum();
    idx.into_iter().map(|i| (i, p[i] / sum)).collect()
}

fn rmsnorm_rows(out: &mut [f32], x: &[f32], w: &[f32], d: usize, eps: f32) {
    for (o, xi) in out.chunks_exact_mut(d).zip(x.chunks_exact(d)) {
        ffi::rmsnorm(o, xi, w, eps);
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += *b;
    }
}

/// Y[t, r] = W[r] . X[t] for every row, split across the pool by rows. Each output element is
/// computed by one thread in a fixed order, so the result does not depend on the thread count.
fn matmul(pool: &ThreadPool, w: MatRef, x: &[f32], y: &mut [f32], n: usize) -> Result<()> {
    let (rows, cols, ty) = (w.rows, w.cols, w.ty);
    assert!(x.len() >= n * cols && y.len() >= n * rows, "matmul: buffers too small");
    if pool.threads() == 1 || rows * cols * n < (1 << 16) {
        // SAFETY: sizes asserted; single thread.
        if !unsafe { ffi::matmul_raw(w.ptr, ty, x.as_ptr(), y.as_mut_ptr(), cols, rows, 0, rows, n) } {
            bail!("matmul failed for type {}", type_name(ty));
        }
        return Ok(());
    }
    let (wp, xp, yp) = (SendConstPtr(w.ptr), SendConstPtr(x.as_ptr()), SendPtr(y.as_mut_ptr()));
    let failed = AtomicBool::new(false);
    pool.run(|i, nt| {
        let (r0, r1) = split(rows, i, nt);
        // SAFETY: sizes asserted; threads write disjoint row ranges.
        if r0 < r1 && !unsafe { ffi::matmul_raw(wp.get(), ty, xp.get(), yp.get(), cols, rows, r0, r1, n) } {
            failed.store(true, Ordering::Relaxed);
        }
    });
    if failed.load(Ordering::Relaxed) {
        bail!("matmul failed for type {}", type_name(ty));
    }
    Ok(())
}
