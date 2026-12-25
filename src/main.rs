//! `zx`: the ZEngineX command line.
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Instant;
use zenginex::error::{Error, Result};
use zenginex::hw::{fmt_bytes, GIB, MIB};
use zenginex::planner::{Footprint, Limits, Mode, Request, Resources};
use zenginex::sampler::Sampler;
use zenginex::tokenizer::Utf8Stream;
use zenginex::{bail, bench, ffi, gguf, hw, model, planner, quality, quantize};

const HELP: &str = "ZEngineX (zx) — adaptive LLM inference on the hardware you already own

USAGE:
  zx info                                   hardware report and what this build supports
  zx inspect  MODEL.gguf                    metadata, tensor types, dense/expert footprint
  zx plan     MODEL.gguf [PLAN]             how this machine would run the model
  zx run      MODEL.gguf -p TEXT [GEN] [PLAN]
  zx bench    MODEL.gguf [--prompt-tokens 128] [--gen 32] [--json FILE] [PLAN]
  zx quantize IN.gguf OUT.gguf --type q8_0|q4_0|f16 [--pure]
  zx ppl      MODEL.gguf (--text-file F | --text S) [--max-tokens 512] [PLAN]
  zx compare  REF.gguf TEST.gguf (--text-file F | --text S) [--max-tokens 512] [PLAN]

GEN:   -n N (default 128)  --temp T (0 = greedy, default 0.7)  --top-k K (40)  --top-p P (0.95)
       --seed S  --prompt-file F  --tokens 1,2,3  --no-bos  --stats
PLAN:  --ctx N  --mode auto|resident|stream  --expert-cache-mb MB  --no-prefetch

RESOURCES
  Default mode (--resources all): everything detected is used — every CPU thread, the
  available RAM (minus a small OS reserve), every usable GPU with its memory (minus a driver
  reserve), and one parallel storage read per CPU thread.
  Custom mode (--resources custom, or implied by any limit below) caps each resource. A limit
  can only reduce what was detected: a larger value is clamped to it, with a note.
  --max-threads N            CPU threads                     (alias: --threads, -t)
  --max-ram GIB              RAM                             (alias: --mem-budget)
  --gpus 0,2 | --no-gpu      which GPUs (indices from `zx info`), or none
  --max-vram GIB             memory per GPU
  --max-io-threads N         parallel storage reads (streamed MoE experts)
";

const SWITCHES: &[&str] = &["no-bos", "pure", "no-prefetch", "stats", "help", "no-gpu"];

struct Args {
    pos: Vec<String>,
    opts: HashMap<String, String>,
    flags: HashSet<String>,
}

impl Args {
    fn parse(raw: impl Iterator<Item = String>) -> Result<Args> {
        let mut a = Args { pos: Vec::new(), opts: HashMap::new(), flags: HashSet::new() };
        let mut it = raw;
        while let Some(s) = it.next() {
            let name = match s.as_str() {
                "-p" => "prompt".to_string(),
                "-n" => "n".to_string(),
                "-t" => "threads".to_string(),
                "-h" => "help".to_string(),
                x if x.starts_with("--") => x.trim_start_matches('-').to_string(),
                _ => {
                    a.pos.push(s);
                    continue;
                }
            };
            if let Some((k, v)) = name.split_once('=') {
                a.opts.insert(k.to_string(), v.to_string());
            } else if SWITCHES.contains(&name.as_str()) {
                a.flags.insert(name);
            } else {
                let v = it.next().ok_or_else(|| Error(format!("--{name} needs a value")))?;
                a.opts.insert(name, v);
            }
        }
        Ok(a)
    }

    fn get<T: FromStr>(&self, k: &str) -> Result<Option<T>> {
        match self.opts.get(k) {
            None => Ok(None),
            Some(v) => v.parse().map(Some).map_err(|_| Error(format!("invalid value '{v}' for --{k}"))),
        }
    }

    fn get_or<T: FromStr>(&self, k: &str, d: T) -> Result<T> {
        Ok(self.get(k)?.unwrap_or(d))
    }

    fn flag(&self, k: &str) -> bool {
        self.flags.contains(k)
    }

    fn model(&self, i: usize) -> Result<PathBuf> {
        self.pos.get(i).map(PathBuf::from).ok_or_else(|| Error("missing model path (see `zx --help`)".into()))
    }

    fn request(&self) -> Result<Request> {
        let mode = match self.opts.get("mode").map(String::as_str) {
            None | Some("auto") => None,
            Some("resident") => Some(Mode::Resident),
            Some("stream") => Some(Mode::Stream),
            Some(m) => bail!("--mode must be auto, resident or stream (got {m})"),
        };
        Ok(Request {
            ctx: self.get("ctx")?,
            mode,
            expert_cache: self.get::<u64>("expert-cache-mb")?.map(|m| m * MIB),
            no_prefetch: self.flag("no-prefetch"),
            resources: self.resources()?,
        })
    }

    fn either<T: FromStr>(&self, a: &str, b: &str) -> Result<Option<T>> {
        if self.opts.contains_key(a) && self.opts.contains_key(b) {
            bail!("--{a} and --{b} mean the same thing; give one");
        }
        Ok(self.get(a)?.or(self.get(b)?))
    }

    fn resources(&self) -> Result<Resources> {
        let gib = |v: Option<f64>| -> Result<Option<u64>> {
            match v {
                Some(g) if g.is_nan() || g <= 0.0 => bail!("memory limits must be positive"),
                Some(g) => Ok(Some((g * GIB as f64) as u64)),
                None => Ok(None),
            }
        };
        let gpus = match self.opts.get("gpus") {
            None => None,
            Some(list) => Some(
                list.split(',')
                    .map(|x| x.trim().parse::<usize>().map_err(|_| Error(format!("bad GPU index '{x}' in --gpus"))))
                    .collect::<Result<Vec<_>>>()?,
            ),
        };
        let limits = Limits {
            threads: self.either("max-threads", "threads")?,
            ram: gib(self.either("max-ram", "mem-budget")?)?,
            vram: gib(self.get("max-vram")?)?,
            gpus,
            no_gpu: self.flag("no-gpu"),
            io_threads: self.get("max-io-threads")?,
        };
        if limits.threads == Some(0) || limits.io_threads == Some(0) {
            bail!("--max-threads and --max-io-threads must be at least 1");
        }
        if limits.no_gpu && limits.gpus.is_some() {
            bail!("--no-gpu and --gpus contradict each other; give one");
        }
        match self.opts.get("resources").map(String::as_str) {
            None | Some("custom") if !limits.is_empty() => Ok(Resources::Custom(limits)),
            Some("custom") => {
                eprintln!("[zx] note: --resources custom without limits uses everything, like the default");
                Ok(Resources::Custom(limits))
            }
            None | Some("all") if limits.is_empty() => Ok(Resources::All),
            Some("all") => bail!("--resources all uses everything; remove the limits or use --resources custom"),
            Some(other) => bail!("--resources must be all or custom (got {other})"),
            None => unreachable!(),
        }
    }

    fn text(&self) -> Result<String> {
        if let Some(f) = self.opts.get("text-file") {
            return std::fs::read_to_string(f).map_err(|e| Error(format!("cannot read {f}: {e}")));
        }
        self.opts.get("text").cloned().ok_or_else(|| Error("give --text-file FILE or --text STRING".into()))
    }
}

fn main() {
    let mut raw = std::env::args().skip(1);
    let cmd = raw.next().unwrap_or_else(|| "help".into());
    let result = Args::parse(raw).and_then(|a| {
        if a.flag("help") {
            print!("{HELP}");
            return Ok(());
        }
        match cmd.as_str() {
            "info" => cmd_info(),
            "inspect" => cmd_inspect(&a),
            "plan" => cmd_plan(&a),
            "run" => cmd_run(&a),
            "bench" => cmd_bench(&a),
            "quantize" => cmd_quantize(&a),
            "ppl" => cmd_quality(&a, false),
            "compare" => cmd_quality(&a, true),
            "help" | "--help" | "-h" => {
                print!("{HELP}");
                Ok(())
            }
            other => Err(Error(format!("unknown command '{other}' (see `zx --help`)"))),
        }
    });
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn cmd_info() -> Result<()> {
    print!("{}", hw::detect().report());
    println!("Architectures   : llama (dense and Mixtral-style MoE)");
    println!("Weight types    : F32, F16, Q8_0, Q4_0 (other GGUF types are listed by `zx inspect`)");
    println!("Backends        : CPU, plus every GPU exposed by an OpenCL driver (used by default)");
    Ok(())
}

fn cmd_inspect(a: &Args) -> Result<()> {
    let path = a.model(0)?;
    let (_map, g) = model::open_gguf(&path)?;
    println!("file            : {} (GGUF v{})", path.display(), g.version);
    println!("architecture    : {}", g.architecture());
    for (k, v) in &g.meta {
        let shown = match v {
            gguf::Value::Array(_, items) => format!("[{} items]", items.len()),
            gguf::Value::Str(s) if s.len() > 80 => format!("{:?}...", &s.chars().take(80).collect::<String>()),
            other => format!("{other:?}"),
        };
        println!("  {k} = {shown}");
    }
    let mut by_type: std::collections::BTreeMap<String, (usize, u64)> = Default::default();
    for t in &g.tensors {
        let e = by_type.entry(gguf::type_name(t.ty)).or_default();
        e.0 += 1;
        e.1 += t.nbytes;
    }
    println!("tensors         : {}", g.tensors.len());
    for (ty, (n, b)) in &by_type {
        let ok = g.tensors.iter().filter(|t| gguf::type_name(t.ty) == *ty).all(|t| ffi::type_supported(t.ty));
        println!("  {ty:<6} {n:>5} tensors {:>12}{}", fmt_bytes(*b), if ok { "" } else { "  (not computable yet)" });
    }
    let fp = Footprint::from_gguf(&g);
    println!("dense weights   : {}", fmt_bytes(fp.dense_bytes));
    if fp.is_moe() {
        println!(
            "routed experts  : {} ({} per layer x {} layers, {} active per token, {} each)",
            fmt_bytes(fp.expert_bytes),
            fp.n_experts,
            fp.n_layers,
            fp.n_experts_used,
            fmt_bytes(fp.expert_unit_bytes())
        );
    }
    match model::Config::from_gguf(&g) {
        Ok(c) => println!("config          : {c:?}"),
        Err(e) => println!("config          : cannot run: {e}"),
    }
    Ok(())
}

fn cmd_plan(a: &Args) -> Result<()> {
    let path = a.model(0)?;
    let (_map, g) = model::open_gguf(&path)?;
    let hw = hw::detect();
    let fp = Footprint::from_gguf(&g);
    let plan = planner::plan(&hw, &fp, &a.request()?);
    print!("{}\n{}", hw.report(), plan.report(&fp, &hw));
    Ok(())
}

fn prompt_tokens(a: &Args, e: &zenginex::Engine) -> Result<Vec<u32>> {
    if let Some(list) = a.opts.get("tokens") {
        return list
            .split(',')
            .map(|s| s.trim().parse::<u32>().map_err(|_| Error(format!("bad token id '{s}'"))))
            .collect();
    }
    let text = match a.opts.get("prompt-file") {
        Some(f) => std::fs::read_to_string(f).map_err(|err| Error(format!("cannot read {f}: {err}")))?,
        None => a.opts.get("prompt").cloned().ok_or_else(|| Error("give a prompt with -p TEXT".into()))?,
    };
    let tok = e.tokenizer.as_ref().map_err(|err| err.clone())?;
    Ok(tok.encode(&text, tok.add_bos && !a.flag("no-bos")))
}

fn cmd_run(a: &Args) -> Result<()> {
    let path = a.model(0)?;
    let e = zenginex::load(&path, &a.request()?)?;
    let prompt = prompt_tokens(a, &e)?;
    if prompt.is_empty() {
        bail!("the prompt is empty");
    }
    let ctx = e.plan.ctx;
    if prompt.len() >= ctx {
        bail!("prompt of {} tokens does not fit the context of {ctx}; raise --ctx", prompt.len());
    }
    let n_gen = a.get_or("n", 128usize)?.min(ctx - prompt.len());
    eprintln!(
        "[zx] {:?} tier, {} resources, {} threads, {} GPU(s), ctx {}, {}, loaded in {:.2}s",
        e.plan.tier,
        if e.plan.granted.custom { "custom" } else { "all" },
        e.plan.threads,
        e.model.gpu_summary().len(),
        ctx,
        if e.model.is_streaming() { "experts streamed" } else { "weights memory-mapped" },
        e.load_seconds
    );
    for line in e.model.gpu_summary() {
        eprintln!("[zx] {line}");
    }
    for n in e.plan.notes.iter().chain(&e.model.notes) {
        eprintln!("[zx] note: {n}");
    }
    let mut sampler = Sampler::new(
        a.get_or("temp", 0.7f32)?,
        a.get_or("top-k", 40usize)?,
        a.get_or("top-p", 0.95f32)?,
        a.get_or("seed", 0x5EEDu64)?,
    );
    let tok = e.tokenizer.as_ref().ok();
    let eos = tok.and_then(|t| t.eos);
    let mut sess = e.model.new_session(ctx);
    let t0 = Instant::now();
    let mut logits = e.model.forward(&e.pool, &mut sess, &prompt, false)?;
    let mut next = sampler.sample(&logits);
    let ttft = t0.elapsed().as_secs_f64();
    let mut out = std::io::stdout().lock();
    let mut utf8 = Utf8Stream::default();
    let t1 = Instant::now();
    let mut generated = 0;
    while generated < n_gen && Some(next) != eos {
        match tok {
            Some(t) => write!(out, "{}", utf8.push(&t.decode_piece(next)))?,
            None => write!(out, "{next} ")?,
        }
        out.flush()?;
        generated += 1;
        if generated == n_gen || sess.pos >= ctx {
            break;
        }
        logits = e.model.forward(&e.pool, &mut sess, &[next], false)?;
        next = sampler.sample(&logits);
    }
    writeln!(out)?;
    let dt = t1.elapsed().as_secs_f64();
    eprintln!(
        "[zx] prompt {} tok, TTFT {:.2}s ({:.1} tok/s prefill) | generated {} tok at {:.2} tok/s{}",
        prompt.len(),
        ttft,
        prompt.len() as f64 / ttft.max(1e-9),
        generated,
        generated.saturating_sub(1) as f64 / dt.max(1e-9),
        hw::peak_rss_bytes().map(|b| format!(" | peak RSS {}", fmt_bytes(b))).unwrap_or_default()
    );
    if let Some(s) = e.model.expert_stats() {
        eprintln!(
            "[zx] experts: hit rate {:.1}%, {} read from storage in {:.2}s, {} prefetched ({} used), {} evictions, {} cached",
            100.0 * s.hit_rate(),
            fmt_bytes(s.bytes_read),
            s.read_seconds,
            s.prefetches,
            s.prefetch_used,
            s.evictions,
            fmt_bytes(s.cached_bytes)
        );
    }
    if e.model.uses_gpu() && e.model.healthy_gpus() < e.model.gpu_summary().len() {
        eprintln!("[zx] note: a GPU failed during this run; its work finished on the CPU");
    }
    if let Err(err) = e.model.save_usage() {
        eprintln!("[zx] could not save expert usage: {err}");
    }
    Ok(())
}

fn cmd_bench(a: &Args) -> Result<()> {
    let path = a.model(0)?;
    let mut req = a.request()?;
    let np = a.get_or("prompt-tokens", 128usize)?;
    let ng = a.get_or("gen", 32usize)?;
    req.ctx = Some(req.ctx.unwrap_or(0).max(np + ng + 1));
    let e = zenginex::load(&path, &req)?;
    let prompt = bench::synthetic_prompt(np, e.model.cfg.n_vocab, 42);
    let r = bench::run(&e.model, &e.pool, &prompt, ng)?;
    println!("model           : {}", path.display());
    println!("plan            : {:?} tier, {} threads, {}", e.plan.tier, e.plan.threads, e.hw.kernel_simd);
    for line in e.model.gpu_summary() {
        println!("gpu             : {line}");
    }
    for n in &e.model.notes {
        println!("note            : {n}");
    }
    println!("load            : {:.2} s", e.load_seconds);
    println!("time to 1st tok : {:.3} s  ({} prompt tokens, {:.1} tok/s prefill)", r.ttft_s, r.prompt_tokens, r.prefill_tps);
    println!("decode          : {:.2} tok/s ({} tokens)", r.decode_tps, r.gen_tokens);
    if let Some(b) = r.peak_rss {
        println!("peak RSS        : {}", fmt_bytes(b));
    }
    if let Some(b) = r.storage_read {
        println!("storage reads   : {}", fmt_bytes(b));
    }
    if let Some(s) = &r.experts {
        println!("expert cache    : {:.1}% hits, {} read from storage", 100.0 * s.hit_rate(), fmt_bytes(s.bytes_read));
    }
    if let Some(f) = a.opts.get("json") {
        let extra = [
            ("model", format!("{:?}", path.display().to_string())),
            ("threads", e.plan.threads.to_string()),
            ("tier", format!("\"{:?}\"", e.plan.tier)),
            ("streaming", e.model.is_streaming().to_string()),
            ("gpus", e.model.gpu_summary().len().to_string()),
            ("resources", format!("\"{}\"", if e.plan.granted.custom { "custom" } else { "all" })),
            ("simd", format!("{:?}", e.hw.kernel_simd)),
            ("load_s", format!("{:.4}", e.load_seconds)),
        ];
        std::fs::write(f, r.to_json(&extra) + "\n")?;
        println!("json            : {f}");
    }
    let _ = e.model.save_usage();
    Ok(())
}

fn cmd_quantize(a: &Args) -> Result<()> {
    let (input, output) = (a.model(0)?, a.model(1)?);
    let ty = quantize::parse_type(a.opts.get("type").map(String::as_str).unwrap_or("q8_0"))?;
    let hw = hw::detect();
    let mut notes = Vec::new();
    let threads = planner::grant(&hw, &a.resources()?, &mut notes).threads;
    notes.iter().for_each(|n| eprintln!("[zx] note: {n}"));
    let pool = zenginex::pool::ThreadPool::new(threads);
    let t0 = Instant::now();
    let r = quantize::quantize_file(&input, &output, ty, a.flag("pure"), &pool)?;
    println!(
        "{} -> {}: {} tensors quantized, {} copied, {} -> {} in {:.1}s",
        input.display(),
        output.display(),
        r.quantized,
        r.copied,
        fmt_bytes(r.bytes_in),
        fmt_bytes(r.bytes_out),
        t0.elapsed().as_secs_f64()
    );
    if r.requantized > 0 {
        println!("note: {} tensors were re-quantized from an already-quantized type; quality loss compounds", r.requantized);
    }
    println!("measure the quality cost with: zx compare {} {} --text-file <text>", input.display(), output.display());
    Ok(())
}

fn cmd_quality(a: &Args, compare: bool) -> Result<()> {
    let req = a.request()?;
    let reference = zenginex::load(&a.model(0)?, &req)?;
    let test = if compare { Some(zenginex::load(&a.model(1)?, &req)?) } else { None };
    let tok = reference.tokenizer.as_ref().map_err(|e| e.clone())?;
    let mut tokens = tok.encode(&a.text()?, tok.add_bos);
    tokens.truncate(a.get_or("max-tokens", 512usize)?);
    let r = quality::evaluate(&reference.pool, &reference.model, test.as_ref().map(|t| &t.model), &tokens, a.get_or("chunk", 64usize)?)?;
    println!("tokens scored   : {}", r.tokens);
    println!("perplexity      : {:.4}  ({})", r.ppl_ref, Path::new(&a.pos[0]).display());
    if let (Some(p), Some(kl), Some(mx), Some(t1)) = (r.ppl_test, r.mean_kl, r.max_kl, r.top1_agreement) {
        println!("perplexity      : {:.4}  ({})", p, Path::new(&a.pos[1]).display());
        println!("ppl ratio       : {:.4}", p / r.ppl_ref);
        println!("KL(ref || test) : mean {kl:.6}, max {mx:.6} nats");
        println!("top-1 agreement : {:.2}%", 100.0 * t1);
    }
    Ok(())
}
