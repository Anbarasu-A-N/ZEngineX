//! End-to-end checks of the Rust runtime + C kernels against the NumPy oracle
//! (tools/zxref.py), on the committed tiny fixtures in tests/fixtures.
use std::path::{Path, PathBuf};
use zenginex::experts::StatsSnapshot;
use zenginex::ffi;
use zenginex::gguf::Gguf;
use zenginex::model::{open_gguf, LoadOptions, Model};
use zenginex::planner::{DevicePlacement, ExpertPlacement, Limits, Mode, Request, Resources};
use zenginex::pool::ThreadPool;
use zenginex::tokenizer::Tokenizer;

struct Case {
    file: String,
    logits: String,
    positions: usize,
    vocab: usize,
    moe: bool,
}

struct Manifest {
    seq: Vec<u32>,
    models: Vec<Case>,
    tok: Vec<(Vec<u32>, String)>,
}

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("zx-test-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn manifest() -> Manifest {
    let text = std::fs::read_to_string(dir().join("manifest.txt")).expect("run tools/zxref.py fixtures tests/fixtures");
    let mut m = Manifest { seq: vec![], models: vec![], tok: vec![] };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("sequence ") {
            m.seq = rest.split_whitespace().map(|x| x.parse().unwrap()).collect();
        } else if let Some(rest) = line.strip_prefix("model ") {
            let f: Vec<&str> = rest.split_whitespace().collect();
            m.models.push(Case {
                file: f[0].into(),
                logits: f[1].into(),
                positions: f[2].parse().unwrap(),
                vocab: f[3].parse().unwrap(),
                moe: f[4] == "1",
            });
        } else if let Some(rest) = line.strip_prefix("tok ") {
            let (ids, text) = rest.split_once('\t').unwrap();
            m.tok.push((ids.split(',').map(|x| x.parse().unwrap()).collect(), text.to_string()));
        }
    }
    m
}

fn read_f32(p: &Path) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn load(file: &str, placement: ExpertPlacement, usage: Option<PathBuf>) -> Model {
    Model::load(&dir().join(file), &LoadOptions { placement, prefault_dense: false, usage_file: usage, gpu: vec![] })
        .unwrap()
}

fn all_logits(m: &Model, pool: &ThreadPool, seq: &[u32]) -> Vec<f32> {
    let mut s = m.new_session(64);
    m.forward(pool, &mut s, seq, true).unwrap()
}

fn streamed(cache_bytes: u64, io_threads: usize, prefetch: bool) -> ExpertPlacement {
    ExpertPlacement::Streamed { cache_bytes, pin_bytes: 0, io_threads, prefetch }
}

#[test]
fn logits_match_reference_oracle() {
    let m = manifest();
    let pool = ThreadPool::new(3);
    for c in &m.models {
        let model = load(&c.file, ExpertPlacement::Resident, None);
        assert_eq!(model.cfg.n_vocab, c.vocab);
        let got = all_logits(&model, &pool, &m.seq);
        let want = read_f32(&dir().join(&c.logits));
        assert_eq!(got.len(), c.positions * c.vocab);
        let err = max_abs_diff(&got, &want);
        assert!(err < 1e-4, "{}: max |logit - oracle| = {err}", c.file);
    }
}

#[test]
fn incremental_decode_matches_batched_prefill() {
    let m = manifest();
    let pool = ThreadPool::new(2);
    for c in &m.models {
        let model = load(&c.file, ExpertPlacement::Resident, None);
        let batch = all_logits(&model, &pool, &m.seq);
        let nv = c.vocab;
        // one token at a time
        let mut s = model.new_session(64);
        for (i, &t) in m.seq.iter().enumerate() {
            let l = model.forward(&pool, &mut s, &[t], false).unwrap();
            let err = max_abs_diff(&l, &batch[i * nv..(i + 1) * nv]);
            assert!(err < 1e-4, "{} pos {i}: decode vs prefill differ by {err}", c.file);
        }
        // chunked prefill: 5 tokens, then the rest
        let mut s = model.new_session(64);
        let a = model.forward(&pool, &mut s, &m.seq[..5], true).unwrap();
        let b = model.forward(&pool, &mut s, &m.seq[5..], true).unwrap();
        let joined: Vec<f32> = a.into_iter().chain(b).collect();
        assert!(max_abs_diff(&joined, &batch) < 1e-4, "{}: chunked prefill differs", c.file);
    }
}

#[test]
fn thread_count_does_not_change_results() {
    let m = manifest();
    for file in ["tiny_dense_f32.gguf", "tiny_moe_q4_0.gguf"] {
        let model = load(file, ExpertPlacement::Resident, None);
        let one = all_logits(&model, &ThreadPool::new(1), &m.seq);
        for t in [2, 3, 5] {
            assert_eq!(one, all_logits(&model, &ThreadPool::new(t), &m.seq), "{file} with {t} threads");
        }
    }
}

#[test]
fn expert_placement_is_bit_exact() {
    // Placement only decides speed: streamed experts, any cache size, any I/O parallelism,
    // with or without prefetch, must give exactly the logits of the memory-mapped model.
    let m = manifest();
    let pool = ThreadPool::new(3);
    for c in m.models.iter().filter(|c| c.moe) {
        let reference = all_logits(&load(&c.file, ExpertPlacement::Resident, None), &pool, &m.seq);
        let unit = {
            let (_, g) = open_gguf(&dir().join(&c.file)).unwrap();
            zenginex::planner::Footprint::from_gguf(&g).expert_unit_bytes()
        };
        for cache in [0, unit, 3 * unit, 1 << 30] {
            for io in [1, 3] {
                for prefetch in [false, true] {
                    let model = load(&c.file, streamed(cache, io, prefetch), None);
                    let got = all_logits(&model, &pool, &m.seq);
                    assert_eq!(got, reference, "{} cache={cache} io={io} prefetch={prefetch}", c.file);
                    // decode path too
                    let mut s = model.new_session(64);
                    for (i, &t) in m.seq.iter().enumerate() {
                        let l = model.forward(&pool, &mut s, &[t], false).unwrap();
                        assert!(max_abs_diff(&l, &reference[i * c.vocab..(i + 1) * c.vocab]) < 1e-4);
                    }
                    let st: StatsSnapshot = model.expert_stats().expect("streamed model has stats");
                    assert!(st.misses + st.joined + st.hits > 0);
                    assert!(st.cached_bytes <= cache.max(unit), "cache {} over budget {cache}", st.cached_bytes);
                }
            }
        }
    }
}

#[test]
fn big_cache_serves_repeat_work_from_ram() {
    let m = manifest();
    let pool = ThreadPool::new(2);
    let model = load("tiny_moe_f32.gguf", streamed(1 << 30, 2, false), None);
    let _ = all_logits(&model, &pool, &m.seq);
    let first = model.expert_stats().unwrap();
    let _ = all_logits(&model, &pool, &m.seq);
    let second = model.expert_stats().unwrap();
    assert_eq!(second.bytes_read, first.bytes_read, "second pass should not touch storage");
    assert!(second.hits > first.hits);
}

#[test]
fn usage_history_pins_hot_experts() {
    let m = manifest();
    let pool = ThreadPool::new(2);
    let usage = tmp("usage").join("tiny_moe_f32.zxusage");
    let _ = std::fs::remove_file(&usage);
    {
        let model = load("tiny_moe_f32.gguf", streamed(0, 1, false), Some(usage.clone()));
        let _ = all_logits(&model, &pool, &m.seq);
        model.save_usage().unwrap();
    }
    let text = std::fs::read_to_string(&usage).unwrap();
    assert!(text.lines().filter(|l| !l.starts_with('#')).count() > 0);
    let pinned = ExpertPlacement::Streamed { cache_bytes: 1 << 30, pin_bytes: 1 << 30, io_threads: 2, prefetch: false };
    let model = load("tiny_moe_f32.gguf", pinned, Some(usage));
    assert!(model.expert_stats().unwrap().pinned_experts > 0);
    let reference = all_logits(&load("tiny_moe_f32.gguf", ExpertPlacement::Resident, None), &pool, &m.seq);
    assert_eq!(all_logits(&model, &pool, &m.seq), reference);
}

#[test]
fn planned_loading_end_to_end() {
    let m = manifest();
    let path = dir().join("tiny_moe_q8_0.gguf");
    let reference = all_logits(&load("tiny_moe_q8_0.gguf", ExpertPlacement::Resident, None), &ThreadPool::new(1), &m.seq);
    for mode in [Mode::Auto, Mode::Stream, Mode::Resident] {
        // CPU only here so the comparison can be bit-exact; GPU paths are tested below
        let limits = Limits { threads: Some(2), no_gpu: true, ..Default::default() };
        let req = Request { mode: Some(mode), ctx: Some(64), resources: Resources::Custom(limits), ..Default::default() };
        let e = zenginex::load(&path, &req).unwrap();
        assert_eq!(e.model.is_streaming(), mode == Mode::Stream);
        assert_eq!(all_logits(&e.model, &e.pool, &m.seq), reference, "{mode:?}");
        assert!(e.tokenizer.is_ok());
    }
}

#[test]
fn tokenizer_matches_oracle() {
    let m = manifest();
    let (_map, g) = open_gguf(&dir().join("tiny_dense_f32.gguf")).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    for (ids, text) in &m.tok {
        assert_eq!(&tok.encode(text, false), ids, "encoding {text:?}");
        assert_eq!(tok.decode(ids), format!(" {text}"), "decoding {text:?}");
    }
    assert_eq!(tok.encode("hi", true)[0], 1);
}

fn tensor_bytes<'a>(map: &'a [u8], g: &Gguf, name: &str) -> (u32, &'a [u8]) {
    let t = g.tensor(name).unwrap();
    (t.ty, &map[t.offset as usize..(t.offset + t.nbytes) as usize])
}

#[test]
fn quantizer_is_bit_exact_with_oracle() {
    let out = tmp("quant");
    let pool = ThreadPool::new(3);
    for (ty, suffix) in [(ffi::F16, "f16"), (ffi::Q8_0, "q8_0"), (ffi::Q4_0, "q4_0")] {
        for arch in ["dense", "moe"] {
            let dst = out.join(format!("{arch}_{suffix}.gguf"));
            zenginex::quantize::quantize_file(&dir().join(format!("tiny_{arch}_f32.gguf")), &dst, ty, true, &pool).unwrap();
            let (ma, ga) = open_gguf(&dst).unwrap();
            let (mb, gb) = open_gguf(&dir().join(format!("tiny_{arch}_{suffix}.gguf"))).unwrap();
            assert_eq!(ga.tensors.len(), gb.tensors.len());
            for t in &gb.tensors {
                assert_eq!(tensor_bytes(&ma, &ga, &t.name), tensor_bytes(&mb, &gb, &t.name), "{arch} {suffix} {}", t.name);
            }
        }
    }
}

#[test]
fn quantize_default_policy_protects_sensitive_tensors() {
    let dst = tmp("quant-policy").join("q4.gguf");
    zenginex::quantize::quantize_file(&dir().join("tiny_moe_f32.gguf"), &dst, ffi::Q4_0, false, &ThreadPool::new(2)).unwrap();
    let (_m, g) = open_gguf(&dst).unwrap();
    assert_eq!(g.tensor("output.weight").unwrap().ty, ffi::Q8_0);
    assert_eq!(g.tensor("blk.0.ffn_gate_inp.weight").unwrap().ty, ffi::F32);
    assert_eq!(g.tensor("blk.0.attn_norm.weight").unwrap().ty, ffi::F32);
    assert_eq!(g.tensor("blk.0.ffn_up_exps.weight").unwrap().ty, ffi::Q4_0);
    // and the result runs
    let model = Model::load(&dst, &LoadOptions::default()).unwrap();
    let mut s = model.new_session(16);
    assert!(model.forward(&ThreadPool::new(2), &mut s, &[1, 2, 3], false).unwrap().iter().all(|x| x.is_finite()));
}

#[test]
fn quality_report_of_identical_models_is_exact() {
    let m = manifest();
    let pool = ThreadPool::new(2);
    let a = load("tiny_dense_f16.gguf", ExpertPlacement::Resident, None);
    let r = zenginex::quality::evaluate(&pool, &a, Some(&a), &m.seq, 4).unwrap();
    assert_eq!(r.tokens, m.seq.len() - 1);
    assert!(r.mean_kl.unwrap().abs() < 1e-9);
    assert_eq!(r.top1_agreement, Some(1.0));
    let q4 = load("tiny_dense_q4_0.gguf", ExpertPlacement::Resident, None);
    let r = zenginex::quality::evaluate(&pool, &a, Some(&q4), &m.seq, 5).unwrap();
    assert!(r.mean_kl.unwrap() > 0.0, "q4_0 must differ measurably from f16");
}

#[test]
fn bad_inputs_are_errors_not_panics() {
    let model = load("tiny_dense_f32.gguf", ExpertPlacement::Resident, None);
    let pool = ThreadPool::new(1);
    let mut s = model.new_session(4);
    assert!(model.forward(&pool, &mut s, &[100_000], false).is_err());
    assert!(model.forward(&pool, &mut s, &[1, 2, 3, 4, 5], false).is_err());
    assert!(model.forward(&pool, &mut s, &[], false).is_err());
    assert_eq!(s.pos, 0, "failed calls must not advance the session");
    let bytes = std::fs::read(dir().join("tiny_dense_f32.gguf")).unwrap();
    let cut = tmp("trunc").join("cut.gguf");
    std::fs::write(&cut, &bytes[..bytes.len() / 2]).unwrap();
    assert!(Model::load(&cut, &LoadOptions::default()).is_err());
}

fn everything_on(index: usize, c: &Case, expert_slots: usize) -> DevicePlacement {
    DevicePlacement {
        index,
        name: String::new(),
        budget: 1 << 30,
        max_alloc: 1 << 30,
        unified: false,
        output_head: true,
        layers: vec![0, 1],
        expert_slots: if c.moe { expert_slots } else { 0 },
        used: 0,
    }
}

#[test]
fn unavailable_gpu_falls_back_to_cpu() {
    let m = manifest();
    let pool = ThreadPool::new(2);
    for c in &m.models {
        let opts = LoadOptions { gpu: vec![everything_on(9999, c, 8)], ..Default::default() };
        let model = Model::load(&dir().join(&c.file), &opts).unwrap();
        assert!(!model.uses_gpu());
        assert!(model.notes.iter().any(|n| n.contains("runs on the CPU")), "{:?}", model.notes);
        let err = max_abs_diff(&all_logits(&model, &pool, &m.seq), &read_f32(&dir().join(&c.logits)));
        assert!(err < 1e-4, "{}: {err}", c.file);
    }
}

#[test]
fn gpu_offload_matches_oracle() {
    let devs = zenginex::gpu::devices();
    if devs.is_empty() {
        eprintln!("skipped: no OpenCL GPU here ({})", zenginex::gpu::runtime_status().1);
        return;
    }
    let m = manifest();
    let pool = ThreadPool::new(2);
    for dev in &devs {
        for c in &m.models {
            // everything on the GPU; then (MoE) half the experts on the GPU, the rest streamed
            let mut setups = vec![(ExpertPlacement::Resident, 8)];
            if c.moe {
                setups.push((streamed(0, 2, true), 4));
            }
            for (placement, slots) in setups {
                let opts = LoadOptions { placement, gpu: vec![everything_on(dev.index, c, slots)], ..Default::default() };
                let model = Model::load(&dir().join(&c.file), &opts).unwrap();
                assert!(model.uses_gpu(), "{}: {:?}", dev.name, model.notes);
                let want = read_f32(&dir().join(&c.logits));
                let err = max_abs_diff(&all_logits(&model, &pool, &m.seq), &want);
                assert!(err < 1e-4, "{} on {}: {err}", c.file, dev.name);
                let mut s = model.new_session(64);
                for (i, &t) in m.seq.iter().enumerate() {
                    let l = model.forward(&pool, &mut s, &[t], false).unwrap();
                    assert!(max_abs_diff(&l, &want[i * c.vocab..(i + 1) * c.vocab]) < 1e-4);
                }
            }
        }
    }
}

#[test]
fn default_resources_use_everything_and_limits_only_reduce() {
    let path = dir().join("tiny_moe_f16.gguf");
    let e = zenginex::load(&path, &Request::default()).unwrap();
    assert!(!e.plan.granted.custom);
    assert_eq!(e.plan.threads, e.hw.logical_cpus, "all CPU threads by default");
    assert_eq!(e.pool.threads(), e.hw.logical_cpus);
    assert_eq!(e.plan.gpu.is_empty(), e.hw.compute_gpus.is_empty(), "a usable GPU is used by default");
    assert_eq!(e.model.uses_gpu(), !e.hw.compute_gpus.is_empty());
    assert_eq!(e.plan.granted.io_threads, e.hw.logical_cpus, "one storage read per CPU thread by default");
    assert_eq!(e.plan.granted.gpus.len(), e.hw.compute_gpus.len(), "every GPU is granted by default");

    let more = Limits {
        threads: Some(1 << 20),
        ram: Some(1 << 60),
        vram: Some(1 << 60),
        io_threads: Some(1 << 20),
        ..Default::default()
    };
    let e2 = zenginex::load(&path, &Request { resources: Resources::Custom(more), ..Default::default() }).unwrap();
    assert_eq!(e2.plan.threads, e.plan.threads, "a larger limit cannot add threads");
    assert_eq!(e2.plan.granted.io_threads, e.plan.granted.io_threads, "a larger limit cannot add storage reads");
    assert_eq!(e2.plan.granted.gpus.len(), e.plan.granted.gpus.len());
    // RAM is re-detected per load (it fluctuates), so compare with this load's own default grant
    let default_ram = e2.hw.available_ram - zenginex::planner::ram_reserve(e2.hw.available_ram);
    assert_eq!(e2.plan.budget, default_ram, "a larger limit cannot add RAM");
    assert!(e2.plan.notes.iter().any(|n| n.contains("can only reduce")));

    let less = Limits { threads: Some(1), no_gpu: true, io_threads: Some(1), ..Default::default() };
    let req = Request { resources: Resources::Custom(less), mode: Some(Mode::Stream), ..Default::default() };
    let e3 = zenginex::load(&path, &req).unwrap();
    assert_eq!(e3.pool.threads(), 1);
    assert!(matches!(e3.plan.experts, ExpertPlacement::Streamed { io_threads: 1, .. }), "{:?}", e3.plan.experts);
    assert!(!e3.model.uses_gpu());
    let m = manifest();
    let err = max_abs_diff(&all_logits(&e3.model, &e3.pool, &m.seq), &read_f32(&dir().join("tiny_moe_f16.logits.bin")));
    assert!(err < 1e-4);
}

#[test]
fn gpu_failure_mid_run_finishes_on_the_cpu() {
    // Needs a device that fails partway: CI runs this with the mock OpenCL driver and
    // ZX_MOCK_FAIL_AFTER set (see .github/workflows/ci.yml).
    if std::env::var("ZX_MOCK_FAIL_AFTER").is_err() || zenginex::gpu::devices().is_empty() {
        eprintln!("skipped: needs the mock OpenCL driver with ZX_MOCK_FAIL_AFTER");
        return;
    }
    let m = manifest();
    let pool = ThreadPool::new(2);
    let mut saw_failure = false;
    for c in &m.models {
        let opts = LoadOptions { gpu: vec![everything_on(0, c, 8)], ..Default::default() };
        let model = Model::load(&dir().join(&c.file), &opts).unwrap();
        assert!(model.uses_gpu());
        let want = read_f32(&dir().join(&c.logits));
        for _ in 0..3 {
            let err = max_abs_diff(&all_logits(&model, &pool, &m.seq), &want);
            assert!(err < 1e-4, "{}: {err}", c.file);
        }
        saw_failure |= model.healthy_gpus() == 0;
    }
    assert!(saw_failure, "the device never failed: raise the run length or lower ZX_MOCK_FAIL_AFTER");
}

#[test]
fn every_granted_gpu_is_usable_at_once() {
    // with two or more devices, split one model across all of them
    let devs = zenginex::gpu::devices();
    if devs.len() < 2 {
        eprintln!("skipped: needs two GPUs (or the mock driver with ZX_MOCK_DEVICES=2)");
        return;
    }
    let m = manifest();
    let pool = ThreadPool::new(2);
    for c in &m.models {
        let mut a = everything_on(devs[0].index, c, 4);
        let mut b = everything_on(devs[1].index, c, 4);
        a.layers = vec![0];
        b.layers = vec![1];
        b.output_head = false;
        let model = Model::load(&dir().join(&c.file), &LoadOptions { gpu: vec![a, b], ..Default::default() }).unwrap();
        assert_eq!(model.gpu_summary().len(), 2, "{:?}", model.notes);
        let err = max_abs_diff(&all_logits(&model, &pool, &m.seq), &read_f32(&dir().join(&c.logits)));
        assert!(err < 1e-4, "{} split over two GPUs: {err}", c.file);
    }
}
