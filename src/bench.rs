//! Reproducible micro-benchmark of one model on this machine: load time, time to first token,
//! prefill and decode speed, memory and storage traffic, expert-cache behaviour.
use crate::error::Result;
use crate::experts::StatsSnapshot;
use crate::hw;
use crate::model::Model;
use crate::pool::ThreadPool;
use crate::sampler::argmax;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct BenchResult {
    pub prompt_tokens: usize,
    pub gen_tokens: usize,
    pub ttft_s: f64,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub peak_rss: Option<u64>,
    pub storage_read: Option<u64>,
    pub experts: Option<StatsSnapshot>,
}

/// Deterministic pseudo-random prompt (ids 3.. to skip the usual special tokens), so every
/// machine benchmarks the same work.
pub fn synthetic_prompt(n: usize, vocab: usize, seed: u64) -> Vec<u32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (3 + s % (vocab.max(4) as u64 - 3)) as u32
        })
        .collect()
}

pub fn run(model: &Model, pool: &ThreadPool, prompt: &[u32], gen: usize) -> Result<BenchResult> {
    let mut sess = model.new_session(prompt.len() + gen + 1);
    let read0 = hw::storage_read_bytes();
    let t0 = Instant::now();
    let logits = model.forward(pool, &mut sess, prompt, false)?;
    let mut tok = argmax(&logits);
    let ttft = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    for _ in 0..gen {
        let logits = model.forward(pool, &mut sess, &[tok], false)?;
        tok = argmax(&logits);
    }
    let decode = t1.elapsed().as_secs_f64();
    Ok(BenchResult {
        prompt_tokens: prompt.len(),
        gen_tokens: gen,
        ttft_s: ttft,
        prefill_tps: prompt.len() as f64 / ttft.max(1e-9),
        decode_tps: gen as f64 / decode.max(1e-9),
        peak_rss: hw::peak_rss_bytes(),
        storage_read: match (read0, hw::storage_read_bytes()) {
            (Some(a), Some(b)) => Some(b.saturating_sub(a)),
            _ => None,
        },
        experts: model.expert_stats(),
    })
}

fn opt<T: std::fmt::Display>(v: Option<T>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "null".into())
}

impl BenchResult {
    pub fn to_json(&self, extra: &[(&str, String)]) -> String {
        let mut s = format!(
            "{{\"prompt_tokens\":{},\"gen_tokens\":{},\"ttft_s\":{:.4},\"prefill_tok_s\":{:.3},\"decode_tok_s\":{:.3},\
             \"peak_rss_bytes\":{},\"storage_read_bytes\":{}",
            self.prompt_tokens,
            self.gen_tokens,
            self.ttft_s,
            self.prefill_tps,
            self.decode_tps,
            opt(self.peak_rss),
            opt(self.storage_read)
        );
        if let Some(e) = &self.experts {
            s += &format!(
                ",\"expert_hits\":{},\"expert_misses\":{},\"expert_joined\":{},\"expert_hit_rate\":{:.4},\
                 \"expert_bytes_read\":{},\"expert_read_s\":{:.4},\"prefetches\":{},\"prefetch_used\":{},\"evictions\":{}",
                e.hits, e.misses, e.joined, e.hit_rate(), e.bytes_read, e.read_seconds, e.prefetches, e.prefetch_used, e.evictions
            );
        }
        for (k, v) in extra {
            s += &format!(",\"{k}\":{v}");
        }
        s + "}"
    }
}
