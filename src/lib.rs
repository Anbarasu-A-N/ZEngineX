//! ZEngineX: an adaptive Rust + C inference engine.
//!
//! Layers, top to bottom:
//! * [`planner`] turns detected hardware ([`hw`]) and a model's footprint into a plan;
//! * [`model`] executes the llama architecture (dense and MoE) with a batched forward pass;
//! * [`experts`] streams routed experts between storage and a bounded RAM cache;
//! * [`gpu`] runs layers, the output head and experts on every usable GPU (OpenCL);
//! * [`pool`] runs kernel sections on persistent worker threads;
//! * [`ffi`] binds the C kernels in `csrc/`, which do the arithmetic.
pub mod bench;
pub mod error;
pub mod experts;
pub mod ffi;
pub mod gguf;
pub mod gpu;
pub mod hw;
pub mod model;
pub mod planner;
pub mod pool;
pub mod quality;
pub mod quantize;
pub mod sampler;
pub mod tokenizer;

pub use error::{Error, Result};

use model::{LoadOptions, Model};
use planner::{Footprint, Plan, Request};
use pool::ThreadPool;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizer::Tokenizer;

/// A model loaded according to a plan for this machine, with its worker pool.
pub struct Engine {
    pub model: Model,
    pub tokenizer: std::result::Result<Tokenizer, Error>,
    pub plan: Plan,
    pub hw: hw::HwInfo,
    pub footprint: Footprint,
    pub pool: ThreadPool,
    pub load_seconds: f64,
}

/// Where routing statistics for a model are kept: next to the model file.
pub fn usage_path(model: &Path) -> PathBuf {
    let mut p = model.as_os_str().to_owned();
    p.push(".zxusage");
    PathBuf::from(p)
}

/// Detects the hardware, grants resources (all of them unless `req.resources` limits them),
/// plans, and loads `path` accordingly.
pub fn load(path: &Path, req: &Request) -> Result<Engine> {
    let t0 = Instant::now();
    let (map, g) = model::open_gguf(path)?;
    let hw = hw::detect();
    let footprint = Footprint::from_gguf(&g);
    let plan = planner::plan(&hw, &footprint, req);
    let opts = LoadOptions {
        placement: plan.experts.clone(),
        prefault_dense: plan.prefault_dense,
        usage_file: Some(usage_path(path)),
        gpu: plan.gpu.clone(),
    };
    let model = Model::from_parts(path, map, &g, &opts)?;
    let tokenizer = Tokenizer::from_gguf(&g);
    let pool = ThreadPool::new(plan.threads);
    Ok(Engine { model, tokenizer, plan, hw, footprint, pool, load_seconds: t0.elapsed().as_secs_f64() })
}
