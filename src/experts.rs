//! Routed-expert storage for MoE models: the RAM <-> storage tier.
//!
//! * Experts are read with explicit positional reads (not page faults) into a cache with a
//!   hard byte budget, so memory use is bounded and measurable.
//! * Eviction is LRU, except for a pinned hot set learned from past routing (usage counts
//!   persisted next to the model). The engine gets faster on the workloads you actually run.
//! * A pool of loader threads reads misses while the compute threads work on experts that
//!   are already resident; a request for an expert that is already being read joins that read.
//! * Placement never changes results: an expert's bytes are identical whether they came from
//!   the cache or from disk, and the model combines expert outputs in a fixed order.
use crate::error::Result;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Instant;

/// Where one matrix of every expert of one layer lives in the file.
#[derive(Debug, Clone)]
pub struct ExpertMat {
    /// File offset of each expert's matrix.
    pub offsets: Vec<u64>,
    pub ty: u32,
    pub rows: usize,
    pub cols: usize,
    pub bytes: u64,
}

#[derive(Debug, Clone)]
pub struct LayerExperts {
    pub gate: ExpertMat,
    pub up: ExpertMat,
    pub down: ExpertMat,
}

impl LayerExperts {
    pub fn unit_bytes(&self) -> u64 {
        self.gate.bytes + self.up.bytes + self.down.bytes
    }
}

/// One expert's three matrices, owned.
pub struct ExpertBuf {
    pub gate: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
}

impl ExpertBuf {
    fn bytes(&self) -> u64 {
        (self.gate.len() + self.up.len() + self.down.len()) as u64
    }
}

pub type Loaded = std::result::Result<(usize, Arc<ExpertBuf>), String>;

#[derive(Default)]
pub struct Stats {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub joined: AtomicU64,
    pub prefetches: AtomicU64,
    pub prefetch_used: AtomicU64,
    pub evictions: AtomicU64,
    pub bytes_read: AtomicU64,
    pub read_nanos: AtomicU64,
}

#[derive(Debug, Clone, Default)]
pub struct StatsSnapshot {
    pub hits: u64,
    pub misses: u64,
    pub joined: u64,
    pub prefetches: u64,
    pub prefetch_used: u64,
    pub evictions: u64,
    pub bytes_read: u64,
    pub read_seconds: f64,
    pub cached_bytes: u64,
    pub cached_experts: usize,
    pub pinned_experts: usize,
}

impl StatsSnapshot {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses + self.joined;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

enum Slot {
    /// A read is in flight; these requesters get the result when it lands.
    Loading { waiters: Vec<Sender<Loaded>>, prefetched: bool },
    Ready { buf: Arc<ExpertBuf>, last_used: u64, prefetched: bool },
}

struct Inner {
    map: HashMap<(usize, usize), Slot>,
    tick: u64,
    used: u64,
    budget: u64,
    pinned: HashSet<(usize, usize)>,
    usage: Vec<u64>,
}

struct Job {
    layer: usize,
    expert: usize,
}

pub struct StreamStore {
    layers: Arc<Vec<LayerExperts>>,
    n_experts: usize,
    inner: Arc<Mutex<Inner>>,
    stats: Arc<Stats>,
    jobs: Mutex<Option<Sender<Job>>>,
    loaders: Vec<JoinHandle<()>>,
    usage_path: Option<PathBuf>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Reads exactly `buf.len()` bytes at `offset` without moving a shared cursor (safe to call
/// from several threads on one file).
#[cfg(unix)]
pub fn read_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(windows)]
pub fn read_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        done += n;
    }
    Ok(())
}

fn read_expert(file: &File, le: &LayerExperts, e: usize) -> std::io::Result<ExpertBuf> {
    let rd = |m: &ExpertMat| -> std::io::Result<Vec<u8>> {
        let mut v = vec![0u8; m.bytes as usize];
        read_at(file, &mut v, m.offsets[e])?;
        Ok(v)
    };
    Ok(ExpertBuf { gate: rd(&le.gate)?, up: rd(&le.up)?, down: rd(&le.down)? })
}

/// How a [`StreamStore`] may use memory and storage.
#[derive(Debug, Clone)]
pub struct StreamConfig {
    /// Hard byte budget of the RAM cache.
    pub cache_bytes: u64,
    /// Part of the budget that may hold experts pinned from usage history.
    pub pin_bytes: u64,
    /// Parallel storage reads.
    pub io_threads: usize,
    /// Where routing usage is persisted.
    pub usage_path: Option<PathBuf>,
}

impl StreamStore {
    /// `exclude`: experts held elsewhere (a GPU), never pinned here.
    pub fn open(
        model_path: &Path,
        layers: Vec<LayerExperts>,
        n_experts: usize,
        cfg: StreamConfig,
        exclude: &HashSet<(usize, usize)>,
    ) -> Result<StreamStore> {
        let StreamConfig { cache_bytes, pin_bytes, io_threads, usage_path } = cfg;
        let file = Arc::new(File::open(model_path)?);
        let layers = Arc::new(layers);
        let n_layers = layers.len();
        let inner = Arc::new(Mutex::new(Inner {
            map: HashMap::new(),
            tick: 0,
            used: 0,
            budget: cache_bytes,
            pinned: HashSet::new(),
            usage: vec![0; n_layers * n_experts],
        }));
        let stats = Arc::new(Stats::default());
        let (tx, rx) = channel::<Job>();
        let rx = Arc::new(Mutex::new(rx));
        let mut loaders = Vec::new();
        for i in 0..io_threads.max(1) {
            let (file, layers, inner, stats, rx) =
                (file.clone(), layers.clone(), inner.clone(), stats.clone(), rx.clone());
            loaders.push(
                std::thread::Builder::new()
                    .name(format!("zx-io-{i}"))
                    .spawn(move || loader_loop(file, layers, inner, stats, rx))?,
            );
        }
        let store = StreamStore {
            layers,
            n_experts,
            inner,
            stats,
            jobs: Mutex::new(Some(tx)),
            loaders,
            usage_path,
        };
        store.warm_from_usage(pin_bytes, exclude);
        Ok(store)
    }

    /// Pins the most-used experts (from persisted usage) up to `pin_bytes`, skipping those held
    /// elsewhere (`exclude`, e.g. on a GPU), and starts reading them in the background.
    fn warm_from_usage(&self, pin_bytes: u64, exclude: &HashSet<(usize, usize)>) {
        let Some(path) = &self.usage_path else { return };
        let n_layers = self.layers.len();
        let usage = read_usage(path, n_layers, self.n_experts);
        lock(&self.inner).usage.clone_from(&usage);
        let mut total = 0;
        let mut pins = Vec::new();
        for (l, e) in rank_by_usage(&usage, n_layers, self.n_experts) {
            let unit = self.layers[l].unit_bytes();
            if usage[l * self.n_experts + e] == 0 || total + unit > pin_bytes {
                break;
            }
            if exclude.contains(&(l, e)) {
                continue;
            }
            total += unit;
            pins.push((l, e));
        }
        lock(&self.inner).pinned.extend(pins.iter().copied());
        for (l, e) in pins {
            self.request(l, e, None, true);
        }
    }

    pub fn layer(&self, l: usize) -> &LayerExperts {
        &self.layers[l]
    }

    /// Requests `experts` of `layer`. Every expert is delivered exactly once on the returned
    /// channel: immediately if cached, otherwise when its read completes.
    pub fn fetch(&self, layer: usize, experts: &[usize]) -> Receiver<Loaded> {
        let (tx, rx) = channel();
        {
            let mut inner = lock(&self.inner);
            for &e in experts {
                let i = layer * self.n_experts + e;
                inner.usage[i] += 1;
            }
        }
        for &e in experts {
            self.request(layer, e, Some(tx.clone()), false);
        }
        rx
    }

    /// Counts uses of experts served from elsewhere (a GPU) so usage history stays complete.
    pub fn note_use(&self, layer: usize, experts: &[usize]) {
        let mut inner = lock(&self.inner);
        for &e in experts {
            inner.usage[layer * self.n_experts + e] += 1;
        }
    }

    /// Starts reading experts that will probably be needed soon. Never blocks.
    pub fn prefetch(&self, layer: usize, experts: &[usize]) {
        for &e in experts {
            self.request(layer, e, None, true);
        }
    }

    fn request(&self, layer: usize, e: usize, reply: Option<Sender<Loaded>>, prefetch: bool) {
        let key = (layer, e);
        let mut enqueue = false;
        {
            let mut inner = lock(&self.inner);
            inner.tick += 1;
            let tick = inner.tick;
            match inner.map.get_mut(&key) {
                Some(Slot::Ready { buf, last_used, prefetched }) => {
                    if let Some(tx) = reply {
                        *last_used = tick;
                        self.stats.hits.fetch_add(1, Ordering::Relaxed);
                        if std::mem::replace(prefetched, false) {
                            self.stats.prefetch_used.fetch_add(1, Ordering::Relaxed);
                        }
                        let _ = tx.send(Ok((e, buf.clone())));
                    }
                }
                Some(Slot::Loading { waiters, prefetched }) => {
                    if let Some(tx) = reply {
                        waiters.push(tx);
                        self.stats.joined.fetch_add(1, Ordering::Relaxed);
                        if std::mem::replace(prefetched, false) {
                            self.stats.prefetch_used.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                None => {
                    if prefetch {
                        self.stats.prefetches.fetch_add(1, Ordering::Relaxed);
                    } else {
                        self.stats.misses.fetch_add(1, Ordering::Relaxed);
                    }
                    let waiters = reply.into_iter().collect();
                    inner.map.insert(key, Slot::Loading { waiters, prefetched: prefetch });
                    enqueue = true;
                }
            }
        }
        if enqueue {
            let sent = lock(&self.jobs).as_ref().map(|tx| tx.send(Job { layer, expert: e }).is_ok()).unwrap_or(false);
            if !sent {
                // store shutting down: fail the waiters instead of leaving them blocked
                if let Some(Slot::Loading { waiters, .. }) = lock(&self.inner).map.remove(&key) {
                    for w in waiters {
                        let _ = w.send(Err("expert store is shut down".into()));
                    }
                }
            }
        }
    }

    pub fn stats(&self) -> StatsSnapshot {
        let s = &self.stats;
        let inner = lock(&self.inner);
        StatsSnapshot {
            hits: s.hits.load(Ordering::Relaxed),
            misses: s.misses.load(Ordering::Relaxed),
            joined: s.joined.load(Ordering::Relaxed),
            prefetches: s.prefetches.load(Ordering::Relaxed),
            prefetch_used: s.prefetch_used.load(Ordering::Relaxed),
            evictions: s.evictions.load(Ordering::Relaxed),
            bytes_read: s.bytes_read.load(Ordering::Relaxed),
            read_seconds: s.read_nanos.load(Ordering::Relaxed) as f64 * 1e-9,
            cached_bytes: inner.used,
            cached_experts: inner.map.values().filter(|s| matches!(s, Slot::Ready { .. })).count(),
            pinned_experts: inner.pinned.len(),
        }
    }

    /// Writes routing usage counts so the next run can pin the hot set.
    pub fn save_usage(&self) -> Result<()> {
        let Some(path) = &self.usage_path else { return Ok(()) };
        let inner = lock(&self.inner);
        let mut s = String::from("# ZEngineX expert usage: layer expert count\n");
        for (i, &c) in inner.usage.iter().enumerate() {
            if c > 0 {
                s += &format!("{} {} {}\n", i / self.n_experts, i % self.n_experts, c);
            }
        }
        drop(inner);
        std::fs::write(path, s)?;
        Ok(())
    }
}

/// Usage counts per (layer, expert) from a `.zxusage` file; zeros if missing or unreadable.
pub fn read_usage(path: &Path, n_layers: usize, n_experts: usize) -> Vec<u64> {
    let mut usage = vec![0u64; n_layers * n_experts];
    let text = std::fs::read_to_string(path).unwrap_or_default();
    for line in text.lines() {
        let f: Vec<u64> = line.split_whitespace().filter_map(|x| x.parse().ok()).collect();
        if let [l, e, c] = f[..] {
            let (l, e) = (l as usize, e as usize);
            if l < n_layers && e < n_experts {
                usage[l * n_experts + e] = c;
            }
        }
    }
    usage
}

/// All (layer, expert) pairs, most used first; ties (and no history) interleave layers so every
/// layer gets a fair share of a fast tier.
pub fn rank_by_usage(usage: &[u64], n_layers: usize, n_experts: usize) -> Vec<(usize, usize)> {
    let mut all: Vec<(usize, usize)> = (0..n_experts).flat_map(|e| (0..n_layers).map(move |l| (l, e))).collect();
    all.sort_by(|a, b| usage[b.0 * n_experts + b.1].cmp(&usage[a.0 * n_experts + a.1]));
    all
}

fn loader_loop(
    file: Arc<File>,
    layers: Arc<Vec<LayerExperts>>,
    inner: Arc<Mutex<Inner>>,
    stats: Arc<Stats>,
    rx: Arc<Mutex<Receiver<Job>>>,
) {
    loop {
        let job = match lock(&rx).recv() {
            Ok(j) => j,
            Err(_) => return, // sender dropped: shutting down
        };
        let key = (job.layer, job.expert);
        let t0 = Instant::now();
        let res = read_expert(&file, &layers[job.layer], job.expert);
        stats.read_nanos.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let mut g = lock(&inner);
        let (waiters, prefetched) = match g.map.remove(&key) {
            Some(Slot::Loading { waiters, prefetched }) => (waiters, prefetched),
            Some(other) => {
                g.map.insert(key, other);
                (Vec::new(), false)
            }
            None => (Vec::new(), false),
        };
        match res {
            Ok(buf) => {
                let buf = Arc::new(buf);
                stats.bytes_read.fetch_add(buf.bytes(), Ordering::Relaxed);
                g.tick += 1;
                let tick = g.tick;
                g.used += buf.bytes();
                g.map.insert(key, Slot::Ready { buf: buf.clone(), last_used: tick, prefetched });
                evict(&mut g, &stats);
                drop(g);
                for w in waiters {
                    let _ = w.send(Ok((job.expert, buf.clone())));
                }
            }
            Err(e) => {
                drop(g);
                let msg = format!("reading expert {} of layer {}: {e}", job.expert, job.layer);
                for w in waiters {
                    let _ = w.send(Err(msg.clone()));
                }
            }
        }
    }
}

/// Evicts least-recently-used, unpinned experts until the cache fits its budget. Buffers
/// still held by a computation stay alive (Arc) until it finishes.
fn evict(g: &mut Inner, stats: &Stats) {
    while g.used > g.budget {
        let victim = g
            .map
            .iter()
            .filter_map(|(k, s)| match s {
                Slot::Ready { last_used, .. } if !g.pinned.contains(k) => Some((*last_used, *k)),
                _ => None,
            })
            .min();
        let Some((_, k)) = victim else { break };
        if let Some(Slot::Ready { buf, .. }) = g.map.remove(&k) {
            g.used -= buf.bytes();
            stats.evictions.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl Drop for StreamStore {
    fn drop(&mut self) {
        lock(&self.jobs).take(); // closes the job channel; loaders exit after current reads
        for h in self.loaders.drain(..) {
            let _ = h.join();
        }
    }
}
