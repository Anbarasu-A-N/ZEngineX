//! A persistent worker pool for the compute kernels.
//!
//! Decode runs a few hundred small parallel sections per token; spawning threads for each
//! would cost more than the math. Workers park on a condvar and wake for each section.
//! Work is split by index (`split`), never by arrival, so results are identical whatever
//! the thread count or timing.
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

type Job = dyn Fn(usize, usize) + Sync;

#[derive(Clone, Copy)]
struct JobRef(*const Job);
// SAFETY: the pointee is Sync, and `ThreadPool::run` keeps it alive until all workers finish.
unsafe impl Send for JobRef {}

struct State {
    generation: u64,
    job: Option<JobRef>,
    pending: usize,
    shutdown: bool,
    panicked: bool,
}

struct Shared {
    state: Mutex<State>,
    start: Condvar,
    done: Condvar,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub struct ThreadPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    run_lock: Mutex<()>,
    n: usize,
}

impl ThreadPool {
    pub fn new(threads: usize) -> ThreadPool {
        let n = threads.max(1);
        let shared = Arc::new(Shared {
            state: Mutex::new(State { generation: 0, job: None, pending: 0, shutdown: false, panicked: false }),
            start: Condvar::new(),
            done: Condvar::new(),
        });
        let workers = (1..n)
            .map(|idx| {
                let sh = Arc::clone(&shared);
                std::thread::Builder::new()
                    .name(format!("zx-worker-{idx}"))
                    .spawn(move || worker_loop(sh, idx, n))
                    .expect("failed to spawn worker thread")
            })
            .collect();
        ThreadPool { shared, workers, run_lock: Mutex::new(()), n }
    }

    pub fn threads(&self) -> usize {
        self.n
    }

    /// Calls `f(i, n)` once for each `i` in `0..n` (the calling thread takes `i = 0`) and
    /// returns when all calls have finished. Do not call `run` from inside `f`.
    pub fn run<F: Fn(usize, usize) + Sync>(&self, f: F) {
        if self.n == 1 {
            f(0, 1);
            return;
        }
        let _serial = lock(&self.run_lock);
        let local: &(dyn Fn(usize, usize) + Sync) = &f;
        // SAFETY: lifetime extension only. We do not return before `pending == 0`, i.e. before
        // every worker has finished using the reference, and we clear it before returning.
        let job: &'static Job = unsafe {
            std::mem::transmute::<&(dyn Fn(usize, usize) + Sync), &'static (dyn Fn(usize, usize) + Sync)>(local)
        };
        {
            let mut st = lock(&self.shared.state);
            st.job = Some(JobRef(job as *const Job));
            st.generation += 1;
            st.pending = self.n - 1;
        }
        self.shared.start.notify_all();
        let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(0, self.n)));
        let worker_panicked = {
            let mut st = lock(&self.shared.state);
            while st.pending > 0 {
                st = self.shared.done.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            st.job = None;
            std::mem::replace(&mut st.panicked, false)
        };
        if let Err(p) = mine {
            std::panic::resume_unwind(p);
        }
        if worker_panicked {
            panic!("a ZEngineX worker thread panicked");
        }
    }
}

fn worker_loop(sh: Arc<Shared>, idx: usize, n: usize) {
    let mut seen = 0u64;
    loop {
        let job = {
            let mut st = lock(&sh.state);
            while st.generation == seen && !st.shutdown {
                st = sh.start.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            if st.shutdown {
                return;
            }
            seen = st.generation;
            st.job
        };
        if let Some(JobRef(p)) = job {
            // SAFETY: see `ThreadPool::run`.
            let f: &Job = unsafe { &*p };
            let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(idx, n))).is_ok();
            let mut st = lock(&sh.state);
            if !ok {
                st.panicked = true;
            }
            st.pending -= 1;
            if st.pending == 0 {
                sh.done.notify_all();
            }
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        lock(&self.shared.state).shutdown = true;
        self.shared.start.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// The `i`-th of `n` near-equal contiguous chunks of `0..len`.
pub fn split(len: usize, i: usize, n: usize) -> (usize, usize) {
    let base = len / n;
    let rem = len % n;
    let start = i * base + i.min(rem);
    let end = start + base + usize::from(i < rem);
    (start, end)
}

/// A raw pointer that may cross threads. Callers guarantee disjoint writes.
/// Access it through `get()` inside closures (capturing the field directly would capture a
/// bare raw pointer, which is not `Sync`).
#[derive(Clone, Copy)]
pub struct SendPtr<T>(pub *mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline]
    pub fn get(self) -> *mut T {
        self.0
    }
}

#[derive(Clone, Copy)]
pub struct SendConstPtr<T>(pub *const T);
unsafe impl<T> Send for SendConstPtr<T> {}
unsafe impl<T> Sync for SendConstPtr<T> {}
impl<T> SendConstPtr<T> {
    #[inline]
    pub fn get(self) -> *const T {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn split_covers_range_exactly() {
        for len in [0usize, 1, 7, 100, 1023] {
            for n in 1..9 {
                let mut next = 0;
                for i in 0..n {
                    let (a, b) = split(len, i, n);
                    assert_eq!(a, next);
                    next = b;
                }
                assert_eq!(next, len);
            }
        }
    }

    #[test]
    fn every_index_runs_once_per_section() {
        let pool = ThreadPool::new(4);
        for _ in 0..200 {
            let hits: Vec<AtomicUsize> = (0..4).map(|_| AtomicUsize::new(0)).collect();
            pool.run(|i, n| {
                assert_eq!(n, 4);
                hits[i].fetch_add(1, Ordering::SeqCst);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::SeqCst) == 1));
        }
    }

    #[test]
    fn worker_panic_propagates() {
        let pool = ThreadPool::new(3);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run(|i, _| {
                if i == 2 {
                    panic!("boom");
                }
            })
        }));
        assert!(r.is_err());
        pool.run(|_, _| {}); // still usable afterwards
    }
}
