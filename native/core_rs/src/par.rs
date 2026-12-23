//! v6: tiny row-parallel helper shared by the heavy pixel kernels.
//!
//! The Rust core is called from a single Python thread. Camera pipelines are
//! dominated by whole-frame passes whose output rows are **independent**
//! (median blur, separable Gaussian, Sobel, sliding-window max), so splitting
//! the row range across a few workers is deterministic — every output byte is
//! produced by exactly the same arithmetic as the single-threaded path.
//!
//! The budget is bounded (`MAX_WORKERS = 8`, half of a 16-logical-core host)
//! and only applies to frames big enough to amortise the spawn cost. This is
//! a real-time capture program: a kernel that eats every core would starve the
//! two camera reader threads and turn a latency win into dropped frames.

/// Small frames (Python side: 720x540 = 388 800 px) stay single-threaded so the
/// ~60 us spawn cost never dominates.
use std::sync::{Condvar, Mutex};

const PARALLEL_MIN_PIXELS: usize = 150_000;
/// Upper bound on workers regardless of core count.
/// v9: raised from 4 to 8 (half of a 16-logical-core host) so 1080p median
/// blur / fused Canny / Hough voting stay inside the 10 ms detector budget
/// while still leaving cores for the camera reader threads. Small frames stay
/// single-threaded (`PARALLEL_MIN_PIXELS`).
const MAX_WORKERS: usize = 8;

/// How many workers to use for a frame with `pixels` pixels.
#[inline]
pub fn thread_budget(pixels: usize) -> usize {
    if pixels < PARALLEL_MIN_PIXELS {
        return 1;
    }
    let n = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1);
    n.min(MAX_WORKERS).max(1)
}

/// `Send`/`Sync` wrapper so raw image pointers can cross a scoped thread
/// boundary. Safety is the caller's: every worker touches a disjoint row range.
#[derive(Clone, Copy)]
pub struct SendPtr<T>(pub *const T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline(always)]
    pub fn get(self) -> *const T {
        self.0
    }
}

/// Persistent worker pool state for `parallel_rows`.
///
/// Spawning 4 OS threads per call (`std::thread::scope`) cost ~0.4 ms per
/// `parallel_rows` call on Windows/MinGW — more than an entire 1080p
/// morphology pass. The pool wakes pre-spawned workers with a condvar instead.
///
/// v12: multiple concurrent callers (FusionDetector runs `color` / `hough` /
/// `motion` on three Python threads at once) share the same worker pool
/// through a small set of job slots. Workers pull whatever chunk is pending
/// from any active slot, so three simultaneous kernels all stay parallel
/// instead of two of them silently degrading to single-threaded inline work
/// (measured 16.2 ms wall for three concurrent kernels vs ~5 ms serial sum
/// when the old single-job pool fell back inline).
const POOL_CAP: usize = MAX_WORKERS;
const MAX_JOBS: usize = 16;

#[derive(Clone, Copy)]
struct JobSlot {
    active: bool,
    func: Option<unsafe fn(*const (), usize, usize)>,
    ctx: usize,
    chunks: [(usize, usize); POOL_CAP],
    n_chunks: usize,
    next_chunk: usize,
    done: usize,
}

impl JobSlot {
    const EMPTY: JobSlot = JobSlot {
        active: false,
        func: None,
        ctx: 0,
        chunks: [(0, 0); POOL_CAP],
        n_chunks: 0,
        next_chunk: 0,
        done: 0,
    };
}

struct PoolState {
    jobs: [JobSlot; MAX_JOBS],
}

// SAFETY: each `ctx` is the address of the caller's stack closure, kept alive
// by the caller until every chunk signals completion (the caller blocks on
// `done == n_chunks` before returning). `func` is a monomorphised trampoline
// that only ever casts `ctx` back to that same `F`.
unsafe impl Send for PoolState {}

static POOL_STATE: Mutex<PoolState> = Mutex::new(PoolState {
    jobs: [JobSlot::EMPTY; MAX_JOBS],
});
static POOL_CV_START: Condvar = Condvar::new();
static POOL_CV_DONE: Condvar = Condvar::new();
static POOL_INIT: std::sync::Once = std::sync::Once::new();
static POOL_WORKERS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    /// True while a worker (or nested caller) is executing a pool chunk;
    /// nested `parallel_rows` calls run inline to guarantee no self-deadlock.
    static IN_POOL_TASK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

unsafe fn pool_trampoline<F: Fn(usize, usize) + Sync>(
    ctx: *const (),
    y0: usize,
    y1: usize,
) {
    let body = &*(ctx as *const F);
    body(y0, y1);
}

struct PoolTask {
    slot: usize,
    func: unsafe fn(*const (), usize, usize),
    ctx: usize,
    y0: usize,
    y1: usize,
}

fn take_pending_task(st: &mut PoolState) -> Option<PoolTask> {
    for (slot_idx, slot) in st.jobs.iter_mut().enumerate() {
        if slot.active && slot.next_chunk < slot.n_chunks {
            let func = slot.func?;
            let chunk_idx = slot.next_chunk;
            slot.next_chunk += 1;
            let (y0, y1) = slot.chunks[chunk_idx];
            return Some(PoolTask {
                slot: slot_idx,
                func,
                ctx: slot.ctx,
                y0,
                y1,
            });
        }
    }
    None
}

fn pool_worker(_id: usize) {
    loop {
        let task = {
            let mut st = POOL_STATE.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(task) = take_pending_task(&mut st) {
                    break task;
                }
                st = POOL_CV_START
                    .wait(st)
                    .unwrap_or_else(|e| e.into_inner());
            }
        };
        IN_POOL_TASK.with(|flag| flag.set(true));
        unsafe { (task.func)(task.ctx as *const (), task.y0, task.y1) };
        IN_POOL_TASK.with(|flag| flag.set(false));
        let mut st = POOL_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &mut st.jobs[task.slot];
        slot.done += 1;
        if slot.done >= slot.n_chunks {
            POOL_CV_DONE.notify_all();
        }
    }
}

fn ensure_pool() -> usize {
    POOL_INIT.call_once(|| {
        let avail = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1);
        let n = avail.min(POOL_CAP).max(1);
        for id in 0..n {
            let _ = std::thread::Builder::new()
                .name(format!("sphere-core-par-{id}"))
                .spawn(move || pool_worker(id));
        }
        POOL_WORKERS.store(n, std::sync::atomic::Ordering::Release);
    });
    POOL_WORKERS.load(std::sync::atomic::Ordering::Acquire)
}

/// Run `f(y0, y1)` over the row range `0..h`, split into `threads` contiguous
/// chunks. `threads <= 1` runs inline. Chunks remain deterministic (each row
/// produced by the same arithmetic); panics inside a worker would abort the
/// job, but every kernel here is panic-free for validated inputs.
#[inline]
pub fn parallel_rows<F>(threads: usize, h: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    if h == 0 {
        return;
    }
    if threads <= 1 || IN_POOL_TASK.with(|flag| flag.get()) {
        f(0, h);
        return;
    }
    let pool_n = ensure_pool();
    let workers = threads.min(pool_n).min(POOL_CAP).min(h);
    if workers <= 1 {
        f(0, h);
        return;
    }
    let chunk = h.div_ceil(workers);
    let mut chunks = [(0usize, 0usize); POOL_CAP];
    let mut n_chunks = 0usize;
    let mut y0 = 0usize;
    while y0 < h && n_chunks < POOL_CAP {
        let y1 = (y0 + chunk).min(h);
        chunks[n_chunks] = (y0, y1);
        n_chunks += 1;
        y0 = y1;
    }
    let func: unsafe fn(*const (), usize, usize) = pool_trampoline::<F>;
    let ctx = (&f as *const F) as usize;
    let mut st = POOL_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(slot_idx) = st.jobs.iter().position(|slot| !slot.active) else {
        // All slots busy (extreme fan-out): run inline rather than block.
        drop(st);
        f(0, h);
        return;
    };
    let slot = &mut st.jobs[slot_idx];
    slot.active = true;
    slot.func = Some(func);
    slot.ctx = ctx;
    slot.chunks = chunks;
    slot.n_chunks = n_chunks;
    slot.next_chunk = 0;
    slot.done = 0;
    POOL_CV_START.notify_all();
    while st.jobs[slot_idx].done < n_chunks {
        st = POOL_CV_DONE.wait(st).unwrap_or_else(|e| e.into_inner());
    }
    st.jobs[slot_idx] = JobSlot::EMPTY;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn budget_is_bounded_and_small_frames_serial() {
        assert_eq!(thread_budget(10), 1);
        let big = thread_budget(1920 * 1080);
        assert!((1..=MAX_WORKERS).contains(&big), "big={big}");
    }

    #[test]
    fn parallel_rows_covers_every_row_exactly_once() {
        let h = 1000usize;
        let hits: Vec<u32> = vec![0u32; h];
        let counter = AtomicUsize::new(0);
        parallel_rows(4, h, |y0, y1| {
            counter.fetch_add(y1 - y0, Ordering::Relaxed);
        });
        assert_eq!(counter.load(Ordering::Relaxed), h);
        // Single-chunk path writes inline (each chunk owns its own slice).
        let base = SendPtr(hits.as_ptr());
        parallel_rows(1, h, |y0, y1| unsafe {
            let dst = base.get() as *mut u32;
            for i in y0..y1 {
                *dst.add(i) += 1;
            }
        });
        assert!(hits.iter().all(|&v| v == 1));
    }

    #[test]
    fn parallel_rows_concurrent_callers_all_rows_once() {
        let mut handles = Vec::new();
        for caller in 0..3usize {
            handles.push(std::thread::spawn(move || {
                let h = 3000usize;
                let counter = AtomicUsize::new(0);
                parallel_rows(4, h, |y0, y1| {
                    counter.fetch_add(y1 - y0, Ordering::Relaxed);
                });
                assert_eq!(counter.load(Ordering::Relaxed), h, "caller {caller} missed rows");
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
    }
}
