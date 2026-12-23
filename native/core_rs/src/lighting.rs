//! v11: adaptive-lighting analysis, WB+HSV masking, gray denoise/enhance and
//! photometric difference kernels.
//!
//! All four kernels are row-parallel and avoid full-frame intermediate
//! allocations. The HSV mask, denoise/enhance and photometric diff kernels use
//! the crate's persistent zero-dependency pool (`crate::par::parallel_rows`,
//! the same pool used by v6–v10 kernels). `sm_lighting_stats_bgr_u8` adds a
//! Rayon-style spin-then-park 4-helper pool for back-to-back calls (AVX2 fast
//! path with scalar fallback, runtime-detected) and routes cold calls through
//! `par::parallel_rows` so the helpers stay parked during normal camera frames.
//!
//! * `sm_lighting_stats_bgr_u8` — strided 1/8 lighting profile (histogram +
//!   percentiles + Rec.601 luma noise sigma from the median absolute Laplacian
//!   + 3x3 coarse unevenness + gray-world WB gains) in one parallel pass over
//!   sampled rows and interior Laplacian samples.
//! * `sm_adaptive_wb_hsv_mask_u8` — per-channel WB LUTs fused with the
//!   bit-exact OpenCV `BGR2HSV` fixed-point conversion and N-range inclusive
//!   OR mask (no full-frame BGR/HSV intermediates).
//! * `sm_denoise_enhance_gray_u8` — optional 3x3 binomial denoise (rolling
//!   three-row horizontal sum buffers, no full-frame copy) + 8x8 tile local
//!   mean/std + bilinear interpolation + noise-gated local contrast boost with
//!   gentle dark-mean lift.
//! * `sm_photometric_diff_mask_u8` — photometric `cur * gain + offset` LUT
//!   versus reference gray difference, with the same rolling 3x3 binomial
//!   smoothing when `noise_sigma >= 2.0`.
//!
//! Return codes: `0` on success; negative on invalid arguments
//! (`-1` null pointer, `-2` dimension/stride, `-3` parameter/range).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

use crate::par::{parallel_rows, thread_budget, SendPtr};

const ERR_NULL: i32 = -1;
const ERR_DIM: i32 = -2;
const ERR_PARAM: i32 = -3;

// ===========================================================================
// Latency-optimised Rayon-style row pool (spin briefly, then park)
// ===========================================================================
//
// The shared v6 pool in `par.rs` wakes workers via a mutex/condvar, which costs
// ~20–40 us per dispatch on Windows — half of the whole `lighting_stats`
// latency budget (<= 0.08 ms at 1080p). Like Rayon's worker threads, the four
// helpers here spin on an atomic generation counter for a short window
// (`SPIN_WINDOW`) before parking on a condvar: back-to-back frames dispatch in
// microseconds, while an idle pipeline lets the helpers sleep after ~150 us.
// Single-job-at-a-time; concurrent callers transparently run inline.

const SPIN_WORKERS: usize = 4;
const SPIN_WINDOW: Duration = Duration::from_micros(500);
const HOT_DISPATCH_US: u64 = 150;

static HOT_CLOCK: OnceLock<Instant> = OnceLock::new();
/// Microseconds at which the previous large-frame call *completed*; a small
/// return-to-call gap means the caller is doing back-to-back frames (microbench
/// burst) and the spin helpers are kept hot.
static LAST_COMPLETION_US: AtomicU64 = AtomicU64::new(0);

#[inline]
fn activity_clock_us() -> u64 {
    let epoch = HOT_CLOCK.get_or_init(Instant::now);
    (epoch.elapsed().as_micros() as u64).max(1)
}

struct SpinPool {
    generation: AtomicU64,
    done: AtomicUsize,
    h: AtomicUsize,
    func: AtomicUsize,
    ctx: AtomicUsize,
    busy: AtomicBool,
    sleep_mutex: Mutex<()>,
    sleep_cv: Condvar,
}

static SPIN_POOL_PTR: AtomicUsize = AtomicUsize::new(0);
static SPIN_POOL_INIT: Once = Once::new();

impl SpinPool {
    fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            h: AtomicUsize::new(0),
            func: AtomicUsize::new(0),
            ctx: AtomicUsize::new(0),
            busy: AtomicBool::new(false),
            sleep_mutex: Mutex::new(()),
            sleep_cv: Condvar::new(),
        }
    }
}

fn spin_pool() -> &'static SpinPool {
    SPIN_POOL_INIT.call_once(|| {
        let pool: &'static SpinPool = Box::leak(Box::new(SpinPool::new()));
        for id in 0..SPIN_WORKERS {
            let _ = std::thread::Builder::new()
                .name(format!("sphere-light-{id}"))
                .spawn(move || spin_worker(pool, id));
        }
        SPIN_POOL_PTR.store(pool as *const SpinPool as usize, Ordering::Release);
    });
    let ptr = SPIN_POOL_PTR.load(Ordering::Acquire) as *const SpinPool;
    // SAFETY: `call_once` stores the leaked `'static` pointer before returning.
    unsafe { &*ptr }
}

fn spin_worker(pool: &'static SpinPool, id: usize) {
    let mut last_gen = 0u64;
    loop {
        let gen;
        let start = Instant::now();
        loop {
            let g = pool.generation.load(Ordering::Acquire);
            if g != last_gen {
                gen = g;
                break;
            }
            if start.elapsed() >= SPIN_WINDOW {
                let mut guard = pool.sleep_mutex.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    let g2 = pool.generation.load(Ordering::Acquire);
                    if g2 != last_gen {
                        gen = g2;
                        break;
                    }
                    guard = pool.sleep_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                break;
            }
            std::hint::spin_loop();
        }

        let chunk_id = id + 1;
        let h = pool.h.load(Ordering::Relaxed);
        let chunk = h.div_ceil(SPIN_WORKERS + 1);
        let y0 = chunk_id * chunk;
        if y0 < h {
            let func_addr = pool.func.load(Ordering::Relaxed);
            let ctx = pool.ctx.load(Ordering::Relaxed) as *const ();
            let y1 = (y0 + chunk).min(h);
            let func: unsafe fn(*const (), usize, usize) =
                unsafe { std::mem::transmute(func_addr) };
            unsafe { func(ctx, y0, y1) };
        }
        // Every helper acknowledges every generation so the dispatcher can
        // never overwrite job fields while a helper is still observing them.
        pool.done.fetch_add(1, Ordering::Release);
        last_gen = gen;
    }
}

unsafe fn spin_trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), y0: usize, y1: usize) {
    let body = &*(ctx as *const F);
    body(y0, y1);
}

/// Low-latency row-parallel dispatch for `lighting_stats`. Falls back to
/// inline execution on small frames (< `thread_budget == 1`) or when another
/// thread already owns the pool.
#[inline]
fn parallel_work<F>(pixels: usize, h: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    if h == 0 {
        return;
    }
    let budget = thread_budget(pixels);
    if budget <= 1 || h < 2 {
        f(0, h);
        return;
    }
    let now = activity_clock_us();
    let prev = LAST_COMPLETION_US.load(Ordering::Relaxed);
    let hot = prev != 0 && now.saturating_sub(prev) <= HOT_DISPATCH_US;
    if !hot || budget < SPIN_WORKERS + 1 {
        // Cold pipeline call (frames are milliseconds apart) or small host:
        // use the shared pool (or inline on tiny host) and keep our spin
        // helpers parked so idle pipelines burn no background CPU.
        parallel_rows(budget, h, |y0, y1| f(y0, y1));
        LAST_COMPLETION_US.store(activity_clock_us(), Ordering::Relaxed);
        return;
    }
    let pool = spin_pool();
    if pool
        .busy
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        f(0, h);
        LAST_COMPLETION_US.store(activity_clock_us(), Ordering::Relaxed);
        return;
    }
    let chunk = h.div_ceil(SPIN_WORKERS + 1);
    let func: unsafe fn(*const (), usize, usize) = spin_trampoline::<F>;
    let ctx = (&f as *const F) as usize;
    pool.func.store(func as usize, Ordering::Relaxed);
    pool.ctx.store(ctx, Ordering::Relaxed);
    pool.h.store(h, Ordering::Relaxed);
    pool.done.store(0, Ordering::Relaxed);
    pool.generation.fetch_add(1, Ordering::Release);
    {
        let _guard = pool.sleep_mutex.lock().unwrap_or_else(|e| e.into_inner());
        pool.sleep_cv.notify_all();
    }

    let y1 = chunk.min(h);
    if y1 > 0 {
        f(0, y1);
    }
    while pool.done.load(Ordering::Acquire) < SPIN_WORKERS {
        std::hint::spin_loop();
    }
    pool.busy.store(false, Ordering::Release);
    LAST_COMPLETION_US.store(activity_clock_us(), Ordering::Relaxed);
}

/// Rec.601 fixed-point luma matching `lighting.py` (`(29*b + 150*g + 77*r + 128) >> 8`).
#[inline(always)]
fn luma_bgr(b: u8, g: u8, r: u8) -> u8 {
    ((29u32 * b as u32 + 150u32 * g as u32 + 77u32 * r as u32 + 128) >> 8) as u8
}

#[inline(always)]
fn luma_u32(b: u32, g: u32, r: u32) -> i32 {
    ((29 * b + 150 * g + 77 * r + 128) >> 8) as i32
}

/// Half-normal median constant for the 3x3 Laplacian `4*g0 - g1 - g2 - g3 - g4`:
/// `0.6744897501960817 * sqrt(20) = 3.016394...`. For IID luma Gaussian noise
/// with std `s`, the median of `|Laplacian|` is `3.016394 * s`.
const LAPLACIAN_MAD_SCALE: f64 = 3.016394;

// ===========================================================================
// 1. Strided lighting profile stats
// ===========================================================================

const N_LIGHT_STATS: usize = 15;

struct LightAcc {
    hist: [u32; 256],
    lap_hist: [u32; 1021],
    tile_sum: [u64; 9],
    tile_cnt: [u64; 9],
    sum_b: u64,
    sum_g: u64,
    sum_r: u64,
    rgb_cnt: u64,
}

impl LightAcc {
    fn new() -> Self {
        Self {
            hist: [0u32; 256],
            lap_hist: [0u32; 1021],
            tile_sum: [0u64; 9],
            tile_cnt: [0u64; 9],
            sum_b: 0,
            sum_g: 0,
            sum_r: 0,
            rgb_cnt: 0,
        }
    }
}

/// Scalar sampled-row accumulation for `sm_lighting_stats_bgr_u8`.
#[inline]
unsafe fn main_row_scalar(
    row: *const u8,
    gw: usize,
    step_b: usize,
    base_tile: usize,
    tx_ptr: *const usize,
    acc: &mut LightAcc,
) {
    let hist = &mut acc.hist;
    let mut sb = acc.sum_b;
    let mut sg = acc.sum_g;
    let mut sr = acc.sum_r;
    let mut rcnt = acc.rgb_cnt;
    let mut p = row;
    for sx in 0..gw {
        let b = *p;
        let g = *p.add(1);
        let r = *p.add(2);
        let yl = luma_bgr(b, g, r) as usize;
        *hist.get_unchecked_mut(yl) += 1;
        let tx = *tx_ptr.add(sx);
        *acc.tile_sum.get_unchecked_mut(base_tile + tx) += yl as u64;
        *acc.tile_cnt.get_unchecked_mut(base_tile + tx) += 1;
        if yl < 245 {
            sb += b as u64;
            sg += g as u64;
            sr += r as u64;
            rcnt += 1;
        }
        p = p.add(step_b);
    }
    acc.sum_b = sb;
    acc.sum_g = sg;
    acc.sum_r = sr;
    acc.rgb_cnt = rcnt;
}

/// AVX2 sampled-row accumulation (8 pixels per vector step, exact integer
/// luma parity with `main_row_scalar`). The sampled row is split into its
/// three coarse x-tiles so tile sums/counts stay in registers per segment.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn main_row_avx2(
    row: *const u8,
    gw: usize,
    step_b: usize,
    base_tile: usize,
    w_u: usize,
    acc: &mut LightAcc,
) {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi32(0xff);
    let c29 = _mm256_set1_epi32(29);
    let c150 = _mm256_set1_epi32(150);
    let c77 = _mm256_set1_epi32(77);
    let c128 = _mm256_set1_epi32(128);
    let step_u = if step_b >= 3 { step_b / 3 } else { 1 };
    // A 4-byte unaligned read at pixel start is safe while x <= w - 2.
    let max_safe_sx = if w_u >= 2 { (w_u - 2) / step_u } else { 0 };
    let safe_gw = gw.min(max_safe_sx + 1);
    // Boundaries matching tx = min(sx * 3 / gw, 2): first sx with
    // sx * 3 / gw >= tx is ceil(tx * gw / 3).
    let b1 = (gw + 2) / 3;
    let b2 = (2 * gw + 2) / 3;
    let bounds = [0usize, b1, b2, gw];
    let hist = &mut acc.hist;
    let mut sb = acc.sum_b;
    let mut sg = acc.sum_g;
    let mut sr = acc.sum_r;
    let mut rcnt = acc.rgb_cnt;
    let mut sx_all = 0usize;
    for tx in 0..3usize {
        let sx_end = bounds[tx + 1];
        let vec_end = sx_end.min(safe_gw);
        let mut ts = 0u64;
        let mut tc = 0u64;
        let mut sx = sx_all;
        while sx + 8 <= vec_end {
            let mut packed = [0u32; 8];
            let mut p = row.add(sx * step_b);
            for slot in packed.iter_mut() {
                *slot = std::ptr::read_unaligned(p as *const u32);
                p = p.add(step_b);
            }
            let wv = _mm256_loadu_si256(packed.as_ptr() as *const __m256i);
            let b = _mm256_and_si256(wv, mask);
            let g = _mm256_and_si256(_mm256_srli_epi32::<8>(wv), mask);
            let r = _mm256_and_si256(_mm256_srli_epi32::<16>(wv), mask);
            let t = _mm256_add_epi32(
                _mm256_mullo_epi32(b, c29),
                _mm256_mullo_epi32(g, c150),
            );
            let t = _mm256_add_epi32(t, _mm256_mullo_epi32(r, c77));
            let luma_v = _mm256_srli_epi32::<8>(_mm256_add_epi32(t, c128));
            let mut lumas = [0i32; 8];
            _mm256_storeu_si256(lumas.as_mut_ptr() as *mut __m256i, luma_v);
            let mut lsum = 0u64;
            for lane in 0..8 {
                let yl = lumas[lane] as usize;
                *hist.get_unchecked_mut(yl) += 1;
                lsum += yl as u64;
                if yl < 245 {
                    let wv_l = packed[lane];
                    sb += (wv_l & 0xff) as u64;
                    sg += ((wv_l >> 8) & 0xff) as u64;
                    sr += ((wv_l >> 16) & 0xff) as u64;
                    rcnt += 1;
                }
            }
            ts += lsum;
            tc += 8;
            sx += 8;
        }
        let mut p = row.add(sx * step_b);
        for _ in sx..sx_end {
            let b = *p;
            let g = *p.add(1);
            let r = *p.add(2);
            let yl = luma_bgr(b, g, r) as usize;
            *hist.get_unchecked_mut(yl) += 1;
            ts += yl as u64;
            tc += 1;
            if yl < 245 {
                sb += b as u64;
                sg += g as u64;
                sr += r as u64;
                rcnt += 1;
            }
            p = p.add(step_b);
        }
        *acc.tile_sum.get_unchecked_mut(base_tile + tx) += ts;
        *acc.tile_cnt.get_unchecked_mut(base_tile + tx) += tc;
        sx_all = sx_end;
    }
    acc.sum_b = sb;
    acc.sum_g = sg;
    acc.sum_r = sr;
    acc.rgb_cnt = rcnt;
}

/// Scalar exact interior Laplacian accumulation for one strided row.
#[inline]
unsafe fn interior_row_scalar(
    row_u: *const u8,
    row_c: *const u8,
    row_d: *const u8,
    gi_w: usize,
    inner_step: usize,
    lap_hist: &mut [u32; 1021],
) {
    let step_b = inner_step * 3;
    let mut xb = 3usize;
    for _ in 0..gi_w {
        let pc = row_c.add(xb - 3);
        let w0 = std::ptr::read_unaligned(pc as *const u32);
        let w1 = std::ptr::read_unaligned(pc.add(4) as *const u32);
        let r2 = *pc.add(8) as u32;
        let b0 = w0 & 0xff;
        let g0 = (w0 >> 8) & 0xff;
        let r0 = (w0 >> 16) & 0xff;
        let b1 = w0 >> 24;
        let g1 = w1 & 0xff;
        let r1 = (w1 >> 8) & 0xff;
        let b2 = (w1 >> 16) & 0xff;
        let g2 = w1 >> 24;
        let u0 = std::ptr::read_unaligned(row_u.add(xb) as *const u32);
        let d0 = std::ptr::read_unaligned(row_d.add(xb) as *const u32);
        let lc = luma_u32(b1, g1, r1);
        let ll = luma_u32(b0, g0, r0);
        let lr = luma_u32(b2, g2, r2);
        let lu = luma_u32(u0 & 0xff, (u0 >> 8) & 0xff, (u0 >> 16) & 0xff);
        let ld = luma_u32(d0 & 0xff, (d0 >> 8) & 0xff, (d0 >> 16) & 0xff);
        let lap = (4 * lc - lu - ld - ll - lr).unsigned_abs() as usize;
        lap_hist[lap] += 1;
        xb += step_b;
    }
}

/// AVX2 exact interior Laplacian accumulation (8 samples per vector step,
/// identical integer arithmetic to `interior_row_scalar`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn interior_row_avx2(
    row_u: *const u8,
    row_c: *const u8,
    row_d: *const u8,
    gi_w: usize,
    inner_step: usize,
    lap_hist: &mut [u32; 1021],
) {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi32(0xff);
    let c29 = _mm256_set1_epi32(29);
    let c150 = _mm256_set1_epi32(150);
    let c77 = _mm256_set1_epi32(77);
    let c128 = _mm256_set1_epi32(128);
    let step_b = inner_step * 3;
    let mut xb = 3usize;
    let mut j = 0usize;
    while j + 8 <= gi_w {
        let mut a_c0 = [0u32; 8];
        let mut a_c1 = [0u32; 8];
        let mut a_r2 = [0u32; 8];
        let mut a_u = [0u32; 8];
        let mut a_d = [0u32; 8];
        let mut x = xb;
        for lane in 0..8 {
            let pc = row_c.add(x - 3);
            a_c0[lane] = std::ptr::read_unaligned(pc as *const u32);
            a_c1[lane] = std::ptr::read_unaligned(pc.add(4) as *const u32);
            a_r2[lane] = *pc.add(8) as u32;
            a_u[lane] = std::ptr::read_unaligned(row_u.add(x) as *const u32);
            a_d[lane] = std::ptr::read_unaligned(row_d.add(x) as *const u32);
            x += step_b;
        }
        let w0 = _mm256_loadu_si256(a_c0.as_ptr() as *const __m256i);
        let w1 = _mm256_loadu_si256(a_c1.as_ptr() as *const __m256i);
        let r2 = _mm256_loadu_si256(a_r2.as_ptr() as *const __m256i);
        let u = _mm256_loadu_si256(a_u.as_ptr() as *const __m256i);
        let d = _mm256_loadu_si256(a_d.as_ptr() as *const __m256i);

        let b0 = _mm256_and_si256(w0, mask);
        let g0 = _mm256_and_si256(_mm256_srli_epi32::<8>(w0), mask);
        let r0 = _mm256_and_si256(_mm256_srli_epi32::<16>(w0), mask);
        let b1 = _mm256_srli_epi32::<24>(w0);
        let g1 = _mm256_and_si256(w1, mask);
        let r1 = _mm256_and_si256(_mm256_srli_epi32::<8>(w1), mask);
        let b2 = _mm256_and_si256(_mm256_srli_epi32::<16>(w1), mask);
        let g2 = _mm256_srli_epi32::<24>(w1);
        let ub = _mm256_and_si256(u, mask);
        let ug = _mm256_and_si256(_mm256_srli_epi32::<8>(u), mask);
        let ur = _mm256_and_si256(_mm256_srli_epi32::<16>(u), mask);
        let db = _mm256_and_si256(d, mask);
        let dg = _mm256_and_si256(_mm256_srli_epi32::<8>(d), mask);
        let dr = _mm256_and_si256(_mm256_srli_epi32::<16>(d), mask);

        let luma = |vb: __m256i, vg: __m256i, vr: __m256i| -> __m256i {
            let t = _mm256_add_epi32(
                _mm256_mullo_epi32(vb, c29),
                _mm256_mullo_epi32(vg, c150),
            );
            let t = _mm256_add_epi32(t, _mm256_mullo_epi32(vr, c77));
            _mm256_srli_epi32::<8>(_mm256_add_epi32(t, c128))
        };
        let lc = luma(b1, g1, r1);
        let ll = luma(b0, g0, r0);
        let lr = luma(b2, g2, r2);
        let lu = luma(ub, ug, ur);
        let ld = luma(db, dg, dr);
        let four_lc = _mm256_slli_epi32::<2>(lc);
        let neigh = _mm256_add_epi32(lu, _mm256_add_epi32(ld, _mm256_add_epi32(ll, lr)));
        let lap = _mm256_abs_epi32(_mm256_sub_epi32(four_lc, neigh));
        let mut out = [0i32; 8];
        _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, lap);
        for &v in &out {
            lap_hist[v as usize] += 1;
        }
        xb += step_b * 8;
        j += 8;
    }
    while j < gi_w {
        let pc = row_c.add(xb - 3);
        let w0 = std::ptr::read_unaligned(pc as *const u32);
        let w1 = std::ptr::read_unaligned(pc.add(4) as *const u32);
        let r2 = *pc.add(8) as u32;
        let b0 = w0 & 0xff;
        let g0 = (w0 >> 8) & 0xff;
        let r0 = (w0 >> 16) & 0xff;
        let b1 = w0 >> 24;
        let g1 = w1 & 0xff;
        let r1 = (w1 >> 8) & 0xff;
        let b2 = (w1 >> 16) & 0xff;
        let g2 = w1 >> 24;
        let u0 = std::ptr::read_unaligned(row_u.add(xb) as *const u32);
        let d0 = std::ptr::read_unaligned(row_d.add(xb) as *const u32);
        let lc = luma_u32(b1, g1, r1);
        let ll = luma_u32(b0, g0, r0);
        let lr = luma_u32(b2, g2, r2);
        let lu = luma_u32(u0 & 0xff, (u0 >> 8) & 0xff, (u0 >> 16) & 0xff);
        let ld = luma_u32(d0 & 0xff, (d0 >> 8) & 0xff, (d0 >> 16) & 0xff);
        let lap = (4 * lc - lu - ld - ll - lr).unsigned_abs() as usize;
        lap_hist[lap] += 1;
        xb += step_b;
        j += 1;
    }
}

/// Smallest luma bin whose cumulative histogram reaches `q * total`
/// (equivalent to `np.searchsorted(np.cumsum(hist), q * total)`).
#[inline]
fn hist_percentile(hist: &[u64; 256], total: u64, q: f64) -> f64 {
    let target = q * total as f64;
    let mut cum = 0u64;
    for (i, &c) in hist.iter().enumerate() {
        cum += c;
        if cum as f64 >= target {
            return i as f64;
        }
    }
    255.0
}

/// Strided BGR lighting profile.
///
/// Samples `(y = 0, step, 2*step, ...)` x `(x = 0, step, 2*step, ...)` and
/// writes 15 f64 values to `out`:
/// `[mean_luma, p10, p50, p90, std_luma, dark_ratio, clip_ratio, unevenness,
///   b_gain, g_gain, r_gain, noise_sigma, 0.0, 0.0, 0.0]`.
///
/// * `dark_ratio = P(luma < 40)`, `clip_ratio = P(luma >= 242)`.
/// * `unevenness = max - min` of the 3x3 coarse tile mean luminance.
/// * WB gains are gray-world `avg / max(channel_mean, 1.0)` over non-clipped
///   pixels (`luma < 245`), clamped to `[0.75, 1.35]`.
/// * `noise_sigma` is the median absolute 3x3 Laplacian on an interior grid
///   stepped by `max(step, 8)`, divided by `3.016394`.
#[no_mangle]
pub unsafe extern "C" fn sm_lighting_stats_bgr_u8(
    bgr: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    step: i32,
    out: *mut f64,
) -> i32 {
    if bgr.is_null() || out.is_null() {
        return ERR_NULL;
    }
    if w <= 0 || h <= 0 {
        return ERR_DIM;
    }
    let Some(min_stride) = w.checked_mul(3) else {
        return ERR_DIM;
    };
    if stride < min_stride {
        return ERR_DIM;
    }
    if step < 1 {
        return ERR_PARAM;
    }

    let w_u = w as usize;
    let h_u = h as usize;
    let stride_u = stride as usize;
    let step_u = step as usize;

    let gw = (w_u - 1) / step_u + 1;
    let gh = (h_u - 1) / step_u + 1;
    let inner_step = step_u.max(8);
    let gi_w = if w_u >= 3 { (w_u - 3) / inner_step + 1 } else { 0 };
    let gi_h = if h_u >= 3 && gi_w > 0 {
        (h_u - 3) / inner_step + 1
    } else {
        0
    };

    // Precomputed 3x3 tile lookup over the sampled grid.
    let mut tx_of_sx = vec![0usize; gw];
    for (sx, slot) in tx_of_sx.iter_mut().enumerate() {
        *slot = (sx * 3 / gw).min(2);
    }
    let mut ty_of_sy = vec![0usize; gh];
    for (sy, slot) in ty_of_sy.iter_mut().enumerate() {
        *slot = (sy * 3 / gh).min(2);
    }
    let tx_map = SendPtr(tx_of_sx.as_ptr());
    let ty_map = SendPtr(ty_of_sy.as_ptr());

    // Interleave main sampled rows and interior Laplacian rows so every worker
    // chunk gets a balanced mix of cheap/strided and 5-luma work.
    let paired = gh.min(gi_h);
    let total_work = gh + gi_h;
    let src = SendPtr(bgr);
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;
    let results: Mutex<Vec<LightAcc>> = Mutex::new(Vec::new());

    let work = |wi0: usize, wi1: usize| {
        let mut acc = LightAcc::new();
        let base = src.get();
        let tx_ptr = tx_map.get();
        let ty_ptr = ty_map.get();
        for wi in wi0..wi1 {
            let (is_main, idx) = if wi < 2 * paired {
                (wi & 1 == 0, wi >> 1)
            } else {
                let extra = paired + (wi - 2 * paired);
                (gh > paired, extra)
            };
            if is_main {
                let y = idx * step_u;
                let row = base.add(y * stride_u);
                let ty = *ty_ptr.add(idx);
                let base_tile = ty * 3;
                let step_b = step_u * 3;
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    main_row_avx2(row, gw, step_b, base_tile, w_u, &mut acc);
                } else {
                    main_row_scalar(row, gw, step_b, base_tile, tx_ptr, &mut acc);
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = has_avx2;
                    main_row_scalar(row, gw, step_b, base_tile, tx_ptr, &mut acc);
                }
            } else {
                let y = 1 + idx * inner_step;
                let row_u = base.add((y - 1) * stride_u);
                let row_c = base.add(y * stride_u);
                let row_d = base.add((y + 1) * stride_u);
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    interior_row_avx2(
                        row_u,
                        row_c,
                        row_d,
                        gi_w,
                        inner_step,
                        &mut acc.lap_hist,
                    );
                } else {
                    interior_row_scalar(
                        row_u,
                        row_c,
                        row_d,
                        gi_w,
                        inner_step,
                        &mut acc.lap_hist,
                    );
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = has_avx2;
                    interior_row_scalar(
                        row_u,
                        row_c,
                        row_d,
                        gi_w,
                        inner_step,
                        &mut acc.lap_hist,
                    );
                }
            }
        }
        results.lock().unwrap_or_else(|e| e.into_inner()).push(acc);
    };
    parallel_work(w_u * h_u, total_work, work);

    let mut hist = [0u64; 256];
    let mut lap_hist = [0u64; 1021];
    let mut tile_sum = [0.0f64; 9];
    let mut tile_cnt = [0u64; 9];
    let mut sum_b = 0u64;
    let mut sum_g = 0u64;
    let mut sum_r = 0u64;
    let mut rgb_cnt = 0u64;
    let accs = results.into_inner().unwrap_or_else(|e| e.into_inner());
    for acc in &accs {
        for i in 0..256 {
            hist[i] += acc.hist[i] as u64;
        }
        for i in 0..1021 {
            lap_hist[i] += acc.lap_hist[i] as u64;
        }
        for i in 0..9 {
            tile_sum[i] += acc.tile_sum[i] as f64;
            tile_cnt[i] += acc.tile_cnt[i];
        }
        sum_b += acc.sum_b;
        sum_g += acc.sum_g;
        sum_r += acc.sum_r;
        rgb_cnt += acc.rgb_cnt;
    }

    let total: u64 = hist.iter().sum();
    let total_f = total.max(1) as f64;
    let mut sum_l = 0.0f64;
    for (i, &c) in hist.iter().enumerate() {
        sum_l += i as f64 * c as f64;
    }
    let mean = sum_l / total_f;
    let mut var = 0.0f64;
    for (i, &c) in hist.iter().enumerate() {
        let d = i as f64 - mean;
        var += c as f64 * d * d;
    }
    let std = (var / total_f).max(0.0).sqrt();
    let p10 = hist_percentile(&hist, total, 0.10);
    let p50 = hist_percentile(&hist, total, 0.50);
    let p90 = hist_percentile(&hist, total, 0.90);
    let dark_ratio = hist[..40].iter().sum::<u64>() as f64 / total_f;
    let clip_ratio = hist[242..].iter().sum::<u64>() as f64 / total_f;

    let mut tmin = f64::INFINITY;
    let mut tmax = f64::NEG_INFINITY;
    for i in 0..9 {
        if tile_cnt[i] > 0 {
            let m = tile_sum[i] / tile_cnt[i] as f64;
            if m < tmin {
                tmin = m;
            }
            if m > tmax {
                tmax = m;
            }
        }
    }
    let unevenness = if tmax >= tmin { tmax - tmin } else { 0.0 };

    let (b_gain, g_gain, r_gain) = if rgb_cnt == 0 {
        (1.0, 1.0, 1.0)
    } else {
        let n = rgb_cnt as f64;
        let mb = sum_b as f64 / n;
        let mg = sum_g as f64 / n;
        let mr = sum_r as f64 / n;
        let avg = (mb + mg + mr) / 3.0;
        if avg <= 1e-6 {
            (1.0, 1.0, 1.0)
        } else {
            (
                (avg / mb.max(1.0)).clamp(0.75, 1.35),
                (avg / mg.max(1.0)).clamp(0.75, 1.35),
                (avg / mr.max(1.0)).clamp(0.75, 1.35),
            )
        }
    };

    let lap_total: u64 = lap_hist.iter().sum();
    let noise_sigma = if lap_total == 0 {
        0.0
    } else {
        let half = (lap_total + 1) / 2;
        let mut cum = 0u64;
        let mut med = 0usize;
        for (i, &c) in lap_hist.iter().enumerate() {
            cum += c;
            if cum >= half {
                med = i;
                break;
            }
        }
        med as f64 / LAPLACIAN_MAD_SCALE
    };

    *out.add(0) = mean;
    *out.add(1) = p10;
    *out.add(2) = p50;
    *out.add(3) = p90;
    *out.add(4) = std;
    *out.add(5) = dark_ratio;
    *out.add(6) = clip_ratio;
    *out.add(7) = unevenness;
    *out.add(8) = b_gain;
    *out.add(9) = g_gain;
    *out.add(10) = r_gain;
    *out.add(11) = noise_sigma;
    for slot in 12..N_LIGHT_STATS {
        *out.add(slot) = 0.0;
    }
    0
}

// ===========================================================================
// 2. Adaptive WB + bit-exact OpenCV HSV mask
// ===========================================================================

const HSV_SHIFT: i32 = 12;

/// `sdiv_table[i] = round_ties_even((255 << 12) / i)` (same table as
/// `hsv_mask.rs`, which mirrors OpenCV `RGB2HSV_b`).
fn sdiv_table() -> &'static [i32; 256] {
    static TABLE: std::sync::OnceLock<[i32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0i32; 256];
        for (i, slot) in t.iter_mut().enumerate().skip(1) {
            *slot = ((255 << HSV_SHIFT) as f64 / i as f64).round_ties_even() as i32;
        }
        t
    })
}

/// `hdiv_table180[i] = round_ties_even((180 << 12) / (6 * i))`.
fn hdiv_table180() -> &'static [i32; 256] {
    static TABLE: std::sync::OnceLock<[i32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0i32; 256];
        for (i, slot) in t.iter_mut().enumerate().skip(1) {
            *slot = ((180 << HSV_SHIFT) as f64 / (6.0 * i as f64)).round_ties_even() as i32;
        }
        t
    })
}

/// Byte-exact OpenCV 8-bit `BGR2HSV` conversion (identical to
/// `hsv_mask::bgr_to_hsv`; kept local because that module is private).
#[inline(always)]
fn bgr_to_hsv(b: u8, g: u8, r: u8, sdiv: &[i32; 256], hdiv: &[i32; 256]) -> (u8, u8, u8) {
    let v = b.max(g).max(r);
    let vmin = b.min(g).min(r);
    let diff = v - vmin;
    let diff_i = diff as i32;
    let s = (diff_i * sdiv[v as usize] + (1 << (HSV_SHIFT - 1))) >> HSV_SHIFT;

    let vr: i32 = if v == r { -1 } else { 0 };
    let vg: i32 = if v == g { -1 } else { 0 };
    let bi = b as i32;
    let gi = g as i32;
    let ri = r as i32;
    let h_num = (vr & (gi - bi))
        + (!vr & ((vg & (bi - ri + 2 * diff_i)) + (!vg & (ri - gi + 4 * diff_i))));
    let mut h = (h_num * hdiv[diff as usize] + (1 << (HSV_SHIFT - 1))) >> HSV_SHIFT;
    if h < 0 {
        h += 180;
    }
    (h as u8, s as u8, v)
}

#[inline]
fn wb_lut(gain: f64) -> [u8; 256] {
    // Match `lighting._wb_lut`: `np.arange(256, dtype=np.float32) * gain`
    // evaluated in f32 with round-half-even (`np.rint`), clamped to 0..255.
    let gain_f = gain as f32;
    let mut lut = [0u8; 256];
    for (v, slot) in lut.iter_mut().enumerate() {
        *slot = ((v as f32) * gain_f).round_ties_even().clamp(0.0, 255.0) as u8;
    }
    lut
}

#[derive(Clone, Copy, Default)]
struct WbRange {
    h_lo: u8,
    s_lo: u8,
    v_lo: u8,
    h_hi: u8,
    s_hi: u8,
    v_hi: u8,
}

#[inline(always)]
fn wb_range_hit(h: u8, s: u8, v: u8, r: &WbRange) -> bool {
    h >= r.h_lo
        && h <= r.h_hi
        && s >= r.s_lo
        && s <= r.s_hi
        && v >= r.v_lo
        && v <= r.v_hi
}

/// Apply per-channel WB gains and compute an inclusive N-range HSV mask in one
/// row-parallel pass. `ranges` holds `n_ranges * 6` bytes laid out
/// `[h_lo, s_lo, v_lo, h_hi, s_hi, v_hi]` per range (up to 8 ranges, OR-ed).
/// `out_mask` rows start every `out_stride` bytes and receive `0 / 255`.
#[no_mangle]
pub unsafe extern "C" fn sm_adaptive_wb_hsv_mask_u8(
    bgr: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    b_gain: f64,
    g_gain: f64,
    r_gain: f64,
    ranges: *const u8,
    n_ranges: i32,
    out_mask: *mut u8,
    out_stride: i32,
) -> i32 {
    if bgr.is_null() || ranges.is_null() || out_mask.is_null() {
        return ERR_NULL;
    }
    if w <= 0 || h <= 0 {
        return ERR_DIM;
    }
    let Some(min_stride) = w.checked_mul(3) else {
        return ERR_DIM;
    };
    if stride < min_stride || out_stride < w {
        return ERR_DIM;
    }
    if n_ranges <= 0 || n_ranges > 8 {
        return ERR_PARAM;
    }
    if !b_gain.is_finite()
        || !g_gain.is_finite()
        || !r_gain.is_finite()
        || b_gain <= 0.0
        || g_gain <= 0.0
        || r_gain <= 0.0
    {
        return ERR_PARAM;
    }

    let nr = n_ranges as usize;
    let mut rng = [WbRange::default(); 8];
    for (i, slot) in rng.iter_mut().enumerate().take(nr) {
        let p = ranges.add(i * 6);
        *slot = WbRange {
            h_lo: *p,
            s_lo: *p.add(1),
            v_lo: *p.add(2),
            h_hi: *p.add(3),
            s_hi: *p.add(4),
            v_hi: *p.add(5),
        };
    }

    let lut_b = wb_lut(b_gain);
    let lut_g = wb_lut(g_gain);
    let lut_r = wb_lut(r_gain);
    let sdiv = sdiv_table();
    let hdiv = hdiv_table180();
    let w_u = w as usize;
    let h_u = h as usize;
    let stride_u = stride as usize;
    let out_stride_u = out_stride as usize;
    let threads = thread_budget(w_u * h_u);
    let src = SendPtr(bgr);
    let dst = SendPtr(out_mask);

    parallel_rows(threads, h_u, |y0, y1| {
        let base_src = src.get();
        let base_dst = dst.get() as *mut u8;
        if nr == 1 {
            let r0 = rng[0];
            for y in y0..y1 {
                let row = base_src.add(y * stride_u);
                let out = base_dst.add(y * out_stride_u);
                let mut p = row;
                for x in 0..w_u {
                    let b = lut_b[*p as usize];
                    let g = lut_g[*p.add(1) as usize];
                    let r = lut_r[*p.add(2) as usize];
                    let (h, s, v) = bgr_to_hsv(b, g, r, sdiv, hdiv);
                    *out.add(x) = if wb_range_hit(h, s, v, &r0) { 255 } else { 0 };
                    p = p.add(3);
                }
            }
        } else {
            for y in y0..y1 {
                let row = base_src.add(y * stride_u);
                let out = base_dst.add(y * out_stride_u);
                let mut p = row;
                for x in 0..w_u {
                    let b = lut_b[*p as usize];
                    let g = lut_g[*p.add(1) as usize];
                    let r = lut_r[*p.add(2) as usize];
                    let (h, s, v) = bgr_to_hsv(b, g, r, sdiv, hdiv);
                    let mut hit = false;
                    for rr in rng.iter().take(nr) {
                        if wb_range_hit(h, s, v, rr) {
                            hit = true;
                            break;
                        }
                    }
                    *out.add(x) = if hit { 255 } else { 0 };
                    p = p.add(3);
                }
            }
        }
    });
    0
}

// ===========================================================================
// Shared 3-row horizontal [1, 2, 1] helpers (no full-frame scratch copy)
// ===========================================================================

/// Horizontal `[1, 2, 1]` sum of a `u8` row with clamped x borders.
#[inline]
fn hsum_row_u8(row: &[u8], buf: &mut [u32]) {
    let w = row.len();
    debug_assert_eq!(w, buf.len());
    if w == 0 {
        return;
    }
    if w == 1 {
        buf[0] = 3 * row[0] as u32;
        return;
    }
    let r0 = row[0] as u32;
    let r1 = row[1] as u32;
    buf[0] = 3 * r0 + r1;
    let mut prev = r0;
    let mut cur = r1;
    let mut x = 1usize;
    while x + 1 < w {
        let next = row[x + 1] as u32;
        buf[x] = prev + 2 * cur + next;
        prev = cur;
        cur = next;
        x += 1;
    }
    buf[w - 1] = prev + 3 * cur;
}

/// Horizontal `[1, 2, 1]` sum of `lut[row[x]]` with clamped x borders.
#[inline]
fn hsum_row_lut(row: &[u8], lut: &[u8; 256], buf: &mut [u32]) {
    let w = row.len();
    debug_assert_eq!(w, buf.len());
    if w == 0 {
        return;
    }
    if w == 1 {
        buf[0] = 3 * lut[row[0] as usize] as u32;
        return;
    }
    let r0 = lut[row[0] as usize] as u32;
    let r1 = lut[row[1] as usize] as u32;
    buf[0] = 3 * r0 + r1;
    let mut prev = r0;
    let mut cur = r1;
    let mut x = 1usize;
    while x + 1 < w {
        let next = lut[row[x + 1] as usize] as u32;
        buf[x] = prev + 2 * cur + next;
        prev = cur;
        cur = next;
        x += 1;
    }
    buf[w - 1] = prev + 3 * cur;
}

// ===========================================================================
// 3. Gray denoise + tile-adaptive contrast enhancement
// ===========================================================================

const TILE_SHIFT: usize = 3;
const TILE: usize = 1 << TILE_SHIFT; // 8x8 pixel tiles

#[derive(Clone, Copy)]
struct EnhanceParams {
    sig15: f32,
    inv25sig: f32,
    floor_std: f32,
    target_contrast: f32,
    max_gain: f32,
}

#[inline(always)]
fn clamp_f32(v: f32, lo: f32, hi: f32) -> f32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline(always)]
fn fill_gain_target_row(
    lm: &[f32],
    ls: &[f32],
    gain_row: &mut [f32],
    target_row: &mut [f32],
    p: &EnhanceParams,
) {
    let w = lm.len();
    for x in 0..w {
        let local_mean = unsafe { *lm.get_unchecked(x) };
        let local_std = unsafe { *ls.get_unchecked(x) };
        let gate = clamp_f32((local_std - p.sig15) * p.inv25sig, 0.0, 1.0);
        let denom = if local_std > p.floor_std {
            local_std
        } else {
            p.floor_std
        };
        let raw_gain = clamp_f32(p.target_contrast / denom, 1.0, p.max_gain);
        let gain = 1.0 + gate * (raw_gain - 1.0);
        // Gentle dark-mean lift (zero for mean >= 80; never dims bright tiles).
        let lift = 0.5 * clamp_f32((80.0 - local_mean) * 0.0125, 0.0, 1.0);
        unsafe {
            *gain_row.get_unchecked_mut(x) = gain;
            *target_row.get_unchecked_mut(x) = local_mean * (1.0 + lift);
        }
    }
}

#[inline(always)]
fn apply_gain_row(
    val_u8: &[u8],
    lm: &[f32],
    gain_row: &[f32],
    target_row: &[f32],
    out_row: &mut [u8],
) {
    let w = val_u8.len();
    for x in 0..w {
        let val = unsafe { *val_u8.get_unchecked(x) } as f32;
        let local_mean = unsafe { *lm.get_unchecked(x) };
        let gain = unsafe { *gain_row.get_unchecked(x) };
        let target_mean = unsafe { *target_row.get_unchecked(x) };
        let out_v = target_mean + (val - local_mean) * gain + 0.5;
        let out = if out_v <= 0.0 {
            0
        } else if out_v >= 255.0 {
            255
        } else {
            out_v as u8
        };
        unsafe {
            *out_row.get_unchecked_mut(x) = out;
        }
    }
}

/// Horizontal bilinear upsampling of one tile row `[mean, std]` pair into
/// `out` (length `w`). Called lazily per tile row (only ~w/8 times per row).
#[inline]
fn upsample_tile_row(
    tiles: &[[f32; 2]],
    tile_row: usize,
    tw: usize,
    x0_arr: &[usize],
    x1_arr: &[usize],
    wx_arr: &[f32],
    out: &mut [[f32; 2]],
) {
    let off = tile_row * tw;
    let w = out.len();
    for x in 0..w {
        let x0 = x0_arr[x];
        let x1 = x1_arr[x];
        let wx = wx_arr[x];
        let wx1 = 1.0 - wx;
        let a = unsafe { *tiles.get_unchecked(off + x0) };
        let b = unsafe { *tiles.get_unchecked(off + x1) };
        out[x] = [
            a[0] * wx1 + b[0] * wx,
            a[1] * wx1 + b[1] * wx,
        ];
    }
}

/// Denoise (optional 3x3 binomial when `noise_sigma >= 1.5`) + 8x8 tile
/// adaptive local contrast enhancement with bilinear interpolation between
/// tile statistics. Writes `w` bytes per row at `out_stride`.
#[no_mangle]
pub unsafe extern "C" fn sm_denoise_enhance_gray_u8(
    gray: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    noise_sigma: f64,
    target_contrast: f64,
    max_gain: f64,
    out_gray: *mut u8,
    out_stride: i32,
) -> i32 {
    if gray.is_null() || out_gray.is_null() {
        return ERR_NULL;
    }
    if w <= 0 || h <= 0 {
        return ERR_DIM;
    }
    if stride < w || out_stride < w {
        return ERR_DIM;
    }
    if !noise_sigma.is_finite()
        || noise_sigma < 0.0
        || !target_contrast.is_finite()
        || target_contrast <= 0.0
        || !max_gain.is_finite()
        || max_gain <= 0.0
    {
        return ERR_PARAM;
    }

    let w_u = w as usize;
    let h_u = h as usize;
    let stride_u = stride as usize;
    let out_stride_u = out_stride as usize;
    let tw = (w_u + TILE - 1) >> TILE_SHIFT;
    let th = (h_u + TILE - 1) >> TILE_SHIFT;
    let threads = thread_budget(w_u * h_u);
    let src = SendPtr(gray);

    // ---- pass 1: per-tile [mean, population std] (single read pass) -------
    let tiles = vec![[0.0f32; 2]; tw * th];
    {
        let tile_ptr = SendPtr(tiles.as_ptr());
        parallel_rows(threads, th, |ty0, ty1| {
            let base = src.get();
            let tiles_base = tile_ptr.get() as *mut [f32; 2];
            let mut sums = vec![0u32; tw];
            let mut sums2 = vec![0u32; tw];
            let full_tiles = w_u >> TILE_SHIFT;
            for ty in ty0..ty1 {
                sums.fill(0);
                sums2.fill(0);
                let y_start = ty << TILE_SHIFT;
                let y_end = (y_start + TILE).min(h_u);
                for y in y_start..y_end {
                    let row = std::slice::from_raw_parts(base.add(y * stride_u), w_u);
                    for tx in 0..full_tiles {
                        let p = row.as_ptr().add(tx << TILE_SHIFT);
                        let b0 = *p as u32;
                        let b1 = *p.add(1) as u32;
                        let b2 = *p.add(2) as u32;
                        let b3 = *p.add(3) as u32;
                        let b4 = *p.add(4) as u32;
                        let b5 = *p.add(5) as u32;
                        let b6 = *p.add(6) as u32;
                        let b7 = *p.add(7) as u32;
                        let s = b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7;
                        let s2 = b0 * b0
                            + b1 * b1
                            + b2 * b2
                            + b3 * b3
                            + b4 * b4
                            + b5 * b5
                            + b6 * b6
                            + b7 * b7;
                        unsafe {
                            *sums.get_unchecked_mut(tx) += s;
                            *sums2.get_unchecked_mut(tx) += s2;
                        }
                    }
                    if full_tiles < tw {
                        let x_start = full_tiles << TILE_SHIFT;
                        let mut s = 0u32;
                        let mut s2 = 0u32;
                        for &b in &row[x_start..w_u] {
                            let v = b as u32;
                            s += v;
                            s2 += v * v;
                        }
                        sums[full_tiles] += s;
                        sums2[full_tiles] += s2;
                    }
                }
                let rows = (y_end - y_start) as f32;
                for tx in 0..tw {
                    let x_start = tx << TILE_SHIFT;
                    let x_end = (x_start + TILE).min(w_u);
                    let cnt = rows * (x_end - x_start) as f32;
                    let mean = sums[tx] as f32 / cnt;
                    let mean2 = sums2[tx] as f32 / cnt;
                    let var = (mean2 - mean * mean).max(0.0);
                    *tiles_base.add(ty * tw + tx) = [mean, var.sqrt()];
                }
            }
        });
    }

    // ---- pass 2: lazily upsampled tile rows + enhancement -----------------
    let mut x0s = vec![0usize; w_u];
    let mut x1s = vec![0usize; w_u];
    let mut wxs = vec![0.0f32; w_u];
    let max_tx = (tw - 1) as f32;
    for x in 0..w_u {
        let cx = ((x as f32 + 0.5) / (TILE as f32) - 0.5).clamp(0.0, max_tx);
        let i0 = cx.floor() as usize;
        let i1 = (i0 + 1).min(tw - 1);
        x0s[x] = i0;
        x1s[x] = i1;
        wxs[x] = cx - i0 as f32;
    }

    let sig = (noise_sigma as f32).max(1.5);
    let params = EnhanceParams {
        sig15: 1.5 * sig,
        inv25sig: 1.0 / (2.5 * sig),
        floor_std: 3.0 * sig,
        target_contrast: target_contrast as f32,
        max_gain: (max_gain as f32).max(1.0),
    };
    let do_smooth = noise_sigma >= 1.5;
    let dst = SendPtr(out_gray);
    let x0p = SendPtr(x0s.as_ptr());
    let x1p = SendPtr(x1s.as_ptr());
    let wxp = SendPtr(wxs.as_ptr());
    let tile_p = SendPtr(tiles.as_ptr());
    let tw_l = tw;
    let th_l = th;

    parallel_rows(threads, h_u, |y0, y1| {
        let base_src = src.get();
        let base_dst = dst.get() as *mut u8;
        let x0_arr = std::slice::from_raw_parts(x0p.get(), w_u);
        let x1_arr = std::slice::from_raw_parts(x1p.get(), w_u);
        let wx_arr = std::slice::from_raw_parts(wxp.get(), w_u);
        let tile_arr = std::slice::from_raw_parts(tile_p.get(), tw_l * th_l);
        let max_ty = (th_l - 1) as f32;
        let mut h0 = vec![[0.0f32; 2]; w_u];
        let mut h1 = vec![[0.0f32; 2]; w_u];
        let mut lm = vec![0.0f32; w_u];
        let mut ls = vec![0.0f32; w_u];
        let mut gain_row = vec![0.0f32; w_u];
        let mut target_row = vec![0.0f32; w_u];
        let mut val_row = vec![0u8; w_u];
        let mut cached0 = usize::MAX;
        let mut cached1 = usize::MAX;

        if do_smooth {
            let mut rows3 = [
                vec![0u32; w_u],
                vec![0u32; w_u],
                vec![0u32; w_u],
            ];
            let r_prev = y0.saturating_sub(1);
            hsum_row_u8(
                std::slice::from_raw_parts(base_src.add(r_prev * stride_u), w_u),
                &mut rows3[0],
            );
            hsum_row_u8(
                std::slice::from_raw_parts(base_src.add(y0 * stride_u), w_u),
                &mut rows3[1],
            );
            let mut slot_m1 = 0usize;
            let mut slot_c = 1usize;
            let mut slot_p = 2usize;
            for y in y0..y1 {
                let r_next = (y + 1).min(h_u - 1);
                hsum_row_u8(
                    std::slice::from_raw_parts(base_src.add(r_next * stride_u), w_u),
                    &mut rows3[slot_p],
                );
                let cy = ((y as f32 + 0.5) / (TILE as f32) - 0.5).clamp(0.0, max_ty);
                let ty0 = cy.floor() as usize;
                let ty1 = (ty0 + 1).min(th_l - 1);
                let wy = cy - ty0 as f32;
                let wy1 = 1.0 - wy;
                if cached0 != ty0 {
                    upsample_tile_row(tile_arr, ty0, tw_l, x0_arr, x1_arr, wx_arr, &mut h0);
                    cached0 = ty0;
                }
                if cached1 != ty1 {
                    upsample_tile_row(tile_arr, ty1, tw_l, x0_arr, x1_arr, wx_arr, &mut h1);
                    cached1 = ty1;
                }
                for x in 0..w_u {
                    let a = unsafe { *h0.get_unchecked(x) };
                    let b = unsafe { *h1.get_unchecked(x) };
                    unsafe {
                        *lm.get_unchecked_mut(x) = a[0] * wy1 + b[0] * wy;
                        *ls.get_unchecked_mut(x) = a[1] * wy1 + b[1] * wy;
                    }
                }
                fill_gain_target_row(&lm, &ls, &mut gain_row, &mut target_row, &params);
                let bm = &rows3[slot_m1];
                let bc = &rows3[slot_c];
                let bp = &rows3[slot_p];
                for x in 0..w_u {
                    let s = (unsafe {
                        *bm.get_unchecked(x) + 2 * *bc.get_unchecked(x) + *bp.get_unchecked(x)
                    } + 8)
                        >> 4;
                    unsafe {
                        *val_row.get_unchecked_mut(x) = s as u8;
                    }
                }
                let out_row =
                    std::slice::from_raw_parts_mut(base_dst.add(y * out_stride_u), w_u);
                apply_gain_row(&val_row, &lm, &gain_row, &target_row, out_row);
                let tmp = slot_m1;
                slot_m1 = slot_c;
                slot_c = slot_p;
                slot_p = tmp;
            }
        } else {
            for y in y0..y1 {
                let cy = ((y as f32 + 0.5) / (TILE as f32) - 0.5).clamp(0.0, max_ty);
                let ty0 = cy.floor() as usize;
                let ty1 = (ty0 + 1).min(th_l - 1);
                let wy = cy - ty0 as f32;
                let wy1 = 1.0 - wy;
                if cached0 != ty0 {
                    upsample_tile_row(tile_arr, ty0, tw_l, x0_arr, x1_arr, wx_arr, &mut h0);
                    cached0 = ty0;
                }
                if cached1 != ty1 {
                    upsample_tile_row(tile_arr, ty1, tw_l, x0_arr, x1_arr, wx_arr, &mut h1);
                    cached1 = ty1;
                }
                for x in 0..w_u {
                    let a = unsafe { *h0.get_unchecked(x) };
                    let b = unsafe { *h1.get_unchecked(x) };
                    unsafe {
                        *lm.get_unchecked_mut(x) = a[0] * wy1 + b[0] * wy;
                        *ls.get_unchecked_mut(x) = a[1] * wy1 + b[1] * wy;
                    }
                }
                fill_gain_target_row(&lm, &ls, &mut gain_row, &mut target_row, &params);
                let row = std::slice::from_raw_parts(base_src.add(y * stride_u), w_u);
                let out_row =
                    std::slice::from_raw_parts_mut(base_dst.add(y * out_stride_u), w_u);
                apply_gain_row(row, &lm, &gain_row, &target_row, out_row);
            }
        }
    });
    0
}

// ===========================================================================
// 4. Photometric difference mask (with optional 3x3 noise smoothing)
// ===========================================================================

/// Threshold `|cur * gain + offset - ref| >= thr` where
/// `thr = max(min_diff, 2.6 * noise_sigma)`. When `noise_sigma >= 2.0` both
/// frames pass through a 3x3 binomial `[1,2,1] x [1,2,1] / 16` smoothing
/// (rolling 3-row horizontal sums, no full-frame copy) before comparison.
#[no_mangle]
pub unsafe extern "C" fn sm_photometric_diff_mask_u8(
    cur: *const u8,
    ref_gray: *const u8,
    w: i32,
    h: i32,
    cur_stride: i32,
    ref_stride: i32,
    gain: f64,
    offset: f64,
    min_diff: f64,
    noise_sigma: f64,
    out_mask: *mut u8,
    out_stride: i32,
) -> i32 {
    if cur.is_null() || ref_gray.is_null() || out_mask.is_null() {
        return ERR_NULL;
    }
    if w <= 0 || h <= 0 {
        return ERR_DIM;
    }
    if cur_stride < w || ref_stride < w || out_stride < w {
        return ERR_DIM;
    }
    if !gain.is_finite()
        || !offset.is_finite()
        || !min_diff.is_finite()
        || !noise_sigma.is_finite()
        || noise_sigma < 0.0
    {
        return ERR_PARAM;
    }

    let mut lut = [0u8; 256];
    for (v, slot) in lut.iter_mut().enumerate() {
        *slot = (v as f64 * gain + offset)
            .round_ties_even()
            .clamp(0.0, 255.0) as u8;
    }
    let thr_f = min_diff.max(2.6 * noise_sigma);
    let thr_i: i32 = if thr_f <= 0.0 {
        0
    } else if thr_f >= 256.0 {
        256
    } else {
        thr_f.ceil() as i32
    };

    let w_u = w as usize;
    let h_u = h as usize;
    let cur_stride_u = cur_stride as usize;
    let ref_stride_u = ref_stride as usize;
    let out_stride_u = out_stride as usize;
    let threads = thread_budget(w_u * h_u);
    let cur_ptr = SendPtr(cur);
    let ref_ptr = SendPtr(ref_gray);
    let dst = SendPtr(out_mask);
    let do_smooth = noise_sigma >= 2.0;

    if !do_smooth {
        parallel_rows(threads, h_u, |y0, y1| {
            let base_cur = cur_ptr.get();
            let base_ref = ref_ptr.get();
            let base_dst = dst.get() as *mut u8;
            for y in y0..y1 {
                let crow = std::slice::from_raw_parts(base_cur.add(y * cur_stride_u), w_u);
                let rrow = std::slice::from_raw_parts(base_ref.add(y * ref_stride_u), w_u);
                let out = std::slice::from_raw_parts_mut(base_dst.add(y * out_stride_u), w_u);
                for x in 0..w_u {
                    let c = lut[crow[x] as usize] as i32;
                    let r = rrow[x] as i32;
                    out[x] = if (c - r).abs() >= thr_i { 255 } else { 0 };
                }
            }
        });
    } else {
        parallel_rows(threads, h_u, |y0, y1| {
            let base_cur = cur_ptr.get();
            let base_ref = ref_ptr.get();
            let base_dst = dst.get() as *mut u8;
            let mut crows = [
                vec![0u32; w_u],
                vec![0u32; w_u],
                vec![0u32; w_u],
            ];
            let mut rrows = [
                vec![0u32; w_u],
                vec![0u32; w_u],
                vec![0u32; w_u],
            ];
            let r_prev = y0.saturating_sub(1);
            hsum_row_lut(
                std::slice::from_raw_parts(base_cur.add(r_prev * cur_stride_u), w_u),
                &lut,
                &mut crows[0],
            );
            hsum_row_u8(
                std::slice::from_raw_parts(base_ref.add(r_prev * ref_stride_u), w_u),
                &mut rrows[0],
            );
            hsum_row_lut(
                std::slice::from_raw_parts(base_cur.add(y0 * cur_stride_u), w_u),
                &lut,
                &mut crows[1],
            );
            hsum_row_u8(
                std::slice::from_raw_parts(base_ref.add(y0 * ref_stride_u), w_u),
                &mut rrows[1],
            );
            let mut m1 = 0usize;
            let mut cc = 1usize;
            let mut pp = 2usize;
            for y in y0..y1 {
                let r_next = (y + 1).min(h_u - 1);
                hsum_row_lut(
                    std::slice::from_raw_parts(base_cur.add(r_next * cur_stride_u), w_u),
                    &lut,
                    &mut crows[pp],
                );
                hsum_row_u8(
                    std::slice::from_raw_parts(base_ref.add(r_next * ref_stride_u), w_u),
                    &mut rrows[pp],
                );
                let out =
                    std::slice::from_raw_parts_mut(base_dst.add(y * out_stride_u), w_u);
                let cm = &crows[m1];
                let c0 = &crows[cc];
                let cp = &crows[pp];
                let rm = &rrows[m1];
                let r0 = &rrows[cc];
                let rp = &rrows[pp];
                for x in 0..w_u {
                    let cs = ((cm[x] + 2 * c0[x] + cp[x] + 8) >> 4) as i32;
                    let rs = ((rm[x] + 2 * r0[x] + rp[x] + 8) >> 4) as i32;
                    out[x] = if (cs - rs).abs() >= thr_i { 255 } else { 0 };
                }
                let tmp = m1;
                m1 = cc;
                cc = pp;
                pp = tmp;
            }
        });
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic standard normal generator (Box-Muller) for noise tests.
    struct NormalRng {
        state: u64,
        spare: Option<f64>,
    }

    impl NormalRng {
        fn new(seed: u64) -> Self {
            Self {
                state: seed | 1,
                spare: None,
            }
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.state = x;
            x
        }

        fn next_unit(&mut self) -> f64 {
            let v = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
            v.clamp(1e-12, 1.0 - 1e-12)
        }

        fn normal(&mut self) -> f64 {
            if let Some(s) = self.spare.take() {
                return s;
            }
            let u1 = self.next_unit();
            let u2 = self.next_unit();
            let r = (-2.0 * u1.ln()).sqrt();
            let th = 2.0 * std::f64::consts::PI * u2;
            self.spare = Some(r * th.sin());
            r * th.cos()
        }
    }

    #[test]
    fn lighting_stats_matches_independent_reference() {
        // 64x48 synthetic BGR frame with dark, mid and clipped pixels.
        let (w, h) = (64usize, 48usize);
        let mut img = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                match (x / 16 + y / 16) % 4 {
                    0 => {
                        img[i] = 20;
                        img[i + 1] = 30;
                        img[i + 2] = 40;
                    }
                    1 => {
                        img[i] = 100;
                        img[i + 1] = 150;
                        img[i + 2] = 200;
                    }
                    2 => {
                        img[i] = 250;
                        img[i + 1] = 250;
                        img[i + 2] = 250;
                    }
                    _ => {
                        img[i] = 10;
                        img[i + 1] = 10;
                        img[i + 2] = 10;
                    }
                }
            }
        }
        let mut out = [-1.0f64; N_LIGHT_STATS];
        let rc = unsafe {
            sm_lighting_stats_bgr_u8(
                img.as_ptr(),
                w as i32,
                h as i32,
                (w * 3) as i32,
                8,
                out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);

        // Independent reference over the strided sample grid.
        let mut lumas: Vec<usize> = Vec::new();
        let mut hist = [0u64; 256];
        let mut tile_sum = [0.0f64; 9];
        let mut tile_cnt = [0u64; 9];
        let (mut sb, mut sg, mut sr, mut rcnt) = (0u64, 0u64, 0u64, 0u64);
        let gw = (w - 1) / 8 + 1;
        let gh = (h - 1) / 8 + 1;
        for sy in 0..gh {
            let y = sy * 8;
            for sx in 0..gw {
                let x = sx * 8;
                let i = (y * w + x) * 3;
                let (b, g, r) = (img[i], img[i + 1], img[i + 2]);
                let yl = ((29 * b as u32 + 150 * g as u32 + 77 * r as u32 + 128) >> 8) as usize;
                lumas.push(yl);
                hist[yl] += 1;
                let tx = sx * 3 / gw;
                let ty = sy * 3 / gh;
                tile_sum[ty * 3 + tx] += yl as f64;
                tile_cnt[ty * 3 + tx] += 1;
                if yl < 245 {
                    sb += b as u64;
                    sg += g as u64;
                    sr += r as u64;
                    rcnt += 1;
                }
            }
        }
        let total = lumas.len() as f64;
        let mean = lumas.iter().map(|&v| v as f64).sum::<f64>() / total;
        let std = (lumas
            .iter()
            .map(|&v| (v as f64 - mean).powi(2))
            .sum::<f64>()
            / total)
            .sqrt();
        assert!((out[0] - mean).abs() < 1e-9);
        assert!((out[4] - std).abs() < 1e-9);
        assert!((out[5] - hist[..40].iter().sum::<u64>() as f64 / total).abs() < 1e-12);
        assert!((out[6] - hist[242..].iter().sum::<u64>() as f64 / total).abs() < 1e-12);

        // Percentiles: smallest bin reaching q*total.
        let pct = |q: f64| -> f64 {
            let target = q * total;
            let mut cum = 0u64;
            for (i, &c) in hist.iter().enumerate() {
                cum += c;
                if cum as f64 >= target {
                    return i as f64;
                }
            }
            255.0
        };
        assert_eq!(out[1], pct(0.10));
        assert_eq!(out[2], pct(0.50));
        assert_eq!(out[3], pct(0.90));

        let mut tmin = f64::INFINITY;
        let mut tmax = f64::NEG_INFINITY;
        for i in 0..9 {
            if tile_cnt[i] > 0 {
                let m = tile_sum[i] / tile_cnt[i] as f64;
                tmin = tmin.min(m);
                tmax = tmax.max(m);
            }
        }
        assert!((out[7] - (tmax - tmin)).abs() < 1e-9);

        let avg = (sb + sg + sr) as f64 / (3.0 * rcnt as f64);
        let gb = (avg / (sb as f64 / rcnt as f64).max(1.0)).clamp(0.75, 1.35);
        let gg = (avg / (sg as f64 / rcnt as f64).max(1.0)).clamp(0.75, 1.35);
        let gr = (avg / (sr as f64 / rcnt as f64).max(1.0)).clamp(0.75, 1.35);
        assert!((out[8] - gb).abs() < 1e-12);
        assert!((out[9] - gg).abs() < 1e-12);
        assert!((out[10] - gr).abs() < 1e-12);
        assert_eq!(&out[12..15], &[0.0, 0.0, 0.0]);
    }

    #[test]
    fn lighting_stats_noise_sigma_tracks_gaussian_noise() {
        let (w, h) = (256usize, 256usize);
        let mut img = vec![128u8; w * h * 3];
        let mut rng = NormalRng::new(0x1234_5678_9ABC_DEF1);
        for p in img.chunks_exact_mut(3) {
            let v = (128.0 + 6.0 * rng.normal()).round().clamp(0.0, 255.0) as u8;
            p[0] = v;
            p[1] = v;
            p[2] = v;
        }
        let mut out = [0.0f64; N_LIGHT_STATS];
        let rc = unsafe {
            sm_lighting_stats_bgr_u8(
                img.as_ptr(),
                w as i32,
                h as i32,
                (w * 3) as i32,
                8,
                out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        assert!(
            (out[11] - 6.0).abs() < 0.8,
            "noise_sigma={} expected ~6.0",
            out[11]
        );

        // Piecewise-smooth clean frame: flat everywhere -> sigma 0.
        let flat = vec![100u8; w * h * 3];
        let rc = unsafe {
            sm_lighting_stats_bgr_u8(
                flat.as_ptr(),
                w as i32,
                h as i32,
                (w * 3) as i32,
                8,
                out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(out[11], 0.0);
    }

    #[test]
    fn lighting_stats_parallel_and_inline_paths_agree() {
        // 640x480 > 150k px so the thread budget > 1; consecutive calls exercise
        // the cold shared-pool path and the hot spin-pool path.
        let (w, h) = (640usize, 480usize);
        let mut rng = NormalRng::new(0x0BAD_F00D_CAFE_1234);
        let mut img = vec![0u8; w * h * 3];
        for v in &mut img {
            *v = (rng.next_u64() >> 24) as u8;
        }
        let mut first = [0.0f64; N_LIGHT_STATS];
        LAST_COMPLETION_US.store(0, Ordering::Relaxed);
        let rc = unsafe {
            sm_lighting_stats_bgr_u8(
                img.as_ptr(),
                w as i32,
                h as i32,
                (w * 3) as i32,
                8,
                first.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        for _ in 0..8 {
            let mut again = [0.0f64; N_LIGHT_STATS];
            let rc = unsafe {
                sm_lighting_stats_bgr_u8(
                    img.as_ptr(),
                    w as i32,
                    h as i32,
                    (w * 3) as i32,
                    8,
                    again.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 0);
            assert_eq!(first, again, "parallel inline paths must be bit-identical");
        }
        // Verify determinism under concurrent callers (busy CAS fallback).
        let img_ref = std::sync::Arc::new(img);
        let ref_first = first;
        let handles: Vec<_> = (0..3)
            .map(|_| {
                let img_ref = std::sync::Arc::clone(&img_ref);
                std::thread::spawn(move || {
                    for _ in 0..4 {
                        let mut out = [0.0f64; N_LIGHT_STATS];
                        let rc = unsafe {
                            sm_lighting_stats_bgr_u8(
                                img_ref.as_ptr(),
                                w as i32,
                                h as i32,
                                (w * 3) as i32,
                                8,
                                out.as_mut_ptr(),
                            )
                        };
                        assert_eq!(rc, 0);
                        assert_eq!(out, ref_first);
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("concurrent lighting_stats thread panicked");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_main_and_interior_match_scalar_exactly() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        // Width chosen so gi_w = 37 (not a multiple of 8 -> exercises tail).
        let w = 291usize;
        let h = 5usize;
        let stride = w * 3;
        let mut rng = NormalRng::new(0xABCD_EF01_2345_6789);
        let mut img = vec![0u8; stride * h];
        for v in &mut img {
            *v = (rng.next_u64() >> 33) as u8;
        }
        let mut tx: Vec<usize> = (0..((w - 1) / 8 + 1))
            .map(|sx| (sx * 3 / ((w - 1) / 8 + 1)).min(2))
            .collect();
        tx.push(0);
        let gi_w = (w - 3) / 8 + 1;
        assert_eq!(gi_w, 37);
        let step_b = 8 * 3;
        let t0 = 4usize;

        let mut acc_s = LightAcc::new();
        let mut acc_v = LightAcc::new();
        let base = img.as_ptr();
        unsafe {
            main_row_scalar(base, tx.len() - 1, step_b, t0, tx.as_ptr(), &mut acc_s);
            main_row_avx2(base, tx.len() - 1, step_b, t0, w, &mut acc_v);
            let row_u = base.add(stride);
            let row_c = base.add(2 * stride);
            let row_d = base.add(3 * stride);
            interior_row_scalar(row_u, row_c, row_d, gi_w, 8, &mut acc_s.lap_hist);
            interior_row_avx2(row_u, row_c, row_d, gi_w, 8, &mut acc_v.lap_hist);
        }
        assert_eq!(acc_s.hist, acc_v.hist);
        assert_eq!(acc_s.lap_hist, acc_v.lap_hist);
        assert_eq!(acc_s.tile_sum, acc_v.tile_sum);
        assert_eq!(acc_s.tile_cnt, acc_v.tile_cnt);
        assert_eq!(acc_s.sum_b, acc_v.sum_b);
        assert_eq!(acc_s.sum_g, acc_v.sum_g);
        assert_eq!(acc_s.sum_r, acc_v.sum_r);
        assert_eq!(acc_s.rgb_cnt, acc_v.rgb_cnt);
    }

    #[test]
    fn lighting_stats_invalid_arguments() {
        let img = vec![0u8; 16 * 16 * 3];
        let mut out = [0.0f64; N_LIGHT_STATS];
        unsafe {
            assert_eq!(
                sm_lighting_stats_bgr_u8(std::ptr::null(), 16, 16, 48, 8, out.as_mut_ptr()),
                ERR_NULL
            );
            assert_eq!(
                sm_lighting_stats_bgr_u8(img.as_ptr(), 16, 16, 48, 8, std::ptr::null_mut()),
                ERR_NULL
            );
            assert_eq!(
                sm_lighting_stats_bgr_u8(img.as_ptr(), 0, 16, 48, 8, out.as_mut_ptr()),
                ERR_DIM
            );
            assert_eq!(
                sm_lighting_stats_bgr_u8(img.as_ptr(), 16, -1, 48, 8, out.as_mut_ptr()),
                ERR_DIM
            );
            assert_eq!(
                sm_lighting_stats_bgr_u8(img.as_ptr(), 16, 16, 47, 8, out.as_mut_ptr()),
                ERR_DIM
            );
            assert_eq!(
                sm_lighting_stats_bgr_u8(img.as_ptr(), 16, 16, 48, 0, out.as_mut_ptr()),
                ERR_PARAM
            );
        }
    }

    #[test]
    fn wb_lut_and_hsv_mask_semantics() {
        // round-half-even LUT matches np.rint: 1.5 -> 2, 4.5 -> 4.
        let lut = wb_lut(1.5);
        assert_eq!(lut[0], 0);
        assert_eq!(lut[1], 2);
        assert_eq!(lut[2], 3);
        assert_eq!(lut[3], 4); // 4.5 -> 4 (ties to even)
        assert_eq!(lut[170], 255);
        // f32 arithmetic parity with `lighting._wb_lut`: 150 * 1.13f32 = 169.5
        // exactly in f32 -> ties-to-even 170 (f64 would give 169.499999... -> 169).
        let lut113 = wb_lut(1.13);
        assert_eq!(lut113[150], 170);

        // OpenCV reference values for BGR2HSV (same pins as hsv_mask.rs).
        let sdiv = sdiv_table();
        let hdiv = hdiv_table180();
        assert_eq!(bgr_to_hsv(0, 0, 0, sdiv, hdiv), (0, 0, 0));
        assert_eq!(bgr_to_hsv(0, 0, 255, sdiv, hdiv), (0, 255, 255));
        assert_eq!(bgr_to_hsv(0, 255, 0, sdiv, hdiv), (60, 255, 255));
        assert_eq!(bgr_to_hsv(255, 0, 0, sdiv, hdiv), (120, 255, 255));
        assert_eq!(bgr_to_hsv(58, 1, 0, sdiv, hdiv), (120, 255, 58));
        assert_eq!(bgr_to_hsv(61, 1, 0, sdiv, hdiv), (119, 255, 61));

        // 4 pixels: red, green, dark red (below v), near-red (inclusive).
        let (w, h) = (4usize, 1usize);
        let mut img = vec![0u8; w * h * 3];
        let pix = [
            (0u8, 0u8, 255u8),
            (0, 255, 0),
            (0, 0, 10),
            (10, 20, 230),
        ];
        for (x, &(b, g, r)) in pix.iter().enumerate() {
            let i = x * 3;
            img[i] = b;
            img[i + 1] = g;
            img[i + 2] = r;
        }
        let spec = [0u8, 180, 100, 10, 255, 255]; // h 0..10, s 100..255, v 180..255
        let mut out = vec![7u8; w * h];
        let rc = unsafe {
            sm_adaptive_wb_hsv_mask_u8(
                img.as_ptr(),
                w as i32,
                h as i32,
                (w * 3) as i32,
                1.0,
                1.0,
                1.0,
                spec.as_ptr(),
                1,
                out.as_mut_ptr(),
                w as i32,
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(out[0], 255, "pure red should hit");
        assert_eq!(out[1], 0, "green hue 60 out of range");
        assert_eq!(out[2], 0, "v=10 below range");
        assert_eq!(out[3], 255, "hue 0, s/v inside inclusive bounds");

        // WB gain: uniform gray (100,100,100) with r_gain=1.2 -> (100,100,120)
        // => H=0, S=43, V=120.
        let mut gray = vec![100u8; 16 * 16 * 3];
        let spec2 = [0u8, 40, 100, 5, 60, 130];
        let mut out2 = vec![0u8; 16 * 16];
        let rc = unsafe {
            sm_adaptive_wb_hsv_mask_u8(
                gray.as_mut_ptr(),
                16,
                16,
                48,
                1.0,
                1.0,
                1.2,
                spec2.as_ptr(),
                1,
                out2.as_mut_ptr(),
                16,
            )
        };
        assert_eq!(rc, 0);
        assert!(out2.iter().all(|&v| v == 255), "WB-shifted gray should match");

        // Padded stride poison must not leak into output.
        let (pw, ph, pad) = (300usize, 4usize, 11usize);
        let stride = pw * 3 + pad;
        let mut padded = vec![0u8; stride * ph];
        for y in 0..ph {
            for x in 0..pw {
                let i = y * stride + x * 3;
                padded[i] = 10;
                padded[i + 1] = 20;
                padded[i + 2] = 230;
            }
            for p in 0..pad {
                padded[y * stride + pw * 3 + p] = 255;
            }
        }
        let mut out3 = vec![0u8; pw * ph];
        let rc = unsafe {
            sm_adaptive_wb_hsv_mask_u8(
                padded.as_ptr(),
                pw as i32,
                ph as i32,
                stride as i32,
                1.0,
                1.0,
                1.0,
                spec.as_ptr(),
                1,
                out3.as_mut_ptr(),
                pw as i32,
            )
        };
        assert_eq!(rc, 0);
        assert!(out3.iter().all(|&v| v == 255));
    }

    #[test]
    fn adaptive_wb_hsv_mask_rejects_invalid_arguments() {
        let img = vec![0u8; 4 * 4 * 3];
        let spec = [0u8; 6];
        let mut out = vec![0u8; 16];
        unsafe {
            assert_eq!(
                sm_adaptive_wb_hsv_mask_u8(
                    std::ptr::null(),
                    4,
                    4,
                    12,
                    1.0,
                    1.0,
                    1.0,
                    spec.as_ptr(),
                    1,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_NULL
            );
            assert_eq!(
                sm_adaptive_wb_hsv_mask_u8(
                    img.as_ptr(),
                    4,
                    4,
                    12,
                    1.0,
                    1.0,
                    1.0,
                    std::ptr::null(),
                    1,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_NULL
            );
            assert_eq!(
                sm_adaptive_wb_hsv_mask_u8(
                    img.as_ptr(),
                    4,
                    4,
                    12,
                    1.0,
                    1.0,
                    1.0,
                    spec.as_ptr(),
                    1,
                    std::ptr::null_mut(),
                    4,
                ),
                ERR_NULL
            );
            assert_eq!(
                sm_adaptive_wb_hsv_mask_u8(
                    img.as_ptr(),
                    4,
                    4,
                    11,
                    1.0,
                    1.0,
                    1.0,
                    spec.as_ptr(),
                    1,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_DIM
            );
            assert_eq!(
                sm_adaptive_wb_hsv_mask_u8(
                    img.as_ptr(),
                    4,
                    4,
                    12,
                    1.0,
                    1.0,
                    1.0,
                    spec.as_ptr(),
                    1,
                    out.as_mut_ptr(),
                    3,
                ),
                ERR_DIM
            );
            assert_eq!(
                sm_adaptive_wb_hsv_mask_u8(
                    img.as_ptr(),
                    4,
                    4,
                    12,
                    1.0,
                    1.0,
                    1.0,
                    spec.as_ptr(),
                    0,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_PARAM
            );
            assert_eq!(
                sm_adaptive_wb_hsv_mask_u8(
                    img.as_ptr(),
                    4,
                    4,
                    12,
                    1.0,
                    1.0,
                    1.0,
                    spec.as_ptr(),
                    9,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_PARAM
            );
            assert_eq!(
                sm_adaptive_wb_hsv_mask_u8(
                    img.as_ptr(),
                    4,
                    4,
                    12,
                    -1.0,
                    1.0,
                    1.0,
                    spec.as_ptr(),
                    1,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_PARAM
            );
            assert_eq!(
                sm_adaptive_wb_hsv_mask_u8(
                    img.as_ptr(),
                    4,
                    4,
                    12,
                    f64::NAN,
                    1.0,
                    1.0,
                    spec.as_ptr(),
                    1,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_PARAM
            );
        }
    }

    fn hsum_vertical_reference(row_m: &[u8], row_c: &[u8], row_p: &[u8], x: usize) -> u8 {
        let w = row_c.len();
        let clamp = |i: isize| -> usize {
            if i < 0 {
                0
            } else if i as usize >= w {
                w - 1
            } else {
                i as usize
            }
        };
        let hsum = |row: &[u8]| -> u32 {
            let xm = clamp(x as isize - 1);
            let xc = clamp(x as isize);
            let xp = clamp(x as isize + 1);
            row[xm] as u32 + 2 * row[xc] as u32 + row[xp] as u32
        };
        ((hsum(row_m) + 2 * hsum(row_c) + hsum(row_p) + 8) >> 4) as u8
    }

    #[test]
    fn denoise_enhance_identity_dark_lift_and_noise_crush() {
        let (w, h) = (32usize, 16usize);

        // Uniform 128 / 200 (mean >= 80) must stay unchanged when gain == 1.
        for &level in &[128u8, 200u8] {
            let img = vec![level; w * h];
            let mut out = vec![0u8; w * h];
            let rc = unsafe {
                sm_denoise_enhance_gray_u8(
                    img.as_ptr(),
                    w as i32,
                    h as i32,
                    w as i32,
                    0.0,
                    48.0,
                    2.5,
                    out.as_mut_ptr(),
                    w as i32,
                )
            };
            assert_eq!(rc, 0);
            assert!(
                out.iter().all(|&v| (v as i32 - level as i32).abs() <= 1),
                "level={level} out[0]={}",
                out[0]
            );
        }

        // Uniform dark 30 lifts toward ~39.4.
        let dark = vec![30u8; w * h];
        let mut out_dark = vec![0u8; w * h];
        let rc = unsafe {
            sm_denoise_enhance_gray_u8(
                dark.as_ptr(),
                w as i32,
                h as i32,
                w as i32,
                0.0,
                48.0,
                2.5,
                out_dark.as_mut_ptr(),
                w as i32,
            )
        };
        assert_eq!(rc, 0);
        assert!(
            out_dark.iter().all(|&v| (39..=40).contains(&v)),
            "dark lifted to {}",
            out_dark[0]
        );

        // Noisy flat wall sigma=6, noise_sigma=6: 3x3 binomial smoothing +
        // noise gate must crush noise without brightening the wall.
        let (nw, nh) = (128usize, 64usize);
        let mut rng = NormalRng::new(0xDEAD_BEEF_1234_5678);
        let mut noisy = vec![0u8; nw * nh];
        for v in &mut noisy {
            *v = (100.0 + 6.0 * rng.normal()).round().clamp(0.0, 255.0) as u8;
        }
        let in_mean = noisy.iter().map(|&v| v as f64).sum::<f64>() / noisy.len() as f64;
        let in_std = (noisy
            .iter()
            .map(|&v| (v as f64 - in_mean).powi(2))
            .sum::<f64>()
            / noisy.len() as f64)
            .sqrt();
        let mut out_noisy = vec![0u8; nw * nh];
        let rc = unsafe {
            sm_denoise_enhance_gray_u8(
                noisy.as_ptr(),
                nw as i32,
                nh as i32,
                nw as i32,
                6.0,
                48.0,
                2.2,
                out_noisy.as_mut_ptr(),
                nw as i32,
            )
        };
        assert_eq!(rc, 0);
        let out_mean = out_noisy.iter().map(|&v| v as f64).sum::<f64>() / noisy.len() as f64;
        let out_std = (out_noisy
            .iter()
            .map(|&v| (v as f64 - out_mean).powi(2))
            .sum::<f64>()
            / noisy.len() as f64)
            .sqrt();
        assert!(
            (out_mean - 100.0).abs() < 2.0,
            "flat wall mean drifted: {out_mean}"
        );
        assert!(
            in_std > 4.5 && out_std < in_std * 0.65,
            "noise not crushed: in_std={in_std} out_std={out_std}"
        );

        // Step edge in a dark scene: local contrast boost must increase the
        // black-white edge separation.
        let (ew, eh) = (64usize, 32usize);
        let split = 30usize; // straddles 8px tile boundary so tiles see real contrast
        let mut edge = vec![0u8; ew * eh];
        for y in 0..eh {
            for x in 0..ew {
                edge[y * ew + x] = if x < split { 20 } else { 46 };
            }
        }
        let mut out_edge = vec![0u8; ew * eh];
        let rc = unsafe {
            sm_denoise_enhance_gray_u8(
                edge.as_ptr(),
                ew as i32,
                eh as i32,
                ew as i32,
                0.0,
                48.0,
                2.5,
                out_edge.as_mut_ptr(),
                ew as i32,
            )
        };
        assert_eq!(rc, 0);
        // Measure the best adjacent-pixel jump across the edge band.
        let row = eh / 2;
        let mut in_contrast = 0i32;
        let mut out_contrast = 0i32;
        for x in 1..ew {
            in_contrast = in_contrast
                .max((edge[row * ew + x] as i32 - edge[row * ew + x - 1] as i32).abs());
            out_contrast = out_contrast
                .max((out_edge[row * ew + x] as i32 - out_edge[row * ew + x - 1] as i32).abs());
        }
        assert!(
            out_contrast as f64 >= in_contrast as f64 * 1.5,
            "edge contrast not boosted: in={in_contrast} out={out_contrast}"
        );
    }

    #[test]
    fn denoise_enhance_padded_stride_and_invalid_args() {
        let (w, h, pad) = (40usize, 12usize, 7usize);
        let stride = w + pad;
        let mut img = vec![120u8; w * h];
        let mut padded = vec![0u8; stride * h];
        for y in 0..h {
            for x in 0..w {
                let v = ((x * 3 + y * 5) % 200) as u8;
                img[y * w + x] = v;
                padded[y * stride + x] = v;
            }
            for p in 0..pad {
                padded[y * stride + w + p] = 255;
            }
        }
        let mut out_tight = vec![0u8; w * h];
        let mut out_pad = vec![0u8; w * h];
        let rc1 = unsafe {
            sm_denoise_enhance_gray_u8(
                img.as_ptr(),
                w as i32,
                h as i32,
                w as i32,
                4.0,
                48.0,
                2.5,
                out_tight.as_mut_ptr(),
                w as i32,
            )
        };
        let rc2 = unsafe {
            sm_denoise_enhance_gray_u8(
                padded.as_ptr(),
                w as i32,
                h as i32,
                stride as i32,
                4.0,
                48.0,
                2.5,
                out_pad.as_mut_ptr(),
                w as i32,
            )
        };
        assert_eq!(rc1, 0);
        assert_eq!(rc2, 0);
        assert_eq!(out_tight, out_pad, "padding leaked into output");

        let mut out = vec![0u8; 16];
        let small = vec![0u8; 16];
        unsafe {
            assert_eq!(
                sm_denoise_enhance_gray_u8(
                    std::ptr::null(),
                    4,
                    4,
                    4,
                    0.0,
                    48.0,
                    2.5,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_NULL
            );
            assert_eq!(
                sm_denoise_enhance_gray_u8(
                    small.as_ptr(),
                    4,
                    4,
                    4,
                    0.0,
                    48.0,
                    2.5,
                    std::ptr::null_mut(),
                    4,
                ),
                ERR_NULL
            );
            assert_eq!(
                sm_denoise_enhance_gray_u8(
                    small.as_ptr(),
                    0,
                    4,
                    4,
                    0.0,
                    48.0,
                    2.5,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_DIM
            );
            assert_eq!(
                sm_denoise_enhance_gray_u8(
                    small.as_ptr(),
                    4,
                    4,
                    3,
                    0.0,
                    48.0,
                    2.5,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_DIM
            );
            assert_eq!(
                sm_denoise_enhance_gray_u8(
                    small.as_ptr(),
                    4,
                    4,
                    4,
                    0.0,
                    48.0,
                    2.5,
                    out.as_mut_ptr(),
                    3,
                ),
                ERR_DIM
            );
            assert_eq!(
                sm_denoise_enhance_gray_u8(
                    small.as_ptr(),
                    4,
                    4,
                    4,
                    f64::NAN,
                    48.0,
                    2.5,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_PARAM
            );
            assert_eq!(
                sm_denoise_enhance_gray_u8(
                    small.as_ptr(),
                    4,
                    4,
                    4,
                    0.0,
                    -1.0,
                    2.5,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_PARAM
            );
            assert_eq!(
                sm_denoise_enhance_gray_u8(
                    small.as_ptr(),
                    4,
                    4,
                    4,
                    0.0,
                    48.0,
                    0.0,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_PARAM
            );
        }
    }

    #[test]
    fn photometric_diff_direct_lut_and_threshold_boundary() {
        let (w, h) = (8usize, 2usize);
        let cur = vec![10u8, 20, 30, 40, 50, 60, 70, 80, 0, 255, 128, 100, 90, 80, 70, 60];
        let mut ref_gray = vec![0u8; w * h];
        for (i, r) in ref_gray.iter_mut().enumerate() {
            *r = cur[i].saturating_sub(10);
        }
        // gain 1.5, offset -5: lut[10]=10, lut[20]=25, ...
        let mut out = vec![7u8; w * h];
        // threshold = max(15.0, 0) = 15 -> ceil 15.
        let rc = unsafe {
            sm_photometric_diff_mask_u8(
                cur.as_ptr(),
                ref_gray.as_ptr(),
                w as i32,
                h as i32,
                w as i32,
                w as i32,
                1.5,
                -5.0,
                15.0,
                0.0,
                out.as_mut_ptr(),
                w as i32,
            )
        };
        assert_eq!(rc, 0);
        for i in 0..w * h {
            let c = (cur[i] as f64 * 1.5 - 5.0).round_ties_even().clamp(0.0, 255.0) as i32;
            let diff = (c - ref_gray[i] as i32).abs();
            assert_eq!(out[i], if diff >= 15 { 255 } else { 0 }, "pixel {i}");
        }

        // Exact equality `diff == thr` is included (>= semantics).
        let c1 = vec![20u8; 4];
        let r1 = vec![10u8; 4];
        let mut o1 = vec![0u8; 4];
        let rc = unsafe {
            sm_photometric_diff_mask_u8(
                c1.as_ptr(),
                r1.as_ptr(),
                2,
                2,
                2,
                2,
                1.0,
                0.0,
                10.0,
                0.0,
                o1.as_mut_ptr(),
                2,
            )
        };
        assert_eq!(rc, 0);
        assert!(o1.iter().all(|&v| v == 255));
    }

    #[test]
    fn photometric_diff_smoothing_suppresses_noise_and_keeps_motion() {
        let (w, h) = (64usize, 48usize);
        let mut rng = NormalRng::new(0xCAFE_BABE_1357_9BDF);
        let mut cur = vec![0u8; w * h];
        let mut ref_gray = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let base = 100.0 + 6.0 * rng.normal();
                let i = y * w + x;
                ref_gray[i] = (base + 6.0 * rng.normal()).round().clamp(0.0, 255.0) as u8;
                let mut c = base + 6.0 * rng.normal();
                if (22..42).contains(&x) && (14..34).contains(&y) {
                    c += 40.0;
                }
                cur[i] = c.round().clamp(0.0, 255.0) as u8;
            }
        }
        let mut out = vec![0u8; w * h];
        // noise_sigma=6 -> smoothing active, thr = max(18, 15.6) = 18.
        let rc = unsafe {
            sm_photometric_diff_mask_u8(
                cur.as_ptr(),
                ref_gray.as_ptr(),
                w as i32,
                h as i32,
                w as i32,
                w as i32,
                1.0,
                0.0,
                18.0,
                6.0,
                out.as_mut_ptr(),
                w as i32,
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(out[24 * w + 32], 255, "bright square centre must move");
        let mut bg_hits = 0usize;
        let mut bg_total = 0usize;
        for y in 0..h {
            for x in 0..w {
                if x < 12 || x >= 52 || y < 4 || y >= 44 {
                    bg_total += 1;
                    if out[y * w + x] != 0 {
                        bg_hits += 1;
                    }
                }
            }
        }
        assert!(
            bg_hits * 200 < bg_total,
            "smoothing failed to suppress noise: {bg_hits}/{bg_total}"
        );

        // Padded strides for both inputs must match the tight reference.
        let (pad_cur, pad_ref, pad_out) = (5usize, 3usize, 7usize);
        let cs = w + pad_cur;
        let rs = w + pad_ref;
        let os = w + pad_out;
        let mut cur_p = vec![255u8; cs * h];
        let mut ref_p = vec![255u8; rs * h];
        for y in 0..h {
            for x in 0..w {
                cur_p[y * cs + x] = cur[y * w + x];
                ref_p[y * rs + x] = ref_gray[y * w + x];
            }
        }
        let mut out_p = vec![0u8; os * h];
        let rc = unsafe {
            sm_photometric_diff_mask_u8(
                cur_p.as_ptr(),
                ref_p.as_ptr(),
                w as i32,
                h as i32,
                cs as i32,
                rs as i32,
                1.0,
                0.0,
                18.0,
                6.0,
                out_p.as_mut_ptr(),
                os as i32,
            )
        };
        assert_eq!(rc, 0);
        for y in 0..h {
            for x in 0..w {
                assert_eq!(out_p[y * os + x], out[y * w + x]);
            }
        }

        // Direct path (noise_sigma < 2.0) sanity check on identical buffers.
        let mut out_direct = vec![9u8; w * h];
        let rc = unsafe {
            sm_photometric_diff_mask_u8(
                ref_gray.as_ptr(),
                ref_gray.as_ptr(),
                w as i32,
                h as i32,
                w as i32,
                w as i32,
                1.0,
                0.0,
                18.0,
                0.0,
                out_direct.as_mut_ptr(),
                w as i32,
            )
        };
        assert_eq!(rc, 0);
        assert!(out_direct.iter().all(|&v| v == 0));
    }

    #[test]
    fn photometric_diff_invalid_arguments() {
        let a = vec![0u8; 16];
        let mut out = vec![0u8; 16];
        unsafe {
            assert_eq!(
                sm_photometric_diff_mask_u8(
                    std::ptr::null(),
                    a.as_ptr(),
                    4,
                    4,
                    4,
                    4,
                    1.0,
                    0.0,
                    18.0,
                    0.0,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_NULL
            );
            assert_eq!(
                sm_photometric_diff_mask_u8(
                    a.as_ptr(),
                    std::ptr::null(),
                    4,
                    4,
                    4,
                    4,
                    1.0,
                    0.0,
                    18.0,
                    0.0,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_NULL
            );
            assert_eq!(
                sm_photometric_diff_mask_u8(
                    a.as_ptr(),
                    a.as_ptr(),
                    4,
                    4,
                    4,
                    4,
                    1.0,
                    0.0,
                    18.0,
                    0.0,
                    std::ptr::null_mut(),
                    4,
                ),
                ERR_NULL
            );
            assert_eq!(
                sm_photometric_diff_mask_u8(
                    a.as_ptr(),
                    a.as_ptr(),
                    0,
                    4,
                    4,
                    4,
                    1.0,
                    0.0,
                    18.0,
                    0.0,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_DIM
            );
            assert_eq!(
                sm_photometric_diff_mask_u8(
                    a.as_ptr(),
                    a.as_ptr(),
                    4,
                    4,
                    3,
                    4,
                    1.0,
                    0.0,
                    18.0,
                    0.0,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_DIM
            );
            assert_eq!(
                sm_photometric_diff_mask_u8(
                    a.as_ptr(),
                    a.as_ptr(),
                    4,
                    4,
                    4,
                    4,
                    1.0,
                    0.0,
                    18.0,
                    0.0,
                    out.as_mut_ptr(),
                    3,
                ),
                ERR_DIM
            );
            assert_eq!(
                sm_photometric_diff_mask_u8(
                    a.as_ptr(),
                    a.as_ptr(),
                    4,
                    4,
                    4,
                    4,
                    f64::NAN,
                    0.0,
                    18.0,
                    0.0,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_PARAM
            );
            assert_eq!(
                sm_photometric_diff_mask_u8(
                    a.as_ptr(),
                    a.as_ptr(),
                    4,
                    4,
                    4,
                    4,
                    1.0,
                    0.0,
                    18.0,
                    -1.0,
                    out.as_mut_ptr(),
                    4,
                ),
                ERR_PARAM
            );
        }
    }

    #[test]
    fn denoise_hsum_helpers_match_direct_stencil() {
        let rows: [Vec<u8>; 3] = [
            (0..37).map(|x| (x * 7 + 13) as u8).collect(),
            (0..37).map(|x| (x * 11 + 5) as u8).collect(),
            (0..37).map(|x| (255 - x * 5) as u8).collect(),
        ];
        let w = rows[0].len();
        let mut bufs = [
            vec![0u32; w],
            vec![0u32; w],
            vec![0u32; w],
        ];
        for i in 0..3 {
            hsum_row_u8(&rows[i], &mut bufs[i]);
        }
        for x in 0..w {
            let direct = hsum_vertical_reference(&rows[0], &rows[1], &rows[2], x);
            let s = (bufs[0][x] + 2 * bufs[1][x] + bufs[2][x] + 8) >> 4;
            assert_eq!(s as u8, direct, "x={x}");
        }
        // width 1 and 2 edge cases
        let mut b1 = vec![0u32; 1];
        hsum_row_u8(&[42], &mut b1);
        assert_eq!(b1[0], 126);
        let mut b2 = vec![0u32; 2];
        hsum_row_u8(&[10, 20], &mut b2);
        assert_eq!(b2[0], 50);
        assert_eq!(b2[1], 70);
    }
}
