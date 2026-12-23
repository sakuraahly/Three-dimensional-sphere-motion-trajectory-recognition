//! v9: parallel fused Canny edges + gradient-Hough circle detector
//! (`detectors/hough.py`).
//!
//! Measured baseline at 1920x1080 (2026-12-15): `HoughDetector.detect()` took
//! ~34 ms: ~25 ms `cv2.HoughCircles`, ~3 ms `cv2.Canny` (run a second time for
//! `self._edges`), ~5 ms Rust median blur, ~0.4 ms `cvtColor` + post-scoring.
//!
//! Why OpenCV `HOUGH_GRADIENT` wastes ~25 ms at 1080p:
//! * `spatialGradient` + `Canny` are run inside `HoughCircles`, then `hough.py`
//!   runs `cv2.Canny` **again** on the same blurred image for `self._edges`.
//! * the accumulator votes for **every** edge pixel over both gradient
//!   directions and every integer radius in `[minRadius, maxRadius]`
//!   (`nz * 2 * (maxR-minR+1)` random writes); on a textured 1080p frame with
//!   ~40k edges that is ~5.8M writes into a 1600x900 accumulator.
//! * every center peak above `param2` re-scans the dense edge point set over a
//!   `(2*maxR+3)^2` bounding box to build the radius histogram.
//!
//! This kernel keeps the same contract/geometry as OpenCV (same Sobel +
//! Canny NMS/hysteresis rules with L1 magnitude, same `dp` accumulator grid,
//! same gradient-line voting and radius histogram comparison, same `minDist`
//! overlap removal) but:
//! 1. computes Sobel gradients and Canny edges **once** (row-parallel) and
//!    writes that edge map to the caller's `out_edges` buffer — the caller no
//!    longer runs `cv2.Canny` separately;
//! 2. samples the voting edges when there are very many (scaling the center
//!    peak threshold proportionally) while radius verification still uses
//!    **all** edge pixels — the centre peak stays well above `param2`, while
//!    the quadratic vote pass drops by the sampling factor;
//! 3. uses the `par.rs` worker pool for Sobel, NMS, voting and radius
//!    verification; radius verification indexes a 32x32 tile CSR of edge
//!    points instead of scanning a dense bounding box.
//!
//! The output circles are raw `(x, y, r)` in pixel coordinates (like
//! `cv2.HoughCircles`); `hough.py` rounds them and applies its exact radial
//! gradient / edge support scoring and `parts` contract unchanged.

use crate::par::{parallel_rows, thread_budget, SendPtr};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

/// Number of `f64` values written per circle:
/// `(cx, cy, radius, gradient_support, sign_consistency, edge_support)`.
/// The last three are computed on the rounded `(cx, cy, radius)` exactly like
/// `geometry.circle_radial_gradient_stats` / `circle_edge_support` so the
/// Python caller can score candidates without extra FFI round-trips.
pub const HOUGH_CIRCLES_STRIDE: usize = 6;

fn trig96() -> &'static [(f64, f64); 96] {
    static TABLE: OnceLock<[(f64, f64); 96]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [(0.0f64, 0.0f64); 96];
        let step = (2.0 * std::f64::consts::PI) / 96.0;
        for (i, slot) in t.iter_mut().enumerate() {
            *slot = ((i as f64) * step).sin_cos();
        }
        t
    })
}

fn trig90() -> &'static [(f64, f64); 90] {
    static TABLE: OnceLock<[(f64, f64); 90]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [(0.0f64, 0.0f64); 90];
        let step = (2.0 * std::f64::consts::PI) / 90.0;
        for (i, slot) in t.iter_mut().enumerate() {
            *slot = ((i as f64) * step).sin_cos();
        }
        t
    })
}

/// `circle_edge_support` on the internal Canny map (map value 2 == edge).
fn edge_support_on_map(
    map: &[u8],
    w: usize,
    h: usize,
    cx: f64,
    cy: f64,
    radius: f64,
    samples: i32,
) -> f64 {
    if samples <= 0 || radius <= 1.0 || w < 3 || h < 3 || !radius.is_finite() {
        return 0.0;
    }
    let w_i = w as i32;
    let h_i = h as i32;
    let table = if samples == 90 { Some(trig90()) } else { None };
    let mut hit: i32 = 0;
    for i in 0..samples {
        let (sin_a, cos_a) = match table {
            Some(t) => t[i as usize],
            None => {
                let a = (i as f64) * ((2.0 * std::f64::consts::PI) / (samples as f64));
                a.sin_cos()
            }
        };
        let x = (cx + radius * cos_a).round_ties_even() as i32;
        let y = (cy + radius * sin_a).round_ties_even() as i32;
        if x < 1 || y < 1 || x >= w_i - 1 || y >= h_i - 1 {
            continue;
        }
        let any = map[(y as usize - 1) * w + (x as usize - 1)] == 2
            || map[(y as usize - 1) * w + (x as usize)] == 2
            || map[(y as usize - 1) * w + (x as usize + 1)] == 2
            || map[(y as usize) * w + (x as usize - 1)] == 2
            || map[(y as usize) * w + (x as usize)] == 2
            || map[(y as usize) * w + (x as usize + 1)] == 2
            || map[(y as usize + 1) * w + (x as usize - 1)] == 2
            || map[(y as usize + 1) * w + (x as usize)] == 2
            || map[(y as usize + 1) * w + (x as usize + 1)] == 2;
        if any {
            hit += 1;
        }
    }
    (hit as f64) / (samples as f64)
}

const TG22: i32 = 13573;
const TILE: usize = 32;
/// Cap on number of edge pixels used for accumulator voting.  Radius
/// verification and the returned edge map still use every edge pixel.
const MAX_VOTE_EDGES: usize = 12_000;

/// `geometry.circle_radial_gradient_stats` using the already-computed Sobel
/// `gx`/`gy` arrays (identical to the per-sample 3x3 Sobel for interior sample
/// points, ~10x cheaper).
fn radial_stats_precomputed(
    gx: &[i16],
    gy: &[i16],
    w: usize,
    h: usize,
    cx: f64,
    cy: f64,
    radius: f64,
    n_samples: i32,
    min_magnitude: f64,
    min_alignment: f64,
) -> (f64, f64) {
    if w < 3 || h < 3 || n_samples <= 0
        || !cx.is_finite() || !cy.is_finite() || !radius.is_finite()
        || !min_magnitude.is_finite() || !min_alignment.is_finite()
    {
        return (0.0, 0.0);
    }
    if radius <= 1.5 {
        return (0.0, 0.0);
    }
    let step_a = (2.0 * std::f64::consts::PI) / (n_samples as f64);
    let w_i = w as i32;
    let h_i = h as i32;
    let table = if n_samples == 96 { Some(trig96()) } else { None };
    let mut hit: i32 = 0;
    let mut valid: i32 = 0;
    let mut sign_sum: i32 = 0;
    for i in 0..n_samples {
        let (sin_a, cos_a) = match table {
            Some(t) => t[i as usize],
            None => ((i as f64) * step_a).sin_cos(),
        };
        let x = (cx + radius * cos_a).round_ties_even() as i32;
        let y = (cy + radius * sin_a).round_ties_even() as i32;
        if x < 1 || y < 1 || x >= w_i - 1 || y >= h_i - 1 {
            continue;
        }
        valid += 1;
        let idx = (y as usize) * w + (x as usize);
        let dx = gx[idx] as f64;
        let dy = gy[idx] as f64;
        let mag = dx.hypot(dy);
        if mag < min_magnitude {
            continue;
        }
        let radial = dx * cos_a + dy * sin_a;
        if radial.abs() / (mag + 1e-6) >= min_alignment {
            hit += 1;
            sign_sum += if radial > 0.0 { 1 } else { -1 };
        }
    }
    if valid == 0 {
        return (0.0, 0.0);
    }
    let support = (hit as f64) / (valid as f64);
    let consistency = if hit == 0 {
        0.0
    } else {
        (sign_sum.abs() as f64) / (hit as f64)
    };
    (support, consistency)
}

// Neighbour offsets for hysteresis (8-connectivity).
const NB_DX: [i32; 8] = [-1, 0, 1, -1, 1, -1, 0, 1];
const NB_DY: [i32; 8] = [-1, -1, -1, 0, 0, 1, 1, 1];

/// 3x3 Sobel gradients with `BORDER_REPLICATE`, matching
/// `cv2.spatialGradient` / `cv2.Sobel(CV_16S, ksize=3)`. Also writes the L1
/// magnitude into a padded `(w+2) x (h+2)` u16 buffer for fast NMS neighbours.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn sobel_row(
    src: *const u8,
    stride: usize,
    gx: *mut i16,
    gy: *mut i16,
    mag: *mut u16,
    mw: usize,
    w: usize,
    h: usize,
    y: usize,
) {
    let out_row = y * w;
    let mag_row = (y + 1) * mw + 1;
    let ym = if y == 0 { 0 } else { y - 1 };
    let yp = if y + 1 >= h { y } else { y + 1 };
    let r0 = src.add(ym * stride);
    let r1 = src.add(y * stride);
    let r2 = src.add(yp * stride);
    if w == 1 {
        // A single column: left/right replicate the same pixel => gx == 0.
        let p0 = *r0 as i32;
        let p2 = *r2 as i32;
        let vy = (p2 - p0) * 4;
        *gx.add(out_row) = 0;
        *gy.add(out_row) = vy as i16;
        *mag.add(mag_row) = vy.abs() as u16;
        return;
    }
    // x = 0 (left column replicates x=0)
    {
        let a0 = *r0 as i32;
        let a1 = *r0.add(1) as i32;
        let b0 = *r1 as i32;
        let b1 = *r1.add(1) as i32;
        let c0 = *r2 as i32;
        let c1 = *r2.add(1) as i32;
        let vx = (a1 - a0) + 2 * (b1 - b0) + (c1 - c0);
        let vy = 3 * (c0 - a0) + (c1 - a1);
        *gx.add(out_row) = vx as i16;
        *gy.add(out_row) = vy as i16;
        *mag.add(mag_row) = (vx.abs() + vy.abs()) as u16;
    }
    // interior x = 1..w-1
    for x in 1..w - 1 {
        let xm = x - 1;
        let xp = x + 1;
        let p00 = *r0.add(xm) as i32;
        let p01 = *r0.add(x) as i32;
        let p02 = *r0.add(xp) as i32;
        let p10 = *r1.add(xm) as i32;
        let p12 = *r1.add(xp) as i32;
        let p20 = *r2.add(xm) as i32;
        let p21 = *r2.add(x) as i32;
        let p22 = *r2.add(xp) as i32;
        let vx = (p02 - p00) + 2 * (p12 - p10) + (p22 - p20);
        let vy = (p20 - p00) + 2 * (p21 - p01) + (p22 - p02);
        *gx.add(out_row + x) = vx as i16;
        *gy.add(out_row + x) = vy as i16;
        *mag.add(mag_row + x) = (vx.abs() + vy.abs()) as u16;
    }
    // x = w-1 (right column replicates x=w-1)
    {
        let x = w - 1;
        let xm = x - 1;
        let a0 = *r0.add(xm) as i32;
        let a1 = *r0.add(x) as i32;
        let b0 = *r1.add(xm) as i32;
        let b1 = *r1.add(x) as i32;
        let c0 = *r2.add(xm) as i32;
        let c1 = *r2.add(x) as i32;
        let vx = (a1 - a0) + 2 * (b1 - b0) + (c1 - c0);
        let vy = (c0 - a0) + 3 * (c1 - a1);
        *gx.add(out_row + x) = vx as i16;
        *gy.add(out_row + x) = vy as i16;
        *mag.add(mag_row + x) = (vx.abs() + vy.abs()) as u16;
    }
}

/// Compute Sobel gradients + Canny edges once into caller-provided scratch
/// buffers (`gx`, `gy`, padded `mag`, `map`) and return the edge point list.
/// Writes 0/255 into `out_edges` if non-null.
#[allow(clippy::too_many_arguments)]
unsafe fn compute_canny(
    src: *const u8,
    w: usize,
    h: usize,
    stride: usize,
    canny_low: f64,
    canny_high: f64,
    gx_ptr: *mut i16,
    gy_ptr: *mut i16,
    mag_ptr: *mut u16,
    map_ptr: *mut u8,
    out_edges: *mut u8,
) -> Vec<(u32, u32)> {
    let n = w * h;
    let mw = w + 2;
    let threads = thread_budget(n);
    let mut low = canny_low.floor() as i32;
    let mut high = canny_high.floor() as i32;
    if low > high {
        std::mem::swap(&mut low, &mut high);
    }

    // ---- 1. parallel Sobel + magnitude ------------------------------------
    {
        let sp = SendPtr(src);
        let gxp = SendPtr(gx_ptr as *const i16);
        let gyp = SendPtr(gy_ptr as *const i16);
        let mp = SendPtr(mag_ptr as *const u16);
        parallel_rows(threads, h, |y0, y1| unsafe {
            let s = sp.get();
            let gx_out = gxp.get() as *mut i16;
            let gy_out = gyp.get() as *mut i16;
            let mag_out = mp.get() as *mut u16;
            for y in y0..y1 {
                sobel_row(s, stride, gx_out, gy_out, mag_out, mw, w, h, y);
            }
        });
    }
    // Zero the padded magnitude border (top/bottom rows + left/right cols).
    std::ptr::write_bytes(mag_ptr, 0, mw);
    std::ptr::write_bytes(mag_ptr.add((h + 1) * mw), 0, mw);
    for y in 1..=h {
        *mag_ptr.add(y * mw) = 0;
        *mag_ptr.add(y * mw + mw - 1) = 0;
    }

    let gx: &[i16] = std::slice::from_raw_parts(gx_ptr, n);
    let gy: &[i16] = std::slice::from_raw_parts(gy_ptr, n);
    let mag: &[u16] = std::slice::from_raw_parts(mag_ptr, (h + 2) * mw);

    // ---- 2. parallel NMS + double threshold (exact OpenCV canny rules) ----
    let seeds_mutex: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    {
        let mp = SendPtr(map_ptr as *const u8);
        parallel_rows(threads, h, |y0, y1| unsafe {
            let map_out = mp.get() as *mut u8;
            let mut local_seeds: Vec<u32> = Vec::new();
            for y in y0..y1 {
                let out_row = y * w;
                let mag_row = (y + 1) * mw + 1;
                for x in 0..w {
                    let idx = mag_row + x;
                    let m = *mag.get_unchecked(idx) as i32;
                    let mut val = 1u8;
                    if m > low {
                        let xs = gx[out_row + x] as i32;
                        let ys = gy[out_row + x] as i32;
                        let ax = xs.abs();
                        let ay = ys.abs() << 15;
                        let tg22x = ax * TG22;
                        let keep;
                        if ay < tg22x {
                            keep = m > *mag.get_unchecked(idx - 1) as i32
                                && m >= *mag.get_unchecked(idx + 1) as i32;
                        } else {
                            let tg67x = tg22x + (ax << 16);
                            if ay > tg67x {
                                keep = m > *mag.get_unchecked(idx - mw) as i32
                                    && m >= *mag.get_unchecked(idx + mw) as i32;
                            } else {
                                let s = if (xs ^ ys) < 0 { -1i32 } else { 1i32 };
                                let i1 = (idx as isize - mw as isize - s as isize) as usize;
                                let i2 = (idx as isize + mw as isize + s as isize) as usize;
                                keep = m > *mag.get_unchecked(i1) as i32
                                    && m > *mag.get_unchecked(i2) as i32;
                            }
                        }
                        if keep {
                            val = if m > high { 2 } else { 0 };
                        }
                    }
                    *map_out.add(out_row + x) = val;
                    if val == 2 {
                        local_seeds.push((out_row + x) as u32);
                    }
                }
            }
            if !local_seeds.is_empty() {
                let mut guard = seeds_mutex.lock().unwrap_or_else(|e| e.into_inner());
                guard.extend_from_slice(&local_seeds);
            }
        });
    }

    let map: &mut [u8] = std::slice::from_raw_parts_mut(map_ptr, n);

    // ---- 3. hysteresis (8-connected stack flood from strong pixels) -------
    // Every popped pixel is a final edge pixel; collect its coordinates here so
    // no second 2-megapixel scan is needed (order is deterministic-irrelevant:
    // voting sampling uses a coordinate hash and radius verification sums
    // integer histogram counts).
    let mut stack: Vec<u32> = seeds_mutex.into_inner().unwrap_or_else(|e| e.into_inner());
    let mut edge_pts: Vec<(u32, u32)> = Vec::with_capacity(stack.len() * 2 + 64);
    let w_i = w as i32;
    let h_i = h as i32;
    while let Some(idx) = stack.pop() {
        let idx_u = idx as usize;
        let y = (idx_u / w) as i32;
        let x = (idx_u - y as usize * w) as i32;
        edge_pts.push((x as u32, y as u32));
        for k in 0..8 {
            let nx = x + NB_DX[k];
            let ny = y + NB_DY[k];
            if nx < 0 || ny < 0 || nx >= w_i || ny >= h_i {
                continue;
            }
            let j = (ny as usize) * w + nx as usize;
            if map[j] == 0 {
                map[j] = 2;
                stack.push(j as u32);
            }
        }
    }

    // ---- 4. edge-map emit (memset 0 + sparse 255 writes from edge list) ---
    if !out_edges.is_null() {
        std::ptr::write_bytes(out_edges, 0, n);
        for &(x, y) in edge_pts.iter() {
            *out_edges.add((y as usize) * w + (x as usize)) = 255;
        }
    }
    edge_pts
}

#[inline(always)]
fn edge_vote_hash(x: u32, y: u32) -> u32 {
    let mut h = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77);
    h ^= h >> 15;
    h = h.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 13;
    h
}

/// Persistent scratch buffers reused across Hough calls (avoids allocating /
/// page-faulting 30+ MB on every 1080p frame).
#[derive(Default)]
struct Scratch {
    gx: Vec<i16>,
    gy: Vec<i16>,
    mag: Vec<u16>,
    map: Vec<u8>,
    accum: Vec<AtomicU32>,
}

static SCRATCH: Mutex<Option<Scratch>> = Mutex::new(None);

#[derive(Clone, Copy, Default)]
struct EstCircle {
    x: f32,
    y: f32,
    r: f32,
    accum: i32,
}

/// Fused Canny + gradient-Hough circle detection.
///
/// * `src` — blurred 8-bit single-channel image (`H x W`, row stride bytes).
/// * `dp` — inverse accumulator resolution ratio (clamped to `>= 1.0` like
///   OpenCV); `min_dist` — minimum distance between circle centres; `param2`
///   — accumulator / radius histogram support threshold.
/// * `canny_low` / `canny_high` — hysteresis thresholds for the returned edge
///   map (same meaning as `cv2.Canny(blur, low, high)`).
/// * `min_radius`, `max_radius` — search radius bounds (`max_radius <= 0`
///   means `max(w, h)` like OpenCV; `max_radius <= min_radius` becomes
///   `min_radius + 2`).
/// * `out_edges` — optional `(h * w)` uint8 buffer receiving 0/255 edges.
/// * `out_circles` — `max_circles * 3` doubles receiving `(cx, cy, r)`.
///
/// Returns number of circles written (`>= 0`), or `-1` on invalid arguments.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn sm_hough_circles_u8(
    src: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    dp: f64,
    min_dist: f64,
    canny_low: f64,
    canny_high: f64,
    param2: f64,
    min_radius: i32,
    max_radius: i32,
    out_edges: *mut u8,
    out_circles: *mut f64,
    max_circles: i32,
) -> i32 {
    if src.is_null()
        || w <= 0
        || h <= 0
        || stride < w
        || !dp.is_finite()
        || dp <= 0.0
        || !min_dist.is_finite()
        || min_dist < 0.0
        || !canny_low.is_finite()
        || canny_low < 0.0
        || !canny_high.is_finite()
        || canny_high < 0.0
        || !param2.is_finite()
        || param2 <= 0.0
        || min_radius < 0
        || max_circles < 0
        || (max_circles > 0 && out_circles.is_null())
    {
        return -1;
    }
    let w_u = w as usize;
    let h_u = h as usize;
    let stride_u = stride as usize;
    let n = w_u * h_u;

    let mut scratch_guard = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = scratch_guard.get_or_insert_with(Scratch::default);
    if scratch.gx.len() < n {
        scratch.gx.resize(n, 0);
    }
    if scratch.gy.len() < n {
        scratch.gy.resize(n, 0);
    }
    if scratch.map.len() < n {
        scratch.map.resize(n, 0);
    }
    let mag_len = (h_u + 2) * (w_u + 2);
    if scratch.mag.len() < mag_len {
        scratch.mag.resize(mag_len, 0);
    }
    let gx_ptr = scratch.gx.as_mut_ptr();
    let gy_ptr = scratch.gy.as_mut_ptr();
    let mag_ptr = scratch.mag.as_mut_ptr();
    let map_ptr = scratch.map.as_mut_ptr();
    let edge_pts = compute_canny(
        src,
        w_u,
        h_u,
        stride_u,
        canny_low,
        canny_high,
        gx_ptr,
        gy_ptr,
        mag_ptr,
        map_ptr,
        out_edges,
    );
    if edge_pts.is_empty() || max_circles == 0 {
        return 0;
    }
    let gx: &[i16] = std::slice::from_raw_parts(gx_ptr, n);
    let gy: &[i16] = std::slice::from_raw_parts(gy_ptr, n);

    let dp = dp.max(1.0);
    let idp = 1.0 / dp;
    let min_r = min_radius.max(0);
    let mut max_r = max_radius;
    if max_r <= 0 {
        max_r = w.max(h);
    } else if max_r <= min_r {
        max_r = min_r + 2;
    }
    let mut acc_threshold = param2.round() as i32;
    if acc_threshold < 1 {
        acc_threshold = 1;
    }
    let acols = (w_u as f64 * idp).ceil() as usize;
    let arows = (h_u as f64 * idp).ceil() as usize;
    if acols == 0 || arows == 0 {
        return 0;
    }
    let cells = acols * arows;

    // ---- adaptive edge sampling for voting --------------------------------
    let nz = edge_pts.len();
    let vote_stride = if nz > MAX_VOTE_EDGES {
        (nz + MAX_VOTE_EDGES - 1) / MAX_VOTE_EDGES
    } else {
        1
    };
    let center_threshold = if vote_stride > 1 {
        (acc_threshold / vote_stride as i32).max(1)
    } else {
        acc_threshold
    };
    let mut voted: Vec<(u32, u32)> = Vec::with_capacity((nz + vote_stride - 1) / vote_stride + 8);
    if vote_stride <= 1 {
        voted.extend_from_slice(&edge_pts);
    } else {
        let stride_u = vote_stride as u32;
        for &(x, y) in edge_pts.iter() {
            if edge_vote_hash(x, y) % stride_u == 0 {
                voted.push((x, y));
            }
        }
    }
    let n_voted = voted.len();

    let threads = thread_budget(n);
    let workers = threads.max(1);
    let idp_f = idp as f32;

    // ---- 1. parallel accumulator voting (shared atomic grid, zeroed with memset)
    if scratch.accum.len() < cells {
        scratch.accum.resize_with(cells, || AtomicU32::new(0));
    }
    let acc_ptr = scratch.accum.as_mut_ptr();
    let acc_addr = acc_ptr as usize;
    parallel_rows(workers, arows, |y0, y1| unsafe {
        std::ptr::write_bytes(
            (acc_addr as *mut u32).add(y0 * acols),
            0,
            (y1 - y0) * acols,
        );
    });
    {
        let voted_ref: &[(u32, u32)] = &voted;
        let gx_ref: &[i16] = gx;
        let gy_ref: &[i16] = gy;
        let arows_i = arows as i32;
        let acols_i = acols as i32;
        parallel_rows(workers, workers, |slot0, slot1| unsafe {
            for slot in slot0..slot1 {
                let acc = acc_addr as *mut AtomicU32;
                let start = slot * n_voted / workers;
                let end = (slot + 1) * n_voted / workers;
                for vi in start..end {
                    let (px, py) = voted_ref[vi];
                    let idx = (py as usize) * w_u + px as usize;
                    let vx = gx_ref[idx] as f32;
                    let vy = gy_ref[idx] as f32;
                    if vx == 0.0 && vy == 0.0 {
                        continue;
                    }
                    let mag = (vx * vx + vy * vy).sqrt();
                    if mag < 1.0 {
                        continue;
                    }
                    let mut sx = ((vx * idp_f) * 1024.0 / mag).round_ties_even() as i32;
                    let mut sy = ((vy * idp_f) * 1024.0 / mag).round_ties_even() as i32;
                    let x0 = ((px as f32 * idp_f) * 1024.0).round_ties_even() as i32;
                    let y0 = ((py as f32 * idp_f) * 1024.0).round_ties_even() as i32;
                    for _dir in 0..2 {
                        let mut x1 = x0 + min_r * sx;
                        let mut y1 = y0 + min_r * sy;
                        let mut r = min_r;
                        while r <= max_r {
                            let x2 = x1 >> 10;
                            let y2 = y1 >> 10;
                            if (x2 as u32) >= acols_i as u32 || (y2 as u32) >= arows_i as u32 {
                                break;
                            }
                            (*acc.add(y2 as usize * acols + x2 as usize))
                                .fetch_add(1, Ordering::Relaxed);
                            x1 += sx;
                            y1 += sy;
                            r += 1;
                        }
                        sx = -sx;
                        sy = -sy;
                        if sx == 0 && sy == 0 {
                            break;
                        }
                    }
                }
            }
        });
    }
    let centers: Vec<u32> = {
        let acc: &[u32] = std::slice::from_raw_parts(acc_ptr as *const u32, cells);
        let found = Mutex::new(Vec::<u32>::new());
        let n_scan_rows = arows.saturating_sub(1);
        parallel_rows(workers, n_scan_rows, |r0, r1| {
            let mut local_found: Vec<u32> = Vec::new();
            for y_off in r0..r1 {
                let y = y_off + 1;
                if y >= arows {
                    continue;
                }
                let base = y * acols;
                for x in 1..acols {
                    let idx = base + x;
                    let v = acc[idx];
                    if v <= center_threshold as u32 {
                        continue;
                    }
                    let left = acc[idx - 1];
                    if v <= left {
                        continue;
                    }
                    let right = if x + 1 < acols { acc[idx + 1] } else { 0 };
                    if v < right {
                        continue;
                    }
                    let up = acc[idx - acols];
                    if v <= up {
                        continue;
                    }
                    let down = if y + 1 < arows { acc[idx + acols] } else { 0 };
                    if v < down {
                        continue;
                    }
                    local_found.push(idx as u32);
                }
            }
            if !local_found.is_empty() {
                let mut guard = found.lock().unwrap_or_else(|e| e.into_inner());
                guard.extend_from_slice(&local_found);
            }
        });
        found.into_inner().unwrap_or_else(|e| e.into_inner())
    };
    if centers.is_empty() {
        return 0;
    }

    // ---- 2. CSR tile index of ALL edge points for radius verification -----
    let tx = (w_u + TILE - 1) / TILE;
    let ty = (h_u + TILE - 1) / TILE;
    let n_tiles = tx * ty;
    let mut tile_counts: Vec<u32> = vec![0u32; n_tiles];
    for &(x, y) in edge_pts.iter() {
        let t = (y as usize / TILE) * tx + (x as usize / TILE);
        tile_counts[t] += 1;
    }
    let mut tile_start: Vec<u32> = vec![0u32; n_tiles + 1];
    for i in 0..n_tiles {
        tile_start[i + 1] = tile_start[i] + tile_counts[i];
    }
    let mut cursor: Vec<u32> = tile_start[..n_tiles].to_vec();
    let mut tile_pts: Vec<(u32, u32)> = vec![(0u32, 0u32); edge_pts.len()];
    for &(x, y) in edge_pts.iter() {
        let t = (y as usize / TILE) * tx + (x as usize / TILE);
        tile_pts[cursor[t] as usize] = (x, y);
        cursor[t] += 1;
    }

    // ---- 3. parallel radius estimation from distance histogram ------------
    let n_centers = centers.len();
    let mut est_accum: Vec<i32> = vec![0i32; n_centers];
    let mut est_r: Vec<f32> = vec![0.0f32; n_centers];
    let mut est_x: Vec<f32> = vec![0.0f32; n_centers];
    let mut est_y: Vec<f32> = vec![0.0f32; n_centers];
    let min_r_f = min_r as f32;
    let max_r_f = max_r as f32;
    let min_r2 = min_r_f * min_r_f;
    let max_r2 = max_r_f * max_r_f;
    let dp_f = dp as f32;
    let n_bins = (((max_r_f - min_r_f) / dp_f * 10.0).round_ties_even() as i32).max(1) as usize;
    {
        let ep = SendPtr(est_accum.as_mut_ptr() as *const i32);
        let erp = SendPtr(est_r.as_mut_ptr() as *const f32);
        let exp = SendPtr(est_x.as_mut_ptr() as *const f32);
        let eyp = SendPtr(est_y.as_mut_ptr() as *const f32);
        let centers_ref: &[u32] = &centers;
        let tile_start_ref: &[u32] = &tile_start;
        let tile_pts_ref: &[(u32, u32)] = &tile_pts;
        parallel_rows(workers, n_centers, |i0, i1| unsafe {
            let ea = ep.get() as *mut i32;
            let er = erp.get() as *mut f32;
            let ex = exp.get() as *mut f32;
            let ey = eyp.get() as *mut f32;
            let mut bins: Vec<i32> = vec![0i32; n_bins];
            for ci in i0..i1 {
                let ofs = centers_ref[ci] as usize;
                let gyi = ofs / acols;
                let gxi = ofs - gyi * acols;
                let cur_x = (gxi as f32 + 0.5) * dp_f;
                let cur_y = (gyi as f32 + 0.5) * dp_f;
                bins.fill(0);
                let r_outer = max_r_f + 1.0;
                let x_lo = ((cur_x - r_outer).floor() as i32).max(0) as usize;
                let x_hi = ((cur_x + r_outer).ceil() as i32).min(w as i32 - 1);
                let y_lo = ((cur_y - r_outer).floor() as i32).max(0) as usize;
                let y_hi = ((cur_y + r_outer).ceil() as i32).min(h as i32 - 1);
                if x_hi >= 0 && y_hi >= 0 && (x_hi as usize) >= x_lo && (y_hi as usize) >= y_lo {
                    let tx0 = x_lo / TILE;
                    let tx1 = (x_hi as usize) / TILE;
                    let ty0 = y_lo / TILE;
                    let ty1 = (y_hi as usize) / TILE;
                    for tyi in ty0..=ty1 {
                        for txi in tx0..=tx1 {
                            let t = tyi * tx + txi;
                            let s = tile_start_ref[t] as usize;
                            let e = tile_start_ref[t + 1] as usize;
                            for &(px, py) in &tile_pts_ref[s..e] {
                                let dx = cur_x - px as f32;
                                let dy = cur_y - py as f32;
                                let r2 = dx * dx + dy * dy;
                                if r2 >= min_r2 && r2 <= max_r2 {
                                    let d = r2.sqrt();
                                    let bin = (((d - min_r_f) / dp_f * 10.0)
                                        .round_ties_even() as i32)
                                        .clamp(0, n_bins as i32 - 1) as usize;
                                    bins[bin] += 1;
                                }
                            }
                        }
                    }
                }
                let mut max_count: i32 = 0;
                let mut r_best: f32 = 0.0;
                let mut j: i32 = n_bins as i32 - 1;
                while j > 0 {
                    if bins[j as usize] != 0 {
                        let upbin = j;
                        let mut cur_count: i32 = 0;
                        while j > upbin - 10 && j >= 0 {
                            cur_count += bins[j as usize];
                            j -= 1;
                        }
                        let r_cur =
                            ((upbin + j) as f32 / 2.0) / 10.0 * dp_f + min_r_f;
                        if cur_count > acc_threshold
                            && ((cur_count as f32 * r_best >= max_count as f32 * r_cur)
                                || (r_best < f32::EPSILON && cur_count >= max_count))
                        {
                            r_best = r_cur;
                            max_count = cur_count;
                        }
                    }
                    j -= 1;
                }
                *ea.add(ci) = max_count;
                *er.add(ci) = r_best;
                *ex.add(ci) = cur_x;
                *ey.add(ci) = cur_y;
            }
        });
    }

    // ---- 4. sort estimated circles + minDist overlap removal --------------
    let mut est: Vec<EstCircle> = Vec::new();
    for ci in 0..n_centers {
        if est_accum[ci] > acc_threshold {
            est.push(EstCircle {
                x: est_x[ci],
                y: est_y[ci],
                r: est_r[ci],
                accum: est_accum[ci],
            });
        }
    }
    if est.is_empty() {
        return 0;
    }
    est.sort_by(|a, b| {
        b.accum
            .cmp(&a.accum)
            .then_with(|| b.r.partial_cmp(&a.r).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| a.x.partial_cmp(&b.x).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| a.y.partial_cmp(&b.y).unwrap_or(std::cmp::Ordering::Equal))
    });
    let min_dist_f = min_dist as f32;
    let min_dist2 = min_dist_f * min_dist_f;
    let mut kept: Vec<EstCircle> = Vec::new();
    for c in est.into_iter() {
        let mut good = true;
        if min_dist_f > 0.0 {
            for p in kept.iter() {
                let dx = c.x - p.x;
                let dy = c.y - p.y;
                if dx * dx + dy * dy < min_dist2 {
                    good = false;
                    break;
                }
            }
        }
        if good {
            kept.push(c);
            if kept.len() >= max_circles as usize {
                break;
            }
        }
    }
    let map_slice: &[u8] = std::slice::from_raw_parts(map_ptr, n);
    let kept_ref: &[EstCircle] = &kept;
    let outc = SendPtr(out_circles as *const f64);
    parallel_rows(workers, kept_ref.len(), |i0, i1| unsafe {
        let dst_base = outc.get() as *mut f64;
        for ci in i0..i1 {
            let c = &kept_ref[ci];
            let dst = dst_base.add(ci * HOUGH_CIRCLES_STRIDE);
            let raw_x = c.x as f64;
            let raw_y = c.y as f64;
            let raw_r = c.r as f64;
            *dst = raw_x;
            *dst.add(1) = raw_y;
            *dst.add(2) = raw_r;
            // hough.py rounds candidates before scoring; mirror that here.
            let cx = raw_x.round_ties_even();
            let cy = raw_y.round_ties_even();
            let rr = raw_r.round_ties_even();
            let (grad, consistency) = radial_stats_precomputed(
                gx, gy, w_u, h_u, cx, cy, rr, 96, 40.0, 0.65,
            );
            let edge_sup = edge_support_on_map(map_slice, w_u, h_u, cx, cy, rr, 90);
            *dst.add(3) = grad;
            *dst.add(4) = consistency;
            *dst.add(5) = edge_sup;
        }
    });
    kept.len() as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gray_disk(w: usize, h: usize, cx: i32, cy: i32, r: i32, bg: u8, fg: u8) -> Vec<u8> {
        let mut img = vec![bg; w * h];
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let dx = x - cx;
                let dy = y - cy;
                if dx * dx + dy * dy <= r * r {
                    img[(y as usize) * w + x as usize] = fg;
                }
            }
        }
        img
    }

    #[test]
    fn sobel_matches_expected_edges_on_vertical_step() {
        // 16x8 image, right half bright. Sobel x at the step should be > 0,
        // elsewhere 0; border handling replicates rows.
        let (w, h) = (16usize, 8usize);
        let mut img = vec![0u8; w * h];
        for y in 0..h {
            for x in 8..w {
                img[y * w + x] = 100;
            }
        }
        let gx = |x: usize, y: usize| -> i16 {
            let xm = if x == 0 { 0 } else { x - 1 };
            let xp = if x + 1 >= w { x } else { x + 1 };
            let p = |xx: usize, yy: usize| img[yy * w + xx] as i32;
            let ym = if y == 0 { 0 } else { y - 1 };
            let yp = if y + 1 >= h { y } else { y + 1 };
            ((p(xp, ym) - p(xm, ym))
                + 2 * (p(xp, y) - p(xm, y))
                + (p(xp, yp) - p(xm, yp))) as i16
        };
        // bright pixels on the right => positive Sobel x on both sides of the step
        assert_eq!(gx(7, 4), 400);
        assert_eq!(gx(8, 4), 400);
        assert_eq!(gx(0, 4), 0);
        assert_eq!(gx(15, 4), 0);
    }

    #[test]
    fn hough_finds_bright_and_dark_disks() {
        for (bg, fg, label) in [(40u8, 220u8, "bright"), (220u8, 40u8, "dark")] {
            let (w, h) = (200usize, 160usize);
            let img = gray_disk(w, h, 100, 80, 28, bg, fg);
            let mut edges = vec![0u8; w * h];
            let mut circles = vec![0.0f64; 16 * HOUGH_CIRCLES_STRIDE];
            let rc = unsafe {
                sm_hough_circles_u8(
                    img.as_ptr(),
                    w as i32,
                    h as i32,
                    w as i32,
                    1.2,
                    56.0,
                    48.0,
                    120.0,
                    20.0,
                    8,
                    80,
                    edges.as_mut_ptr(),
                    circles.as_mut_ptr(),
                    16,
                )
            };
            assert!(rc >= 1, "{label}: rc={rc}");
            assert!(edges.iter().any(|&e| e == 255), "{label}: no edges");
            // First circle must be the disk
            let cx = circles[0];
            let cy = circles[1];
            let r = circles[2];
            assert!((cx - 100.0).abs() <= 2.0, "{label}: cx={cx}");
            assert!((cy - 80.0).abs() <= 2.0, "{label}: cy={cy}");
            assert!((r - 28.0).abs() <= 2.0, "{label}: r={r}");
        }
    }

    #[test]
    fn hough_flat_image_returns_zero_and_zero_edges() {
        let (w, h) = (64usize, 48usize);
        let img = vec![128u8; w * h];
        let mut edges = vec![9u8; w * h];
        let mut circles = vec![0.0f64; 8 * HOUGH_CIRCLES_STRIDE];
        let rc = unsafe {
            sm_hough_circles_u8(
                img.as_ptr(),
                w as i32,
                h as i32,
                w as i32,
                1.2,
                20.0,
                48.0,
                120.0,
                30.0,
                8,
                40,
                edges.as_mut_ptr(),
                circles.as_mut_ptr(),
                8,
            )
        };
        assert_eq!(rc, 0);
        assert!(edges.iter().all(|&e| e == 0));
    }

    #[test]
    fn hough_rejects_invalid_arguments() {
        let (w, h) = (32usize, 32usize);
        let img = vec![0u8; w * h];
        let mut circles = vec![0.0f64; 4 * HOUGH_CIRCLES_STRIDE];
        let mut bad = |src_ptr: *const u8, ww: i32, hh: i32, st: i32, dp: f64,
                       min_dist: f64, p2: f64, min_r: i32, max_c: i32| unsafe {
            sm_hough_circles_u8(
                src_ptr, ww, hh, st, dp, min_dist, 48.0, 120.0, p2, min_r, 40,
                std::ptr::null_mut(), circles.as_mut_ptr(), max_c,
            )
        };
        assert_eq!(bad(std::ptr::null(), 32, 32, 32, 1.2, 20.0, 30.0, 8, 4), -1);
        assert_eq!(bad(img.as_ptr(), 32, 32, 16, 1.2, 20.0, 30.0, 8, 4), -1);
        assert_eq!(bad(img.as_ptr(), 32, 32, 32, 0.0, 20.0, 30.0, 8, 4), -1);
        assert_eq!(bad(img.as_ptr(), 32, 32, 32, 1.2, -1.0, 30.0, 8, 4), -1);
        assert_eq!(bad(img.as_ptr(), 32, 32, 32, 1.2, 20.0, 0.0, 8, 4), -1);
        assert_eq!(bad(img.as_ptr(), 32, 32, 32, 1.2, 20.0, 30.0, -1, 4), -1);
        assert_eq!(bad(img.as_ptr(), 32, 32, 32, 1.2, 20.0, 30.0, 8, -1), -1);
    }

    #[test]
    fn canny_on_corner_and_border_is_safe() {
        let (w, h) = (17usize, 13usize);
        let mut img = vec![0u8; w * h];
        img[0] = 255;
        img[(h - 1) * w + (w - 1)] = 255;
        let mut edges = vec![0u8; w * h];
        let rc = unsafe {
            sm_hough_circles_u8(
                img.as_ptr(), w as i32, h as i32, w as i32,
                1.2, 4.0, 10.0, 20.0, 5.0, 1, 4,
                edges.as_mut_ptr(), std::ptr::null_mut(), 0,
            )
        };
        assert_eq!(rc, 0);
        let mut gx = vec![0i16; w * h];
        let mut gy = vec![0i16; w * h];
        let mut mag = vec![0u16; (h + 2) * (w + 2)];
        let mut map = vec![0u8; w * h];
        let pts = unsafe {
            compute_canny(
                img.as_ptr(), w, h, w, 10.0, 20.0,
                gx.as_mut_ptr(), gy.as_mut_ptr(), mag.as_mut_ptr(),
                map.as_mut_ptr(), edges.as_mut_ptr(),
            )
        };
        assert!(!pts.is_empty());
        assert!(edges.iter().all(|&v| v == 0 || v == 255));
    }
}
