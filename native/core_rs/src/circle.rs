//! v6: circle verification kernels shared by `geometry.py`, `hough.py`,
//! `generic.py` and `metal.py`.
//!
//! `geometry.circle_edge_support` is a 72-iteration Python loop with a NumPy
//! slice + `.any()` per iteration (~185 us per candidate at 720x540, measured
//! 2026-12-14) and `metal._ring_scores` is a vectorised but very allocation
//! heavy batch (819 us for 121 centres x 72 angles) called ~16 times per
//! highlight candidate. Both are pure gather/compare loops — ideal for the DLL.

use std::f64::consts::PI;

/// Fraction of a circle's perimeter that lands on an edge pixel, matching
/// `geometry.circle_edge_support` (3x3 `any()` neighbourhood, 1-pixel inset).
///
/// Returns the number of hit samples in `0..=samples`, or `-1` for invalid
/// arguments (callers then fall back to the pure-Python implementation).
#[no_mangle]
pub unsafe extern "C" fn sm_circle_edge_support(
    edges: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    cx: f64,
    cy: f64,
    radius: f64,
    samples: i32,
) -> i32 {
    if edges.is_null() || w < 3 || h < 3 || stride < w || samples <= 0 {
        return -1;
    }
    if !cx.is_finite() || !cy.is_finite() || !radius.is_finite() || radius <= 1.0 {
        return -1;
    }
    let w_u = w as usize;
    let stride_u = stride as usize;
    let step = (2.0 * PI) / (samples as f64);
    let mut hit: i32 = 0;

    for i in 0..samples {
        let (sin_a, cos_a) = (i as f64 * step).sin_cos();
        let x = (cx + radius * cos_a).round_ties_even() as i32;
        let y = (cy + radius * sin_a).round_ties_even() as i32;
        if x < 1 || y < 1 || x >= w - 1 || y >= h - 1 {
            continue;
        }
        let xm = (x - 1) as usize;
        let xp = (x + 1) as usize;
        let r0 = ((y - 1) as usize) * stride_u;
        let r1 = (y as usize) * stride_u;
        let r2 = ((y + 1) as usize) * stride_u;
        let any = *edges.add(r0 + xm) != 0
            || *edges.add(r0 + x as usize) != 0
            || *edges.add(r0 + xp) != 0
            || *edges.add(r1 + xm) != 0
            || *edges.add(r1 + x as usize) != 0
            || *edges.add(r1 + xp) != 0
            || *edges.add(r2 + xm) != 0
            || *edges.add(r2 + x as usize) != 0
            || *edges.add(r2 + xp) != 0;
        let _ = w_u;
        if any {
            hit += 1;
        }
    }
    hit
}

/// Taubin seed fit + iterative sigma trimming, matching `geometry.fit_circle_robust`.
#[inline]
fn taubin(pts: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    let n = pts.len();
    if n < 3 {
        return None;
    }
    let nf = n as f64;
    let (mut sx, mut sy) = (0.0f64, 0.0f64);
    for &(x, y) in pts {
        sx += x;
        sy += y;
    }
    let x_m = sx / nf;
    let y_m = sy / nf;
    let (mut suu, mut svv, mut suv) = (0.0f64, 0.0f64, 0.0f64);
    let (mut suuu, mut svvv, mut suvv, mut svuu) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for &(x, y) in pts {
        let u = x - x_m;
        let v = y - y_m;
        let uu = u * u;
        let vv = v * v;
        suu += uu;
        svv += vv;
        suv += u * v;
        suuu += uu * u;
        svvv += vv * v;
        suvv += u * vv;
        svuu += v * uu;
    }
    let b0 = 0.5 * (suuu + suvv);
    let b1 = 0.5 * (svvv + svuu);
    let det = suu * svv - suv * suv;
    let (uc, vc) = if det.abs() > 1e-18 {
        ((svv * b0 - suv * b1) / det, (-suv * b0 + suu * b1) / det)
    } else {
        (0.0, 0.0)
    };
    let r_sq = uc * uc + vc * vc + (suu + svv) / nf;
    let r = if r_sq > 0.0 { r_sq.sqrt() } else { 0.0 };
    Some((uc + x_m, vc + y_m, r))
}

/// Robust circle fit: `iterations` rounds of Taubin + `trim_sigma` trimming.
///
/// Bit-parallel with `geometry.fit_circle_robust` (population sigma, `+1e-6`
/// slack, stop when fewer than 5 points remain or nothing is trimmed).
/// Returns `1` on success (writing `out_cx/out_cy/out_r`), `0` on invalid input.
/// Slice form of `sm_fit_circle_robust` (same Taubin + sigma trimming arithmetic).
pub(crate) fn fit_circle_robust_points(
    pts: &[(f64, f64)],
    iterations: usize,
    trim_sigma: f64,
) -> Option<(f64, f64, f64)> {
    if pts.len() < 3 || !trim_sigma.is_finite() || trim_sigma <= 0.0 {
        return None;
    }
    let mut work: Vec<(f64, f64)> = pts.to_vec();
    let (mut cx, mut cy, mut r) = (0.0f64, 0.0f64, 0.0f64);
    if work.len() >= 5 {
        let mut residuals: Vec<f64> = Vec::with_capacity(work.len());
        for _ in 0..iterations {
            let Some((nx, ny, nr)) = taubin(&work) else { break };
            cx = nx;
            cy = ny;
            r = nr;
            residuals.clear();
            let mut sum_d = 0.0f64;
            for &(x, y) in &work {
                let d = ((x - cx).hypot(y - cy) - r).abs();
                residuals.push(d);
                sum_d += d;
            }
            let m = work.len() as f64;
            let mean_d = sum_d / m;
            let mut var_sum = 0.0f64;
            for &d in &residuals {
                let diff = d - mean_d;
                var_sum += diff * diff;
            }
            let sigma = (var_sum / m).sqrt();
            if sigma < 1e-6 {
                break;
            }
            let thresh = trim_sigma * sigma + 1e-6;
            let keep_count = residuals.iter().filter(|&&d| d <= thresh).count();
            if keep_count < 5 || keep_count == work.len() {
                break;
            }
            let mut next = Vec::with_capacity(keep_count);
            for (pt, &d) in work.iter().zip(residuals.iter()) {
                if d <= thresh {
                    next.push(*pt);
                }
            }
            work = next;
        }
    } else {
        let Some((fx, fy, fr)) = taubin(&work) else { return None };
        cx = fx;
        cy = fy;
        r = fr;
    }
    if !cx.is_finite() || !cy.is_finite() || !r.is_finite() {
        return None;
    }
    Some((cx, cy, r))
}

#[no_mangle]
pub unsafe extern "C" fn sm_fit_circle_robust(
    n: i32,
    xs: *const f64,
    ys: *const f64,
    iterations: i32,
    trim_sigma: f64,
    out_cx: *mut f64,
    out_cy: *mut f64,
    out_r: *mut f64,
) -> i32 {
    if n < 3 || xs.is_null() || ys.is_null() {
        return 0;
    }
    if !trim_sigma.is_finite() || trim_sigma <= 0.0 || iterations < 0 {
        return 0;
    }
    let count = n as usize;
    let mut work: Vec<(f64, f64)> = Vec::with_capacity(count);
    for i in 0..count {
        let x = *xs.add(i);
        let y = *ys.add(i);
        if !x.is_finite() || !y.is_finite() {
            return 0;
        }
        work.push((x, y));
    }

    let Some((cx, cy, r)) = fit_circle_robust_points(&work, iterations as usize, trim_sigma)
    else {
        return 0;
    };
    if !out_cx.is_null() {
        *out_cx = cx;
    }
    if !out_cy.is_null() {
        *out_cy = cy;
    }
    if !out_r.is_null() {
        *out_r = r;
    }
    1
}

/// Slice form of `geometry.radial_consistency` (same two-pass population sigma).
pub(crate) fn radial_consistency_slice(
    pts: &[(f64, f64)],
    cx: f64,
    cy: f64,
    radius: f64,
) -> f64 {
    if pts.len() < 3 || !cx.is_finite() || !cy.is_finite()
        || !radius.is_finite() || radius <= 1e-6
    {
        return f64::NAN;
    }
    let count = pts.len();
    let mut d = Vec::with_capacity(count);
    let mut mean = 0.0f64;
    for &(x, y) in pts {
        let v = (x - cx).hypot(y - cy);
        mean += v;
        d.push(v);
    }
    mean /= count as f64;
    let mut var = 0.0f64;
    for &v in &d {
        let diff = v - mean;
        var += diff * diff;
    }
    let sigma = (var / count as f64).sqrt();
    let out = 1.0 - sigma / radius;
    if out > 0.0 { out } else { 0.0 }
}

/// `geometry.radial_consistency`: `max(0, 1 - std(distances) / radius)`.
///
/// Returns the value, or `NaN` for invalid arguments (fewer than 3 points,
/// non-positive radius, non-finite input) so the caller can fall back.
#[no_mangle]
pub unsafe extern "C" fn sm_radial_consistency(
    n: i32,
    xs: *const f64,
    ys: *const f64,
    cx: f64,
    cy: f64,
    radius: f64,
) -> f64 {
    if n < 3 || xs.is_null() || ys.is_null() {
        return f64::NAN;
    }
    if !cx.is_finite() || !cy.is_finite() || !radius.is_finite() || radius <= 1e-6 {
        return f64::NAN;
    }
    let count = n as usize;
    let mut d = Vec::with_capacity(count);
    let mut mean = 0.0f64;
    for i in 0..count {
        let x = *xs.add(i);
        let y = *ys.add(i);
        if !x.is_finite() || !y.is_finite() {
            return f64::NAN;
        }
        let v = (x - cx).hypot(y - cy);
        mean += v;
        d.push(v);
    }
    mean /= count as f64;
    let mut var = 0.0f64;
    for &v in &d {
        let diff = v - mean;
        var += diff * diff;
    }
    let sigma = (var / count as f64).sqrt();
    let out = 1.0 - sigma / radius;
    if out > 0.0 {
        out
    } else {
        0.0
    }
}

/// Batch ring scores for `metal._ring_scores` (same radius, `n` centres).
///
/// Semantics are the Python vectorised version, evaluated in `f32` like NumPy:
/// per centre, sample `n_angles` ring points at `radius`, keep in-bounds ones,
/// require `|grad| >= min_magnitude` and `|radial| / (|grad| + 1e-6) >= min_alignment`,
/// then `support * consistency * edge_support` where `edge_support` counts
/// 3x3 edge neighbourhoods (clipped to one hit per sample).
///
/// `gx`/`gy` are contiguous `float32` `h x w` arrays, `edges` is contiguous
/// `uint8` `h x w` (stride == w). Writes `n` `f32` scores to `out_scores`.
/// Returns `1` on success, `0` on invalid arguments.
#[no_mangle]
pub unsafe extern "C" fn sm_circle_ring_scores(
    gx: *const f32,
    gy: *const f32,
    edges: *const u8,
    w: i32,
    h: i32,
    centers: *const f64,
    radius: f64,
    n_angles: i32,
    min_magnitude: f64,
    min_alignment: f64,
    out_scores: *mut f32,
    n: i32,
) -> i32 {
    if gx.is_null() || gy.is_null() || edges.is_null() || centers.is_null() || out_scores.is_null() {
        return 0;
    }
    if w < 3 || h < 3 || n <= 0 || n_angles <= 0 {
        return 0;
    }
    if !radius.is_finite() || radius <= 2.0 {
        return 0;
    }
    if !min_magnitude.is_finite() || !min_alignment.is_finite() {
        return 0;
    }
    let w_u = w as usize;
    let gx32 = std::slice::from_raw_parts(gx, w_u * h as usize);
    let gy32 = std::slice::from_raw_parts(gy, w_u * h as usize);
    let ed = std::slice::from_raw_parts(edges, w_u * h as usize);
    let ang_step = (2.0 * PI) / (n_angles as f64);

    // Pre-compute the unit circle once; every centre reuses it.
    let mut ca: Vec<f64> = Vec::with_capacity(n_angles as usize);
    let mut sa: Vec<f64> = Vec::with_capacity(n_angles as usize);
    for i in 0..n_angles as usize {
        let (s, c) = (i as f64 * ang_step).sin_cos();
        ca.push(c);
        sa.push(s);
    }

    let mag_min = min_magnitude as f32;
    let align_min = min_alignment as f32;

    for ci in 0..n as usize {
        let cxf = *centers.add(ci * 2);
        let cyf = *centers.add(ci * 2 + 1);
        let mut n_valid: u32 = 0;
        let mut n_hit: u32 = 0;
        let mut n_pos: u32 = 0;
        let mut n_neg: u32 = 0;
        let mut edge_hits: u32 = 0;
        let mut n_edge_valid: u32 = 0;

        for k in 0..n_angles as usize {
            let xf = cxf + radius * ca[k];
            let yf = cyf + radius * sa[k];
            let xi = xf.round_ties_even() as i32;
            let yi = yf.round_ties_even() as i32;
            if !(xi > 1 && yi > 1 && xi < w - 2 && yi < h - 2) {
                continue;
            }
            n_valid += 1;
            n_edge_valid += 1;
            let idx = yi as usize * w_u + xi as usize;
            let gxv = gx32[idx];
            let gyv = gy32[idx];
            let mag = gxv.hypot(gyv);
            let radial = gxv * ca[k] as f32 + gyv * sa[k] as f32;
            if mag >= mag_min && (radial.abs() / (mag + 1e-6)) >= align_min {
                n_hit += 1;
                if radial > 0.0 {
                    n_pos += 1;
                } else if radial < 0.0 {
                    n_neg += 1;
                }
            }
            // 3x3 neighbourhood: any edge pixel counts once (edge_hit clipped to 1).
            let mut any = false;
            for dy in -1i32..=1 {
                let yy = (yi + dy).clamp(0, h - 1) as usize;
                let base = yy * w_u;
                for dx in -1i32..=1 {
                    let xx = (xi + dx).clamp(0, w_u as i32 - 1) as usize;
                    if *ed.get_unchecked(base + xx) != 0 {
                        any = true;
                    }
                }
            }
            if any {
                edge_hits += 1;
            }
        }

        let score = if n_valid == 0 {
            0.0f32
        } else {
            let nv = n_valid as f32;
            let support = n_hit as f32 / nv;
            let consistency = if n_hit == 0 {
                0.0
            } else {
                (n_pos as f32 - n_neg as f32).abs() / (n_hit as f32)
            };
            let edge_support = if n_edge_valid == 0 {
                0.0
            } else {
                edge_hits as f32 / nv
            };
            support * consistency * edge_support
        };
        *out_scores.add(ci) = score;
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_support_counts_ring_pixels() {
        // 64x64 image, ring drawn at r=20 around (32,32) — every sample hits.
        let mut edges = vec![0u8; 64 * 64];
        for i in 0..720 {
            let a = i as f64 * (2.0 * PI) / 720.0;
            let x = (32.0 + 20.0 * a.cos()).round_ties_even() as i32;
            let y = (32.0 + 20.0 * a.sin()).round_ties_even() as i32;
            edges[y as usize * 64 + x as usize] = 255;
        }
        let hit = unsafe { sm_circle_edge_support(edges.as_ptr(), 64, 64, 64, 32.0, 32.0, 20.0, 72) };
        assert_eq!(hit, 72, "full ring must hit every sample");
        // Off-image circle: samples are skipped, hit stays 0.
        let hit_off = unsafe {
            sm_circle_edge_support(edges.as_ptr(), 64, 64, 64, -50.0, -50.0, 20.0, 72)
        };
        assert_eq!(hit_off, 0);
    }

    #[test]
    fn fit_circle_matches_analytic_and_rejects_outliers() {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for i in 0..180 {
            let a = i as f64 * (2.0 * PI) / 180.0;
            xs.push(50.0 + 17.5 * a.cos());
            ys.push(60.0 - 17.5 * a.sin());
        }
        let (mut cx, mut cy, mut r) = (0.0f64, 0.0f64, 0.0f64);
        let rc = unsafe {
            sm_fit_circle_robust(
                xs.len() as i32, xs.as_ptr(), ys.as_ptr(), 3, 2.0,
                &mut cx, &mut cy, &mut r,
            )
        };
        assert_eq!(rc, 1);
        assert!((cx - 50.0).abs() < 1e-9 && (cy - 60.0).abs() < 1e-9 && (r - 17.5).abs() < 1e-9);

        // Truth (30,40,r=10) + 15 outliers inside ±6 px: trimming must recover it.
        let mut xo: Vec<f64> = Vec::new();
        let mut yo: Vec<f64> = Vec::new();
        for i in 0..160 {
            let a = i as f64 * (2.0 * PI) / 160.0;
            xo.push(30.0 + 10.0 * a.cos());
            yo.push(40.0 + 10.0 * a.sin());
        }
        // Deterministic pseudo-random blobs (LCG) inside a ±6 px square.
        let mut seed: u64 = 7;
        for _ in 0..15 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let ux = ((seed >> 33) % 12001) as f64 / 1000.0 - 6.0;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let uy = ((seed >> 33) % 12001) as f64 / 1000.0 - 6.0;
            xo.push(30.0 + ux);
            yo.push(40.0 + uy);
        }
        let rc2 = unsafe {
            sm_fit_circle_robust(
                xo.len() as i32, xo.as_ptr(), yo.as_ptr(), 3, 2.0,
                &mut cx, &mut cy, &mut r,
            )
        };
        assert_eq!(rc2, 1);
        assert!((cx - 30.0).abs() < 0.5, "cx={cx}");
        assert!((cy - 40.0).abs() < 0.5, "cy={cy}");
        assert!((r - 10.0).abs() < 0.5, "r={r}");
    }

    #[test]
    fn fit_circle_small_and_invalid() {
        let xs = [0.0, 1.0, 0.0];
        let ys = [0.0, 0.0, 1.0];
        let (mut cx, mut cy, mut r) = (0.0f64, 0.0f64, 0.0f64);
        // 3 points -> Taubin seed only, valid.
        let rc = unsafe {
            sm_fit_circle_robust(3, xs.as_ptr(), ys.as_ptr(), 3, 2.0, &mut cx, &mut cy, &mut r)
        };
        assert_eq!(rc, 1);
        unsafe {
            assert_eq!(sm_fit_circle_robust(2, xs.as_ptr(), ys.as_ptr(), 3, 2.0,
                                            &mut cx, &mut cy, &mut r), 0);
            assert_eq!(sm_fit_circle_robust(3, std::ptr::null(), ys.as_ptr(), 3, 2.0,
                                            &mut cx, &mut cy, &mut r), 0);
        }
    }

    #[test]
    fn radial_consistency_perfect_and_noisy() {
        let n = 240usize;
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for i in 0..n {
            let a = i as f64 * (2.0 * PI) / n as f64;
            xs.push(10.0 + 8.0 * a.cos());
            ys.push(-4.0 + 8.0 * a.sin());
        }
        let good = unsafe { sm_radial_consistency(n as i32, xs.as_ptr(), ys.as_ptr(), 10.0, -4.0, 8.0) };
        assert!((good - 1.0).abs() < 1e-12, "good={good}");
        // Square perimeter points -> radial spread ~1.19 px -> consistency ~0.85.
        let mut xs2: Vec<f64> = Vec::new();
        let mut ys2: Vec<f64> = Vec::new();
        for i in 0..10 {
            let t = -8.0 + 16.0 * (i as f64) / 9.0;
            xs2.extend([t, t, -8.0, 8.0]);
            ys2.extend([-8.0, 8.0, t, t]);
        }
        let nsq = xs2.len() as i32;
        let bad = unsafe { sm_radial_consistency(nsq, xs2.as_ptr(), ys2.as_ptr(), 0.0, 0.0, 8.0) };
        assert!(bad < 0.95 && bad > 0.5, "bad={bad}");
        assert!(unsafe { sm_radial_consistency(2, xs2.as_ptr(), ys2.as_ptr(), 0.0, 0.0, 8.0) }.is_nan());
    }

    #[test]
    fn ring_scores_zero_when_no_gradient() {
        let (w, h) = (64usize, 64usize);
        let gx = vec![0f32; w * h];
        let gy = vec![0f32; w * h];
        let edges = vec![0u8; w * h];
        let centers = [32.0f64, 32.0];
        let mut out = [9.0f32];
        let rc = unsafe {
            sm_circle_ring_scores(gx.as_ptr(), gy.as_ptr(), edges.as_ptr(), w as i32, h as i32,
                                  centers.as_ptr(), 20.0, 72, 20.0, 0.5, out.as_mut_ptr(), 1)
        };
        assert_eq!(rc, 1);
        assert_eq!(out[0], 0.0);
    }

    #[test]
    fn ring_scores_high_for_synthetic_radial_gradient() {
        let (w, h) = (96usize, 96usize);
        let mut gx = vec![0f32; w * h];
        let mut gy = vec![0f32; w * h];
        let edges = vec![255u8; w * h];
        // Pure radial gradient field centred at (48, 48).
        for y in 0..h {
            for x in 0..w {
                let dx = x as f32 - 48.0;
                let dy = y as f32 - 48.0;
                let n = (dx * dx + dy * dy).sqrt() + 1e-6;
                gx[y * w + x] = 100.0 * dx / n;
                gy[y * w + x] = 100.0 * dy / n;
            }
        }
        let centers = [48.0f64, 48.0];
        let mut out = [0.0f32];
        unsafe {
            sm_circle_ring_scores(gx.as_ptr(), gy.as_ptr(), edges.as_ptr(), w as i32, h as i32,
                                  centers.as_ptr(), 20.0, 72, 20.0, 0.5, out.as_mut_ptr(), 1);
        }
        assert!(out[0] > 0.98, "out={}", out[0]);
    }
}
