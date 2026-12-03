//! High-performance native geometry & circle-refinement core for SphereMotion.
//!
//! Zero external crates: builds completely offline in ~2 seconds and exposes a
//! flat C ABI (`sphere_core.dll`) consumed by `src/sphere_tracker/_native_core.py`.

pub mod capture_queue;
pub mod frame_ring;

use std::f64::consts::PI;

const DEFAULT_MIN_MAGNITUDE: f64 = 40.0;
const DEFAULT_MIN_ALIGNMENT: f64 = 0.65;
const DEFAULT_REFINE_STEP: f64 = 0.25;
const DEFAULT_MIN_GRADIENT: f64 = 15.0;

#[no_mangle]
pub extern "C" fn sm_core_version() -> u32 {
    2
}

#[inline(always)]
fn reflect101(idx: i32, len: i32) -> i32 {
    if len <= 1 {
        0
    } else if idx < 0 {
        -idx
    } else if idx >= len {
        2 * len - 2 - idx
    } else {
        idx
    }
}

/// 3x3 Sobel magnitude at ROI-local `(lx, ly)` with OpenCV `BORDER_REFLECT_101`.
#[inline(always)]
unsafe fn sobel_mag_roi(
    gray: *const u8,
    stride: usize,
    rx0: i32,
    ry0: i32,
    rw: i32,
    rh: i32,
    lx: i32,
    ly: i32,
) -> f64 {
    if lx > 0 && lx < rw - 1 && ly > 0 && ly < rh - 1 {
        let gx_x = (rx0 + lx) as usize;
        let gy_y = (ry0 + ly) as usize;
        let r0 = (gy_y - 1) * stride;
        let r1 = gy_y * stride;
        let r2 = (gy_y + 1) * stride;
        let xm = gx_x - 1;
        let xp = gx_x + 1;
        let p00 = *gray.add(r0 + xm) as i32;
        let p01 = *gray.add(r0 + gx_x) as i32;
        let p02 = *gray.add(r0 + xp) as i32;
        let p10 = *gray.add(r1 + xm) as i32;
        let p12 = *gray.add(r1 + xp) as i32;
        let p20 = *gray.add(r2 + xm) as i32;
        let p21 = *gray.add(r2 + gx_x) as i32;
        let p22 = *gray.add(r2 + xp) as i32;
        let gx = ((p02 - p00) + 2 * (p12 - p10) + (p22 - p20)) as f64;
        let gy = ((p20 - p00) + 2 * (p21 - p01) + (p22 - p02)) as f64;
        return (gx * gx + gy * gy).sqrt();
    }

    let ym = (ry0 + reflect101(ly - 1, rh)) as usize;
    let yc = (ry0 + reflect101(ly, rh)) as usize;
    let yp = (ry0 + reflect101(ly + 1, rh)) as usize;
    let xm = (rx0 + reflect101(lx - 1, rw)) as usize;
    let xc = (rx0 + reflect101(lx, rw)) as usize;
    let xp = (rx0 + reflect101(lx + 1, rw)) as usize;

    let r0 = ym * stride;
    let r1 = yc * stride;
    let r2 = yp * stride;

    let p00 = *gray.add(r0 + xm) as i32;
    let p01 = *gray.add(r0 + xc) as i32;
    let p02 = *gray.add(r0 + xp) as i32;
    let p10 = *gray.add(r1 + xm) as i32;
    let p12 = *gray.add(r1 + xp) as i32;
    let p20 = *gray.add(r2 + xm) as i32;
    let p21 = *gray.add(r2 + xc) as i32;
    let p22 = *gray.add(r2 + xp) as i32;

    let gx = ((p02 - p00) + 2 * (p12 - p10) + (p22 - p20)) as f64;
    let gy = ((p20 - p00) + 2 * (p21 - p01) + (p22 - p02)) as f64;
    (gx * gx + gy * gy).sqrt()
}

/// Taubin algebraic circle fit matching `geometry.py::fit_circle_taubin`.
fn fit_circle_taubin(pts: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    let n = pts.len();
    if n < 3 {
        return None;
    }
    let nf = n as f64;
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    for &(x, y) in pts {
        sum_x += x;
        sum_y += y;
    }
    let x_m = sum_x / nf;
    let y_m = sum_y / nf;

    let mut suu = 0.0;
    let mut svv = 0.0;
    let mut suv = 0.0;
    let mut suuu = 0.0;
    let mut svvv = 0.0;
    let mut suvv = 0.0;
    let mut svuu = 0.0;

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

/// Robust iterative outlier-trimmed circle fit matching `geometry.py::fit_circle_robust`.
fn fit_circle_robust(pts: &[(f64, f64)], iterations: usize, trim_sigma: f64) -> Option<(f64, f64, f64)> {
    if pts.len() < 5 {
        return fit_circle_taubin(pts);
    }
    let mut work: Vec<(f64, f64)> = pts.to_vec();
    let mut residuals: Vec<f64> = Vec::with_capacity(pts.len());
    let mut cx = 0.0;
    let mut cy = 0.0;
    let mut r = 0.0;

    for _ in 0..iterations {
        let Some((nx, ny, nr)) = fit_circle_taubin(&work) else {
            break;
        };
        cx = nx;
        cy = ny;
        r = nr;

        residuals.clear();
        let mut sum_d = 0.0;
        for &(x, y) in &work {
            let d = ((x - cx).hypot(y - cy) - r).abs();
            residuals.push(d);
            sum_d += d;
        }
        let n = work.len() as f64;
        let mean_d = sum_d / n;
        let mut var_sum = 0.0;
        for &d in &residuals {
            let diff = d - mean_d;
            var_sum += diff * diff;
        }
        let sigma = (var_sum / n).sqrt();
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

    Some((cx, cy, r))
}

unsafe fn radial_gradient_stats_impl(
    gray: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    cx: f64,
    cy: f64,
    radius: f64,
    n_samples: i32,
    min_magnitude: f64,
    min_alignment: f64,
    out_support: *mut f64,
    out_consistency: *mut f64,
) -> i32 {
    if gray.is_null()
        || out_support.is_null()
        || out_consistency.is_null()
        || w <= 0
        || h <= 0
        || stride < w
        || n_samples <= 0
        || !cx.is_finite()
        || !cy.is_finite()
        || !radius.is_finite()
        || !min_magnitude.is_finite()
        || !min_alignment.is_finite()
    {
        return 0;
    }
    if radius <= 1.5 || w < 3 || h < 3 {
        *out_support = 0.0;
        *out_consistency = 0.0;
        return 1;
    }

    let stride_u = stride as usize;
    let step_a = (2.0 * PI) / (n_samples as f64);
    let mut hit: i32 = 0;
    let mut valid: i32 = 0;
    let mut sign_sum: i32 = 0;

    for i in 0..n_samples {
        let a = (i as f64) * step_a;
        let (sin_a, cos_a) = a.sin_cos();
        let x = (cx + radius * cos_a).round_ties_even() as i32;
        let y = (cy + radius * sin_a).round_ties_even() as i32;
        if x < 1 || y < 1 || x >= w - 1 || y >= h - 1 {
            continue;
        }
        valid += 1;

        let r0 = ((y - 1) as usize) * stride_u;
        let r1 = (y as usize) * stride_u;
        let r2 = ((y + 1) as usize) * stride_u;
        let xm = (x - 1) as usize;
        let xc = x as usize;
        let xp = (x + 1) as usize;

        let p00 = *gray.add(r0 + xm) as i32;
        let p01 = *gray.add(r0 + xc) as i32;
        let p02 = *gray.add(r0 + xp) as i32;
        let p10 = *gray.add(r1 + xm) as i32;
        let p12 = *gray.add(r1 + xp) as i32;
        let p20 = *gray.add(r2 + xm) as i32;
        let p21 = *gray.add(r2 + xc) as i32;
        let p22 = *gray.add(r2 + xp) as i32;

        let dx = ((p02 - p00) + 2 * (p12 - p10) + (p22 - p20)) as f64;
        let dy = ((p20 - p00) + 2 * (p21 - p01) + (p22 - p02)) as f64;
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
        *out_support = 0.0;
        *out_consistency = 0.0;
        return 1;
    }

    let support = (hit as f64) / (valid as f64);
    let consistency = if hit == 0 {
        0.0
    } else {
        (sign_sum.abs() as f64) / (hit as f64)
    };
    *out_support = support;
    *out_consistency = consistency;
    1
}

/// Computes `(support, consistency)` around `(cx, cy, radius)` matching
/// `geometry.py::circle_radial_gradient_stats` with default thresholds (40.0, 0.65).
#[no_mangle]
pub unsafe extern "C" fn sm_circle_radial_gradient_stats(
    gray: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    cx: f64,
    cy: f64,
    radius: f64,
    n_samples: i32,
    out_mean_mag: *mut f64,
    out_alignment: *mut f64,
) -> i32 {
    radial_gradient_stats_impl(
        gray,
        w,
        h,
        stride,
        cx,
        cy,
        radius,
        n_samples,
        DEFAULT_MIN_MAGNITUDE,
        DEFAULT_MIN_ALIGNMENT,
        out_mean_mag,
        out_alignment,
    )
}

/// Extended variant accepting explicit `min_magnitude` and `min_alignment`.
#[no_mangle]
pub unsafe extern "C" fn sm_circle_radial_gradient_stats_ex(
    gray: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    cx: f64,
    cy: f64,
    radius: f64,
    n_samples: i32,
    min_magnitude: f64,
    min_alignment: f64,
    out_support: *mut f64,
    out_consistency: *mut f64,
) -> i32 {
    radial_gradient_stats_impl(
        gray,
        w,
        h,
        stride,
        cx,
        cy,
        radius,
        n_samples,
        min_magnitude,
        min_alignment,
        out_support,
        out_consistency,
    )
}

unsafe fn refine_circle_subpixel_impl(
    gray: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    cx: f64,
    cy: f64,
    radius: f64,
    search_band: f64,
    step: f64,
    min_gradient: f64,
    n_rays: i32,
    out_cx: *mut f64,
    out_cy: *mut f64,
    out_r: *mut f64,
) -> i32 {
    if gray.is_null()
        || out_cx.is_null()
        || out_cy.is_null()
        || out_r.is_null()
        || w <= 0
        || h <= 0
        || stride < w
        || n_rays < 3
        || !cx.is_finite()
        || !cy.is_finite()
        || !radius.is_finite()
        || !search_band.is_finite()
        || !step.is_finite()
        || !min_gradient.is_finite()
        || radius < 3.0
        || search_band <= 0.0
        || step <= 0.0
    {
        return 0;
    }

    let n_samples = ((2.0 * search_band / step) as i32) + 1;
    if n_samples < 3 {
        return 0;
    }
    let start_off = radius - search_band;
    if start_off <= 1.0 {
        return 0;
    }

    let margin = radius + search_band + 4.0;
    let rx0 = ((cx - margin).floor() as i32).max(0);
    let ry0 = ((cy - margin).floor() as i32).max(0);
    let rx1 = ((cx + margin).ceil() as i32 + 1).min(w);
    let ry1 = ((cy + margin).ceil() as i32 + 1).min(h);
    let rw = rx1 - rx0;
    let rh = ry1 - ry0;
    if rw <= 0 || rh <= 0 {
        return 0;
    }

    let stride_u = stride as usize;
    let max_x = if rw > 1 { (rw as f64) - 1.001 } else { 0.0 };
    let max_y = if rh > 1 { (rh as f64) - 1.001 } else { 0.0 };
    let base_x = cx - (rx0 as f64);
    let base_y = cy - (ry0 as f64);
    let step_a = (2.0 * PI) / (n_rays as f64);

    let n_samples_u = n_samples as usize;
    let mut stack_prof = [0.0f64; 128];
    let mut heap_prof: Vec<f64> = if n_samples_u > 128 {
        vec![0.0f64; n_samples_u]
    } else {
        Vec::new()
    };
    let prof: &mut [f64] = if n_samples_u <= 128 {
        &mut stack_prof[..n_samples_u]
    } else {
        &mut heap_prof[..n_samples_u]
    };

    let mut edge_pts: Vec<(f64, f64)> = Vec::with_capacity(n_rays as usize);

    for i in 0..n_rays {
        let a = (i as f64) * step_a;
        let (sin_a, cos_a) = a.sin_cos();

        let mut best_k: usize = 0;
        let mut best_val: f64 = -1.0;

        // Per-ray cell cache: consecutive 0.25-px steps frequently stay in the
        // same integer pixel cell, avoiding redundant 3x3 Sobel evaluations.
        let mut cache_x0: i32 = i32::MIN;
        let mut cache_y0: i32 = i32::MIN;
        let mut m00 = 0.0;
        let mut m10 = 0.0;
        let mut m01 = 0.0;
        let mut m11 = 0.0;

        for k in 0..n_samples_u {
            let off = start_off + step * (k as f64);
            let x = (base_x + cos_a * off).clamp(0.0, max_x);
            let y = (base_y + sin_a * off).clamp(0.0, max_y);
            let x0 = x.floor() as i32;
            let y0 = y.floor() as i32;

            if x0 != cache_x0 || y0 != cache_y0 {
                let x1 = (x0 + 1).min(rw - 1);
                let y1 = (y0 + 1).min(rh - 1);
                m00 = sobel_mag_roi(gray, stride_u, rx0, ry0, rw, rh, x0, y0);
                m10 = sobel_mag_roi(gray, stride_u, rx0, ry0, rw, rh, x1, y0);
                m01 = sobel_mag_roi(gray, stride_u, rx0, ry0, rw, rh, x0, y1);
                m11 = sobel_mag_roi(gray, stride_u, rx0, ry0, rw, rh, x1, y1);
                cache_x0 = x0;
                cache_y0 = y0;
            }

            let fx = x - (x0 as f64);
            let fy = y - (y0 as f64);
            let val = m00 * (1.0 - fx) * (1.0 - fy)
                + m10 * fx * (1.0 - fy)
                + m01 * (1.0 - fx) * fy
                + m11 * fx * fy;
            prof[k] = val;
            if val > best_val {
                best_val = val;
                best_k = k;
            }
        }

        if best_k > 0 && best_k < n_samples_u - 1 && best_val >= min_gradient {
            let y0 = prof[best_k - 1];
            let y1 = prof[best_k];
            let y2 = prof[best_k + 1];
            let denom = y0 - 2.0 * y1 + y2;
            let delta = if denom.abs() > 1e-6 {
                (0.5 * (y0 - y2) / denom).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let s = start_off + step * (best_k as f64) + delta * step;
            edge_pts.push((cx + s * cos_a, cy + s * sin_a));
        }
    }

    let min_valid = 8usize.max((n_rays / 3) as usize);
    if edge_pts.len() < min_valid {
        return 0;
    }

    let Some((fx, fy, fr)) = fit_circle_robust(&edge_pts, 3, 2.0) else {
        return 0;
    };
    if !fx.is_finite() || !fy.is_finite() || !fr.is_finite() || fr <= 0.0 {
        return 0;
    }

    *out_cx = fx;
    *out_cy = fy;
    *out_r = fr;
    1
}

/// Subpixel radial circle refinement matching `geometry.py::refine_circle_subpixel_checked`
/// with default `step = 0.25` and `min_gradient = 15.0`.
#[no_mangle]
pub unsafe extern "C" fn sm_refine_circle_subpixel(
    gray: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    cx: f64,
    cy: f64,
    radius: f64,
    search_band: f64,
    n_rays: i32,
    out_cx: *mut f64,
    out_cy: *mut f64,
    out_r: *mut f64,
) -> i32 {
    refine_circle_subpixel_impl(
        gray,
        w,
        h,
        stride,
        cx,
        cy,
        radius,
        search_band,
        DEFAULT_REFINE_STEP,
        DEFAULT_MIN_GRADIENT,
        n_rays,
        out_cx,
        out_cy,
        out_r,
    )
}

/// Extended variant accepting explicit `step` and `min_gradient`.
#[no_mangle]
pub unsafe extern "C" fn sm_refine_circle_subpixel_ex(
    gray: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    cx: f64,
    cy: f64,
    radius: f64,
    search_band: f64,
    step: f64,
    min_gradient: f64,
    n_rays: i32,
    out_cx: *mut f64,
    out_cy: *mut f64,
    out_r: *mut f64,
) -> i32 {
    refine_circle_subpixel_impl(
        gray,
        w,
        h,
        stride,
        cx,
        cy,
        radius,
        search_band,
        step,
        min_gradient,
        n_rays,
        out_cx,
        out_cy,
        out_r,
    )
}

#[inline(always)]
fn triangulate_rays_impl(
    o1v: [f64; 3],
    d1v: [f64; 3],
    o2v: [f64; 3],
    d2v: [f64; 3],
) -> Option<([f64; 3], f64, f64)> {
    for arr in [&o1v, &d1v, &o2v, &d2v] {
        if !arr[0].is_finite() || !arr[1].is_finite() || !arr[2].is_finite() {
            return None;
        }
    }

    let n1 = (d1v[0] * d1v[0] + d1v[1] * d1v[1] + d1v[2] * d1v[2]).sqrt();
    let n2 = (d2v[0] * d2v[0] + d2v[1] * d2v[1] + d2v[2] * d2v[2]).sqrt();
    if n1 < 1e-12 || n2 < 1e-12 {
        return None;
    }

    let u1 = [d1v[0] / n1, d1v[1] / n1, d1v[2] / n1];
    let u2 = [d2v[0] / n2, d2v[1] / n2, d2v[2] / n2];

    let b = u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2];
    let denom = 1.0 - b * b;
    if denom < 1e-12 {
        return None;
    }

    let w0 = [o1v[0] - o2v[0], o1v[1] - o2v[1], o1v[2] - o2v[2]];
    let d = u1[0] * w0[0] + u1[1] * w0[1] + u1[2] * w0[2];
    let e = u2[0] * w0[0] + u2[1] * w0[1] + u2[2] * w0[2];

    let t1 = (b * e - d) / denom;
    let t2 = (e - b * d) / denom;

    let p1 = [o1v[0] + t1 * u1[0], o1v[1] + t1 * u1[1], o1v[2] + t1 * u1[2]];
    let p2 = [o2v[0] + t2 * u2[0], o2v[1] + t2 * u2[1], o2v[2] + t2 * u2[2]];

    let mid = [
        0.5 * (p1[0] + p2[0]),
        0.5 * (p1[1] + p2[1]),
        0.5 * (p1[2] + p2[2]),
    ];
    let diff = [p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2]];
    let ray_dist = (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]).sqrt();
    let angle_deg = b.clamp(-1.0, 1.0).acos().to_degrees();
    Some((mid, ray_dist, angle_deg))
}

/// Closed-form 3D closest-point triangulation between two rays `(o1, d1)` and `(o2, d2)`.
///
/// Writes midpoint to `out_pt[0..3]`, closest distance between the two rays to
/// `out_ray_dist`, and intersection angle in degrees to `out_angle_deg`.
/// Returns `1` on success, `0` if parallel/degenerate/invalid.
#[no_mangle]
pub unsafe extern "C" fn sm_triangulate_rays(
    o1: *const f64,
    d1: *const f64,
    o2: *const f64,
    d2: *const f64,
    out_pt: *mut f64,
    out_ray_dist: *mut f64,
    out_angle_deg: *mut f64,
) -> i32 {
    if o1.is_null() || d1.is_null() || o2.is_null() || d2.is_null() {
        return 0;
    }

    let o1v = [*o1.add(0), *o1.add(1), *o1.add(2)];
    let d1v = [*d1.add(0), *d1.add(1), *d1.add(2)];
    let o2v = [*o2.add(0), *o2.add(1), *o2.add(2)];
    let d2v = [*d2.add(0), *d2.add(1), *d2.add(2)];

    let Some((mid, ray_dist, angle_deg)) = triangulate_rays_impl(o1v, d1v, o2v, d2v) else {
        return 0;
    };

    if !out_pt.is_null() {
        *out_pt.add(0) = mid[0];
        *out_pt.add(1) = mid[1];
        *out_pt.add(2) = mid[2];
    }
    if !out_ray_dist.is_null() {
        *out_ray_dist = ray_dist;
    }
    if !out_angle_deg.is_null() {
        *out_angle_deg = angle_deg;
    }
    1
}

/// Batch closed-form 3D closest-point triangulation for `n` ray pairs in one FFI call.
///
/// Returns count of valid triangulated pairs, or `-1` on null/invalid arguments.
#[no_mangle]
pub unsafe extern "C" fn sm_triangulate_rays_batch(
    n: i32,
    o1: *const f64,
    d1: *const f64,
    o2: *const f64,
    d2: *const f64,
    out_pts: *mut f64,
    out_dists: *mut f64,
    out_angles: *mut f64,
    out_ok: *mut u8,
) -> i32 {
    if n < 0 {
        return -1;
    }
    if n == 0 {
        return 0;
    }
    if o1.is_null() || d1.is_null() || o2.is_null() || d2.is_null() {
        return -1;
    }

    let count = n as usize;
    let mut valid_count: i32 = 0;

    for i in 0..count {
        let base = i * 3;
        let o1v = [*o1.add(base), *o1.add(base + 1), *o1.add(base + 2)];
        let d1v = [*d1.add(base), *d1.add(base + 1), *d1.add(base + 2)];
        let o2v = [*o2.add(base), *o2.add(base + 1), *o2.add(base + 2)];
        let d2v = [*d2.add(base), *d2.add(base + 1), *d2.add(base + 2)];

        if let Some((mid, ray_dist, angle_deg)) = triangulate_rays_impl(o1v, d1v, o2v, d2v) {
            if !out_pts.is_null() {
                *out_pts.add(base) = mid[0];
                *out_pts.add(base + 1) = mid[1];
                *out_pts.add(base + 2) = mid[2];
            }
            if !out_dists.is_null() {
                *out_dists.add(i) = ray_dist;
            }
            if !out_angles.is_null() {
                *out_angles.add(i) = angle_deg;
            }
            if !out_ok.is_null() {
                *out_ok.add(i) = 1;
            }
            valid_count += 1;
        } else {
            if !out_pts.is_null() {
                *out_pts.add(base) = 0.0;
                *out_pts.add(base + 1) = 0.0;
                *out_pts.add(base + 2) = 0.0;
            }
            if !out_dists.is_null() {
                *out_dists.add(i) = 0.0;
            }
            if !out_angles.is_null() {
                *out_angles.add(i) = 0.0;
            }
            if !out_ok.is_null() {
                *out_ok.add(i) = 0;
            }
        }
    }

    valid_count
}

#[derive(Clone, Copy, Default)]
struct BlobComp {
    area: u32,
    sum_x: u64,
    sum_y: u64,
    shared_ortho: u32,
    shared_diag: u32,
}

#[inline(always)]
fn uf_find(parent: &mut [u32], mut x: u32) -> u32 {
    let mut root = x;
    while parent[root as usize] != root {
        root = parent[root as usize];
    }
    while parent[x as usize] != root {
        let next = parent[x as usize];
        parent[x as usize] = root;
        x = next;
    }
    root
}

#[inline(always)]
fn uf_union(parent: &mut [u32], comps: &mut [BlobComp], a: u32, b: u32) -> u32 {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra == rb {
        return ra;
    }
    let (keep, drop) = if ra < rb { (ra, rb) } else { (rb, ra) };
    parent[drop as usize] = keep;
    let d = comps[drop as usize];
    let k = &mut comps[keep as usize];
    k.area += d.area;
    k.sum_x += d.sum_x;
    k.sum_y += d.sum_y;
    k.shared_ortho += d.shared_ortho;
    k.shared_diag += d.shared_diag;
    keep
}

/// Single-pass native BGR -> OpenCV-compatible HSV thresholding (`H in 0..=179`,
/// `S, V in 0..=255`) with optional dual hue ranges, 4-connected scanline
/// union-find blob labeling, and Cauchy-Crofton circularity estimation.
///
/// Selects the best circular blob whose equivalent radius `sqrt(area / pi)` lies
/// in `[min_r, max_r]`. Returns `1` if found, `0` otherwise.
#[no_mangle]
pub unsafe extern "C" fn sm_color_mask_centroid(
    bgr: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    h_lo1: u8,
    h_hi1: u8,
    h_lo2: u8,
    h_hi2: u8,
    s_min: u8,
    v_min: u8,
    min_r: f64,
    max_r: f64,
    out_cx: *mut f64,
    out_cy: *mut f64,
    out_r: *mut f64,
    out_area: *mut i32,
    out_circularity: *mut f64,
) -> i32 {
    if bgr.is_null()
        || w <= 0
        || h <= 0
        || stride < w * 3
        || !min_r.is_finite()
        || !max_r.is_finite()
        || min_r < 0.0
        || max_r < min_r
    {
        return 0;
    }

    let w_u = w as usize;
    let h_u = h as usize;
    let stride_u = stride as usize;
    let use_range2 = h_hi2 >= h_lo2 && h_hi2 > 0;
    let s_min_u32 = s_min as u32;

    // L1-cache-resident row label buffers (0 = background, >0 = component index + 1).
    let mut prev_row: Vec<u32> = vec![0u32; w_u];
    let mut curr_row: Vec<u32> = vec![0u32; w_u];
    let mut parent: Vec<u32> = Vec::with_capacity(256);
    let mut comps: Vec<BlobComp> = Vec::with_capacity(256);

    for y in 0..h_u {
        let row_ptr = bgr.add(y * stride_u);
        let y_u64 = y as u64;
        let prev_ptr = prev_row.as_ptr();
        let curr_ptr = curr_row.as_mut_ptr();

        let mut left_lbl: u32 = 0;

        for x in 0..w_u {
            let p = row_ptr.add(x * 3);
            let b = *p;
            let g = *p.add(1);
            let r = *p.add(2);

            let v = b.max(g).max(r);
            if v < v_min {
                *curr_ptr.add(x) = 0;
                left_lbl = 0;
                continue;
            }

            let mn = b.min(g).min(r);
            let delta = v - mn;
            // OpenCV S = round(255 * delta / v); avoid division in hot loop.
            let v_u32 = v as u32;
            if (delta as u32) * 255 + (v_u32 >> 1) < s_min_u32 * v_u32 {
                *curr_ptr.add(x) = 0;
                left_lbl = 0;
                continue;
            }

            // Compute OpenCV-compatible Hue in 0..=179 only for S/V-passing pixels.
            let h_u8: u8 = if delta == 0 {
                0
            } else {
                let d_i = delta as i32;
                let half_d = d_i >> 1;
                let (base, num) = if v == r {
                    (0, (g as i32) - (b as i32))
                } else if v == g {
                    (60, (b as i32) - (r as i32))
                } else {
                    (120, (r as i32) - (g as i32))
                };
                let scaled = 30 * num;
                let q = if scaled >= 0 {
                    (scaled + half_d) / d_i
                } else {
                    (scaled - half_d) / d_i
                };
                let mut hv = base + q;
                if hv < 0 {
                    hv += 180;
                } else if hv >= 180 {
                    hv -= 180;
                }
                hv as u8
            };

            let in_hue = (h_u8 >= h_lo1 && h_u8 <= h_hi1)
                || (use_range2 && h_u8 >= h_lo2 && h_u8 <= h_hi2);
            if !in_hue {
                *curr_ptr.add(x) = 0;
                left_lbl = 0;
                continue;
            }

            let up_lbl = *prev_ptr.add(x);
            let root: u32 = if left_lbl == 0 && up_lbl == 0 {
                let id = comps.len() as u32;
                parent.push(id);
                comps.push(BlobComp::default());
                id
            } else if left_lbl != 0 && up_lbl == 0 {
                uf_find(&mut parent, left_lbl - 1)
            } else if left_lbl == 0 && up_lbl != 0 {
                uf_find(&mut parent, up_lbl - 1)
            } else {
                uf_union(&mut parent, &mut comps, left_lbl - 1, up_lbl - 1)
            };

            let mut ortho_inc = 0u32;
            if left_lbl != 0 {
                ortho_inc += 1;
            }
            if up_lbl != 0 {
                ortho_inc += 1;
            }
            let mut diag_inc = 0u32;
            if x > 0 && *prev_ptr.add(x - 1) != 0 {
                diag_inc += 1;
            }
            if x + 1 < w_u && *prev_ptr.add(x + 1) != 0 {
                diag_inc += 1;
            }

            let c = comps.get_unchecked_mut(root as usize);
            c.area += 1;
            c.sum_x += x as u64;
            c.sum_y += y_u64;
            c.shared_ortho += ortho_inc;
            c.shared_diag += diag_inc;

            let lbl = root + 1;
            *curr_ptr.add(x) = lbl;
            left_lbl = lbl;
        }

        std::mem::swap(&mut prev_row, &mut curr_row);
    }

    let min_area = (PI * min_r * min_r).floor().max(1.0) as u32;
    let max_area = (PI * max_r * max_r).ceil() as u64;

    let mut found = false;
    let mut best_score = -1.0f64;
    let mut best_cx = 0.0f64;
    let mut best_cy = 0.0f64;
    let mut best_r = 0.0f64;
    let mut best_area = 0i32;
    let mut best_circ = 0.0f64;

    for (idx, c) in comps.iter().enumerate() {
        if parent[idx] != idx as u32 {
            continue;
        }
        if c.area < min_area || (c.area as u64) > max_area {
            continue;
        }
        let area_f = c.area as f64;
        let eq_r = (area_f / PI).sqrt();
        if eq_r < min_r || eq_r > max_r {
            continue;
        }

        let ortho_edges = (4u64 * (c.area as u64)).saturating_sub(2u64 * (c.shared_ortho as u64)) as f64;
        let diag_edges = (4u64 * (c.area as u64)).saturating_sub(2u64 * (c.shared_diag as u64)) as f64;
        let perim = (PI / 8.0) * (ortho_edges + diag_edges * std::f64::consts::FRAC_1_SQRT_2);
        let circ = if perim > 1e-9 {
            (4.0 * PI * area_f / (perim * perim)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Prefer highest circularity; break ties by larger area.
        let score = circ + (area_f * 1e-12);
        if !found || score > best_score {
            found = true;
            best_score = score;
            best_cx = (c.sum_x as f64) / area_f;
            best_cy = (c.sum_y as f64) / area_f;
            best_r = eq_r;
            best_area = c.area as i32;
            best_circ = circ;
        }
    }

    if !found {
        return 0;
    }

    if !out_cx.is_null() {
        *out_cx = best_cx;
    }
    if !out_cy.is_null() {
        *out_cy = best_cy;
    }
    if !out_r.is_null() {
        *out_r = best_r;
    }
    if !out_area.is_null() {
        *out_area = best_area;
    }
    if !out_circularity.is_null() {
        *out_circularity = best_circ;
    }
    1
}
