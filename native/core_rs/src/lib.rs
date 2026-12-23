//! High-performance native geometry & circle-refinement core for SphereMotion.
//!
//! Zero external crates: builds completely offline in ~2 seconds and exposes a
//! flat C ABI (`sphere_core.dll`) consumed by `src/sphere_tracker/_native_core.py`.

pub mod blob_circle;
pub mod capture_queue;
pub mod circle;
pub mod color_blob;
pub mod frame_ring;
pub mod hough_rs;
pub mod hsv_mask;
pub mod lighting;
pub mod median;
pub mod morph;
pub mod motion_diff;
pub mod par;
pub mod quality_metrics;
pub mod ring;
pub mod saddle_f32;
pub mod solid_bg;

use std::f64::consts::PI;

const DEFAULT_MIN_MAGNITUDE: f64 = 40.0;
const DEFAULT_MIN_ALIGNMENT: f64 = 0.65;
const DEFAULT_REFINE_STEP: f64 = 0.25;
const DEFAULT_MIN_GRADIENT: f64 = 15.0;

/// Native core ABI version.
///
/// * v5 — fused saddle Hessian + NMS, hybrid `sm_saddle_nms_peaks`, lattice BFS.
/// * v6 — adds `median`, `circle`, `solid_bg`, `color_blob` and `saddle_f32`
///   kernels. Every v5 symbol keeps its signature and behaviour.
/// * v7 — adds the fused, row-parallel `sm_color_hsv_mask_multi` (bit-exact
///   `BGR2HSV` + N-range `inRange` + OR) and monomorphised `n_ranges == 1/2`
///   fast paths inside `sm_color_mask_centroid_multi`. Every v5/v6 symbol keeps
///   its signature and behaviour.
/// * v8 — adds `sm_frame_quality_u8` / `sm_frames_quality_u8_batch`
///   (single-pass centre-crop sharpness / brightness / contrast / over / under,
///   exact to OpenCV/NumPy) and `sm_binary_morph_u8` /
///   `sm_binary_morph_open_close` (bit-exact row-parallel binary erode / dilate
///   / open / close for RECT, CROSS and ELLIPSE kernels). Every v5/v6/v7 symbol
///   keeps its signature and behaviour.
/// * v9 — adds `sm_binary_circle_blobs_u8` (RLE scanline union-find + Moore
///   outer-contour extraction: contourArea / arcLength / minEnclosingCircle /
///   moments / robust circle fit / radial consistency in one call) and
///   `sm_hough_circles_u8` (parallel fused Sobel+Canny + gradient Hough circle
///   detector). Every v5..v8 symbol keeps its signature and behaviour.
/// * v10 — adds `sm_static_scene_diff_stats_u8` (parallel changed-pixel count
///   + sum abs diff for the camera-motion static fast path),
///   `sm_signed_diff_otsu_pair_u8` (fused dual-polarity signed diff + exact
///   OpenCV-compatible Otsu thresholds/masks for compensated motion
///   detection) and `sm_gray_bg_diff_mask_u8` (fast single-channel background
///   diff + EMA snapshot update for MotionDetector's static path). Every
///   v5..v9 symbol keeps its signature and behaviour.
/// * v11 — adds adaptive-lighting kernels in `lighting`: strided lighting
///   profile stats with Laplacian noise estimate (`sm_lighting_stats_bgr_u8`),
///   fused WB LUT + OpenCV-exact HSV range mask (`sm_adaptive_wb_hsv_mask_u8`),
///   tile-adaptive gray denoise/enhance (`sm_denoise_enhance_gray_u8`) and
///   photometric difference mask with optional 3x3 smoothing
///   (`sm_photometric_diff_mask_u8`). Every v5..v10 symbol keeps its signature
///   and behaviour.
#[no_mangle]
pub extern "C" fn sm_core_version() -> u32 {
    11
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

// ===========================================================================
// v4: 融合 Hessian 鞍点响应 + 正响应分位阈值 + O(N) NMS 单调队列
//
// 把 `calib/subgrid_axial.py::detect_saddle_lattice` 阶段 2 里最贵的
// Hessian(55.7%) + NMS(22.1%) 合成一遍单缓冲扫描。零外部 crate、全程 f64，
// 逐项对齐 OpenCV 5.0：
//   · GaussianBlur(CV_64F,(0,0),sigma) 核宽 ((round(sigma*8+1)) | 1)，
//     BORDER_REFLECT_101，权重 exp(-0.5·dx²/sigma²) 归一化（含 OpenCV 的二次归一）；
//   · Sobel(CV_64F, ksize=3) 精确整数权重 Ixx=[1,-2,1]×[1,2,1]、
//     Iyy=[1,2,1]×[1,-2,1]、Ixy=[-1,0,1]×[-1,0,1]；
//   · np.percentile(positive, q) 的线性插值分位；
//   · cv2.dilate 的全窗口最大值 = 先水平后垂直的滑动窗口最大值。
// 边距外 saddle 恒 0；邻居采样用全图 smooth + reflect101，与"全图 Sobel 后清边距"等价。
// ===========================================================================

/// O(N) 单调队列滑动窗口最大值：窗口 `[i-r, i+r]`，越界 clamp 到 `[0, n-1]`。
#[inline(always)]
fn sliding_window_max(src: &[f64], out: &mut [f64], r: usize, dq: &mut [usize]) {
    let n = src.len();
    if n == 0 {
        return;
    }
    // 单调队列 O(N)，输出逐位等价 cv2.dilate。dq 为调用方复用的
    // 2 的幂长环形缓冲：head/tail 单调自增 + &mask 取模，无分配、无 drain、
    // 无取模除法 —— 大画幅大 r 时比 VecDeque / Gil–Werman 分块都快。
    let mask = dq.len() - 1;
    let mut head = 0usize;
    let mut tail = 0usize;
    let upto = r.min(n - 1);
    for j in 0..=upto {
        while tail > head {
            let k = dq[(tail - 1) & mask];
            if src[k] <= src[j] {
                tail -= 1;
            } else {
                break;
            }
        }
        dq[tail & mask] = j;
        tail += 1;
    }
    for i in 0..n {
        let left = i.saturating_sub(r);
        while tail > head && dq[head & mask] < left {
            head += 1;
        }
        out[i] = src[dq[head & mask]];
        let right = i + r + 1;
        if right < n {
            while tail > head {
                let k = dq[(tail - 1) & mask];
                if src[k] <= src[right] {
                    tail -= 1;
                } else {
                    break;
                }
            }
            dq[tail & mask] = right;
            tail += 1;
        }
    }
}

/// 融合鞍点峰值检测。返回写出的峰值个数 `(x, y)`（y 升序、x 升序），
/// 非法参数 `-1`，全无正鞍点响应 `-3`，容量不足 `-2`。
#[no_mangle]
pub unsafe extern "C" fn sm_saddle_hessian_peaks(
    gray: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    sigma: f64,
    margin: i32,
    nms_r: i32,
    pct_q: f64,
    thresh_scale: f64,
    out_x: *mut i32,
    out_y: *mut i32,
    capacity: i32,
) -> i32 {
    if gray.is_null()
        || out_x.is_null()
        || out_y.is_null()
        || w <= 0
        || h <= 0
        || stride < w
        || !sigma.is_finite()
        || sigma <= 0.0
        || margin < 0
        || nms_r < 0
        || !pct_q.is_finite()
        || pct_q < 0.0
        || pct_q > 1.0
        || !thresh_scale.is_finite()
        || capacity < 0
    {
        return -1;
    }

    let w_u = w as usize;
    let h_u = h as usize;
    let n = w_u * h_u;
    let stride_u = stride as usize;

    // ---- 1. 归一化：两遍中心矩（总体标准差，防大数相消） -------------------
    let mut g = Vec::with_capacity(n);
    let mut sum = 0.0f64;
    for y in 0..h_u {
        let row = gray.add(y * stride_u);
        for x in 0..w_u {
            let v = *row.add(x) as f64;
            g.push(v);
            sum += v;
        }
    }
    let mean = sum / n as f64;
    let mut var_sum = 0.0f64;
    for &v in &g {
        let d = v - mean;
        var_sum += d * d;
    }
    let std = (var_sum / n as f64).sqrt();
    let inv_std = 1.0 / (std + 1e-6);
    for v in &mut g {
        *v = (*v - mean) * inv_std;
    }

    // ---- 2. 可分离 1D 高斯（OpenCV 核宽 + reflect101 + 二次归一） ----------
    let ksize = ((((sigma * 8.0 + 1.0).round() as usize) | 1).max(3)).min(n.max(3));
    let half = (ksize / 2) as i32;
    let mut kw = vec![0.0f64; ksize];
    for (i, wgt) in kw.iter_mut().enumerate() {
        // OpenCV getGaussianKernel：`exp(-0.5*(x/sigma)*(x/sigma))`，
        // 必须与 `(x*x)/(sigma*sigma)` 区分开，后者会差 1 ulp。
        let x = i as f64 - half as f64;
        let xs = x / sigma;
        *wgt = (-0.5 * xs * xs).exp();
    }
    let ksum: f64 = kw.iter().sum();
    let inv_ksum = 1.0 / ksum;
    for wgt in &mut kw {
        *wgt *= inv_ksum;
    }
    // OpenCV getGaussianKernel 的第二次归一化（CV_64F 分支）。
    let ksum2: f64 = kw.iter().sum();
    let inv_ksum2 = 1.0 / ksum2;
    for wgt in &mut kw {
        *wgt *= inv_ksum2;
    }

    // 预计算 reflect101 索引表：内层循环只做一次 Vec 查表，省去逐 tap 的
    // 分支函数调用；求和顺序与 `acc += wgt * g[base + sx]` 完全一致（逐位等价）。
    let mut rxmap = vec![0usize; w_u + 2 * half as usize];
    for i in 0..rxmap.len() {
        rxmap[i] = reflect101(i as i32 - half, w) as usize;
    }
    let mut rymap = vec![0usize; h_u + 2 * half as usize];
    for i in 0..rymap.len() {
        rymap[i] = reflect101(i as i32 - half, h) as usize;
    }

    let mut tmp = vec![0.0f64; n];
    for y in 0..h_u {
        let base = y * w_u;
        for x in 0..w_u {
            let mut acc = 0.0f64;
            for (k, &wgt) in kw.iter().enumerate() {
                let sx = rxmap[x + k];
                acc += wgt * g[base + sx];
            }
            tmp[base + x] = acc;
        }
    }
    let mut smooth = vec![0.0f64; n];
    for y in 0..h_u {
        for x in 0..w_u {
            let mut acc = 0.0f64;
            for (k, &wgt) in kw.iter().enumerate() {
                let sy = rymap[y + k] * w_u + x;
                acc += wgt * tmp[sy];
            }
            smooth[y * w_u + x] = acc;
        }
    }

    // ---- 3. 3x3 Sobel 二阶导 + saddle（仅写内部，采样全图） ----------------
    let mut saddle = vec![0.0f64; n];
    for y in margin..(h - margin) {
        for x in margin..(w - margin) {
            let mut p = [0.0f64; 9];
            for jy in -1i32..=1 {
                let sy = reflect101(y + jy, h) as usize;
                for jx in -1i32..=1 {
                    let sx = reflect101(x + jx, w) as usize;
                    p[((jy + 1) * 3 + (jx + 1)) as usize] = smooth[sy * w_u + sx];
                }
            }
            // Ixx = [1,-2,1]ᵀ × [1,2,1]
            let ixx = (p[0] + 2.0 * p[1] + p[2])
                - 2.0 * (p[3] + 2.0 * p[4] + p[5])
                + (p[6] + 2.0 * p[7] + p[8]);
            // Iyy = [1,2,1]ᵀ × [1,-2,1]
            let iyy = (p[0] - 2.0 * p[1] + p[2])
                + 2.0 * (p[3] - 2.0 * p[4] + p[5])
                + (p[6] - 2.0 * p[7] + p[8]);
            // Ixy = [-1,0,1]ᵀ × [-1,0,1] = [[1,0,-1],[0,0,0],[-1,0,1]]
            let ixy = p[0] - p[2] - p[6] + p[8];
            saddle[(y as usize) * w_u + x as usize] = ixy * ixy - ixx * iyy;
        }
    }

    // ---- 4–6. 分位阈值 + O(N) NMS + 峰收集 -------------------------------
    // 与 v5 的 sm_saddle_nms_peaks 走**同一份**实现，杜绝复制粘贴导致的数值漂移。
    saddle_nms_peaks_impl(
        saddle.as_ptr(), w, h, margin, nms_r, pct_q, thresh_scale,
        out_x, out_y, capacity,
    )
}

/// O(N) 正响应分位阈值 + 可分离单调队列滑窗最大值 NMS + 峰收集。
///
/// `saddle` 是 `w*h` 行主序 f64（只读，绝不修改）。水平/垂直滑窗都**只比较内圈**
/// `[margin..w-margin)` / `[margin..h-margin)`：外圈视作不参与比较，等效于
/// OpenCV 路径"先把 margin 边清零再 cv2.dilate"，且无需整图拷贝修改输入缓冲。
/// 返回写出的峰数；非法参数 `-1`，无正响应 `-3`，容量不足 `-2`。
unsafe fn saddle_nms_peaks_impl(
    saddle: *const f64,
    w: i32,
    h: i32,
    margin: i32,
    nms_r: i32,
    pct_q: f64,
    thresh_scale: f64,
    out_x: *mut i32,
    out_y: *mut i32,
    capacity: i32,
) -> i32 {
    if saddle.is_null()
        || out_x.is_null()
        || out_y.is_null()
        || w <= 0
        || h <= 0
        || margin < 0
        || nms_r < 0
        || !pct_q.is_finite()
        || pct_q < 0.0
        || pct_q > 1.0
        || !thresh_scale.is_finite()
        || capacity < 0
    {
        return -1;
    }

    let w_u = w as usize;
    let h_u = h as usize;
    let n = w_u * h_u;
    let saddle = std::slice::from_raw_parts(saddle, n);
    let x0 = (margin as usize).min(w_u);
    let x1 = w_u.saturating_sub(margin as usize).max(x0);
    let y0 = (margin as usize).min(h_u);
    let y1 = h_u.saturating_sub(margin as usize).max(y0);
    if x1 <= x0 || y1 <= y0 {
        return -3;
    }

    // ---- 分位阈值：只统计内圈正响应（与"清边界后 saddle[saddle>0]"一致） ----
    let mut pos: Vec<f64> = Vec::new();
    for y in y0..y1 {
        let base = y * w_u;
        for x in x0..x1 {
            let v = saddle[base + x];
            if v > 0.0 {
                pos.push(v);
            }
        }
    }
    if pos.is_empty() {
        return -3;
    }
    let rank = (pos.len() - 1) as f64 * pct_q;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    pos.select_nth_unstable_by(lo, |a, b| a.total_cmp(b));
    let v_lo = pos[lo];
    let v_hi = if hi == lo {
        v_lo
    } else {
        pos.select_nth_unstable_by(hi, |a, b| a.total_cmp(b));
        pos[hi]
    };
    let p_val = v_lo + (rank - lo as f64) * (v_hi - v_lo);
    let thresh = p_val * thresh_scale;

    // ---- 可分离滑动窗口最大值（行 → 列），等价于 cv2.dilate ----------------
    // 只在内圈比较：边界外的噪声（OpenCV 调用方可能还没清零）不会抑制内部峰。
    let r = nms_r as usize;
    let mut dq = vec![0usize; (2 * r + 2).next_power_of_two()];
    let mut row_max = vec![0.0f64; n];
    for y in 0..h_u {
        let base = y * w_u;
        sliding_window_max(&saddle[base + x0..base + x1],
                           &mut row_max[base + x0..base + x1], r, &mut dq);
    }
    let mut col = vec![0.0f64; h_u];
    let mut col_out = vec![0.0f64; h_u];
    // 列扫描时直接判定局部极大并收集，末尾按 (y,x) 排序还原 np.where 顺序
    // （阈值/比较数值完全不变）。
    let mut peaks: Vec<(i32, i32)> = Vec::new();
    for x in x0..x1 {
        for y in y0..y1 {
            col[y] = row_max[y * w_u + x];
        }
        sliding_window_max(&col[y0..y1], &mut col_out[y0..y1], r, &mut dq);
        for y in y0..y1 {
            let idx = y * w_u + x;
            if saddle[idx] == col_out[y] && saddle[idx] > thresh {
                peaks.push((x as i32, y as i32));
            }
        }
    }
    peaks.sort_unstable_by_key(|p| (p.1, p.0));
    if peaks.len() > capacity as usize {
        return -2;
    }
    for (k, &(x, y)) in peaks.iter().enumerate() {
        *out_x.add(k) = x;
        *out_y.add(k) = y;
    }
    peaks.len() as i32
}

/// v5 混合分流：对已算好的 `w*h` 鞍点响应做 O(N) 分位阈值 + NMS + 峰收集。
/// 用于大画幅由 OpenCV SIMD 算 Hessian、Rust 只做 O(N) 后处理的零回退路径。
/// 参数语义与返回码与 `saddle_nms_peaks_impl` 完全相同。
#[no_mangle]
pub unsafe extern "C" fn sm_saddle_nms_peaks(
    saddle: *const f64,
    w: i32,
    h: i32,
    margin: i32,
    nms_r: i32,
    pct_q: f64,
    thresh_scale: f64,
    out_x: *mut i32,
    out_y: *mut i32,
    capacity: i32,
) -> i32 {
    saddle_nms_peaks_impl(
        saddle, w, h, margin, nms_r, pct_q, thresh_scale,
        out_x, out_y, capacity,
    )
}

// ===========================================================================
// v3: 鞍点格网 BFS 原生加速
//
// 与 `calib/subgrid_axial.py::detect_saddle_lattice` 阶段 5 的 Python 循环
// **逐位等价**：同一个种子、同样 4 邻域顺序、同样的"反向邻居实际位移当步长"、
// 同样的 `dist < tol` 与首次访问约束，输出顺序就是 Python `grid` 的插入顺序。
// 唯一区别是最近邻查询不再每次跨 Python→Cython/SciPy，而是走预分配的空间哈希；
// 整段零临时堆分配（除首次建表）。
// ===========================================================================

#[inline(always)]
fn sm_hash_cell(i: i32, j: i32) -> usize {
    let mut h = ((i as u32) as u64) ^ (((j as u32) as u64).rotate_left(16));
    h ^= 0x9E37_79B9_7F4A_7C15u64;
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9u64);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EBu64);
    h ^= h >> 31;
    h as usize
}

/// 预分配开放寻址的 `(i, j) -> 点序号` 表；空槽用 `i32::MAX` 标记。
struct IjHash {
    mask: usize,
    keys_i: Vec<i32>,
    keys_j: Vec<i32>,
    vals: Vec<u32>,
}

impl IjHash {
    fn new(expected: usize) -> Self {
        let need = expected.saturating_mul(4).max(16);
        let mut cap = 16usize;
        while cap < need {
            cap <<= 1;
        }
        Self {
            mask: cap - 1,
            keys_i: vec![i32::MAX; cap],
            keys_j: vec![i32::MAX; cap],
            vals: vec![0u32; cap],
        }
    }

    #[inline(always)]
    fn get(&self, i: i32, j: i32) -> Option<u32> {
        let mut p = sm_hash_cell(i, j) & self.mask;
        loop {
            if self.keys_i[p] == i32::MAX {
                return None;
            }
            if self.keys_i[p] == i && self.keys_j[p] == j {
                return Some(self.vals[p]);
            }
            p = (p + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn insert(&mut self, i: i32, j: i32, v: u32) {
        let mut p = sm_hash_cell(i, j) & self.mask;
        loop {
            if self.keys_i[p] == i32::MAX {
                self.keys_i[p] = i;
                self.keys_j[p] = j;
                self.vals[p] = v;
                return;
            }
            if self.keys_i[p] == i && self.keys_j[p] == j {
                self.vals[p] = v;
                return;
            }
            p = (p + 1) & self.mask;
        }
    }
}

/// 预分配 CSR 空间哈希：把 N 个点装进边长 `cell` 的网格，查询时在 3x3 邻格内
/// 找最近点。`tol <= 0.25 * est_p < cell`，所以最近点若在容差内必落在这 9 格里。
struct SpatialGrid {
    ox: f64,
    oy: f64,
    cell: f64,
    nx: usize,
    ny: usize,
    start: Vec<usize>,
    items: Vec<u32>,
}

impl SpatialGrid {
    fn new(xs: &[f64], ys: &[f64], cell: f64) -> Self {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            if x < min_x { min_x = x; }
            if x > max_x { max_x = x; }
            if y < min_y { min_y = y; }
            if y > max_y { max_y = y; }
        }
        let nx = (((max_x - min_x) / cell).floor() as usize).saturating_add(1).max(1);
        let ny = (((max_y - min_y) / cell).floor() as usize).saturating_add(1).max(1);
        let ncell = nx.saturating_mul(ny);
        let mut counts = vec![0usize; ncell];
        let mut cell_of = vec![0usize; xs.len()];
        for (i, (&x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
            let gx = (((x - min_x) / cell).floor() as usize).min(nx - 1);
            let gy = (((y - min_y) / cell).floor() as usize).min(ny - 1);
            let c = gy * nx + gx;
            cell_of[i] = c;
            counts[c] += 1;
        }
        let mut start = Vec::with_capacity(ncell + 1);
        start.push(0usize);
        for &c in &counts {
            let next = start[start.len() - 1] + c;
            start.push(next);
        }
        let mut cursor = start.clone();
        let mut items = vec![0u32; xs.len()];
        for (i, &c) in cell_of.iter().enumerate() {
            items[cursor[c]] = i as u32;
            cursor[c] += 1;
        }
        Self { ox: min_x, oy: min_y, cell, nx, ny, start, items }
    }

    #[inline(always)]
    fn nearest(&self, qx: f64, qy: f64, xs: &[f64], ys: &[f64], tol2: f64) -> Option<u32> {
        let cx = ((qx - self.ox) / self.cell).floor() as i32;
        let cy = ((qy - self.oy) / self.cell).floor() as i32;
        let mut best_d2 = tol2;
        let mut best: Option<u32> = None;
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let gx = cx + dx;
                let gy = cy + dy;
                if gx < 0 || gy < 0 || gx >= self.nx as i32 || gy >= self.ny as i32 {
                    continue;
                }
                let c = (gy as usize) * self.nx + (gx as usize);
                for &k in &self.items[self.start[c]..self.start[c + 1]] {
                    let idx = k as usize;
                    let ddx = xs[idx] - qx;
                    let ddy = ys[idx] - qy;
                    let d2 = ddx * ddx + ddy * ddy;
                    // 严格 `<` 保留先出现者（CSR 按点序号升序），与 cKDTree 的
                    // 等距取小序号行为一致；正常亚像素点不存在精确等距。
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best = Some(k);
                    }
                }
            }
        }
        best
    }
}

/// 零外部依赖的格网 BFS 生长。输入是已亚像素精修的点集 `(pts_x, pts_y)`、
/// 种子序号与两个基向量；输出 BFS 插入顺序的 `(out_i, out_j, out_pt_idx)`。
/// 返回写出的格点数；参数非法返回 `-1`，输出容量不足返回 `-2`。
#[no_mangle]
pub unsafe extern "C" fn sm_lattice_bfs_grow(
    n: i32,
    pts_x: *const f64,
    pts_y: *const f64,
    seed_idx: i32,
    vx_x: f64,
    vx_y: f64,
    vy_x: f64,
    vy_y: f64,
    est_p: f64,
    tol: f64,
    out_i: *mut i32,
    out_j: *mut i32,
    out_pt_idx: *mut i32,
    capacity: i32,
) -> i32 {
    if n <= 0
        || seed_idx < 0
        || seed_idx >= n
        || capacity < n
        || pts_x.is_null()
        || pts_y.is_null()
        || out_i.is_null()
        || out_j.is_null()
        || out_pt_idx.is_null()
        || !est_p.is_finite()
        || est_p <= 0.0
        || !tol.is_finite()
        || tol <= 0.0
        || !vx_x.is_finite()
        || !vx_y.is_finite()
        || !vy_x.is_finite()
        || !vy_y.is_finite()
    {
        return -1;
    }

    let count = n as usize;
    let xs = std::slice::from_raw_parts(pts_x, count);
    let ys = std::slice::from_raw_parts(pts_y, count);
    if xs.iter().chain(ys.iter()).any(|v| !v.is_finite()) {
        return -1;
    }

    let seed = seed_idx as usize;
    let mut grid = IjHash::new(count);
    let spatial = SpatialGrid::new(xs, ys, est_p);
    let tol2 = tol * tol;
    let mut visited = vec![false; count];
    let mut queue = std::collections::VecDeque::with_capacity(count);
    let seed_u = seed as u32;
    grid.insert(0, 0, seed_u);
    visited[seed] = true;
    queue.push_back((0i32, 0i32));

    let mut written = 0usize;
    *out_i = 0;
    *out_j = 0;
    *out_pt_idx = seed_idx;
    written += 1;

    let dirs = [
        (1i32, 0i32, vx_x, vx_y),
        (-1i32, 0i32, -vx_x, -vx_y),
        (0i32, 1i32, vy_x, vy_y),
        (0i32, -1i32, -vy_x, -vy_y),
    ];

    while let Some((ci, cj)) = queue.pop_front() {
        // 队列里每个格点必然已经在 grid 中（入队与插入同步）。
        let pidx = grid.get(ci, cj).unwrap_or(seed_u) as usize;
        let px = xs[pidx];
        let py = ys[pidx];
        for (di, dj, bvx, bvy) in dirs {
            let ni = ci + di;
            let nj = cj + dj;
            if grid.get(ni, nj).is_some() {
                continue;
            }
            let (step_x, step_y) = if let Some(back) = grid.get(ci - di, cj - dj) {
                let b = back as usize;
                (px - xs[b], py - ys[b])
            } else {
                (bvx, bvy)
            };
            if let Some(k) = spatial.nearest(px + step_x, py + step_y, xs, ys, tol2) {
                let ki = k as usize;
                if !visited[ki] {
                    grid.insert(ni, nj, k);
                    visited[ki] = true;
                    queue.push_back((ni, nj));
                    *out_i.add(written) = ni;
                    *out_j.add(written) = nj;
                    *out_pt_idx.add(written) = k as i32;
                    written += 1;
                }
            }
        }
    }
    written as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 调用 C-ABI，返回 BFS 写出序列 `[(i, j, pt_idx)]` 与返回码。
    fn grow(
        xs: &[f64], ys: &[f64], seed: i32,
        vx: (f64, f64), vy: (f64, f64), est_p: f64, tol: f64,
    ) -> (Vec<(i32, i32, i32)>, i32) {
        let n = xs.len() as i32;
        let mut oi = vec![-99i32; xs.len()];
        let mut oj = vec![-99i32; xs.len()];
        let mut op = vec![-99i32; xs.len()];
        let rc = unsafe {
            sm_lattice_bfs_grow(
                n, xs.as_ptr(), ys.as_ptr(), seed,
                vx.0, vx.1, vy.0, vy.1, est_p, tol,
                oi.as_mut_ptr(), oj.as_mut_ptr(), op.as_mut_ptr(), n,
            )
        };
        let out = (0..rc.max(0) as usize)
            .map(|k| (oi[k], oj[k], op[k]))
            .collect();
        (out, rc)
    }

    #[test]
    fn bfs_3x3_lattice_matches_python_order() {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for j in 0..3 {
            for i in 0..3 {
                xs.push(10.0 * i as f64);
                ys.push(10.0 * j as f64);
            }
        }
        // 种子 = 中心 (20,20) = 序号 4；期望第 0 项是 (0,0,4)，共 9 点。
        let (out, rc) = grow(&xs, &ys, 4, (10.0, 0.0), (0.0, 10.0), 10.0, 2.5);
        assert_eq!(rc, 9);
        assert_eq!(out[0], (0, 0, 4));
        let mut got = std::collections::HashMap::new();
        for &(i, j, p) in &out {
            got.insert((i, j), p);
        }
        for j in -1..=1 {
            for i in -1..=1 {
                let expected = ((j + 1) * 3 + (i + 1)) as i32;
                assert_eq!(got.get(&(i, j)), Some(&expected), "cell ({i},{j})");
            }
        }
    }

    #[test]
    fn bfs_tilted_lattice_with_reverse_step() {
        // 倾斜格网：vx=(10,3), vy=(2,10)，并加微小抖动（远小于 tol）。
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for j in 0..5 {
            for i in 0..5 {
                let jitter = ((i * 7 + j * 13) % 5) as f64 * 0.02;
                xs.push(10.0 * i as f64 + 2.0 * j as f64 + jitter);
                ys.push(3.0 * i as f64 + 10.0 * j as f64 - jitter);
            }
        }
        let (out, rc) = grow(&xs, &ys, 12, (10.0, 3.0), (2.0, 10.0), 10.4, 2.5);
        assert_eq!(rc, 25, "倾斜格网应全长满");
        let uniq: std::collections::HashSet<i32> = out.iter().map(|t| t.2).collect();
        assert_eq!(uniq.len(), 25, "每个点只访问一次");
    }

    #[test]
    fn bfs_single_seed_and_gap() {
        let (out, rc) = grow(&[5.0], &[7.0], 0, (10.0, 0.0), (0.0, 10.0), 10.0, 2.5);
        assert_eq!(rc, 1);
        assert_eq!(out, vec![(0, 0, 0)]);

        // 两列完整格网 + 一个孤立的第三列点：BFS 4 邻域无法跨过缺失的
        // (20,10) 够到 (30,10)，与 Python 的 `while queue` 行为一致。
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for j in 0..3 {
            for i in 0..2 {
                xs.push(10.0 * i as f64);
                ys.push(10.0 * j as f64);
            }
        }
        xs.push(30.0);
        ys.push(10.0);
        // 序号 3 = (10,10)，是整个连通块的中心。
        let (_out, rc) = grow(&xs, &ys, 3, (10.0, 0.0), (0.0, 10.0), 10.0, 1.0);
        assert_eq!(rc, 6, "孤立点应被缺口挡住，实际 {rc}");
    }

    #[test]
    fn bfs_rejects_invalid_arguments() {
        let xs = [0.0, 10.0, 20.0];
        let ys = [0.0, 0.0, 0.0];
        let mut oi = [0i32; 3];
        let mut oj = [0i32; 3];
        let mut op = [0i32; 3];
        let bad = unsafe {
            sm_lattice_bfs_grow(0, xs.as_ptr(), ys.as_ptr(), 0,
                                10.0, 0.0, 0.0, 10.0, 10.0, 2.5,
                                oi.as_mut_ptr(), oj.as_mut_ptr(), op.as_mut_ptr(), 3)
        };
        assert_eq!(bad, -1);
        let bad_cap = unsafe {
            sm_lattice_bfs_grow(3, xs.as_ptr(), ys.as_ptr(), 0,
                                10.0, 0.0, 0.0, 10.0, 10.0, 2.5,
                                oi.as_mut_ptr(), oj.as_mut_ptr(), op.as_mut_ptr(), 2)
        };
        assert_eq!(bad_cap, -1);
        let bad_seed = unsafe {
            sm_lattice_bfs_grow(3, xs.as_ptr(), ys.as_ptr(), 9,
                                10.0, 0.0, 0.0, 10.0, 10.0, 2.5,
                                oi.as_mut_ptr(), oj.as_mut_ptr(), op.as_mut_ptr(), 3)
        };
        assert_eq!(bad_seed, -1);
    }

    #[test]
    fn version_is_eleven() {
        assert_eq!(sm_core_version(), 11);
    }

    /// 合成鞍点阵：内圈两个峰，边界铺满更大的噪声（模拟调用方未清边的缓冲区）。
    /// 断言边界噪声既不参与分位阈值、也不参与 NMS 比较，两个内圈峰都被检出。
    fn nms_with_border_noise(capacity: usize) -> (Vec<(i32, i32)>, i32) {
        let w = 32usize;
        let h = 32usize;
        let mut saddle = vec![0.0f64; w * h];
        for x in 0..w {
            saddle[x] = 1000.0;
            saddle[(h - 1) * w + x] = 1000.0;
        }
        for y in 0..h {
            saddle[y * w] = 1000.0;
            saddle[y * w + w - 1] = 1000.0;
        }
        saddle[10 * w + 10] = 100.0;
        saddle[20 * w + 20] = 100.0;
        let mut ox = vec![0i32; capacity];
        let mut oy = vec![0i32; capacity];
        let rc = unsafe {
            sm_saddle_nms_peaks(
                saddle.as_ptr(), w as i32, h as i32, 4, 2, 0.85, 0.25,
                ox.as_mut_ptr(), oy.as_mut_ptr(), capacity as i32,
            )
        };
        let peaks = (0..rc.max(0) as usize).map(|k| (ox[k], oy[k])).collect();
        (peaks, rc)
    }

    #[test]
    fn nms_peaks_ignore_border_noise() {
        let (peaks, rc) = nms_with_border_noise(64);
        assert_eq!(rc, 2, "边界噪声不得抑制内圈峰，实际 rc={rc}, peaks={peaks:?}");
        assert_eq!(peaks, vec![(10, 10), (20, 20)], "y 升序 / x 升序");
    }

    #[test]
    fn nms_peaks_return_codes() {
        // 全无正响应 -> -3
        let flat = vec![0.0f64; 32 * 32];
        let mut ox = vec![0i32; 64];
        let mut oy = vec![0i32; 64];
        let rc_empty = unsafe {
            sm_saddle_nms_peaks(
                flat.as_ptr(), 32, 32, 4, 2, 0.85, 0.25,
                ox.as_mut_ptr(), oy.as_mut_ptr(), 64,
            )
        };
        assert_eq!(rc_empty, -3);
        // 非法参数（空指针）-> -1
        let rc_bad = unsafe {
            sm_saddle_nms_peaks(
                std::ptr::null(), 32, 32, 4, 2, 0.85, 0.25,
                ox.as_mut_ptr(), oy.as_mut_ptr(), 64,
            )
        };
        assert_eq!(rc_bad, -1);
        let rc_bad_q = unsafe {
            sm_saddle_nms_peaks(
                flat.as_ptr(), 32, 32, 4, 2, 1.5, 0.25,
                ox.as_mut_ptr(), oy.as_mut_ptr(), 64,
            )
        };
        assert_eq!(rc_bad_q, -1);
        // 容量不足 -> -2
        let (_peaks, rc_cap) = nms_with_border_noise(1);
        assert_eq!(rc_cap, -2);
    }

    #[test]
    fn nms_export_delegates_to_shared_impl_bitwise() {
        // sm_saddle_nms_peaks（导出）与融合路径调用的 saddle_nms_peaks_impl
        // 必须是同一份实现：同输入 → 返回码与每个峰坐标逐位一致。
        let w = 48usize;
        let h = 48usize;
        let mut saddle = vec![0.0f64; w * h];
        for y in 0..h {
            for x in 0..w {
                saddle[y * w + x] = if x < 4 || y < 4 || x >= w - 4 || y >= h - 4 {
                    900.0
                } else if x % 12 == 0 && y % 12 == 0 {
                    100.0
                } else {
                    0.0
                };
            }
        }
        let mut ox1 = vec![0i32; w * h];
        let mut oy1 = vec![0i32; w * h];
        let rc1 = unsafe {
            sm_saddle_nms_peaks(
                saddle.as_ptr(), w as i32, h as i32, 4, 2, 0.85, 0.25,
                ox1.as_mut_ptr(), oy1.as_mut_ptr(), (w * h) as i32,
            )
        };
        let mut ox2 = vec![0i32; w * h];
        let mut oy2 = vec![0i32; w * h];
        let rc2 = unsafe {
            saddle_nms_peaks_impl(
                saddle.as_ptr(), w as i32, h as i32, 4, 2, 0.85, 0.25,
                ox2.as_mut_ptr(), oy2.as_mut_ptr(), (w * h) as i32,
            )
        };
        assert_eq!(rc1, rc2);
        assert_eq!(ox1[..rc1.max(0) as usize], ox2[..rc2.max(0) as usize]);
        assert_eq!(oy1[..rc1.max(0) as usize], oy2[..rc2.max(0) as usize]);
        assert!(rc1 >= 9, "内圈 12px 网格应检出 >= 9 个峰，实际 {rc1}");
    }

    /// 生成 `sq×sq` 方格、铺满整幅的棋盘（无留白）。
    fn checkerboard(w: usize, h: usize, sq: usize) -> Vec<u8> {
        let mut img = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                img[y * w + x] = if ((x / sq) + (y / sq)) % 2 == 0 { 255 } else { 0 };
            }
        }
        img
    }

    #[test]
    fn saddle_peaks_detect_checkerboard_corners() {
        let w = 160usize;
        let h = 160usize;
        let sq = 20i32;
        let img = checkerboard(w, h, sq as usize);
        // 8×8 方格 -> 7×7 = 49 个内角点，位于 (20,20)…(140,140)。
        let mut ox = vec![0i32; w * h];
        let mut oy = vec![0i32; w * h];
        let rc = unsafe {
            sm_saddle_hessian_peaks(
                img.as_ptr(), w as i32, h as i32, w as i32,
                2.4, 11, 8, 0.85, 0.25,
                ox.as_mut_ptr(), oy.as_mut_ptr(), (w * h) as i32,
            )
        };
        assert!(rc >= 49, "棋盘角点检出不足：rc={rc}");
        // 输出必须是 y 升序、x 升序（与 np.where(mask) 顺序一致）。
        for k in 1..rc as usize {
            let prev = (oy[k - 1], ox[k - 1]);
            let cur = (oy[k], ox[k]);
            assert!(prev < cur, "输出顺序错：{prev:?} 之后出现 {cur:?}");
        }
        // 每个峰必须落在离某个理论交叉点 ≤ 1.5 px 处。
        for k in 0..rc as usize {
            let gx = ((ox[k] as f64 / sq as f64).round() as i32).clamp(1, 7) * sq;
            let gy = ((oy[k] as f64 / sq as f64).round() as i32).clamp(1, 7) * sq;
            assert!(
                (ox[k] - gx).abs() <= 1 && (oy[k] - gy).abs() <= 1,
                "峰 ({}, {}) 偏离理论角点 ({gx}, {gy})", ox[k], oy[k]
            );
        }
    }

    #[test]
    fn saddle_peaks_flat_returns_minus_three() {
        let w = 64usize;
        let h = 64usize;
        let flat = vec![128u8; w * h];
        let mut ox = vec![0i32; w * h];
        let mut oy = vec![0i32; w * h];
        let rc = unsafe {
            sm_saddle_hessian_peaks(
                flat.as_ptr(), w as i32, h as i32, w as i32,
                2.0, 8, 3, 0.85, 0.25,
                ox.as_mut_ptr(), oy.as_mut_ptr(), (w * h) as i32,
            )
        };
        assert_eq!(rc, -3);
    }

    #[test]
    fn saddle_peaks_rejects_invalid_arguments() {
        let w = 64usize;
        let h = 64usize;
        let flat = vec![128u8; w * h];
        let mut ox = vec![0i32; w * h];
        let mut oy = vec![0i32; w * h];
        // 空指针
        let bad_ptr = unsafe {
            sm_saddle_hessian_peaks(
                std::ptr::null(), w as i32, h as i32, w as i32,
                2.0, 8, 3, 0.85, 0.25,
                ox.as_mut_ptr(), oy.as_mut_ptr(), (w * h) as i32,
            )
        };
        assert_eq!(bad_ptr, -1);
        // sigma 非正
        let bad_sigma = unsafe {
            sm_saddle_hessian_peaks(
                flat.as_ptr(), w as i32, h as i32, w as i32,
                0.0, 8, 3, 0.85, 0.25,
                ox.as_mut_ptr(), oy.as_mut_ptr(), (w * h) as i32,
            )
        };
        assert_eq!(bad_sigma, -1);
        // 分位超范围
        let bad_q = unsafe {
            sm_saddle_hessian_peaks(
                flat.as_ptr(), w as i32, h as i32, w as i32,
                2.0, 8, 3, 1.5, 0.25,
                ox.as_mut_ptr(), oy.as_mut_ptr(), (w * h) as i32,
            )
        };
        assert_eq!(bad_q, -1);
        // 容量不足：棋盘 49 个角点，只给 1 个容量
        let img = checkerboard(160, 160, 20);
        let mut sx = vec![0i32; 1];
        let mut sy = vec![0i32; 1];
        let bad_cap = unsafe {
            sm_saddle_hessian_peaks(
                img.as_ptr(), 160, 160, 160, 2.4, 11, 8, 0.85, 0.25,
                sx.as_mut_ptr(), sy.as_mut_ptr(), 1,
            )
        };
        assert_eq!(bad_cap, -2);
    }
}
