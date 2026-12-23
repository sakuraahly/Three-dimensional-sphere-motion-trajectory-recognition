//! v6: fused `f32` Hessian saddle-peak detector for large calibration frames.
//!
//! `calib/subgrid_axial.detect_saddle_lattice` spends **66 %** of its time in the
//! Hessian block at 1280x720 (measured 2026-12-14: 37.9 ms of 57.0 ms) because
//! the Python path normalises to `float64`, calls `cv2.GaussianBlur(CV_64F)` with
//! a ~43-tap kernel and then three `CV_64F` Sobel passes. The v4 fused kernel is
//! also `f64`, so it loses to OpenCV's AVX2 and is only used for small frames.
//!
//! This kernel keeps every buffer in `f32` (half the memory traffic, so the two
//! separable passes and the three Sobels vectorise) while reproducing the exact
//! same kernel geometry: OpenCV's automatic Gaussian width
//! `ksize = round(sigma*8 + 1) | 1`, `BORDER_REFLECT_101`, the double
//! normalisation, integer-weight Sobels, the `positive` percentile threshold and
//! the O(N) sliding-window-max NMS that only compares the margin-free interior.
//!
//! Precision: `f32` carries ~7 significant digits, so the saddle response is
//! reproduced to ~1e-7 relative. Peak *positions* are integer and, on a real
//! checkerboard, the response is separated by orders of magnitude between a
//! corner and its neighbourhood, so the candidate set is unchanged — verified by
//! `tests/selftest_highspeed.py` (bit-exact candidate match vs the `f64` path on
//! the calibration render) and by `selftest_mono_calib.py`.

use crate::par::{parallel_rows, thread_budget, SendPtr};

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

/// O(N) monotonic-queue sliding-window maximum on `f32`, window `[i-r, i+r]`
/// clamped to `[0, n-1]`. Bit-equivalent to `cv2.dilate` on the same sequence.
#[inline(always)]
fn sliding_window_max_f32(src: &[f32], out: &mut [f32], r: usize, dq: &mut [usize]) {
    let n = src.len();
    if n == 0 {
        return;
    }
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

/// Shared `f32` NMS tail: percentile threshold + separable sliding-window max +
/// peak collection in `np.where` order (y ascending, x ascending).
///
/// Return codes match `sm_saddle_nms_peaks`: peak count, `-1` invalid arguments,
/// `-3` no positive response, `-2` capacity too small.
unsafe fn saddle_nms_peaks_f32_impl(
    threads: usize,
    saddle: &[f32],
    w: i32,
    h: i32,
    margin: i32,
    nms_r: i32,
    pct_q: f32,
    thresh_scale: f32,
    out_x: *mut i32,
    out_y: *mut i32,
    capacity: i32,
) -> i32 {
    if out_x.is_null() || out_y.is_null() || w <= 0 || h <= 0 || margin < 0 || nms_r < 0 {
        return -1;
    }
    if !pct_q.is_finite() || !(0.0..=1.0).contains(&pct_q) || !thresh_scale.is_finite() {
        return -1;
    }
    if capacity < 0 {
        return -1;
    }

    let w_u = w as usize;
    let h_u = h as usize;
    if saddle.len() < w_u * h_u {
        return -1;
    }
    let x0 = (margin as usize).min(w_u);
    let x1 = w_u.saturating_sub(margin as usize).max(x0);
    let y0 = (margin as usize).min(h_u);
    let y1 = h_u.saturating_sub(margin as usize).max(y0);
    if x1 <= x0 || y1 <= y0 {
        return -3;
    }

    let mut pos: Vec<f32> = Vec::new();
    if threads <= 1 {
        for y in y0..y1 {
            let base = y * w_u;
            for x in x0..x1 {
                let v = saddle[base + x];
                if v > 0.0 {
                    pos.push(v);
                }
            }
        }
    } else {
        let chunks: Vec<Vec<f32>> = {
            let sp = SendPtr(saddle.as_ptr());
            let mut parts: Vec<(usize, usize)> = Vec::new();
            let chunk = (y1 - y0).div_ceil(threads);
            let mut yy = y0;
            while yy < y1 {
                let yb = (yy + chunk).min(y1);
                parts.push((yy, yb));
                yy = yb;
            }
            let mut out: Vec<Vec<f32>> = Vec::with_capacity(parts.len());
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(parts.len());
                for &(a, b) in &parts {
                    handles.push(scope.spawn(move || unsafe {
                        let mut local: Vec<f32> = Vec::with_capacity((b - a) * (x1 - x0) / 2);
                        let s = std::slice::from_raw_parts(sp.get(), w_u * h_u);
                        for y in a..b {
                            let base = y * w_u;
                            for x in x0..x1 {
                                let v = *s.get_unchecked(base + x);
                                if v > 0.0 {
                                    local.push(v);
                                }
                            }
                        }
                        local
                    }));
                }
                for h in handles {
                    out.push(h.join().expect("saddle percentile worker panicked"));
                }
            });
            out
        };
        for mut part in chunks {
            pos.append(&mut part);
        }
    }
    if pos.is_empty() {
        return -3;
    }
    let rank = (pos.len() - 1) as f32 * pct_q;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let lo = lo.min(pos.len() - 1);
    let hi = hi.min(pos.len() - 1);
    pos.select_nth_unstable_by(lo, |a, b| a.total_cmp(b));
    let v_lo = pos[lo];
    let v_hi = if hi == lo {
        v_lo
    } else {
        pos.select_nth_unstable_by(hi, |a, b| a.total_cmp(b));
        pos[hi]
    };
    let p_val = v_lo + (rank - lo as f32) * (v_hi - v_lo);
    let thresh = p_val * thresh_scale;

    let r = nms_r as usize;
    let mut row_max = vec![0.0f32; w_u * h_u];
    {
        let sp = SendPtr(saddle.as_ptr());
        let rp = SendPtr(row_max.as_mut_ptr());
        parallel_rows(threads, h_u, |ya, yb| unsafe {
            let s = std::slice::from_raw_parts(sp.get(), w_u * h_u);
            let o = rp.get() as *mut f32;
            let mut dq = vec![0usize; (2 * r + 2).next_power_of_two()];
            for y in ya..yb {
                let base = y * w_u;
                let src = &s[base + x0..base + x1];
                let dst = std::slice::from_raw_parts_mut(o.add(base + x0), x1 - x0);
                sliding_window_max_f32(src, dst, r, &mut dq);
            }
        });
    }
    let mut col = vec![0.0f32; h_u];
    let mut col_out = vec![0.0f32; h_u];
    let mut dq = vec![0usize; (2 * r + 2).next_power_of_two()];
    let mut peaks: Vec<(i32, i32)> = Vec::new();
    for x in x0..x1 {
        for y in y0..y1 {
            col[y] = row_max[y * w_u + x];
        }
        sliding_window_max_f32(&col[y0..y1], &mut col_out[y0..y1], r, &mut dq);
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

/// Fused `f32` Hessian saddle peaks: normalise, Gaussian, Sobel, threshold, NMS.
///
/// Argument semantics and return codes are identical to
/// `sm_saddle_hessian_peaks` (`-1` invalid, `-2` capacity, `-3` no positive
/// response), so callers can swap the two transparently.
#[no_mangle]
pub unsafe extern "C" fn sm_saddle_hessian_peaks_f32(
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
    if gray.is_null() || out_x.is_null() || out_y.is_null() {
        return -1;
    }
    if w <= 0 || h <= 0 || stride < w || margin < 0 || nms_r < 0 || capacity < 0 {
        return -1;
    }
    if !sigma.is_finite() || sigma <= 0.0 {
        return -1;
    }
    if !pct_q.is_finite() || !(0.0..=1.0).contains(&pct_q) || !thresh_scale.is_finite() {
        return -1;
    }

    let w_u = w as usize;
    let h_u = h as usize;
    let n = w_u * h_u;
    let stride_u = stride as usize;
    let threads = thread_budget(n);

    // ---- 1. normalise: exact integer sum for the mean, f64 for sigma --------
    let mut isum: u64 = 0;
    for y in 0..h_u {
        let row = gray.add(y * stride_u);
        for x in 0..w_u {
            isum += *row.add(x) as u64;
        }
    }
    let mean = isum as f64 / n as f64;
    let mut var_sum = 0.0f64;
    for y in 0..h_u {
        let row = gray.add(y * stride_u);
        for x in 0..w_u {
            let d = *row.add(x) as f64 - mean;
            var_sum += d * d;
        }
    }
    let std = (var_sum / n as f64).sqrt();
    let inv_std = 1.0 / (std + 1e-6);

    let mut g: Vec<f32> = Vec::with_capacity(n);
    for y in 0..h_u {
        let row = gray.add(y * stride_u);
        for x in 0..w_u {
            g.push(((*row.add(x) as f64 - mean) * inv_std) as f32);
        }
    }

    // ---- 2. separable 1D Gaussian, OpenCV kernel width / double normalise ---
    let ksize = ((((sigma * 8.0 + 1.0).round() as usize) | 1).max(3)).min(n.max(3));
    let half = (ksize / 2) as i32;
    let mut kw = vec![0.0f32; ksize];
    let mut ksum = 0.0f64;
    for (i, wgt) in kw.iter_mut().enumerate() {
        let x = i as f64 - half as f64;
        let xs = x / sigma;
        let v = (-0.5 * xs * xs).exp();
        *wgt = v as f32;
        ksum += v;
    }
    // OpenCV's second normalisation pass for non-8U depths.
    for wgt in &mut kw {
        *wgt = (*wgt as f64 / ksum) as f32;
    }
    let ksum2: f64 = kw.iter().map(|&v| v as f64).sum();
    for wgt in &mut kw {
        *wgt = (*wgt as f64 / ksum2) as f32;
    }

    let mut rxmap = vec![0usize; w_u + 2 * half as usize];
    for i in 0..rxmap.len() {
        rxmap[i] = reflect101(i as i32 - half, w) as usize;
    }
    let mut rymap = vec![0usize; h_u + 2 * half as usize];
    for i in 0..rymap.len() {
        rymap[i] = reflect101(i as i32 - half, h) as usize;
    }

    let mut tmp = vec![0.0f32; n];
    {
        let gp = SendPtr(g.as_ptr());
        let tp = SendPtr(tmp.as_mut_ptr());
        let kwp = SendPtr(kw.as_ptr());
        let rxp = SendPtr(rxmap.as_ptr());
        let kw_len = ksize;
        let rx_len = rxmap.len();
        parallel_rows(threads, h_u, |y0, y1| unsafe {
            let g_s = std::slice::from_raw_parts(gp.get(), n);
            let t_s = std::slice::from_raw_parts_mut(tp.get() as *mut f32, n);
            let kw_s = std::slice::from_raw_parts(kwp.get(), kw_len);
            let rx_s = std::slice::from_raw_parts(rxp.get(), rx_len);
            for y in y0..y1 {
                let base = y * w_u;
                for x in 0..w_u {
                    // Four independent accumulators break the FMA dependency
                    // chain (one accumulator is latency-bound at ~0.4 MAC/cycle).
                    let mut a0 = 0.0f32;
                    let mut a1 = 0.0f32;
                    let mut a2 = 0.0f32;
                    let mut a3 = 0.0f32;
                    let mut k = 0usize;
                    while k + 3 < kw_len {
                        a0 += *kw_s.get_unchecked(k) * *g_s.get_unchecked(base + *rx_s.get_unchecked(x + k));
                        a1 += *kw_s.get_unchecked(k + 1) * *g_s.get_unchecked(base + *rx_s.get_unchecked(x + k + 1));
                        a2 += *kw_s.get_unchecked(k + 2) * *g_s.get_unchecked(base + *rx_s.get_unchecked(x + k + 2));
                        a3 += *kw_s.get_unchecked(k + 3) * *g_s.get_unchecked(base + *rx_s.get_unchecked(x + k + 3));
                        k += 4;
                    }
                    while k < kw_len {
                        a0 += *kw_s.get_unchecked(k) * *g_s.get_unchecked(base + *rx_s.get_unchecked(x + k));
                        k += 1;
                    }
                    t_s[base + x] = (a0 + a1) + (a2 + a3);
                }
            }
        });
    }
    let mut smooth = vec![0.0f32; n];
    {
        let tp = SendPtr(tmp.as_ptr());
        let sp = SendPtr(smooth.as_mut_ptr());
        let kwp = SendPtr(kw.as_ptr());
        let ryp = SendPtr(rymap.as_ptr());
        let kw_len = ksize;
        let ry_len = rymap.len();
        parallel_rows(threads, h_u, |y0, y1| unsafe {
            let t_s = std::slice::from_raw_parts(tp.get(), n);
            let s_s = std::slice::from_raw_parts_mut(sp.get() as *mut f32, n);
            let kw_s = std::slice::from_raw_parts(kwp.get(), kw_len);
            let ry_s = std::slice::from_raw_parts(ryp.get(), ry_len);
            let mut rows = vec![0usize; kw_len];
            for y in y0..y1 {
                for (k, slot) in rows.iter_mut().enumerate() {
                    *slot = ry_s[y + k] * w_u;
                }
                for x in 0..w_u {
                    let mut a0 = 0.0f32;
                    let mut a1 = 0.0f32;
                    let mut a2 = 0.0f32;
                    let mut a3 = 0.0f32;
                    let mut k = 0usize;
                    while k + 3 < kw_len {
                        a0 += *kw_s.get_unchecked(k) * *t_s.get_unchecked(*rows.get_unchecked(k) + x);
                        a1 += *kw_s.get_unchecked(k + 1) * *t_s.get_unchecked(*rows.get_unchecked(k + 1) + x);
                        a2 += *kw_s.get_unchecked(k + 2) * *t_s.get_unchecked(*rows.get_unchecked(k + 2) + x);
                        a3 += *kw_s.get_unchecked(k + 3) * *t_s.get_unchecked(*rows.get_unchecked(k + 3) + x);
                        k += 4;
                    }
                    while k < kw_len {
                        a0 += *kw_s.get_unchecked(k) * *t_s.get_unchecked(*rows.get_unchecked(k) + x);
                        k += 1;
                    }
                    s_s[y * w_u + x] = (a0 + a1) + (a2 + a3);
                }
            }
        });
    }

    // ---- 3. 3x3 integer-weight Sobels, saddle = Ixy^2 - Ixx*Iyy -------------
    let mut saddle = vec![0.0f32; n];
    {
        let sp = SendPtr(smooth.as_ptr());
        let sadp = SendPtr(saddle.as_mut_ptr());
        parallel_rows(threads, h_u, |y0, y1| unsafe {
            let s_p = sp.get();
            let out_p = sadp.get() as *mut f32;
            let ya = y0.max(margin as usize);
            let yb = y1.min(h_u.saturating_sub(margin as usize).max(ya));
            for y in ya..yb {
                for x in margin..(w - margin) {
                    let mut p = [0.0f32; 9];
                    for jy in -1i32..=1 {
                        let sy = reflect101(y as i32 + jy, h) as usize;
                        for jx in -1i32..=1 {
                            let sx = reflect101(x + jx, w) as usize;
                            p[((jy + 1) * 3 + (jx + 1)) as usize] = *s_p.add(sy * w_u + sx);
                        }
                    }
                    let ixx = (p[0] + 2.0 * p[1] + p[2])
                        - 2.0 * (p[3] + 2.0 * p[4] + p[5])
                        + (p[6] + 2.0 * p[7] + p[8]);
                    let iyy = (p[0] - 2.0 * p[1] + p[2])
                        + 2.0 * (p[3] - 2.0 * p[4] + p[5])
                        + (p[6] - 2.0 * p[7] + p[8]);
                    let ixy = p[0] - p[2] - p[6] + p[8];
                    *out_p.add((y as usize) * w_u + x as usize) = ixy * ixy - ixx * iyy;
                }
            }
        });
    }

    saddle_nms_peaks_f32_impl(
        threads, &saddle, w, h, margin, nms_r, pct_q as f32, thresh_scale as f32,
        out_x, out_y, capacity,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn f32_peaks_detect_checkerboard_corners() {
        let (w, h, sq) = (160usize, 160usize, 20i32);
        let img = checkerboard(w, h, sq as usize);
        let mut ox = vec![0i32; w * h];
        let mut oy = vec![0i32; w * h];
        let rc = unsafe {
            sm_saddle_hessian_peaks_f32(
                img.as_ptr(), w as i32, h as i32, w as i32,
                2.4, 11, 8, 0.85, 0.25,
                ox.as_mut_ptr(), oy.as_mut_ptr(), (w * h) as i32,
            )
        };
        assert!(rc >= 49, "rc={rc}");
        for k in 1..rc as usize {
            assert!((oy[k - 1], ox[k - 1]) < (oy[k], ox[k]), "order broken at {k}");
        }
        for k in 0..rc as usize {
            let gx = ((ox[k] as f64 / sq as f64).round() as i32).clamp(1, 7) * sq;
            let gy = ((oy[k] as f64 / sq as f64).round() as i32).clamp(1, 7) * sq;
            assert!((ox[k] - gx).abs() <= 1 && (oy[k] - gy).abs() <= 1,
                    "peak ({}, {}) off corner ({gx}, {gy})", ox[k], oy[k]);
        }
    }

    #[test]
    fn f32_peaks_flat_returns_minus_three() {
        let w = 64usize;
        let h = 64usize;
        let flat = vec![128u8; w * h];
        let mut ox = vec![0i32; w * h];
        let mut oy = vec![0i32; w * h];
        let rc = unsafe {
            sm_saddle_hessian_peaks_f32(
                flat.as_ptr(), w as i32, h as i32, w as i32,
                2.0, 8, 3, 0.85, 0.25,
                ox.as_mut_ptr(), oy.as_mut_ptr(), (w * h) as i32,
            )
        };
        assert_eq!(rc, -3);
    }

    #[test]
    fn f32_peaks_return_codes() {
        let w = 64usize;
        let h = 64usize;
        let flat = vec![128u8; w * h];
        let mut ox = vec![0i32; w * h];
        let mut oy = vec![0i32; w * h];
        unsafe {
            assert_eq!(sm_saddle_hessian_peaks_f32(
                std::ptr::null(), w as i32, h as i32, w as i32,
                2.0, 8, 3, 0.85, 0.25, ox.as_mut_ptr(), oy.as_mut_ptr(), 64), -1);
            assert_eq!(sm_saddle_hessian_peaks_f32(
                flat.as_ptr(), w as i32, h as i32, w as i32,
                0.0, 8, 3, 0.85, 0.25, ox.as_mut_ptr(), oy.as_mut_ptr(), 64), -1);
            assert_eq!(sm_saddle_hessian_peaks_f32(
                flat.as_ptr(), w as i32, h as i32, w as i32,
                2.0, 8, 3, 1.5, 0.25, ox.as_mut_ptr(), oy.as_mut_ptr(), 64), -1);
            let img = checkerboard(160, 160, 20);
            assert_eq!(sm_saddle_hessian_peaks_f32(
                img.as_ptr(), 160, 160, 160, 2.4, 11, 8, 0.85, 0.25,
                ox.as_mut_ptr(), oy.as_mut_ptr(), 1), -2);
        }
    }
}
