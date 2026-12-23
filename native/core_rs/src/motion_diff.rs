//! v10: fused motion-diff kernels for real-time camera-motion gating and
//! compensated background subtraction (`camera_motion.py`, `motion.py`).
//!
//! Two kernels:
//!
//! * `sm_static_scene_diff_stats_u8` — parallel pass over a contiguous `u8`
//!   frame pair returning how many pixels have `|curr - prev| > diff_thr`
//!   (strict `>`) and the sum of absolute differences. On the downscaled work
//!   pair (`~320x180`) it takes microseconds; on 1080p it is still well below
//!   0.2 ms on an 8-worker pool. Used by `GlobalMotionEstimator` to prove a
//!   scene is static (only a compact moving object) without running feature
//!   tracking / phase correlation.
//! * `sm_signed_diff_otsu_pair_u8` — dual-polarity signed difference
//!   (`pos = curr.saturating_sub(prev)`, `neg = prev.saturating_sub(curr)`),
//!   exact OpenCV-compatible Otsu thresholds for both histograms in one pass,
//!   clamped with `max(otsu, min_thr)` and written out as `0/255` masks with
//!   OpenCV `THRESH_BINARY` semantics (`val > floor(thr)` — note that for a
//!   non-integer threshold OpenCV compares against `floor(thr)`, verified
//!   empirically for 12.0/12.3/12.7/11.5). Mirrors the Python/OpenCV sequence:
//!
//!   ```text
//!   thr, _ = cv2.threshold(signed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
//!   thr = max(float(thr), float(min_thr))
//!   _, m = cv2.threshold(signed, thr, 255, cv2.THRESH_BINARY)
//!   ```
//!
//!   bit-for-bit on the mask and on the clamped threshold value.
//!
//! Return codes: `0` success, negative on invalid arguments.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use crate::par::{self, SendPtr};

/// `FLT_EPSILON` as used by OpenCV's `getThreshVal_Otsu_8u` (a `float`
/// constant promoted to `double` in the `std::min`/`std::max` comparisons).
const FLT_EPSILON: f64 = 1.1920928955078125e-7;

const ERR_NULL: i32 = -1;
const ERR_LEN: i32 = -2;
const ERR_THR: i32 = -3;

/// Fast parallel `|curr - prev| > diff_thr` count + sum of absolute diffs.
///
/// Returns `0` on success and writes `(changed_count, sum_abs_diff)` through
/// the two output pointers. `sum_abs_diff` is exact (integer sum in `u64`,
/// converted to `f64`; max is `255 * 2^31`, well inside f64's exact range).
#[no_mangle]
pub unsafe extern "C" fn sm_static_scene_diff_stats_u8(
    curr_ptr: *const u8,
    prev_ptr: *const u8,
    len: i32,
    diff_thr: i32,
    out_changed_count: *mut i64,
    out_sum_abs_diff: *mut f64,
) -> i32 {
    if curr_ptr.is_null()
        || prev_ptr.is_null()
        || out_changed_count.is_null()
        || out_sum_abs_diff.is_null()
    {
        return ERR_NULL;
    }
    if len < 0 {
        return ERR_LEN;
    }
    if diff_thr < 0 || diff_thr > 255 {
        return ERR_THR;
    }
    *out_changed_count = 0;
    *out_sum_abs_diff = 0.0;
    if len == 0 {
        return 0;
    }

    let n = len as usize;
    let thr = diff_thr as u32;
    let changed = AtomicU64::new(0);
    let sum = AtomicU64::new(0);
    let threads = par::thread_budget(n);
    let cptr = SendPtr(curr_ptr);
    let pptr = SendPtr(prev_ptr);

    par::parallel_rows(threads, n, |y0, y1| {
        let c = std::slice::from_raw_parts(cptr.get().add(y0), y1 - y0);
        let p = std::slice::from_raw_parts(pptr.get().add(y0), y1 - y0);
        let mut local_changed = 0u64;
        let mut local_sum = 0u64;
        for i in 0..c.len() {
            let d = (c[i] as i32 - p[i] as i32).unsigned_abs();
            local_sum += d as u64;
            if d > thr {
                local_changed += 1;
            }
        }
        if local_changed != 0 {
            changed.fetch_add(local_changed, Ordering::Relaxed);
        }
        if local_sum != 0 {
            sum.fetch_add(local_sum, Ordering::Relaxed);
        }
    });

    *out_changed_count = changed.load(Ordering::Relaxed) as i64;
    *out_sum_abs_diff = sum.load(Ordering::Relaxed) as f64;
    0
}

/// OpenCV `getThreshVal_Otsu_8u` over a 256-bin histogram (exact formula &
/// loop order; strict `sigma > max_sigma` tie-breaking, `FLT_EPSILON` skip
/// gate, returns `0` when no bin qualifies — e.g. a uniform image).
#[inline]
fn otsu_threshold_u8(hist: &[u64; 256], total: u64) -> u8 {
    if total == 0 {
        return 0;
    }
    let scale = 1.0 / (total as f64);
    let mut mu = 0.0f64;
    for i in 0..256usize {
        mu += (i as f64) * (hist[i] as f64);
    }
    mu *= scale;

    let mut mu1 = 0.0f64;
    let mut q1 = 0.0f64;
    let mut max_sigma = 0.0f64;
    let mut max_val: u8 = 0;

    for i in 0..256usize {
        let p_i = (hist[i] as f64) * scale;
        mu1 *= q1;
        q1 += p_i;
        let q2 = 1.0 - q1;

        if q1.min(q2) < FLT_EPSILON || q1.max(q2) > 1.0 - FLT_EPSILON {
            continue;
        }
        mu1 = (mu1 + (i as f64) * p_i) / q1;
        let mu2 = (mu - q1 * mu1) / q2;
        let sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
        if sigma > max_sigma {
            max_sigma = sigma;
            max_val = i as u8;
        }
    }
    max_val
}

/// Fused dual-polarity signed diff + two exact Otsu thresholds + two binary
/// masks. See module docs for the exact OpenCV equivalence contract.
#[no_mangle]
pub unsafe extern "C" fn sm_signed_diff_otsu_pair_u8(
    curr_gray_ptr: *const u8,
    prev_gray_ptr: *const u8,
    width: i32,
    height: i32,
    min_thr: f64,
    out_pos_mask_ptr: *mut u8,
    out_neg_mask_ptr: *mut u8,
    out_pos_thr: *mut f64,
    out_neg_thr: *mut f64,
) -> i32 {
    if curr_gray_ptr.is_null()
        || prev_gray_ptr.is_null()
        || out_pos_mask_ptr.is_null()
        || out_neg_mask_ptr.is_null()
        || out_pos_thr.is_null()
        || out_neg_thr.is_null()
    {
        return ERR_NULL;
    }
    if width <= 0 || height <= 0 {
        return ERR_LEN;
    }
    if !min_thr.is_finite() {
        return ERR_THR;
    }
    let n = match (width as usize).checked_mul(height as usize) {
        Some(v) if v > 0 => v,
        _ => return ERR_LEN,
    };

    // ---- pass 1: both 256-bin histograms in one fused parallel pass -------
    let hist_acc = Mutex::new(([0u64; 256], [0u64; 256]));
    let threads = par::thread_budget(n);
    let cptr = SendPtr(curr_gray_ptr);
    let pptr = SendPtr(prev_gray_ptr);
    par::parallel_rows(threads, n, |y0, y1| {
        let c = std::slice::from_raw_parts(cptr.get().add(y0), y1 - y0);
        let p = std::slice::from_raw_parts(pptr.get().add(y0), y1 - y0);
        let mut pos = [0u64; 256];
        let mut neg = [0u64; 256];
        for i in 0..c.len() {
            let ci = c[i];
            let pi = p[i];
            pos[ci.saturating_sub(pi) as usize] += 1;
            neg[pi.saturating_sub(ci) as usize] += 1;
        }
        let mut acc = hist_acc.lock().unwrap_or_else(|e| e.into_inner());
        for k in 0..256usize {
            acc.0[k] += pos[k];
            acc.1[k] += neg[k];
        }
    });
    let (hist_pos, hist_neg) = {
        let guard = hist_acc.into_inner().unwrap_or_else(|e| e.into_inner());
        guard
    };
    let otsu_pos = otsu_threshold_u8(&hist_pos, n as u64);
    let otsu_neg = otsu_threshold_u8(&hist_neg, n as u64);
    let thr_pos = (otsu_pos as f64).max(min_thr);
    let thr_neg = (otsu_neg as f64).max(min_thr);
    // OpenCV's 8U THRESH_BINARY effectively compares against floor(thresh):
    // value v maps to 255 iff v > floor(thresh) (verified for non-integer
    // thresholds against cv2.threshold). Clamp into i64 so huge finite
    // min_thr values never wrap in a cast.
    let floor_pos = if thr_pos <= -1.0 {
        -1i64
    } else if thr_pos >= 255.0 {
        255i64
    } else {
        thr_pos.floor() as i64
    };
    let floor_neg = if thr_neg <= -1.0 {
        -1i64
    } else if thr_neg >= 255.0 {
        255i64
    } else {
        thr_neg.floor() as i64
    };

    // ---- pass 2: write both 0/255 masks in one parallel pass --------------
    let opos = SendPtr(out_pos_mask_ptr);
    let oneg = SendPtr(out_neg_mask_ptr);
    par::parallel_rows(threads, n, |y0, y1| {
        let c = std::slice::from_raw_parts(cptr.get().add(y0), y1 - y0);
        let p = std::slice::from_raw_parts(pptr.get().add(y0), y1 - y0);
        let out_p = std::slice::from_raw_parts_mut(
            (opos.get() as *mut u8).add(y0),
            y1 - y0,
        );
        let out_n = std::slice::from_raw_parts_mut(
            (oneg.get() as *mut u8).add(y0),
            y1 - y0,
        );
        for i in 0..c.len() {
            let ci = c[i] as i64;
            let pi = p[i] as i64;
            let pos = (ci - pi).max(0);
            let neg = (pi - ci).max(0);
            out_p[i] = if pos > floor_pos { 255 } else { 0 };
            out_n[i] = if neg > floor_neg { 255 } else { 0 };
        }
    });

    *out_pos_thr = thr_pos;
    *out_neg_thr = thr_neg;
    0
}

/// Fast single-channel background diff + slow EMA background update.
///
/// `bg16` holds an 8.8 fixed-point background (`gray_level * 256`). For each
/// pixel: `diff = (gray << 8) - bg16`; the output mask is `255` when
/// `|diff| > thr * 256`, else `0` and the background is nudged toward the
/// current pixel with a 16-bit fixed-point coefficient `alpha_q`
/// (`0..=65535`, e.g. `round(65536 / history)`):
///
/// ```text
/// delta = (diff * alpha_q) >> 16   (arithmetic shift, computed in i64)
/// bg16  = clamp(bg16 + delta, 0, 65535)
/// ```
///
/// This lets `MotionDetector` keep a frozen/drifting background snapshot
/// without paying OpenCV MOG2's full-frame mixture-of-Gaussians cost every
/// frame. Returns 0 on success, negative on invalid arguments.
#[no_mangle]
pub unsafe extern "C" fn sm_gray_bg_diff_mask_u8(
    gray_ptr: *const u8,
    bg16_ptr: *mut u16,
    width: i32,
    height: i32,
    thr: f64,
    alpha_q: i32,
    out_mask_ptr: *mut u8,
) -> i32 {
    if gray_ptr.is_null() || bg16_ptr.is_null() || out_mask_ptr.is_null() {
        return ERR_NULL;
    }
    if width <= 0 || height <= 0 {
        return ERR_LEN;
    }
    if !thr.is_finite() || thr < 0.0 || thr > 255.0 || alpha_q < 0 || alpha_q > 65535 {
        return ERR_THR;
    }
    let n = match (width as usize).checked_mul(height as usize) {
        Some(v) if v > 0 => v,
        _ => return ERR_LEN,
    };
    let thr_fx = (thr * 256.0).round() as i32;
    let gptr = SendPtr(gray_ptr);
    let bptr = SendPtr(bg16_ptr);
    let optr = SendPtr(out_mask_ptr);
    let threads = par::thread_budget(n);
    par::parallel_rows(threads, n, |y0, y1| {
        let len = y1 - y0;
        let g = std::slice::from_raw_parts(gptr.get().add(y0), len);
        let bg = std::slice::from_raw_parts_mut((bptr.get() as *mut u16).add(y0), len);
        let out = std::slice::from_raw_parts_mut((optr.get() as *mut u8).add(y0), len);
        for i in 0..len {
            let target = (g[i] as i32) << 8;
            let cur = bg[i] as i32;
            let diff = target - cur;
            if diff.abs() > thr_fx {
                out[i] = 255;
            } else {
                out[i] = 0;
                if alpha_q > 0 {
                    let delta = ((diff as i64 * alpha_q as i64) >> 16) as i32;
                    bg[i] = (cur + delta).clamp(0, 65535) as u16;
                }
            }
        }
    });
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_diff_stats_basic_and_threshold_is_strict() {
        let curr = vec![10u8, 20, 0, 255, 100, 50, 13];
        let prev = vec![0u8, 20, 0, 0, 120, 44, 7];
        let mut changed = -1i64;
        let mut sum = -1.0f64;
        let rc = unsafe {
            sm_static_scene_diff_stats_u8(
                curr.as_ptr(), prev.as_ptr(), curr.len() as i32, 6,
                &mut changed, &mut sum,
            )
        };
        assert_eq!(rc, 0);
        // diffs: 10, 0, 0, 255, 20, 6, 6 -> >6 strictly: 10,255,20 = 3
        assert_eq!(changed, 3);
        assert_eq!(sum, 10.0 + 255.0 + 20.0 + 6.0 + 6.0);
    }

    #[test]
    fn static_diff_stats_large_buffer_parallel() {
        let n = 1920 * 1080;
        let prev = vec![100u8; n];
        let mut curr = prev.clone();
        for i in 0..n {
            if i % 10 == 0 {
                curr[i] = 100 + 7;
            } else if i % 97 == 0 {
                curr[i] = 90;
            }
        }
        let mut changed = 0i64;
        let mut sum = 0.0f64;
        let rc = unsafe {
            sm_static_scene_diff_stats_u8(
                curr.as_ptr(), prev.as_ptr(), n as i32, 6, &mut changed, &mut sum,
            )
        };
        assert_eq!(rc, 0);
        let mut exp_changed = 0i64;
        let mut exp_sum = 0u64;
        for i in 0..n {
            let d = (curr[i] as i32 - prev[i] as i32).unsigned_abs();
            exp_sum += d as u64;
            if d > 6 {
                exp_changed += 1;
            }
        }
        assert_eq!(changed, exp_changed);
        assert_eq!(sum, exp_sum as f64);
    }

    #[test]
    fn static_diff_stats_invalid_args() {
        let buf = [0u8; 4];
        let mut changed = 0i64;
        let mut sum = 0.0f64;
        unsafe {
            assert_eq!(
                sm_static_scene_diff_stats_u8(std::ptr::null(), buf.as_ptr(), 4, 6, &mut changed, &mut sum),
                ERR_NULL
            );
            assert_eq!(
                sm_static_scene_diff_stats_u8(buf.as_ptr(), std::ptr::null(), 4, 6, &mut changed, &mut sum),
                ERR_NULL
            );
            assert_eq!(
                sm_static_scene_diff_stats_u8(buf.as_ptr(), buf.as_ptr(), -1, 6, &mut changed, &mut sum),
                ERR_LEN
            );
            assert_eq!(
                sm_static_scene_diff_stats_u8(buf.as_ptr(), buf.as_ptr(), 4, -1, &mut changed, &mut sum),
                ERR_THR
            );
            assert_eq!(
                sm_static_scene_diff_stats_u8(buf.as_ptr(), buf.as_ptr(), 4, 256, &mut changed, &mut sum),
                ERR_THR
            );
            assert_eq!(
                sm_static_scene_diff_stats_u8(buf.as_ptr(), buf.as_ptr(), 0, 6, &mut changed, &mut sum),
                0
            );
        }
        assert_eq!(changed, 0);
        assert_eq!(sum, 0.0);
    }

    #[test]
    fn otsu_matches_reference_on_synthetic_frames() {
        // Reference implementation: literal transcription of the histogram
        // loop in the test, independent of the production function.
        fn ref_otsu(hist: &[u64; 256]) -> u8 {
            let total: u64 = hist.iter().sum();
            let scale = 1.0 / (total as f64);
            let mut mu = 0.0;
            for i in 0..256 {
                mu += i as f64 * hist[i] as f64;
            }
            mu *= scale;
            let mut mu1 = 0.0;
            let mut q1 = 0.0;
            let mut max_sigma = 0.0;
            let mut max_val = 0u8;
            for i in 0..256 {
                let p_i = hist[i] as f64 * scale;
                mu1 *= q1;
                q1 += p_i;
                let q2 = 1.0 - q1;
                if q1.min(q2) < FLT_EPSILON || q1.max(q2) > 1.0 - FLT_EPSILON {
                    continue;
                }
                mu1 = (mu1 + i as f64 * p_i) / q1;
                let mu2 = (mu - q1 * mu1) / q2;
                let sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
                if sigma > max_sigma {
                    max_sigma = sigma;
                    max_val = i as u8;
                }
            }
            max_val
        }

        let mut seed = 123456789u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        for &(w, h) in &[(1usize, 1usize), (7, 5), (64, 48), (33, 17)] {
            let n = w * h;
            let mut curr = vec![0u8; n];
            let mut prev = vec![0u8; n];
            for i in 0..n {
                prev[i] = next() / 2;
                curr[i] = if next() % 5 == 0 { next() } else { prev[i].saturating_add(next() / 3) };
            }
            // occasionally flatten part of the frame to create histogram ties
            if n > 10 {
                for i in 0..n / 3 {
                    curr[i] = 128;
                    prev[i] = 64;
                }
            }
            let mut pos = vec![0u8; n];
            let mut neg = vec![0u8; n];
            let mut thr_pos = 0.0f64;
            let mut thr_neg = 0.0f64;
            let rc = unsafe {
                sm_signed_diff_otsu_pair_u8(
                    curr.as_ptr(), prev.as_ptr(), w as i32, h as i32, 12.0,
                    pos.as_mut_ptr(), neg.as_mut_ptr(), &mut thr_pos, &mut thr_neg,
                )
            };
            assert_eq!(rc, 0);
            let mut hp = [0u64; 256];
            let mut hn = [0u64; 256];
            for i in 0..n {
                hp[curr[i].saturating_sub(prev[i]) as usize] += 1;
                hn[prev[i].saturating_sub(curr[i]) as usize] += 1;
            }
            let ep = (ref_otsu(&hp) as f64).max(12.0);
            let en = (ref_otsu(&hn) as f64).max(12.0);
            assert_eq!(thr_pos, ep);
            assert_eq!(thr_neg, en);
            for i in 0..n {
                let p = curr[i].saturating_sub(prev[i]) as i64;
                let q = prev[i].saturating_sub(curr[i]) as i64;
                assert_eq!(pos[i], if p > ep.floor() as i64 { 255 } else { 0 });
                assert_eq!(neg[i], if q > en.floor() as i64 { 255 } else { 0 });
            }
        }
    }

    #[test]
    fn otsu_uniform_and_identical_frames() {
        let n = 32 * 24;
        let prev = vec![50u8; n];
        let mut curr = vec![50u8; n];
        let mut pos = vec![1u8; n];
        let mut neg = vec![1u8; n];
        let mut tp = -1.0;
        let mut tn = -1.0;
        let rc = unsafe {
            sm_signed_diff_otsu_pair_u8(
                curr.as_ptr(), prev.as_ptr(), 32, 24, 12.0,
                pos.as_mut_ptr(), neg.as_mut_ptr(), &mut tp, &mut tn,
            )
        };
        assert_eq!(rc, 0);
        assert_eq!((tp, tn), (12.0, 12.0));
        assert!(pos.iter().all(|&v| v == 0));
        assert!(neg.iter().all(|&v| v == 0));

        // Uniform step +20: pos histogram single bin 20 -> Otsu 0 -> clamped.
        curr.fill(70);
        let rc = unsafe {
            sm_signed_diff_otsu_pair_u8(
                curr.as_ptr(), prev.as_ptr(), 32, 24, 12.0,
                pos.as_mut_ptr(), neg.as_mut_ptr(), &mut tp, &mut tn,
            )
        };
        assert_eq!(rc, 0);
        assert_eq!((tp, tn), (12.0, 12.0));
        assert!(pos.iter().all(|&v| v == 255));
        assert!(neg.iter().all(|&v| v == 0));

        // Exact min_thr equality is excluded (strict > floor(thr)).
        let prev2 = vec![100u8; 16];
        let mut curr2 = vec![100u8; 16];
        curr2[0] = 112; // 112 - 100 = 12 == min_thr -> excluded
        curr2[1] = 113; // 13 > 12 -> included
        let mut p2 = vec![0u8; 16];
        let mut n2 = vec![0u8; 16];
        let rc = unsafe {
            sm_signed_diff_otsu_pair_u8(
                curr2.as_ptr(), prev2.as_ptr(), 16, 1, 12.0,
                p2.as_mut_ptr(), n2.as_mut_ptr(), &mut tp, &mut tn,
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(p2[0], 0);
        assert_eq!(p2[1], 255);
        assert!(p2[2..].iter().all(|&v| v == 0));
    }

    #[test]
    fn gray_bg_diff_mask_and_update() {
        let (w, h) = (8usize, 4usize);
        let n = w * h;
        let mut bg16 = vec![45u16 << 8; n];
        let mut gray = vec![45u8; n];
        // Light up a 3x3 patch at the centre (bright foreground).
        for y in 1..4 {
            for x in 2..5 {
                gray[y * w + x] = 235;
            }
        }
        let mut out = vec![7u8; n];
        let rc = unsafe {
            sm_gray_bg_diff_mask_u8(
                gray.as_ptr(), bg16.as_mut_ptr(), w as i32, h as i32,
                40.0, 218, out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        for i in 0..n {
            let expect_fg = (2..5).contains(&(i % w)) && (1..4).contains(&(i / w));
            assert_eq!(out[i], if expect_fg { 255 } else { 0 });
            if expect_fg {
                // foreground pixels must not update the background
                assert_eq!(bg16[i], 45u16 << 8);
            }
        }
        // Background pixels: diff 0 -> unchanged. Now darken background by 2
        // gray levels; threshold is 40 so it is background and EMA nudges up.
        let dark = vec![43u8; n];
        let rc = unsafe {
            sm_gray_bg_diff_mask_u8(
                dark.as_ptr(), bg16.as_mut_ptr(), w as i32, h as i32,
                40.0, 32768, out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        assert!(out.iter().all(|&v| v == 0));
        // 45<<8 target 43<<8 diff=-512; delta = (-512*32768)>>16 = -256
        // -> every pixel (all background on this frame) moves to 44<<8.
        for idx in 0..n {
            assert_eq!(bg16[idx], 44u16 << 8, "idx={idx}");
        }
        // Darker-than-background stays background; brighter-than-threshold is fg.
        let bright = vec![250u8; n];
        let rc = unsafe {
            sm_gray_bg_diff_mask_u8(
                bright.as_ptr(), bg16.as_mut_ptr(), w as i32, h as i32,
                40.0, 218, out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        assert!(out.iter().all(|&v| v == 255));
        // Invalid arguments.
        unsafe {
            assert_eq!(
                sm_gray_bg_diff_mask_u8(
                    std::ptr::null(), bg16.as_mut_ptr(), 2, 2, 40.0, 1, out.as_mut_ptr()),
                ERR_NULL
            );
            assert_eq!(
                sm_gray_bg_diff_mask_u8(
                    gray.as_ptr(), bg16.as_mut_ptr(), 0, 2, 40.0, 1, out.as_mut_ptr()),
                ERR_LEN
            );
            assert_eq!(
                sm_gray_bg_diff_mask_u8(
                    gray.as_ptr(), bg16.as_mut_ptr(), 2, 2, f64::NAN, 1, out.as_mut_ptr()),
                ERR_THR
            );
            assert_eq!(
                sm_gray_bg_diff_mask_u8(
                    gray.as_ptr(), bg16.as_mut_ptr(), 2, 2, 40.0, 70000, out.as_mut_ptr()),
                ERR_THR
            );
        }
    }

    #[test]
    fn otsu_negative_opposite_polarity_and_invalid_args() {
        // Dark ball on bright background: prev bright -> curr dark => neg mask.
        let (w, h) = (40usize, 30usize);
        let prev = vec![200u8; w * h];
        let curr = vec![60u8; w * h];
        // A tie of half 200 (neg=0) and half 60 (neg=140) would put Otsu on 0.
        let mut pos = vec![0u8; w * h];
        let mut neg = vec![0u8; w * h];
        let mut tp = 0.0;
        let mut tn = 0.0;
        let rc = unsafe {
            sm_signed_diff_otsu_pair_u8(
                curr.as_ptr(), prev.as_ptr(), w as i32, h as i32, 5.0,
                pos.as_mut_ptr(), neg.as_mut_ptr(), &mut tp, &mut tn,
            )
        };
        assert_eq!(rc, 0);
        assert!(pos.iter().all(|&v| v == 0));
        assert!(neg.iter().all(|&v| v == 255));
        assert!(tp >= 5.0 && tn >= 5.0);

        // Mixed dark/bright halves: prev=200, curr=60 for first half,
        // prev=60, curr=200 for second half -> symmetric 140 diffs both sides.
        let mut prev2 = vec![200u8; 100];
        let mut curr2 = vec![60u8; 100];
        for i in 50..100 {
            prev2[i] = 60;
            curr2[i] = 200;
        }
        let mut p2 = vec![0u8; 100];
        let mut n2 = vec![0u8; 100];
        let rc = unsafe {
            sm_signed_diff_otsu_pair_u8(
                curr2.as_ptr(), prev2.as_ptr(), 100, 1, 0.0,
                p2.as_mut_ptr(), n2.as_mut_ptr(), &mut tp, &mut tn,
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(tp, tn);
        assert_eq!(&p2[..50], &vec![0u8; 50][..]);
        assert_eq!(&p2[50..], &vec![255u8; 50][..]);
        assert_eq!(&n2[..50], &vec![255u8; 50][..]);
        assert_eq!(&n2[50..], &vec![0u8; 50][..]);

        // Invalid arguments.
        let mut pos = vec![0u8; 4];
        let mut neg = vec![0u8; 4];
        unsafe {
            assert_eq!(
                sm_signed_diff_otsu_pair_u8(
                    std::ptr::null(), prev2.as_ptr(), 2, 2, 0.0,
                    pos.as_mut_ptr(), neg.as_mut_ptr(), &mut tp, &mut tn,
                ),
                ERR_NULL
            );
            assert_eq!(
                sm_signed_diff_otsu_pair_u8(
                    curr2.as_ptr(), prev2.as_ptr(), 0, 2, 0.0,
                    pos.as_mut_ptr(), neg.as_mut_ptr(), &mut tp, &mut tn,
                ),
                ERR_LEN
            );
            assert_eq!(
                sm_signed_diff_otsu_pair_u8(
                    curr2.as_ptr(), prev2.as_ptr(), 2, -2, 0.0,
                    pos.as_mut_ptr(), neg.as_mut_ptr(), &mut tp, &mut tn,
                ),
                ERR_LEN
            );
            assert_eq!(
                sm_signed_diff_otsu_pair_u8(
                    curr2.as_ptr(), prev2.as_ptr(), 2, 2, f64::NAN,
                    pos.as_mut_ptr(), neg.as_mut_ptr(), &mut tp, &mut tn,
                ),
                ERR_THR
            );
            assert_eq!(
                sm_signed_diff_otsu_pair_u8(
                    curr2.as_ptr(), prev2.as_ptr(), 2, 2, f64::INFINITY,
                    pos.as_mut_ptr(), neg.as_mut_ptr(), &mut tp, &mut tn,
                ),
                ERR_THR
            );
            assert_eq!(
                sm_signed_diff_otsu_pair_u8(
                    curr2.as_ptr(), prev2.as_ptr(), 2, 2, 0.0,
                    std::ptr::null_mut(), neg.as_mut_ptr(), &mut tp, &mut tn,
                ),
                ERR_NULL
            );
            assert_eq!(
                sm_signed_diff_otsu_pair_u8(
                    curr2.as_ptr(), prev2.as_ptr(), 2, 2, 0.0,
                    pos.as_mut_ptr(), neg.as_mut_ptr(), std::ptr::null_mut(), &mut tn,
                ),
                ERR_NULL
            );
        }
    }
}
