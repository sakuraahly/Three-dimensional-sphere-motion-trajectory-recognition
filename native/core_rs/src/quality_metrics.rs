//! v8: per-frame image quality metrics (`quality.py::frames_quality`).
//!
//! `frames_quality()` used to pay ~58 ms for eight 1080p grayscale frames:
//! `cv2.Laplacian(crop, CV_64F).var()` allocates a full float64 crop, then
//! `.mean()`, `.std()`, `(crop > 245).mean()` and `(crop < 12).mean()` each walk
//! the crop again in NumPy. Everything needed is computed in **one** pass over
//! the 25%..75% centre crop here.
//!
//! # Exactness
//!
//! * The 3x3 Laplacian is the integer kernel `[[0,1,0],[1,-4,1],[0,1,0]]`
//!   (OpenCV `ksize=1`) with `BORDER_REFLECT_101` (`index -1 -> 1`,
//!   `index len -> len - 2`). Its values are exact integers in `[-1020, 1020]`,
//!   so `sum(lap)` and `sum(lap^2)` are accumulated in `i64` and the variance
//!   numerator `sum_sq * N - sum^2` is evaluated in `i128` before converting to
//!   `f64`: no cancellation, relative error vs `cv2.Laplacian(...).var()` is
//!   at the `f64` rounding floor (~1e-16, requirement `< 1e-9`).
//! * Brightness / contrast use exact `u64` sums (and a `u128` variance
//!   numerator), matching NumPy's population `mean()` / `std()`.
//! * `over` / `under` are exact `u8` threshold counts (`> 245`, `< 12`).
//!
//! Frames are independent and crop rows are independent, so large frames are
//! split across a few workers via the shared `par::parallel_rows` helper.

use crate::par::{parallel_rows, thread_budget, SendPtr};
use std::sync::Mutex;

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

#[derive(Clone, Copy, Default)]
struct Acc {
    sum_lap: i64,
    sum_lap_sq: i64,
    sum_px: u64,
    sum_px_sq: u64,
    n_over: u64,
    n_under: u64,
    count: u64,
}

impl Acc {
    #[inline(always)]
    fn add(&mut self, o: &Acc) {
        self.sum_lap += o.sum_lap;
        self.sum_lap_sq += o.sum_lap_sq;
        self.sum_px += o.sum_px;
        self.sum_px_sq += o.sum_px_sq;
        self.n_over += o.n_over;
        self.n_under += o.n_under;
        self.count += o.count;
    }
}

/// Accumulate crop rows `y0..y1` (crop-local rows) of `src`.
#[allow(clippy::too_many_arguments)]
unsafe fn crop_rows(
    src: *const u8,
    stride: usize,
    cx0: usize,
    cy0: usize,
    cw: usize,
    ch: usize,
    y0: usize,
    y1: usize,
) -> Acc {
    let mut acc = Acc::default();
    if cw == 0 || ch == 0 {
        return acc;
    }
    let ch_i = ch as i32;
    let cw_i = cw as i32;
    for yl in y0..y1 {
        let ym = cy0 + reflect101(yl as i32 - 1, ch_i) as usize;
        let yc = cy0 + yl;
        let yp = cy0 + reflect101(yl as i32 + 1, ch_i) as usize;
        let row_m = src.add(ym * stride);
        let row_c = src.add(yc * stride);
        let row_p = src.add(yp * stride);

        let mut sum_lap: i64 = 0;
        let mut sum_lap_sq: i64 = 0;
        let mut sum_px: u64 = 0;
        let mut sum_px_sq: u64 = 0;
        let mut n_over: u64 = 0;
        let mut n_under: u64 = 0;

        // Leftmost column (reflect101 wraps -1 -> 1 for cw >= 2).
        {
            let xm = cx0 + reflect101(-1, cw_i) as usize;
            let xc = cx0;
            let xp = cx0 + reflect101(1, cw_i) as usize;
            let c = *row_c.add(xc) as i64;
            let lap = *row_m.add(xc) as i64 + *row_p.add(xc) as i64
                + *row_c.add(xm) as i64 + *row_c.add(xp) as i64 - 4 * c;
            sum_lap += lap;
            sum_lap_sq += lap * lap;
            let v = *row_c.add(xc);
            sum_px += v as u64;
            sum_px_sq += (v as u64) * (v as u64);
            if v > 245 { n_over += 1; }
            if v < 12 { n_under += 1; }
        }

        // Interior columns: direct neighbours, no reflection logic in the loop.
        if cw >= 2 {
            let mut x = 1usize;
            while x + 1 < cw {
                let xg = cx0 + x;
                let c = *row_c.add(xg) as i64;
                let lap = *row_m.add(xg) as i64 + *row_p.add(xg) as i64
                    + *row_c.add(xg - 1) as i64 + *row_c.add(xg + 1) as i64 - 4 * c;
                sum_lap += lap;
                sum_lap_sq += lap * lap;
                let v = *row_c.add(xg);
                sum_px += v as u64;
                sum_px_sq += (v as u64) * (v as u64);
                if v > 245 { n_over += 1; }
                if v < 12 { n_under += 1; }
                x += 1;
            }
            // Rightmost column (reflect101 wraps cw -> cw - 2 for cw >= 2).
            let xr = cw - 1;
            let xg = cx0 + xr;
            let xm = cx0 + reflect101(cw_i - 2, cw_i) as usize;
            let xp = cx0 + reflect101(cw_i, cw_i) as usize;
            let c = *row_c.add(xg) as i64;
            let lap = *row_m.add(xg) as i64 + *row_p.add(xg) as i64
                + *row_c.add(xm) as i64 + *row_c.add(xp) as i64 - 4 * c;
            sum_lap += lap;
            sum_lap_sq += lap * lap;
            let v = *row_c.add(xg);
            sum_px += v as u64;
            sum_px_sq += (v as u64) * (v as u64);
            if v > 245 { n_over += 1; }
            if v < 12 { n_under += 1; }
        }

        acc.sum_lap += sum_lap;
        acc.sum_lap_sq += sum_lap_sq;
        acc.sum_px += sum_px;
        acc.sum_px_sq += sum_px_sq;
        acc.n_over += n_over;
        acc.n_under += n_under;
        acc.count += cw as u64;
    }
    acc
}

/// Compute the five quality metrics for one `w x h` uint8 frame with row
/// `stride`. The centre crop is `(w/4 .. 3w/4, h/4 .. 3h/4)` as in
/// `quality.py`. Returns `None` when the crop is empty.
unsafe fn frame_metrics_serial(
    src: *const u8,
    w: usize,
    h: usize,
    stride: usize,
    use_threads: usize,
) -> Option<[f64; 5]> {
    let cx0 = (w as f64 * 0.25) as usize;
    let cx1 = (w as f64 * 0.75) as usize;
    let cy0 = (h as f64 * 0.25) as usize;
    let cy1 = (h as f64 * 0.75) as usize;
    if cx1 <= cx0 || cy1 <= cy0 {
        return None;
    }
    let cw = cx1 - cx0;
    let ch = cy1 - cy0;

    let total = if use_threads <= 1 {
        crop_rows(src, stride, cx0, cy0, cw, ch, 0, ch)
    } else {
        let acc = Mutex::new(Acc::default());
        let sp = SendPtr(src);
        parallel_rows(use_threads, ch, |y0, y1| {
            let local = crop_rows(sp.get(), stride, cx0, cy0, cw, ch, y0, y1);
            let mut g = acc.lock().unwrap_or_else(|e| e.into_inner());
            g.add(&local);
        });
        let out = *acc.lock().unwrap_or_else(|e| e.into_inner());
        out
    };

    if total.count == 0 {
        return None;
    }
    let n = total.count as f64;
    let bright = total.sum_px as f64 / n;
    let num_var = (total.sum_px_sq as u128) * (total.count as u128)
        - (total.sum_px as u128) * (total.sum_px as u128);
    let contrast = (num_var as f64).sqrt() / n;

    let num_lap = (total.sum_lap_sq as i128) * (total.count as i128)
        - (total.sum_lap as i128) * (total.sum_lap as i128);
    let sharp = if num_lap <= 0 {
        0.0
    } else {
        (num_lap as f64) / (n * n)
    };
    let over = total.n_over as f64 / n;
    let under = total.n_under as f64 / n;
    Some([sharp, bright, contrast, over, under])
}

#[inline]
fn validate_frame(ptr: *const u8, w: i32, h: i32, stride: i32) -> bool {
    !ptr.is_null() && w > 0 && h > 0 && stride >= w
}

/// Per-frame quality metrics on the 25%..75% centre crop.
///
/// `out_metrics` receives `[sharp, bright, contrast, over, under]` as f64.
/// Returns `1` on success, `0` on invalid arguments / empty crop.
#[no_mangle]
pub unsafe extern "C" fn sm_frame_quality_u8(
    gray_ptr: *const u8,
    width: i32,
    height: i32,
    stride_bytes: i32,
    out_metrics_5xf64: *mut f64,
) -> i32 {
    if out_metrics_5xf64.is_null()
        || !validate_frame(gray_ptr, width, height, stride_bytes)
    {
        return 0;
    }
    let w = width as usize;
    let h = height as usize;
    let threads = thread_budget(w * h);
    let Some(m) = frame_metrics_serial(
        gray_ptr,
        w,
        h,
        stride_bytes as usize,
        threads,
    ) else {
        return 0;
    };
    for (i, v) in m.iter().enumerate() {
        *out_metrics_5xf64.add(i) = *v;
    }
    1
}

/// Batch version: `n` frames in one FFI call, parallelised across frames.
///
/// `frame_ptrs` is an array of `n` `const uint8_t*`; `widths`, `heights`,
/// `strides` are `n` i32 each; `out_metrics` receives `n * 5` doubles.
/// Returns `1` on success (including `n == 0`), `0` on invalid arguments.
#[no_mangle]
pub unsafe extern "C" fn sm_frames_quality_u8_batch(
    n_frames: i32,
    frame_ptrs: *const *const u8,
    widths: *const i32,
    heights: *const i32,
    strides: *const i32,
    out_metrics: *mut f64,
) -> i32 {
    if n_frames < 0 {
        return 0;
    }
    if n_frames == 0 {
        return 1;
    }
    if frame_ptrs.is_null()
        || widths.is_null()
        || heights.is_null()
        || strides.is_null()
        || out_metrics.is_null()
    {
        return 0;
    }
    let n = n_frames as usize;
    let wslice = std::slice::from_raw_parts(widths, n);
    let hslice = std::slice::from_raw_parts(heights, n);
    let sslice = std::slice::from_raw_parts(strides, n);
    for i in 0..n {
        let ptr = *frame_ptrs.add(i);
        if !validate_frame(ptr, wslice[i], hslice[i], sslice[i]) {
            return 0;
        }
        let w = wslice[i] as f64;
        let h = hslice[i] as f64;
        if ((w * 0.75) as usize) <= ((w * 0.25) as usize)
            || ((h * 0.75) as usize) <= ((h * 0.25) as usize)
        {
            return 0;
        }
    }

    if n == 1 {
        // Only one frame: parallelise rows inside it instead.
        let ptr = *frame_ptrs;
        let w = wslice[0] as usize;
        let h = hslice[0] as usize;
        let stride = sslice[0] as usize;
        let threads = thread_budget(w * h);
        let Some(m) = frame_metrics_serial(ptr, w, h, stride, threads) else {
            return 0;
        };
        for (k, v) in m.iter().enumerate() {
            *out_metrics.add(k) = *v;
        }
        return 1;
    }

    // Validate that every frame has a non-empty crop before spawning.
    let threads = thread_budget(
        wslice
            .iter()
            .zip(hslice.iter())
            .map(|(&w, &h)| (w as usize) * (h as usize))
            .sum(),
    );
    let outp = SendPtr(out_metrics);
    let frames_p = SendPtr(frame_ptrs);
    parallel_rows(threads, n, |f0, f1| {
        let base = outp.get() as *mut f64;
        for i in f0..f1 {
            let ptr = *frames_p.get().add(i);
            let w = wslice[i] as usize;
            let h = hslice[i] as usize;
            let stride = sslice[i] as usize;
            let m = frame_metrics_serial(ptr, w, h, stride, 1)
                .expect("crop validated non-empty above");
            for (k, v) in m.iter().enumerate() {
                *base.add(i * 5 + k) = *v;
            }
        }
    });
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Straightforward reference: reflect101 Laplacian variance + NumPy-like
    /// population statistics, all in f64.
    fn reference(img: &[u8], w: usize, h: usize) -> [f64; 5] {
        let cx0 = (w as f64 * 0.25) as usize;
        let cx1 = (w as f64 * 0.75) as usize;
        let cy0 = (h as f64 * 0.25) as usize;
        let cy1 = (h as f64 * 0.75) as usize;
        let cw = cx1 - cx0;
        let ch = cy1 - cy0;
        let n = (cw * ch) as f64;
        let mut lap: Vec<f64> = Vec::with_capacity(cw * ch);
        let mut sum_px = 0.0f64;
        let mut sum_px2 = 0.0f64;
        let mut over = 0.0f64;
        let mut under = 0.0f64;
        for yl in 0..ch {
            let y = cy0 + yl;
            let ym = cy0 + reflect101(yl as i32 - 1, ch as i32) as usize;
            let yp = cy0 + reflect101(yl as i32 + 1, ch as i32) as usize;
            for xl in 0..cw {
                let x = cx0 + xl;
                let xm = cx0 + reflect101(xl as i32 - 1, cw as i32) as usize;
                let xp = cx0 + reflect101(xl as i32 + 1, cw as i32) as usize;
                let v = img[y * w + x];
                let l = img[ym * w + x] as f64
                    + img[yp * w + x] as f64
                    + img[y * w + xm] as f64
                    + img[y * w + xp] as f64
                    - 4.0 * v as f64;
                lap.push(l);
                sum_px += v as f64;
                sum_px2 += (v as f64) * (v as f64);
                if v > 245 { over += 1.0; }
                if v < 12 { under += 1.0; }
            }
        }
        let mean_lap: f64 = lap.iter().sum::<f64>() / n;
        let var_lap: f64 = lap.iter().map(|&l| (l - mean_lap) * (l - mean_lap)).sum::<f64>() / n;
        let bright = sum_px / n;
        let contrast = (sum_px2 / n - bright * bright).max(0.0).sqrt();
        [var_lap, bright, contrast, over / n, under / n]
    }

    fn fill_pattern(w: usize, h: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        let mut img = vec![0u8; w * h];
        for v in img.iter_mut() {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (s >> 24) as u8;
        }
        img
    }

    #[test]
    fn metrics_match_reference_on_odd_and_even_sizes() {
        for &(w, h) in &[(53usize, 37usize), (64, 48), (17, 101), (128, 96)] {
            let img = fill_pattern(w, h, (w * 31 + h) as u32);
            let mut out = [0.0f64; 5];
            let rc = unsafe {
                sm_frame_quality_u8(
                    img.as_ptr(),
                    w as i32,
                    h as i32,
                    w as i32,
                    out.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 1);
            let want = reference(&img, w, h);
            for i in 0..5 {
                let err = (out[i] - want[i]).abs();
                let rel = err / want[i].abs().max(1e-12);
                assert!(
                    rel < 1e-12 || err < 1e-12,
                    "size {}x{} slot {i}: got={} want={} rel={rel:e}",
                    w,
                    h,
                    out[i],
                    want[i]
                );
            }
        }
    }

    #[test]
    fn metrics_handle_flat_saturated_and_padded_stride() {
        let (w, h) = (41usize, 31usize);
        for &val in &[0u8, 255u8, 128u8] {
            let img = vec![val; w * h];
            let mut out = [0.0f64; 5];
            let rc = unsafe {
                sm_frame_quality_u8(img.as_ptr(), w as i32, h as i32, w as i32, out.as_mut_ptr())
            };
            assert_eq!(rc, 1);
            assert_eq!(out[0], 0.0, "flat sharp val={val}");
            assert_eq!(out[1], val as f64);
            assert_eq!(out[2], 0.0);
            assert_eq!(out[3], if val > 245 { 1.0 } else { 0.0 });
            assert_eq!(out[4], if val < 12 { 1.0 } else { 0.0 });
        }

        // Padded rows: poison the padding, result must equal the tight frame.
        let (pw, ph, pad) = (37usize, 29usize, 11usize);
        let stride = pw + pad;
        let tight = fill_pattern(pw, ph, 0xABCD);
        let mut padded = vec![0xFFu8; stride * ph];
        for y in 0..ph {
            padded[y * stride..y * stride + pw].copy_from_slice(&tight[y * pw..(y + 1) * pw]);
        }
        let mut tight_m = [0.0f64; 5];
        let mut padded_m = [0.0f64; 5];
        unsafe {
            assert_eq!(sm_frame_quality_u8(tight.as_ptr(), pw as i32, ph as i32, pw as i32,
                                           tight_m.as_mut_ptr()), 1);
            assert_eq!(sm_frame_quality_u8(padded.as_ptr(), pw as i32, ph as i32, stride as i32,
                                           padded_m.as_mut_ptr()), 1);
        }
        assert_eq!(tight_m, padded_m);
    }

    #[test]
    fn batch_matches_single_and_rejects_bad_args() {
        let frames: Vec<Vec<u8>> = (0..4u32)
            .map(|i| fill_pattern(45 + i as usize * 2, 33, 7 + i))
            .collect();
        let ptrs: Vec<*const u8> = frames.iter().map(|f| f.as_ptr()).collect();
        let widths: [i32; 4] = [45, 47, 49, 51];
        let heights: [i32; 4] = [33, 33, 33, 33];
        let strides: [i32; 4] = [45, 47, 49, 51];
        let mut out = vec![0.0f64; 4 * 5];
        let rc = unsafe {
            sm_frames_quality_u8_batch(
                4,
                ptrs.as_ptr(),
                widths.as_ptr(),
                heights.as_ptr(),
                strides.as_ptr(),
                out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 1);
        for i in 0..4 {
            let mut single = [0.0f64; 5];
            unsafe {
                assert_eq!(
                    sm_frame_quality_u8(
                        frames[i].as_ptr(),
                        widths[i],
                        heights[i],
                        strides[i],
                        single.as_mut_ptr()
                    ),
                    1
                );
            }
            assert_eq!(&out[i * 5..i * 5 + 5], &single);
        }

        // Empty batch is valid; invalid args return 0.
        unsafe {
            assert_eq!(
                sm_frames_quality_u8_batch(
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut()
                ),
                1
            );
            assert_eq!(
                sm_frames_quality_u8_batch(
                    -1,
                    ptrs.as_ptr(),
                    widths.as_ptr(),
                    heights.as_ptr(),
                    strides.as_ptr(),
                    out.as_mut_ptr()
                ),
                0
            );
            assert_eq!(
                sm_frame_quality_u8(
                    std::ptr::null(),
                    32,
                    32,
                    32,
                    out.as_mut_ptr()
                ),
                0
            );
            let img = vec![0u8; 16];
            assert_eq!(
                sm_frame_quality_u8(img.as_ptr(), 1, 1, 1, out.as_mut_ptr()),
                0,
                "1x1 crop is empty (int(0.25) == int(0.75) == 0) -> invalid"
            );
            assert_eq!(
                sm_frame_quality_u8(img.as_ptr(), 32, 32, 16, out.as_mut_ptr()),
                0,
                "stride < width -> invalid"
            );
            assert_eq!(
                sm_frame_quality_u8(img.as_ptr(), 32, 32, 32, std::ptr::null_mut()),
                0
            );
        }
    }
}
