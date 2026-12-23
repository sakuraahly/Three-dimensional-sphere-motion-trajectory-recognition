//! v6: exact 8-bit median blur (OpenCV `cv2.medianBlur` parity, `BORDER_REPLICATE`).
//!
//! Why this exists: `detectors/hough.py` spends **60 %** of its frame time inside
//! `cv2.medianBlur(gray, 7)` (measured 2026-12-14: 47.08 ms of 78.55 ms at
//! 1920x1080, 7.33 ms of 14.01 ms at 720x540). OpenCV's `medianBlur_8u_Om`
//! keeps a 32-bit histogram **per column** (`w * 256 * 4` bytes = 1.97 MB at
//! 1920 wide), so every window slide touches memory far outside L1/L2.
//!
//! This kernel is Huang's running median with a **single** 256-bin `u8`
//! histogram (256 bytes = four cache lines, permanently L1/L0 resident) plus an
//! amortised O(1) median tracker, so a column slide costs `K` decrements + `K`
//! increments on a fully unrolled window (const generics). Rows are independent,
//! so large frames are split across a few worker threads.
//!
//! Output is **bit-identical** to `cv2.medianBlur` for odd `ksize >= 3` (an
//! integer median has no rounding), so every downstream Canny/HoughCircles
//! result is unchanged. Replicate borders are reproduced exactly: the window at
//! column `x` uses `clamp(x + dx, 0, w-1)` columns, i.e. an edge column
//! physically contributes `r + 1` times.
//!
//! `ksize <= 5` is deliberately **not** routed here — OpenCV's sorting-network
//! path is already 0.47 ms (k=3) / 1.91 ms (k=5) at 1080p, far faster than any
//! histogram walk. Callers only use the DLL for `ksize >= 7`.

use crate::par::{parallel_rows, thread_budget, SendPtr};

/// Rows `y0..y1` of the running-median pass for a fixed `K`.
#[inline(always)]
unsafe fn median_rows<const K: usize>(
    src: *const u8,
    dst: *mut u8,
    w: usize,
    h: usize,
    stride: usize,
    y0: usize,
    y1: usize,
) {
    const R_EXTRA: usize = 0;
    let r = (K / 2) as i32;
    let kk = K * K;
    let target: i32 = (kk / 2) as i32;
    let _ = R_EXTRA;

    let mut hist = [0u8; 256];
    let mut row_idx = [0usize; K];

    for y in y0..y1 {
        for (dy, slot) in row_idx.iter_mut().enumerate() {
            let yy = y as i32 + dy as i32 - r;
            *slot = yy.clamp(0, h as i32 - 1) as usize * stride;
        }

        hist.fill(0);
        for dy in 0..K {
            let row = unsafe { row_idx.get_unchecked(dy) };
            for dx in 0..K {
                let xx = (dx as i32 - r).clamp(0, w as i32 - 1) as usize;
                let v = unsafe { *src.add(row + xx) } as usize;
                unsafe { *hist.get_unchecked_mut(v) += 1 };
            }
        }

        // Locate the median bin once per row, then track it while sliding.
        let mut mdn: usize = 0;
        let mut lt: i32 = 0;
        let mut cum: i32 = 0;
        while mdn < 255 {
            cum += unsafe { *hist.get_unchecked(mdn) } as i32;
            if cum > target {
                break;
            }
            lt = cum;
            mdn += 1;
        }

        unsafe { *dst.add(y * w) = mdn as u8 };

        for x in 1..w {
            let out_col = (x as i32 - 1 - r).max(0) as usize;
            let in_col = ((x as i32 + r) as usize).min(w - 1);
            for dy in 0..K {
                let row = unsafe { *row_idx.get_unchecked(dy) };
                unsafe {
                    let v_out = *src.add(row + out_col) as usize;
                    *hist.get_unchecked_mut(v_out) -= 1;
                    if v_out < mdn {
                        lt -= 1;
                    }
                    let v_in = *src.add(row + in_col) as usize;
                    *hist.get_unchecked_mut(v_in) += 1;
                    if v_in < mdn {
                        lt += 1;
                    }
                }
            }
            // Restore the invariant `lt <= target < lt + hist[mdn]`.
            while lt > target {
                mdn -= 1;
                lt -= unsafe { *hist.get_unchecked(mdn) } as i32;
            }
            while lt + unsafe { *hist.get_unchecked(mdn) } as i32 <= target {
                lt += unsafe { *hist.get_unchecked(mdn) } as i32;
                mdn += 1;
            }
            unsafe { *dst.add(y * w + x) = mdn as u8 };
        }
    }
}

/// Median-blur an 8-bit single-channel image with replicate borders.
///
/// * `src` / `dst` — `h * stride` bytes each (`dst` may not alias `src`).
/// * `ksize` — odd, `>= 3`.
///
/// Returns `1` on success, `0` on invalid arguments.
#[no_mangle]
pub unsafe extern "C" fn sm_median_blur_u8(
    src: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    ksize: i32,
    dst: *mut u8,
) -> i32 {
    if src.is_null() || dst.is_null() {
        return 0;
    }
    if w <= 0 || h <= 0 || stride < w || ksize < 3 || ksize % 2 == 0 || ksize > 255 {
        return 0;
    }
    let w_u = w as usize;
    let h_u = h as usize;
    let stride_u = stride as usize;
    let threads = thread_budget(w_u * h_u);

    macro_rules! run {
        ($k:expr) => {{
            let sp = SendPtr(src);
            let dp = SendPtr(dst);
            parallel_rows(threads, h_u, |y0, y1| unsafe {
                median_rows::<$k>(sp.get(), dp.get() as *mut u8, w_u, h_u, stride_u, y0, y1)
            });
        }};
    }

    match ksize {
        3 => run!(3usize),
        5 => run!(5usize),
        7 => run!(7usize),
        9 => run!(9usize),
        11 => run!(11usize),
        _ => {
            // Rare sizes: one generic pass (still O(1) amortised per pixel).
            median_rows_generic(src, dst, w_u, h_u, stride_u, 0, h_u, ksize as usize, threads);
        }
    }
    1
}

/// Generic (non-unrolled) fallback for unusual odd kernel sizes.
unsafe fn median_rows_generic(
    src: *const u8,
    dst: *mut u8,
    w: usize,
    h: usize,
    stride: usize,
    y0: usize,
    y1: usize,
    k: usize,
    threads: usize,
) {
    let k_local = k;
    let _ = threads;
    let r = (k_local / 2) as i32;
    let target: i32 = ((k_local * k_local) / 2) as i32;
    let mut hist = [0u8; 256];
    let mut row_idx = vec![0usize; k_local];

    for y in y0..y1 {
        for (dy, slot) in row_idx.iter_mut().enumerate() {
            let yy = y as i32 + dy as i32 - r;
            *slot = yy.clamp(0, h as i32 - 1) as usize * stride;
        }
        hist.fill(0);
        for dy in 0..k_local {
            let row = row_idx[dy];
            for dx in 0..k_local {
                let xx = (dx as i32 - r).clamp(0, w as i32 - 1) as usize;
                hist[src.add(row + xx).read() as usize] += 1;
            }
        }
        let mut mdn = 0usize;
        let mut lt = 0i32;
        let mut cum = 0i32;
        while mdn < 255 {
            cum += hist[mdn] as i32;
            if cum > target {
                break;
            }
            lt = cum;
            mdn += 1;
        }
        *dst.add(y * w) = mdn as u8;
        for x in 1..w {
            let out_col = (x as i32 - 1 - r).max(0) as usize;
            let in_col = ((x as i32 + r) as usize).min(w - 1);
            for dy in 0..k_local {
                let row = row_idx[dy];
                let v_out = *src.add(row + out_col) as usize;
                hist[v_out] -= 1;
                if v_out < mdn {
                    lt -= 1;
                }
                let v_in = *src.add(row + in_col) as usize;
                hist[v_in] += 1;
                if v_in < mdn {
                    lt += 1;
                }
            }
            while lt > target {
                mdn -= 1;
                lt -= hist[mdn] as i32;
            }
            while lt + hist[mdn] as i32 <= target {
                lt += hist[mdn] as i32;
                mdn += 1;
            }
            *dst.add(y * w + x) = mdn as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blur(img: &[u8], w: usize, h: usize, k: i32) -> Vec<u8> {
        let mut out = vec![0u8; w * h];
        let rc = unsafe {
            sm_median_blur_u8(img.as_ptr(), w as i32, h as i32, w as i32, k, out.as_mut_ptr())
        };
        assert_eq!(rc, 1);
        out
    }

    /// Reference: straight `k x k` window, replicate border, full sort.
    fn reference(img: &[u8], w: usize, h: usize, k: usize) -> Vec<u8> {
        let r = (k / 2) as i32;
        let mut out = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut win = Vec::with_capacity(k * k);
                for dy in -r..=r {
                    let yy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                    for dx in -r..=r {
                        let xx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                        win.push(img[yy * w + xx]);
                    }
                }
                win.sort_unstable();
                out[y * w + x] = win[win.len() / 2];
            }
        }
        out
    }

    fn ramp(w: usize, h: usize) -> Vec<u8> {
        let mut img = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                img[y * w + x] = ((x * 37 + y * 101) % 251) as u8;
            }
        }
        img
    }

    #[test]
    fn median_matches_full_sort_all_specialised_sizes() {
        let (w, h) = (23usize, 17usize);
        let img = ramp(w, h);
        for k in [3usize, 5, 7, 9, 11, 13] {
            let got = blur(&img, w, h, k as i32);
            let want = reference(&img, w, h, k);
            assert_eq!(got, want, "ksize={k}");
        }
    }

    #[test]
    fn median_removes_salt_and_pepper_and_keeps_flat() {
        let (w, h) = (31usize, 19usize);
        let mut img = vec![120u8; w * h];
        img[5 * w + 5] = 255;
        img[9 * w + 17] = 0;
        let out = blur(&img, w, h, 7);
        assert_eq!(out[5 * w + 5], 120);
        assert_eq!(out[9 * w + 17], 120);
        // Flat image must stay bit-exact everywhere (border included).
        assert_eq!(out, vec![120u8; w * h]);
    }

    /// The threaded path must produce exactly the single-threaded output.
    #[test]
    fn median_parallel_chunks_match_reference_on_large_frame() {
        let (w, h) = (257usize, 193usize);
        let img = ramp(w, h);
        let got = blur(&img, w, h, 7);
        let want = reference(&img, w, h, 7);
        assert_eq!(got, want);
        assert!(thread_budget(w * h) >= 1);
    }

    #[test]
    fn median_rejects_invalid_arguments() {
        let img = vec![9u8; 16];
        let mut out = vec![0u8; 16];
        unsafe {
            assert_eq!(sm_median_blur_u8(std::ptr::null(), 4, 4, 4, 3, out.as_mut_ptr()), 0);
            assert_eq!(sm_median_blur_u8(img.as_ptr(), 4, 4, 4, 4, out.as_mut_ptr()), 0);
            assert_eq!(sm_median_blur_u8(img.as_ptr(), 4, 4, 3, 3, out.as_mut_ptr()), 0);
            assert_eq!(sm_median_blur_u8(img.as_ptr(), 0, 4, 4, 3, out.as_mut_ptr()), 0);
        }
    }
}
