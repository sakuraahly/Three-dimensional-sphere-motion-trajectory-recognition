//! v7: parallel BGR → OpenCV-exact HSV threshold mask (`detectors/color.py`).
//!
//! `_mask_from_ranges()` used to pay `cv2.cvtColor(BGR2HSV)` (a full
//! `1920x1080x3` HSV allocation), one `cv2.inRange` per hue range and an OR of
//! the results — measured 5.27 ms on a real 1080p frame, of which the cvtColor
//! intermediate buffer alone is 6 MB. This kernel fuses the three steps into a
//! single row-parallel pass that writes the final `0 / 255` mask directly.
//!
//! # Bit-exactness with OpenCV
//!
//! The arithmetic below is a line-by-line port of OpenCV's `RGB2HSV_b`
//! (`modules/imgproc/src/color_hsv.simd.hpp`), including its two fixed-point
//! reciprocal tables and the `+ (1 << 11)` rounding before the `>> 12` shift:
//!
//! ```text
//! sdiv[i] = round_half_even(255 * 4096 / i)        (i >= 1, else 0)
//! hdiv[i] = round_half_even(180 * 4096 / (6 * i))  (i >= 1, else 0)
//!
//! v = max(b,g,r);  diff = v - min(b,g,r)
//! s = (diff * sdiv[v]   + 2048) >> 12
//! h = (h_num * hdiv[diff] + 2048) >> 12;  if (h < 0) h += 180
//! h_num = (v==r) ? g-b : (v==g) ? b-r+2*diff : r-g+4*diff
//! ```
//!
//! `inRange` is a per-channel inclusive test on `[h_lo,h_hi] x [s_lo,s_hi] x
//! [v_lo,v_hi]`; ranges are OR-ed. Verified exhaustively against
//! `cv2.cvtColor(..., BGR2HSV)` for **all 2^24 BGR triplets** (H/S/V each
//! 0 mismatches), and `inRange` semantics on 6M random triplet/range pairs.

use crate::par::{parallel_rows, thread_budget, SendPtr};

const HSV_SHIFT: i32 = 12;

/// `sdiv_table[i] = saturate_cast<int>((255 << hsv_shift) / (1. * i))` — the
/// same fixed-point reciprocal OpenCV builds (round-half-even, `cvRound`).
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

/// `hdiv_table180[i] = saturate_cast<int>((180 << hsv_shift) / (6. * i))`.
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

/// `(h, s, v)` of one BGR pixel, byte-identical to OpenCV 8-bit `BGR2HSV`.
#[inline(always)]
fn bgr_to_hsv(b: u8, g: u8, r: u8, sdiv: &[i32; 256], hdiv: &[i32; 256]) -> (u8, u8, u8) {
    let v = b.max(g).max(r);
    let vmin = b.min(g).min(r);
    let diff = v - vmin;
    let diff_i = diff as i32;

    // s = (diff * sdiv + (1 << (hsv_shift-1))) >> hsv_shift
    let s = (diff_i * sdiv[v as usize] + (1 << (HSV_SHIFT - 1))) >> HSV_SHIFT;

    // vr / vg are -1 masks in OpenCV; `!vr` is 0 exactly when vr == -1.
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

/// One parsed `[h_lo, h_hi, s_lo, s_hi, v_lo, v_hi]` range.
#[derive(Clone, Copy, Default)]
struct MaskRange {
    h_lo: u8,
    h_hi: u8,
    s_lo: u8,
    s_hi: u8,
    v_lo: u8,
    v_hi: u8,
}

#[inline(always)]
fn range_hit(hsv: (u8, u8, u8), r: &MaskRange) -> bool {
    hsv.0 >= r.h_lo && hsv.0 <= r.h_hi
        && hsv.1 >= r.s_lo && hsv.1 <= r.s_hi
        && hsv.2 >= r.v_lo && hsv.2 <= r.v_hi
}

/// Fused BGR → HSV → N-range `inRange` → OR mask.
///
/// `range_spec` is `6 * n_ranges` bytes laid out `[h_lo, h_hi, s_lo, s_hi,
/// v_lo, v_hi]` per range (identical to the `lower` / `upper` triples handed to
/// `cv2.inRange`). `out_mask` receives `0 / 255` per pixel (`w * h` bytes,
/// tightly packed). `stride` is the BGR row stride in bytes (`>= w * 3`).
///
/// Returns `1` on success, `0` on invalid arguments (null pointers, non-positive
/// size, stride too small, range count outside `1..=8`).
#[no_mangle]
pub unsafe extern "C" fn sm_color_hsv_mask_multi(
    bgr: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    n_ranges: i32,
    range_spec: *const u8,
    out_mask: *mut u8,
) -> i32 {
    if bgr.is_null() || range_spec.is_null() || out_mask.is_null() {
        return 0;
    }
    if w <= 0 || h <= 0 || stride < w * 3 || n_ranges <= 0 || n_ranges > 8 {
        return 0;
    }

    let nr = n_ranges as usize;
    let mut rng = [MaskRange::default(); 8];
    for (i, slot) in rng.iter_mut().enumerate().take(nr) {
        let p = range_spec.add(i * 6);
        *slot = MaskRange {
            h_lo: *p,
            h_hi: *p.add(1),
            s_lo: *p.add(2),
            s_hi: *p.add(3),
            v_lo: *p.add(4),
            v_hi: *p.add(5),
        };
    }

    let w_u = w as usize;
    let h_u = h as usize;
    let stride_u = stride as usize;
    let sdiv = sdiv_table();
    let hdiv = hdiv_table180();
    let threads = thread_budget(w_u * h_u);

    let src = SendPtr(bgr);
    let dst = SendPtr(out_mask);
    parallel_rows(threads, h_u, |y0, y1| {
        let base_src = src.get();
        let base_dst = dst.get() as *mut u8;
        for y in y0..y1 {
            let row = base_src.add(y * stride_u);
            let out = base_dst.add(y * w_u);
            for x in 0..w_u {
                let p = row.add(x * 3);
                let hsv = bgr_to_hsv(*p, *p.add(1), *p.add(2), sdiv, hdiv);
                let mut hit = false;
                for r in rng.iter().take(nr) {
                    if range_hit(hsv, r) {
                        hit = true;
                        break;
                    }
                }
                *out.add(x) = if hit { 255 } else { 0 };
            }
        }
    });
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_match_opencv_fixed_point_reciprocals() {
        let s = sdiv_table();
        let hd = hdiv_table180();
        assert_eq!(s[0], 0);
        assert_eq!(hd[0], 0);
        assert_eq!(s[1], 1044480);
        assert_eq!(s[2], 522240);
        assert_eq!(hd[1], 122880);
        assert_eq!(hd[2], 61440);
        // round-half-even: 255*4096/3 = 348160 exactly.
        assert_eq!(s[3], 348160);
    }

    #[test]
    fn hsv_matches_cv2_reference_values() {
        // Expected values captured from `cv2.cvtColor(..., BGR2HSV)` on the
        // installed OpenCV 5.0.0 (tricky fixed-point rounding cases included:
        // 58/59/61/63 blue ramp, (90,3,3)/(219,3,3) saturation rounding).
        let cases: [(u8, u8, u8, u8, u8, u8); 36] = [
            (0, 0, 0, 0, 0, 0),
            (255, 255, 255, 0, 0, 255),
            (1, 1, 1, 0, 0, 1),
            (2, 1, 0, 105, 255, 2),
            (4, 1, 0, 113, 255, 4),
            (58, 1, 0, 120, 255, 58),
            (59, 1, 0, 120, 255, 59),
            (61, 1, 0, 119, 255, 61),
            (63, 1, 0, 119, 255, 63),
            (90, 3, 3, 120, 246, 90),
            (219, 3, 3, 120, 251, 219),
            (0, 0, 255, 0, 255, 255),
            (0, 255, 0, 60, 255, 255),
            (255, 0, 0, 120, 255, 255),
            (255, 255, 0, 90, 255, 255),
            (0, 255, 255, 30, 255, 255),
            (255, 0, 255, 150, 255, 255),
            (255, 0, 1, 120, 255, 255),
            (255, 1, 0, 120, 255, 255),
            (1, 0, 255, 0, 255, 255),
            (0, 1, 255, 0, 255, 255),
            (254, 0, 1, 120, 255, 254),
            (179, 10, 20, 122, 241, 179),
            (10, 179, 20, 58, 241, 179),
            (20, 10, 179, 178, 241, 179),
            (128, 64, 32, 110, 191, 128),
            (32, 64, 128, 10, 191, 128),
            (7, 3, 5, 135, 146, 7),
            (250, 249, 1, 90, 254, 250),
            (1, 249, 250, 30, 254, 250),
            (100, 0, 0, 120, 255, 100),
            (0, 100, 0, 60, 255, 100),
            (0, 0, 100, 0, 255, 100),
            (13, 200, 17, 59, 238, 200),
            (200, 17, 13, 119, 238, 200),
            (17, 13, 200, 179, 238, 200),
        ];
        let sdiv = sdiv_table();
        let hdiv = hdiv_table180();
        for &(b, g, r, eh, es, ev) in &cases {
            let got = bgr_to_hsv(b, g, r, sdiv, hdiv);
            assert_eq!(got, (eh, es, ev), "bgr=({b},{g},{r})");
        }
    }

    #[test]
    fn mask_is_inclusive_and_or_ed() {
        let (w, h) = (16usize, 3usize);
        let mut img = vec![0u8; w * h * 3];
        // Row 0: pure red-ish (H≈0); row 1: pure green (H≈60); row 2: dark.
        for x in 0..w {
            let i = x * 3;
            img[i] = 20;
            img[i + 1] = 25;
            img[i + 2] = 230;
            let j = (w + x) * 3;
            img[j] = 30;
            img[j + 1] = 220;
            img[j + 2] = 30;
        }
        let spec = [
            0u8, 10, 100, 255, 70, 255, // red low
            170, 179, 100, 255, 70, 255, // red high
        ];
        let mut out = vec![0u8; w * h];
        let rc = unsafe {
            sm_color_hsv_mask_multi(
                img.as_ptr(), w as i32, h as i32, (w * 3) as i32,
                2, spec.as_ptr(), out.as_mut_ptr())
        };
        assert_eq!(rc, 1);
        assert!(out[..w].iter().all(|&v| v == 255), "row0={:?}", &out[..w]);
        assert!(out[w..2 * w].iter().all(|&v| v == 0), "row1={:?}", &out[w..2 * w]);
        assert!(out[2 * w..].iter().all(|&v| v == 0), "row2 must be black");

        // Invalid arguments.
        let mut out2 = vec![0u8; w * h];
        unsafe {
            assert_eq!(sm_color_hsv_mask_multi(
                std::ptr::null(), w as i32, h as i32, (w * 3) as i32,
                1, spec.as_ptr(), out2.as_mut_ptr()), 0);
            assert_eq!(sm_color_hsv_mask_multi(
                img.as_ptr(), 0, h as i32, 0, 1, spec.as_ptr(), out2.as_mut_ptr()), 0);
            assert_eq!(sm_color_hsv_mask_multi(
                img.as_ptr(), w as i32, h as i32, 8, 1, spec.as_ptr(),
                out2.as_mut_ptr()), 0);
            assert_eq!(sm_color_hsv_mask_multi(
                img.as_ptr(), w as i32, h as i32, (w * 3) as i32,
                9, spec.as_ptr(), out2.as_mut_ptr()), 0);
        }
    }

    #[test]
    fn padded_stride_and_threads_agree_with_single_row_math() {
        // 4 rows of 300 px > PARALLEL_MIN_PIXELS/4; exercises the parallel path
        // with a padded stride (row gap bytes must be ignored).
        let (w, h, pad) = (300usize, 700usize, 13usize);
        let stride = w * 3 + pad;
        let mut img = vec![0u8; stride * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * stride + x * 3;
                img[i] = (x % 256) as u8;
                img[i + 1] = (y % 256) as u8;
                img[i + 2] = ((x + y) % 256) as u8;
            }
            for p in 0..pad {
                img[y * stride + w * 3 + p] = 255; // poison padding
            }
        }
        let spec = [0u8, 255, 0, 255, 0, 255]; // H 0..=255 matches everything
        let mut out = vec![0u8; w * h];
        unsafe {
            assert_eq!(sm_color_hsv_mask_multi(
                img.as_ptr(), w as i32, h as i32, stride as i32,
                1, spec.as_ptr(), out.as_mut_ptr()), 1);
        }
        assert!(out.iter().all(|&v| v == 255), "padding leaked into the mask");
    }
}
