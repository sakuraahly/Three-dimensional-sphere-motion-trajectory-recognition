//! v6: metallic-detector background helpers (`detectors/metal.py`).
//!
//! Two hot spots measured 2026-12-14 on the textured 1080p bench frame at the
//! detector's own 1280x720 working resolution:
//!
//! * `_background_color` → `np.median` over ~228 000 border pixels x 3 channels
//!   (a full sort per channel);
//! * the "solid background" foreground mask → `frame.astype(np.int16)` +
//!   `abs` + `astype(np.float32) ** 2` + `sum(axis=2)` + `sqrt` + compare, i.e.
//!   four full-frame temporaries (3.7 MB, 3.7 MB, 14.7 MB, 3.7 MB).
//!
//! Both kernels reproduce the NumPy/Python semantics **bit-exactly**, including
//! the duplicated corner pixels in the border sample and NumPy's even-length
//! median averaging rule.

/// Median BGR colour of the four border bands, matching `metal._background_color`.
///
/// The Python reference concatenates `img[:band, :]`, `img[-band:, :]`,
/// `img[:, :band]`, `img[:, -band:]` — corners therefore appear in **both** the
/// horizontal and the vertical band, and this kernel reproduces that multiset
/// exactly (its size is `2*band*(w+h)`, always even, so NumPy averages the two
/// middle order statistics).
///
/// Returns `1` on success (writing `out[0..3] = (B, G, R)` as `f32`), `0` on
/// invalid arguments.
#[no_mangle]
pub unsafe extern "C" fn sm_bg_median_bgr(
    bgr: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    band: i32,
    out: *mut f64,
) -> i32 {
    if bgr.is_null() || out.is_null() {
        return 0;
    }
    if w <= 0 || h <= 0 || stride < w * 3 || band <= 0 || band > h || band > w {
        return 0;
    }
    let w_u = w as usize;
    let h_u = h as usize;
    let stride_u = stride as usize;
    let b_u = band as usize;

    let mut hist = [[0u32; 256]; 3];
    let mut n: u32 = 0;

    #[inline(always)]
    unsafe fn push(hist: &mut [[u32; 256]; 3], p: *const u8, n: &mut u32) {
        *hist[0].get_unchecked_mut(*p as usize) += 1;
        *hist[1].get_unchecked_mut(*p.add(1) as usize) += 1;
        *hist[2].get_unchecked_mut(*p.add(2) as usize) += 1;
        *n += 1;
    }

    // Horizontal bands: full rows.
    for y in 0..b_u {
        let row_top = bgr.add(y * stride_u);
        let row_bot = bgr.add((h_u - 1 - y) * stride_u);
        for x in 0..w_u {
            push(&mut hist, row_top.add(x * 3), &mut n);
            push(&mut hist, row_bot.add(x * 3), &mut n);
        }
    }
    // Vertical bands: full columns (corners counted a second time, on purpose).
    for x in 0..b_u {
        let col_l = bgr.add(x * 3);
        let col_r = bgr.add((w_u - 1 - x) * 3);
        for y in 0..h_u {
            push(&mut hist, col_l.add(y * stride_u), &mut n);
            push(&mut hist, col_r.add(y * stride_u), &mut n);
        }
    }

    if n == 0 {
        return 0;
    }
    // NumPy `median` for an even count averages the two middle order statistics.
    let lo_rank = (n as usize - 1) / 2;
    let hi_rank = n as usize / 2;
    for ch in 0..3 {
        let mut cum = 0usize;
        let mut lo_v = 0u32;
        let mut hi_v = 0u32;
        let mut got_lo = false;
        let hc = &hist[ch];
        for (v, &c) in hc.iter().enumerate() {
            if c == 0 {
                continue;
            }
            let next = cum + c as usize;
            if !got_lo && next > lo_rank {
                lo_v = v as u32;
                got_lo = true;
            }
            if next > hi_rank {
                hi_v = v as u32;
                break;
            }
            cum = next;
        }
        *out.add(ch) = 0.5 * (lo_v as f64 + hi_v as f64);
    }
    1
}

/// Foreground mask = `sqrt(sum((pixel - bg)^2)) > thresh`, one pass, no temporaries.
///
/// Matches `metal._from_solid_background` exactly:
/// `diff = |int16(pixel) - rint(bg)|`, `dist = sqrt(sum(diff.astype(f32)**2, axis=2))`
/// evaluated in `float32` with NumPy's left-to-right channel accumulation
/// (`(b*b + g*g) + r*r`), then `dist > SOLID_DIFF_MIN` → `255`, else `0`.
///
/// `bg_b/bg_g/bg_r` must already be `np.rint`-ed to integers by the caller so
/// the (banker's) rounding happens in exactly one place.
///
/// Returns `1` on success, `0` on invalid arguments.
#[no_mangle]
pub unsafe extern "C" fn sm_solid_diff_mask(
    bgr: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    bg_b: i32,
    bg_g: i32,
    bg_r: i32,
    thresh: f64,
    out_mask: *mut u8,
) -> i32 {
    if bgr.is_null() || out_mask.is_null() {
        return 0;
    }
    if w <= 0 || h <= 0 || stride < w * 3 || !thresh.is_finite() {
        return 0;
    }
    let w_u = w as usize;
    let h_u = h as usize;
    let stride_u = stride as usize;
    let t = thresh as f32;

    for y in 0..h_u {
        let row = bgr.add(y * stride_u);
        let orow = out_mask.add(y * w_u);
        for x in 0..w_u {
            let p = row.add(x * 3);
            let db = (*p as i32 - bg_b).abs() as f32;
            let dg = (*p.add(1) as i32 - bg_g).abs() as f32;
            let dr = (*p.add(2) as i32 - bg_r).abs() as f32;
            let sum = (db * db + dg * dg) + dr * dr;
            *orow.add(x) = if sum.sqrt() > t { 255 } else { 0 };
        }
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Straight transcription of `metal._background_color`.
    fn reference_bg(img: &[u8], w: usize, h: usize, band: usize) -> [f64; 3] {
        let mut px: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let at = |x: usize, y: usize, c: usize| img[(y * w + x) * 3 + c] as f32;
        for c in 0..3 {
            for band_rows in [0..band, (h - band)..h] {
                for y in band_rows {
                    for x in 0..w {
                        px[c].push(at(x, y, c));
                    }
                }
            }
            for band_cols in [0..band, (w - band)..w] {
                for x in band_cols {
                    for y in 0..h {
                        px[c].push(at(x, y, c));
                    }
                }
            }
        }
        let mut out = [0.0f64; 3];
        for c in 0..3 {
            px[c].sort_by(|a, b| a.partial_cmp(b).unwrap());
            let n = px[c].len();
            out[c] = 0.5 * (px[c][(n - 1) / 2] as f64 + px[c][n / 2] as f64);
        }
        out
    }

    #[test]
    fn bg_median_matches_reference_including_corner_double_count() {
        let (w, h) = (13usize, 11usize);
        let mut img = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                img[i] = ((x * 17 + y * 5) % 256) as u8;
                img[i + 1] = ((x * 3 + y * 29) % 256) as u8;
                img[i + 2] = ((x * 41 + y * 7) % 256) as u8;
            }
        }
        for band in [1usize, 2, 3] {
            let want = reference_bg(&img, w, h, band);
            let mut got = [0.0f64; 3];
            let rc = unsafe {
                sm_bg_median_bgr(img.as_ptr(), w as i32, h as i32, (w * 3) as i32, band as i32,
                                 got.as_mut_ptr())
            };
            assert_eq!(rc, 1);
            assert_eq!(got, want, "band={band}");
        }
    }

    fn reference_mask(img: &[u8], w: usize, h: usize, bg: [i32; 3], t: f32) -> Vec<u8> {
        let mut out = vec![0u8; w * h];
        for i in 0..(w * h) {
            let mut sum = 0f32;
            for c in 0..3 {
                let d = (img[i * 3 + c] as i32 - bg[c]).abs() as f32;
                sum += d * d;
            }
            out[i] = if sum.sqrt() > t { 255 } else { 0 };
        }
        out
    }

    #[test]
    fn solid_diff_mask_matches_reference() {
        let (w, h) = (9usize, 7usize);
        let mut img = vec![0u8; w * h * 3];
        for (i, v) in img.iter_mut().enumerate() {
            *v = ((i * 53 + 7) % 256) as u8;
        }
        let bg = [100, 110, 120];
        let mut got = vec![0u8; w * h];
        let rc = unsafe {
            sm_solid_diff_mask(img.as_ptr(), w as i32, h as i32, (w * 3) as i32,
                               bg[0], bg[1], bg[2], 28.0, got.as_mut_ptr())
        };
        assert_eq!(rc, 1);
        assert_eq!(got, reference_mask(&img, w, h, bg, 28.0));
    }

    #[test]
    fn solid_helpers_reject_invalid_arguments() {
        let img = vec![0u8; 12];
        let mut out = [0.0f64; 3];
        let mut mask = vec![0u8; 4];
        unsafe {
            assert_eq!(sm_bg_median_bgr(std::ptr::null(), 2, 2, 6, 1, out.as_mut_ptr()), 0);
            assert_eq!(sm_bg_median_bgr(img.as_ptr(), 2, 2, 6, 3, out.as_mut_ptr()), 0);
            assert_eq!(sm_solid_diff_mask(img.as_ptr(), 2, 2, 4, 0, 0, 0, 1.0, mask.as_mut_ptr()), 0);
            assert_eq!(sm_solid_diff_mask(img.as_ptr(), 2, 2, 6, 0, 0, 0, f64::NAN, mask.as_mut_ptr()), 0);
        }
    }
}
