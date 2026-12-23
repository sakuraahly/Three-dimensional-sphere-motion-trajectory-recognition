//! v6: two remaining NumPy hot spots in the metallic-ball textured branch.
//!
//! Profiled 2026-12-14 on a 720x540 frame (`detectors/metal.py`):
//!
//! * `_interior_smoothness` — the interesting part is one division of two means
//!   over two full-frame boolean masks, but NumPy has to materialise `d²`
//!   (`float32`, 1.5 MB), an `inner` mask and an `outer` mask (390 kB each) plus
//!   two fancy-index gathers. Measured 2.2 ms; this kernel is one pass with no
//!   temporaries (~0.25 ms). It runs twice per highlight candidate.
//! * `np.percentile(gray, 99.5)` — a full sort of 388 800 `uint8` values
//!   (1.0–1.5 ms). A 256-bin histogram gives the **exact** same value (the data
//!   are integers, so `a[lo] + frac*(a[hi]-a[lo])` is reproducible bit for bit).

/// `mean(energy[inner]) / (mean(energy[outer]) + 1e-6)` for the annulus pair
/// `metal._interior_smoothness` uses.
///
/// `inner` is `d <= 0.82*r`, `outer` is `1.15*r <= d <= 1.6*r` (all radii
/// squared-compared, `d` measured from `(cx, cy)` in pixel units).
///
/// Returns `1` and writes the ratio, or `0` when the arguments are invalid or
/// either region has fewer than 20 pixels (the Python reference returns `1.0`
/// in that case, i.e. "treat as not smooth, reject").
#[no_mangle]
pub unsafe extern "C" fn sm_ring_energy_ratio(
    energy: *const f32,
    w: i32,
    h: i32,
    cx: f64,
    cy: f64,
    radius: f64,
    out_ratio: *mut f64,
) -> i32 {
    if energy.is_null() || out_ratio.is_null() {
        return 0;
    }
    if w <= 0 || h <= 0 || !cx.is_finite() || !cy.is_finite() {
        return 0;
    }
    if !radius.is_finite() || radius <= 0.0 {
        return 0;
    }
    let r_in = 0.82 * radius;
    let r_out_lo = 1.15 * radius;
    let r_out_hi = 1.6 * radius;
    let in2 = r_in * r_in;
    let out_lo2 = r_out_lo * r_out_lo;
    let out_hi2 = r_out_hi * r_out_hi;

    // Only the annulus bounding box can contain samples; clip it to the frame.
    let x0 = (cx - r_out_hi).floor().max(0.0) as usize;
    let x1 = ((cx + r_out_hi).ceil() as i64 + 1).min(w as i64).max(0) as usize;
    let y0 = (cy - r_out_hi).floor().max(0.0) as usize;
    let y1 = ((cy + r_out_hi).ceil() as i64 + 1).min(h as i64).max(0) as usize;
    if x1 <= x0 || y1 <= y0 {
        return 0;
    }

    let mut sum_in = 0.0f64;
    let mut n_in: u64 = 0;
    let mut sum_out = 0.0f64;
    let mut n_out: u64 = 0;
    for y in y0..y1 {
        let dy = y as f64 - cy;
        let dy2 = dy * dy;
        let row = energy.add(y * w as usize);
        for x in x0..x1 {
            let dx = x as f64 - cx;
            let d2 = dx * dx + dy2;
            if d2 <= in2 {
                sum_in += *row.add(x) as f64;
                n_in += 1;
            } else if d2 >= out_lo2 && d2 <= out_hi2 {
                sum_out += *row.add(x) as f64;
                n_out += 1;
            }
        }
    }
    if n_in < 20 || n_out < 20 {
        return 0;
    }
    let mean_in = sum_in / n_in as f64;
    let mean_out = sum_out / n_out as f64;
    *out_ratio = mean_in / (mean_out + 1e-6);
    1
}

/// Exact `np.percentile(uint8_image, q)` for a single quantile `q` in `0..=100`.
///
/// NumPy converts the integers to `float64`, sorts, then linearly interpolates
/// `a[lo] + frac * (a[hi] - a[lo])` at `rank = (n-1) * q/100`. Because the data
/// are integers a 256-bin histogram recovers `a[lo]` and `a[hi]` exactly, so the
/// result is bit-identical — no sort, no 3 MB float64 copy.
///
/// Returns `1` on success, `0` on invalid arguments / empty image.
#[no_mangle]
pub unsafe extern "C" fn sm_u8_percentile(
    gray: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    q: f64,
    out_value: *mut f64,
) -> i32 {
    if gray.is_null() || out_value.is_null() {
        return 0;
    }
    if w <= 0 || h <= 0 || stride < w || !q.is_finite() || !(0.0..=100.0).contains(&q) {
        return 0;
    }
    let w_u = w as usize;
    let h_u = h as usize;
    let stride_u = stride as usize;

    let mut hist = [0u64; 256];
    for y in 0..h_u {
        let row = gray.add(y * stride_u);
        for x in 0..w_u {
            hist[*row.add(x) as usize] += 1;
        }
    }
    let n: u64 = (w_u as u64) * (h_u as u64);
    let rank = (n - 1) as f64 * (q / 100.0);
    let lo_rank = rank.floor() as u64;
    let hi_rank = rank.ceil() as u64;

    let mut cum: u64 = 0;
    let mut lo_v = 0u32;
    let mut hi_v = 0u32;
    let mut have_lo = false;
    for (v, &c) in hist.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let next = cum + c;
        if !have_lo && next > lo_rank {
            lo_v = v as u32;
            have_lo = true;
        }
        if next > hi_rank {
            hi_v = v as u32;
            break;
        }
        cum = next;
    }
    if !have_lo {
        return 0;
    }
    let frac = rank - lo_rank as f64;
    *out_value = lo_v as f64 + frac * (hi_v as f64 - lo_v as f64);
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_ratio(energy: &[f32], w: usize, h: usize, cx: f64, cy: f64, r: f64) -> Option<f64> {
        let mut si = 0.0f64;
        let mut ni = 0u64;
        let mut so = 0.0f64;
        let mut no = 0u64;
        for y in 0..h {
            for x in 0..w {
                let dx = x as f64 - cx;
                let dy = y as f64 - cy;
                let d2 = dx * dx + dy * dy;
                let e = energy[y * w + x] as f64;
                if d2 <= (0.82 * r) * (0.82 * r) {
                    si += e;
                    ni += 1;
                } else if d2 >= (1.15 * r) * (1.15 * r) && d2 <= (1.6 * r) * (1.6 * r) {
                    so += e;
                    no += 1;
                }
            }
        }
        if ni < 20 || no < 20 {
            return None;
        }
        Some((si / ni as f64) / (so / no as f64 + 1e-6))
    }

    #[test]
    fn ring_energy_ratio_matches_reference() {
        let (w, h) = (120usize, 100usize);
        let mut energy = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                energy[y * w + x] = ((x * 7 + y * 13) % 97) as f32 * 0.5;
            }
        }
        for (cx, cy, r) in [(60.0, 50.0, 18.0), (61.7, 48.3, 12.5), (10.0, 10.0, 6.0)] {
            let want = reference_ratio(&energy, w, h, cx, cy, r);
            let mut got = 0.0f64;
            let rc = unsafe {
                sm_ring_energy_ratio(energy.as_ptr(), w as i32, h as i32, cx, cy, r, &mut got)
            };
            match want {
                Some(want) => {
                    assert_eq!(rc, 1, "cx={cx} cy={cy} r={r}");
                    assert!((got - want).abs() < 1e-9, "got={got} want={want}");
                }
                None => assert_eq!(rc, 0, "expected insufficient sampling"),
            }
        }
    }

    #[test]
    fn percentile_matches_numpy_rule() {
        let (w, h) = (37usize, 29usize);
        let mut img = vec![0u8; w * h];
        for (i, v) in img.iter_mut().enumerate() {
            *v = ((i * 41 + 7) % 251) as u8;
        }
        let mut sorted: Vec<u8> = img.clone();
        sorted.sort_unstable();
        for q in [0.0, 0.5, 50.0, 85.0, 99.5, 100.0] {
            let rank = (sorted.len() - 1) as f64 * q / 100.0;
            let lo = rank.floor() as usize;
            let hi = rank.ceil() as usize;
            let frac = rank - lo as f64;
            let want = sorted[lo] as f64 + frac * (sorted[hi] as f64 - sorted[lo] as f64);
            let mut got = 0.0f64;
            let rc = unsafe {
                sm_u8_percentile(img.as_ptr(), w as i32, h as i32, w as i32, q, &mut got)
            };
            assert_eq!(rc, 1);
            assert!((got - want).abs() < 1e-12, "q={q} got={got} want={want}");
        }
    }

    #[test]
    fn percentile_edge_cases() {
        let img = vec![200u8; 16];
        let mut v = 0.0f64;
        assert_eq!(unsafe { sm_u8_percentile(img.as_ptr(), 4, 4, 4, 99.5, &mut v) }, 1);
        assert!((v - 200.0).abs() < 1e-12);
        unsafe {
            assert_eq!(sm_u8_percentile(std::ptr::null(), 4, 4, 4, 50.0, &mut v), 0);
            assert_eq!(sm_u8_percentile(img.as_ptr(), 0, 4, 4, 50.0, &mut v), 0);
            assert_eq!(sm_u8_percentile(img.as_ptr(), 4, 4, 4, 101.0, &mut v), 0);
            let e = vec![0f32; 16];
            assert_eq!(sm_ring_energy_ratio(e.as_ptr(), 4, 4, 2.0, 2.0, 1.0, &mut v), 0);
        }
    }
}
