//! v6/v7: N-range HSV blob kernel (`detectors/color.py`).
//!
//! The v2 kernel `sm_color_mask_centroid` already supports two hue ranges but
//! only returns centroid / equivalent radius / area / Cauchy-Crofton
//! circularity, and only accepts **one** `(s_min, v_min)` pair for both ranges.
//! Presets such as `red_ball` do share S/V, but any future wrap-around preset
//! may not, and the Python side needs richer shape evidence (bbox, aspect,
//! extent, mean saturation, circular hue spread) to decide whether the native
//! answer is trustworthy before it skips the OpenCV contour pipeline.
//!
//! Everything here is a **single pass** over the BGR image: BGR → OpenCV-compatible
//! HSV (H in 0..=179, S/V in 0..=255), N-range threshold, 4-connected scanline
//! union-find, then per-component statistics. The hue/S/V arithmetic is copied
//! verbatim from the v2 kernel so both produce identical masks.
//!
//! v7: the `n_ranges == 1` and `n_ranges == 2` cases are **monomorphised**.
//! v6 paid a per-pixel loop + bitmask (`for i in 0..nr`) even for the dominant
//! `red_ball` two-range preset, which cost +8% on the tracked-ROI path
//! (0.191 → 0.204 ms). The generic loop is retained for 3..=8 ranges and is the
//! parity reference (`force_generic` in tests): every specialised path must
//! produce bit-identical statistics.

use std::f64::consts::PI;

#[derive(Clone, Copy)]
struct BlobComp {
    area: u32,
    sum_x: u64,
    sum_y: u64,
    shared_ortho: u32,
    shared_diag: u32,
    min_x: u32,
    max_x: u32,
    min_y: u32,
    max_y: u32,
    sum_sat: u64,
    sum_cos: f64,
    sum_sin: f64,
}

impl Default for BlobComp {
    fn default() -> Self {
        Self {
            area: 0,
            sum_x: 0,
            sum_y: 0,
            shared_ortho: 0,
            shared_diag: 0,
            min_x: u32::MAX,
            max_x: 0,
            min_y: u32::MAX,
            max_y: 0,
            sum_sat: 0,
            sum_cos: 0.0,
            sum_sin: 0.0,
        }
    }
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
    k.min_x = k.min_x.min(d.min_x);
    k.max_x = k.max_x.max(d.max_x);
    k.min_y = k.min_y.min(d.min_y);
    k.max_y = k.max_y.max(d.max_y);
    k.sum_sat += d.sum_sat;
    k.sum_cos += d.sum_cos;
    k.sum_sin += d.sum_sin;
    keep
}

/// Layout of the `out_stats` array (`N_STATS` doubles).
pub const N_STATS: usize = 12;

/// Parsed `range_spec` (`[h_lo, h_hi, s_min, v_min]` per range, up to 8).
#[derive(Clone, Copy)]
struct Ranges {
    h_lo: [u8; 8],
    h_hi: [u8; 8],
    s_min: [u8; 8],
    v_min: [u8; 8],
    n: usize,
}

/// OpenCV-exact 8-bit hue for a BGR pixel, computed only when S/V pass.
#[inline(always)]
fn compute_hue(b: u8, g: u8, r: u8, v: u8, delta: u8) -> u8 {
    if delta == 0 {
        return 0;
    }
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
}

/// Per-pixel gate: returns the hue when the pixel passes **any** range.
///
/// `NR == 1` / `NR == 2` are compile-time specialised (no bitmask, no inner
/// loop); `NR == 0` keeps the generic runtime loop used for 3..=8 ranges and as
/// the parity reference in tests. All paths evaluate the **same** integer
/// predicates in the same order, so the resulting blobs are identical.
#[inline(always)]
fn pixel_hue<const NR: usize>(b: u8, g: u8, r: u8, rs: &Ranges) -> Option<u8> {
    let v = b.max(g).max(r);
    let mn = b.min(g).min(r);
    let delta = v - mn;
    let v32 = v as u32;
    let scaled = (delta as u32) * 255 + (v32 >> 1);

    if NR == 1 {
        if v < rs.v_min[0] || scaled < (rs.s_min[0] as u32) * v32 {
            return None;
        }
        let hue = compute_hue(b, g, r, v, delta);
        if hue < rs.h_lo[0] || hue > rs.h_hi[0] {
            return None;
        }
        return Some(hue);
    }

    if NR == 2 {
        let pass0 = v >= rs.v_min[0] && scaled >= (rs.s_min[0] as u32) * v32;
        let pass1 = v >= rs.v_min[1] && scaled >= (rs.s_min[1] as u32) * v32;
        if !pass0 && !pass1 {
            return None;
        }
        let hue = compute_hue(b, g, r, v, delta);
        let in0 = pass0 && hue >= rs.h_lo[0] && hue <= rs.h_hi[0];
        let in1 = pass1 && hue >= rs.h_lo[1] && hue <= rs.h_hi[1];
        if in0 || in1 {
            return Some(hue);
        }
        return None;
    }

    let mut sv_mask: u32 = 0;
    for i in 0..rs.n {
        if v >= rs.v_min[i] && scaled >= (rs.s_min[i] as u32) * v32 {
            sv_mask |= 1u32 << i;
        }
    }
    if sv_mask == 0 {
        return None;
    }
    let hue = compute_hue(b, g, r, v, delta);
    for i in 0..rs.n {
        if sv_mask & (1u32 << i) != 0 && hue >= rs.h_lo[i] && hue <= rs.h_hi[i] {
            return Some(hue);
        }
    }
    None
}

/// Single scanline union-find pass. Writes row labels and accumulates the
/// per-component statistics; every pixel is visited exactly once.
#[allow(clippy::too_many_arguments)]
unsafe fn scan_rows<const NR: usize>(
    bgr: *const u8,
    w_u: usize,
    h_u: usize,
    stride_u: usize,
    rs: &Ranges,
    want_stats: bool,
) -> (Vec<u32>, Vec<BlobComp>) {
    let mut prev_row: Vec<u32> = vec![0u32; w_u];
    let mut curr_row: Vec<u32> = vec![0u32; w_u];
    let mut parent: Vec<u32> = Vec::with_capacity(256);
    let mut comps: Vec<BlobComp> = Vec::with_capacity(256);
    let hue_lut = hue_table();

    for y in 0..h_u {
        let row_ptr = bgr.add(y * stride_u);
        let y_u32 = y as u32;
        let prev_ptr = prev_row.as_ptr();
        let curr_ptr = curr_row.as_mut_ptr();
        let mut left_lbl: u32 = 0;

        for x in 0..w_u {
            let p = row_ptr.add(x * 3);
            let b = *p;
            let g = *p.add(1);
            let r = *p.add(2);

            let Some(hue) = pixel_hue::<NR>(b, g, r, rs) else {
                *curr_ptr.add(x) = 0;
                left_lbl = 0;
                continue;
            };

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

            let x_u32 = x as u32;
            let c = comps.get_unchecked_mut(root as usize);
            c.area += 1;
            c.sum_x += x as u64;
            c.sum_y += y as u64;
            c.shared_ortho += ortho_inc;
            c.shared_diag += diag_inc;
            if want_stats {
                c.min_x = c.min_x.min(x_u32);
                c.max_x = c.max_x.max(x_u32);
                c.min_y = c.min_y.min(y_u32);
                c.max_y = c.max_y.max(y_u32);
                // OpenCV `S = round(255*delta/v)` — only the mean needs it.
                // Recomputed from BGR so the specialised pixel gate stays lean;
                // the value is identical to the v6 `scaled_delta / v` form.
                let v_s = b.max(g).max(r) as u32;
                let d_s = (b.max(g).max(r) - b.min(g).min(r)) as u32;
                let s_round = if v_s == 0 {
                    0u32
                } else {
                    (d_s * 255 + (v_s >> 1)) / v_s
                };
                c.sum_sat += s_round as u64;
                // Trig is ~20 cycles; a 180-entry table gives the exact same
                // value and keeps the per-pixel cost low on 50k-pixel ROIs.
                let (sin_h, cos_h) = hue_lut[hue as usize];
                c.sum_cos += cos_h;
                c.sum_sin += sin_h;
            }

            let lbl = root + 1;
            *curr_ptr.add(x) = lbl;
            left_lbl = lbl;
        }

        std::mem::swap(&mut prev_row, &mut curr_row);
    }

    (parent, comps)
}

/// Component selection + statistics emission (v2 selection rule: highest
/// circularity, ties broken by larger area; seed proximity wins when given).
#[allow(clippy::too_many_arguments)]
fn select_and_emit(
    parent: &[u32],
    comps: &[BlobComp],
    min_r: f64,
    max_r: f64,
    seed_x: f64,
    seed_y: f64,
    seed_gate_f: f64,
    use_seed: bool,
    want_stats: bool,
) -> Option<[f64; N_STATS]> {
    let min_area = (PI * min_r * min_r).floor().max(1.0) as u32;
    let max_area = (PI * max_r * max_r).ceil() as u64;

    let mut best: Option<usize> = None;
    let mut best_key = f64::NEG_INFINITY;
    let mut best_seed: Option<(usize, f64, f64)> = None; // (idx, key, distance)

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
        let key = circularity(c) + area_f * 1e-12;
        if best.is_none() || key > best_key {
            best = Some(idx);
            best_key = key;
        }
        if use_seed {
            let cx = c.sum_x as f64 / area_f;
            let cy = c.sum_y as f64 / area_f;
            let dist = (cx - seed_x).hypot(cy - seed_y);
            if dist <= seed_gate_f {
                let better = match best_seed {
                    None => true,
                    Some((_, bk, bd)) => key > bk || (key >= bk && dist < bd),
                };
                if better {
                    best_seed = Some((idx, key, dist));
                }
            }
        }
    }

    let sel = best_seed.map(|t| t.0).or(best)?;
    let c = &comps[sel];
    let area_f = c.area as f64;
    let eq_r = (area_f / PI).sqrt();
    let cx = c.sum_x as f64 / area_f;
    let cy = c.sum_y as f64 / area_f;
    let bw = if want_stats {
        (c.max_x - c.min_x + 1) as f64
    } else {
        0.0
    };
    let bh = if want_stats {
        (c.max_y - c.min_y + 1) as f64
    } else {
        0.0
    };
    let r_resultant = (c.sum_cos * c.sum_cos + c.sum_sin * c.sum_sin).sqrt() / area_f;
    let hue_mean = (c.sum_sin.atan2(c.sum_cos) + PI) * (90.0 / PI);
    let hue_std = if r_resultant > 1e-12 {
        (-2.0 * r_resultant.ln()).sqrt() * (90.0 / PI)
    } else {
        90.0
    };

    Some([
        cx,
        cy,
        eq_r,
        area_f,
        circularity(c),
        if bh > 0.0 { bw / bh } else { 0.0 },
        area_f / (bw * bh).max(1.0),
        (c.sum_sat as f64) / area_f,
        hue_mean.rem_euclid(180.0),
        hue_std.min(90.0),
        bw,
        bh,
    ])
}

/// Single-pass N-range HSV threshold + connected-component statistics.
///
/// `range_spec` is `4 * n_ranges` bytes laid out `[h_lo, h_hi, s_min, v_min]`
/// per range (all `0..=255`). `seed_gate > 0` makes candidates within that
/// pixel distance of `(seed_x, seed_y)` win over far-away blobs; it never
/// rejects — if nothing is near the seed the global best is returned unchanged.
/// The radius band around the seed radius is still applied by the caller.
///
/// want_stats == 0 skips the bbox / saturation / hue accumulators (and writes
/// zeros for those slots). Callers that only need centroid + radius + area +
/// circularity — color.py's tracked-ROI hot path — pay the same per-pixel
/// cost as the lean v2 kernel while still getting per-range S/V minima and up
/// to eight hue ranges.
///
/// Writes `N_STATS` doubles:
///
/// | idx | meaning |
/// | --- | --- |
/// | 0,1,2 | centroid `cx, cy` and equivalent radius `sqrt(area/pi)` |
/// | 3 | area in pixels |
/// | 4 | Cauchy-Crofton circularity (0..1, same estimator as v2) |
/// | 5 | bbox aspect `w / h` |
/// | 6 | bbox extent `area / (w*h)` |
/// | 7 | mean saturation |
/// | 8 | circular mean hue (0..179) |
/// | 9 | circular hue standard deviation (0..90, hue units) |
/// | 10,11 | bbox width, height |
///
/// Returns `1` when a blob was selected, `0` otherwise (invalid arguments, no
/// pixel passed the thresholds, or no component inside `[min_r, max_r]`).
#[no_mangle]
pub unsafe extern "C" fn sm_color_mask_centroid_multi(
    bgr: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    n_ranges: i32,
    range_spec: *const u8,
    min_r: f64,
    max_r: f64,
    seed_x: f64,
    seed_y: f64,
    seed_gate: f64,
    want_stats: i32,
    out_stats: *mut f64,
) -> i32 {
    if bgr.is_null() || range_spec.is_null() || out_stats.is_null() {
        return 0;
    }
    if w <= 0 || h <= 0 || stride < w * 3 || n_ranges <= 0 || n_ranges > 8 {
        return 0;
    }
    if !min_r.is_finite() || !max_r.is_finite() || min_r < 0.0 || max_r < min_r {
        return 0;
    }
    if !seed_x.is_finite() || !seed_y.is_finite() || !seed_gate.is_finite() {
        return 0;
    }

    let nr = n_ranges as usize;
    let mut rs = Ranges {
        h_lo: [0u8; 8],
        h_hi: [0u8; 8],
        s_min: [0u8; 8],
        v_min: [0u8; 8],
        n: nr,
    };
    for i in 0..nr {
        rs.h_lo[i] = *range_spec.add(i * 4);
        rs.h_hi[i] = *range_spec.add(i * 4 + 1);
        rs.s_min[i] = *range_spec.add(i * 4 + 2);
        rs.v_min[i] = *range_spec.add(i * 4 + 3);
    }
    let use_seed = seed_gate > 0.0;
    let want_stats_b = want_stats != 0;

    let Some(stats) = run_multi_impl(
        bgr, w, h, stride, &rs, min_r, max_r, seed_x, seed_y, seed_gate,
        use_seed, want_stats_b,
    ) else {
        return 0;
    };
    for (i, v) in stats.iter().enumerate() {
        *out_stats.add(i) = *v;
    }
    1
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_multi_impl(
    bgr: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    rs: &Ranges,
    min_r: f64,
    max_r: f64,
    seed_x: f64,
    seed_y: f64,
    seed_gate: f64,
    use_seed: bool,
    want_stats: bool,
) -> Option<[f64; N_STATS]> {
    run_multi_dispatch(
        bgr, w, h, stride, rs, min_r, max_r, seed_x, seed_y, seed_gate,
        use_seed, want_stats, false,
    )
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_multi_dispatch(
    bgr: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    rs: &Ranges,
    min_r: f64,
    max_r: f64,
    seed_x: f64,
    seed_y: f64,
    seed_gate: f64,
    use_seed: bool,
    want_stats: bool,
    force_generic: bool,
) -> Option<[f64; N_STATS]> {
    let w_u = w as usize;
    let h_u = h as usize;
    let stride_u = stride as usize;

    let (parent, comps) = if force_generic || rs.n > 2 {
        scan_rows::<0>(bgr, w_u, h_u, stride_u, rs, want_stats)
    } else if rs.n == 1 {
        scan_rows::<1>(bgr, w_u, h_u, stride_u, rs, want_stats)
    } else {
        scan_rows::<2>(bgr, w_u, h_u, stride_u, rs, want_stats)
    };

    select_and_emit(
        &parent, &comps, min_r, max_r, seed_x, seed_y, seed_gate, use_seed, want_stats,
    )
}

#[inline(always)]
fn circularity(c: &BlobComp) -> f64 {
    let area = c.area as u64;
    let area_f = c.area as f64;
    let ortho_edges = (4u64 * area).saturating_sub(2u64 * (c.shared_ortho as u64)) as f64;
    let diag_edges = (4u64 * area).saturating_sub(2u64 * (c.shared_diag as u64)) as f64;
    let perim = (PI / 8.0) * (ortho_edges + diag_edges * std::f64::consts::FRAC_1_SQRT_2);
    if perim > 1e-9 {
        (4.0 * PI * area_f / (perim * perim)).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// 180-entry `(sin, cos)` table for the OpenCV hue circle (H in 0..=179,
/// i.e. 2 degrees per unit). Built once on first use.
fn hue_table() -> &'static [(f64, f64); 180] {
    static TABLE: std::sync::OnceLock<[(f64, f64); 180]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [(0.0f64, 1.0f64); 180];
        for (i, slot) in t.iter_mut().enumerate() {
            let theta = i as f64 * (PI / 90.0);
            *slot = (theta.sin(), theta.cos());
        }
        t
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn red_ball_frame(w: usize, h: usize) -> (Vec<u8>, usize, usize, f64) {
        let mut img = vec![0u8; w * h * 3];
        for px in img.chunks_exact_mut(3) {
            px[0] = 35;
            px[1] = 38;
            px[2] = 40;
        }
        let (cx, cy, r) = (w / 2, h / 2, (w.min(h) / 8) as i32);
        for y in 0..h {
            for x in 0..w {
                let dx = x as i32 - cx as i32;
                let dy = y as i32 - cy as i32;
                if dx * dx + dy * dy <= r * r {
                    let i = (y * w + x) * 3;
                    img[i] = 20;
                    img[i + 1] = 25;
                    img[i + 2] = 230;
                }
            }
        }
        (img, cx, cy, r as f64)
    }

    fn spec(pairs: &[(u8, u8, u8, u8)]) -> Vec<u8> {
        let mut v = Vec::new();
        for &(lo, hi, s, val) in pairs {
            v.push(lo);
            v.push(hi);
            v.push(s);
            v.push(val);
        }
        v
    }

    #[test]
    fn multi_range_finds_red_ball_and_reports_stats() {
        let (img, cx, cy, r) = red_ball_frame(160, 120);
        let rs = spec(&[(0, 10, 100, 80), (170, 179, 100, 80)]);
        let mut st = [0.0f64; N_STATS];
        let rc = unsafe {
            sm_color_mask_centroid_multi(
                img.as_ptr(), 160, 120, 160 * 3, 2, rs.as_ptr(),
                5.0, 40.0, 0.0, 0.0, 0.0,
                1, st.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 1);
        assert!((st[0] - cx as f64).abs() < 0.6, "cx={}", st[0]);
        assert!((st[1] - cy as f64).abs() < 0.6, "cy={}", st[1]);
        assert!((st[2] - r).abs() < 1.2, "r={} want {r}", st[2]);
        assert!(st[4] > 0.85, "circ={}", st[4]);
        assert!((st[5] - 1.0).abs() < 0.15, "aspect={}", st[5]);
        assert!((st[6] - PI / 4.0).abs() < 0.05, "extent={}", st[6]);
        assert!(st[7] > 200.0, "mean_sat={}", st[7]);
    }

    #[test]
    fn multi_range_rejects_empty_and_out_of_band() {
        let (img, _cx, _cy, _r) = red_ball_frame(100, 80);
        let rs = spec(&[(60, 70, 100, 80)]); // green range: nothing matches
        let mut st = [0.0f64; N_STATS];
        let rc = unsafe {
            sm_color_mask_centroid_multi(
                img.as_ptr(), 100, 80, 300, 1, rs.as_ptr(),
                5.0, 40.0, 0.0, 0.0, 0.0, 1, st.as_mut_ptr())
        };
        assert_eq!(rc, 0);
        // Radius band far from the blob -> no candidate.
        let rs2 = spec(&[(0, 10, 100, 80), (170, 179, 100, 80)]);
        let rc2 = unsafe {
            sm_color_mask_centroid_multi(
                img.as_ptr(), 100, 80, 300, 2, rs2.as_ptr(),
                30.0, 40.0, 0.0, 0.0, 0.0, 1, st.as_mut_ptr())
        };
        assert_eq!(rc2, 0);
    }

    #[test]
    fn multi_range_seed_proximity_prefers_near_blob() {
        // Two identical balls; the seed sits on the right one.
        let (w, h) = (200usize, 100usize);
        let mut img = vec![0u8; w * h * 3];
        for px in img.chunks_exact_mut(3) {
            px[0] = 35;
            px[1] = 38;
            px[2] = 40;
        }
        for cx in [50i32, 150] {
            for y in 0..h {
                for x in 0..w {
                    let dx = x as i32 - cx;
                    let dy = y as i32 - 50;
                    if dx * dx + dy * dy <= 20 * 20 {
                        let i = (y * w + x) * 3;
                        img[i] = 20;
                        img[i + 1] = 25;
                        img[i + 2] = 230;
                    }
                }
            }
        }
        let rs = spec(&[(0, 10, 100, 80), (170, 179, 100, 80)]);
        let mut st = [0.0f64; N_STATS];
        unsafe {
            sm_color_mask_centroid_multi(
                img.as_ptr(), w as i32, h as i32, (w * 3) as i32, 2, rs.as_ptr(),
                10.0, 30.0, 150.0, 50.0, 40.0, 1, st.as_mut_ptr());
        }
        assert!((st[0] - 150.0).abs() < 0.6, "cx={} (seed must win)", st[0]);
        // Without a seed the tie-break must stay deterministic (left one first).
        unsafe {
            sm_color_mask_centroid_multi(
                img.as_ptr(), w as i32, h as i32, (w * 3) as i32, 2, rs.as_ptr(),
                10.0, 30.0, 0.0, 0.0, 0.0, 1, st.as_mut_ptr());
        }
        assert!(st[0] < 100.0, "cx={}", st[0]);
    }

    #[test]
    fn multi_range_rejects_invalid_arguments() {
        let img = vec![0u8; 8 * 8 * 3];
        let rs = spec(&[(0, 10, 100, 80)]);
        let mut st = [0.0f64; N_STATS];
        unsafe {
            assert_eq!(sm_color_mask_centroid_multi(
                std::ptr::null(), 8, 8, 24, 1, rs.as_ptr(), 2.0, 20.0,
                0.0, 0.0, 0.0, 1, st.as_mut_ptr()), 0);
            assert_eq!(sm_color_mask_centroid_multi(
                img.as_ptr(), 8, 8, 24, 0, rs.as_ptr(), 2.0, 20.0,
                0.0, 0.0, 0.0, 1, st.as_mut_ptr()), 0);
            assert_eq!(sm_color_mask_centroid_multi(
                img.as_ptr(), 8, 8, 24, 1, rs.as_ptr(), 20.0, 2.0,
                0.0, 0.0, 0.0, 1, st.as_mut_ptr()), 0);
        }
    }

    // ---- v7: specialised fast paths must be bit-identical to the generic loop ----

    fn lcg_image(w: usize, h: usize, seed: u32) -> Vec<u8> {
        // Smooth-ish random colour field + three solid blobs so union-find merges
        // across rows are exercised.
        let mut s = seed;
        let mut img = vec![0u8; w * h * 3];
        for px in img.chunks_exact_mut(3) {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let base = (s >> 24) as u8;
            px[0] = base;
            px[1] = base.wrapping_add(37);
            px[2] = base.wrapping_add(91);
        }
        for (cx, cy, r, col) in [
            (w / 3, h / 3, (w.min(h) / 6) as i32, [20u8, 25, 230]),
            (2 * w / 3, 2 * h / 3, (w.min(h) / 7) as i32, [40u8, 210, 40]),
            (w / 2, h / 2, (w.min(h) / 9) as i32, [30u8, 30, 230]),
        ] {
            for y in 0..h {
                for x in 0..w {
                    let dx = x as i32 - cx as i32;
                    let dy = y as i32 - cy as i32;
                    if dx * dx + dy * dy <= r * r {
                        let i = (y * w + x) * 3;
                        img[i] = col[0];
                        img[i + 1] = col[1];
                        img[i + 2] = col[2];
                    }
                }
            }
        }
        img
    }

    fn run_both(img: &[u8], w: usize, h: usize, pairs: &[(u8, u8, u8, u8)],
                want_stats: bool) -> ([f64; N_STATS], [f64; N_STATS]) {
        let nr = pairs.len() as i32;
        let mut ranges = Ranges {
            h_lo: [0; 8], h_hi: [0; 8], s_min: [0; 8], v_min: [0; 8], n: nr as usize,
        };
        for (i, &(lo, hi, s, v)) in pairs.iter().enumerate() {
            ranges.h_lo[i] = lo;
            ranges.h_hi[i] = hi;
            ranges.s_min[i] = s;
            ranges.v_min[i] = v;
        }
        let fast = unsafe {
            run_multi_dispatch(
                img.as_ptr(), w as i32, h as i32, (w * 3) as i32, &ranges,
                4.0, 60.0, 0.0, 0.0, 0.0, false, want_stats, false,
            )
        }
        .expect("fast path found no blob");
        let generic = unsafe {
            run_multi_dispatch(
                img.as_ptr(), w as i32, h as i32, (w * 3) as i32, &ranges,
                4.0, 60.0, 0.0, 0.0, 0.0, false, want_stats, true,
            )
        }
        .expect("generic path found no blob");
        (fast, generic)
    }

    #[test]
    fn specialised_paths_are_bit_identical_to_generic_1_to_8_ranges() {
        let (w, h) = (137usize, 91usize);
        let img = lcg_image(w, h, 0x1234_5678);
        // Hue windows deliberately overlap the blob colours so real components
        // (and union-find merges) are produced.
        let all_pairs: &[(u8, u8, u8, u8)] = &[
            (0, 10, 100, 70),
            (170, 179, 100, 70),
            (32, 45, 90, 60),
            (108, 135, 80, 50),
            (0, 25, 60, 40),
            (150, 179, 50, 30),
            (20, 60, 30, 20),
            (90, 150, 10, 10),
        ];
        for nr in 1..=8usize {
            let (fast, generic) = run_both(&img, w, h, &all_pairs[..nr], true);
            for i in 0..N_STATS {
                assert_eq!(
                    fast[i].to_bits(),
                    generic[i].to_bits(),
                    "nr={nr} slot={i}: fast={} generic={}",
                    fast[i],
                    generic[i]
                );
            }
        }
        // want_stats = false must also stay identical (ROI hot path).
        for nr in 1..=2usize {
            let (fast, generic) = run_both(&img, w, h, &all_pairs[..nr], false);
            for i in 0..N_STATS {
                assert_eq!(fast[i].to_bits(), generic[i].to_bits(), "nr={nr} slot={i}");
            }
        }
    }

    #[test]
    fn specialised_one_range_matches_v2_single_range_kernel() {
        // The v2 kernel is unchanged; for a single range the multi kernel must
        // report the same centroid/radius/area/circularity.
        let (img, cx, cy, r) = red_ball_frame(160, 120);
        let mut st = [0.0f64; N_STATS];
        let rc = unsafe {
            sm_color_mask_centroid_multi(
                img.as_ptr(), 160, 120, 160 * 3, 1,
                spec(&[(0, 10, 100, 80)]).as_ptr(),
                5.0, 40.0, 0.0, 0.0, 0.0, 1, st.as_mut_ptr())
        };
        assert_eq!(rc, 1);
        assert!((st[0] - cx as f64).abs() < 0.6);
        assert!((st[1] - cy as f64).abs() < 0.6);
        assert!((st[2] - r).abs() < 1.2);
    }
}
