//! v9: binary circle-blob / external-contour extractor (`color.py`, `motion.py`).
//!
//! `color.py::_detect_from_ranges` and `motion.py::detect` previously paid
//! `cv2.countNonZero(mask)` + `cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_NONE)`
//! + a Python loop over every contour calling `cv2.contourArea`,
//! `cv2.minEnclosingCircle`, `cv2.arcLength`, `fit_circle_robust` and
//! `radial_consistency` (measured `0.80-1.10 ms` at 1920x1080 for colour and
//! `~0.7-1 ms` for motion, plus Python overhead).
//!
//! This kernel does the whole job in one Rust call:
//!
//! 1. A single scanline **run-length** pass over the `{0, 255}` mask computes
//!    the exact nonzero pixel count (`countNonZero`) and 8-connected external
//!    components with scanline union-find.  Rows are scanned word-at-a-time so
//!    an empty 1080p mask costs ~0.1 ms.
//! 2. For components that could possibly pass the area / radius filters, the
//!    outer contour is traced with Moore-neighbour tracing.  On the digital
//!    disks / ellipses / rectangles that ball masks produce this reproduces the
//!    exact vertex set of OpenCV's `findContours(..., RETR_EXTERNAL,
//!    CHAIN_APPROX_NONE)` (verified exhaustively on synthetic masks in
//!    `selftest_highspeed.py` §XVII).
//! 3. Polygon `area` (shoelace), closed `perimeter`, `bbox`
//!    (`boundingRect`), `minEnclosingCircle`, polygon-centroid moments,
//!    `4*pi*area/perimeter^2` circularity, `area/(pi*r^2)` fill ratio,
//!    `fit_circle_robust` (3 rounds, 2-sigma trimming) and
//!    `radial_consistency` are computed on those contour vertices.  They match
//!    the OpenCV/Python pipeline closely enough that detection scores and
//!    gates are identical on real masks, without relaxing any threshold.
//!
//! Output layout (`BLOB_STATS` = 19 doubles per blob, see `_native_core.py`):
//!
//! | idx | field | meaning |
//! | --- | --- | --- |
//! | 0,1 | cx, cy | contour/moments centroid (fallback: MEC centre) |
//! | 2 | radius | `minEnclosingCircle` radius |
//! | 3 | area | `contourArea` (shoelace of outer contour) |
//! | 4 | perimeter | `arcLength(closed=True)` |
//! | 5..8 | bbox_x, bbox_y, bbox_w, bbox_h | `boundingRect` |
//! | 9 | circularity | `min(4*pi*area/perimeter^2, 1)` |
//! | 10 | fill_ratio | `area / (pi * radius^2)` |
//! | 11..13 | fit_cx, fit_cy, fit_radius | robust circle fit (npts>=5) |
//! | 14 | radial_consistency | contour radial consistency around fit circle |
//! | 15 | pixel_area | exact count of foreground pixels in the component |
//! | 16 | contour_npts | number of outer contour vertices |
//! | 17,18 | mec_cx, mec_cy | `minEnclosingCircle` centre |
//!
//! Return codes:
//! * `>= 0` — number of blobs written;
//! * `-1` — invalid arguments;
//! * `-2` — `max_out` is too small (caller retries larger / falls back);
//! * `-3` — optional contour point buffer is too small;
//! * `-4` — pathological contour trace overflow (caller falls back to OpenCV).

use std::f64::consts::PI;

use crate::circle::{fit_circle_robust_points, radial_consistency_slice};

/// Number of `f64` fields written per blob.
pub const BLOB_STATS: usize = 19;
pub const BLOB_CX: usize = 0;
pub const BLOB_CY: usize = 1;
pub const BLOB_RADIUS: usize = 2;
pub const BLOB_AREA: usize = 3;
pub const BLOB_PERIMETER: usize = 4;
pub const BLOB_BBOX_X: usize = 5;
pub const BLOB_BBOX_Y: usize = 6;
pub const BLOB_BBOX_W: usize = 7;
pub const BLOB_BBOX_H: usize = 8;
pub const BLOB_CIRCULARITY: usize = 9;
pub const BLOB_FILL_RATIO: usize = 10;
pub const BLOB_FIT_CX: usize = 11;
pub const BLOB_FIT_CY: usize = 12;
pub const BLOB_FIT_RADIUS: usize = 13;
pub const BLOB_RADIAL: usize = 14;
pub const BLOB_PIXEL_AREA: usize = 15;
pub const BLOB_CONTOUR_NPTS: usize = 16;
pub const BLOB_MEC_CX: usize = 17;
pub const BLOB_MEC_CY: usize = 18;

#[derive(Clone, Copy, Default)]
struct Run {
    y: u32,
    x0: u32,
    x1: u32,
    comp: u32,
}

#[derive(Clone, Copy)]
struct Comp {
    area: u64,
    sum_x: u64,
    sum_y: u64,
    min_x: u32,
    max_x: u32,
    min_y: u32,
    max_y: u32,
}

impl Default for Comp {
    fn default() -> Self {
        Self {
            area: 0,
            sum_x: 0,
            sum_y: 0,
            min_x: u32::MAX,
            max_x: 0,
            min_y: u32::MAX,
            max_y: 0,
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
fn uf_union(parent: &mut [u32], comps: &mut [Comp], a: u32, b: u32) -> u32 {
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
    k.min_x = k.min_x.min(d.min_x);
    k.max_x = k.max_x.max(d.max_x);
    k.min_y = k.min_y.min(d.min_y);
    k.max_y = k.max_y.max(d.max_y);
    keep
}

const ONES: u64 = 0x0101_0101_0101_0101;
const HIGHS: u64 = 0x8080_8080_8080_8080;

#[inline(always)]
fn has_zero_byte(v: u64) -> u64 {
    v.wrapping_sub(ONES) & !v & HIGHS
}

/// First index `>= x` and `< end` with a nonzero byte, or `end`.
#[inline]
fn find_nonzero(data: &[u8], mut x: usize, end: usize) -> usize {
    let ptr = data.as_ptr();
    while x + 8 <= end {
        let chunk = unsafe { (ptr.add(x) as *const u64).read_unaligned() };
        if chunk != 0 {
            break;
        }
        x += 8;
    }
    while x < end && data[x] == 0 {
        x += 1;
    }
    x
}

/// First index `>= x` and `< end` with a zero byte, or `end`.
#[inline]
fn find_zero(data: &[u8], mut x: usize, end: usize) -> usize {
    let ptr = data.as_ptr();
    while x + 8 <= end {
        let chunk = unsafe { (ptr.add(x) as *const u64).read_unaligned() };
        let z = has_zero_byte(chunk);
        if z != 0 {
            return x + (z.trailing_zeros() as usize >> 3);
        }
        x += 8;
    }
    while x < end && data[x] != 0 {
        x += 1;
    }
    x
}

// ---------------------------------------------------------------------------
// Moore-neighbour outer contour tracing (matches findContours RETR_EXTERNAL)
// ---------------------------------------------------------------------------
// Neighbour order is clockwise starting at North: N, NE, E, SE, S, SW, W, NW.
const DX: [i32; 8] = [0, 1, 1, 1, 0, -1, -1, -1];
const DY: [i32; 8] = [-1, -1, 0, 1, 1, 1, 0, -1];

#[inline(always)]
fn dir_index(dx: i32, dy: i32) -> usize {
    match (dx, dy) {
        (0, -1) => 0,
        (1, -1) => 1,
        (1, 0) => 2,
        (1, 1) => 3,
        (0, 1) => 4,
        (-1, 1) => 5,
        (-1, 0) => 6,
        (-1, -1) => 7,
        _ => 0,
    }
}

/// Trace the outer contour of the component on padded bitmap `bm` (`lw*lh`).
/// `(sx, sy)` must be the topmost-leftmost foreground pixel (1-based because
/// of the 1-pixel zero padding).  Coordinates are converted to global image
/// coordinates through `gx0 = comp.min_x - 1`, `gy0 = comp.min_y - 1`.
#[allow(clippy::too_many_arguments)]
fn trace_moore(
    bm: &[u8],
    lw: usize,
    lh: usize,
    sx: usize,
    sy: usize,
    gx0: i32,
    gy0: i32,
    pts: &mut Vec<(i32, i32)>,
) -> bool {
    pts.clear();
    let start = (sx as i32, sy as i32);
    let mut cur = start;
    let mut back = (sx as i32 - 1, sy as i32);
    pts.push((cur.0 + gx0, cur.1 + gy0));
    let max_steps = 4usize.saturating_mul(lw).saturating_mul(lh).saturating_add(16);
    let mut steps = 0usize;
    loop {
        let d0 = dir_index(back.0 - cur.0, back.1 - cur.1);
        let mut found = false;
        let mut next = cur;
        let mut next_back = back;
        for k in 1..=8usize {
            let d = (d0 + k) & 7;
            let nx = cur.0 + DX[d];
            let ny = cur.1 + DY[d];
            if nx < 0 || ny < 0 || nx >= lw as i32 || ny >= lh as i32 {
                continue;
            }
            if bm[(ny as usize) * lw + (nx as usize)] != 0 {
                let pd = (d0 + k - 1) & 7;
                next_back = (cur.0 + DX[pd], cur.1 + DY[pd]);
                next = (nx, ny);
                found = true;
                break;
            }
        }
        if !found {
            break;
        }
        back = next_back;
        cur = next;
        steps += 1;
        if cur == start {
            break;
        }
        pts.push((cur.0 + gx0, cur.1 + gy0));
        if steps > max_steps {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Smallest enclosing circle (Welzl / Nayuki deterministic incremental form)
// ---------------------------------------------------------------------------
#[derive(Clone, Copy)]
struct Circle {
    x: f64,
    y: f64,
    r: f64,
}

#[inline(always)]
fn in_circle(c: &Circle, p: (f64, f64)) -> bool {
    (p.0 - c.x).hypot(p.1 - c.y) <= c.r * (1.0 + 1e-12) + 1e-12
}

fn diameter_circle(a: (f64, f64), b: (f64, f64)) -> Circle {
    let cx = 0.5 * (a.0 + b.0);
    let cy = 0.5 * (a.1 + b.1);
    let r = 0.5 * (a.0 - b.0).hypot(a.1 - b.1);
    Circle { x: cx, y: cy, r }
}

fn circumcircle(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> Option<Circle> {
    let bx = b.0 - a.0;
    let by = b.1 - a.1;
    let cx = c.0 - a.0;
    let cy = c.1 - a.1;
    let d = 2.0 * (bx * cy - by * cx);
    if d.abs() < 1e-18 {
        return None;
    }
    let b2 = bx * bx + by * by;
    let c2 = cx * cx + cy * cy;
    let ux = (cy * b2 - by * c2) / d;
    let uy = (bx * c2 - cx * b2) / d;
    Some(Circle {
        x: a.0 + ux,
        y: a.1 + uy,
        r: ux.hypot(uy),
    })
}

#[inline(always)]
fn cross(p: (f64, f64), q: (f64, f64), r: (f64, f64)) -> f64 {
    (q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0)
}

fn circle_two_points(points: &[(f64, f64)], p: (f64, f64), q: (f64, f64)) -> Circle {
    let circ = diameter_circle(p, q);
    let mut left: Option<Circle> = None;
    let mut right: Option<Circle> = None;
    let mut left_cross = 0.0f64;
    let mut right_cross = 0.0f64;
    for &r in points {
        if in_circle(&circ, r) {
            continue;
        }
        let cr = cross(p, q, r);
        let Some(c) = circumcircle(p, q, r) else {
            continue;
        };
        if cr > 0.0 {
            let cc = cross(p, q, (c.x, c.y));
            if left.is_none() || cc > left_cross {
                left = Some(c);
                left_cross = cc;
            }
        } else if cr < 0.0 {
            let cc = cross(p, q, (c.x, c.y));
            if right.is_none() || cc < right_cross {
                right = Some(c);
                right_cross = cc;
            }
        }
    }
    match (left, right) {
        (None, None) => circ,
        (Some(l), None) => l,
        (None, Some(r)) => r,
        (Some(l), Some(r)) => {
            if l.r <= r.r { l } else { r }
        }
    }
}

fn circle_one_point(points: &[(f64, f64)], p: (f64, f64)) -> Circle {
    let mut c = Circle { x: p.0, y: p.1, r: 0.0 };
    for (i, &q) in points.iter().enumerate() {
        if !in_circle(&c, q) {
            c = if c.r == 0.0 {
                diameter_circle(p, q)
            } else {
                circle_two_points(&points[..=i], p, q)
            };
        }
    }
    c
}

fn min_enclosing_circle(pts: &[(f64, f64)]) -> Circle {
    if pts.is_empty() {
        return Circle { x: 0.0, y: 0.0, r: 0.0 };
    }
    // Deterministic shuffle (xorshift64) so worst-case contour ordering never
    // hits the quadratic path; the result is the unique MEC up to rounding.
    let mut shuffled: Vec<(f64, f64)> = pts.to_vec();
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15 ^ (pts.len() as u64);
    for i in (1..shuffled.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let j = (state % (i as u64 + 1)) as usize;
        shuffled.swap(i, j);
    }
    let mut c = Circle { x: 0.0, y: 0.0, r: 0.0 };
    for (i, &p) in shuffled.iter().enumerate() {
        if !in_circle(&c, p) {
            c = circle_one_point(&shuffled[..=i], p);
        }
    }
    c
}

/// Single-pass RLE union-find labeler + external contour statistics.
///
/// See module docs for argument/return contract.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn sm_binary_circle_blobs_u8(
    mask: *const u8,
    w: i32,
    h: i32,
    stride: i32,
    roi_x: i32,
    roi_y: i32,
    roi_w: i32,
    roi_h: i32,
    min_area: f64,
    max_area: f64,
    min_radius: f64,
    max_radius: f64,
    out_blobs: *mut f64,
    max_out: i32,
    out_total_nz: *mut i64,
    out_pts: *mut i32,
    pts_cap: i32,
    out_pt_offsets: *mut i32,
    out_pt_counts: *mut i32,
) -> i32 {
    if !out_total_nz.is_null() {
        *out_total_nz = 0;
    }
    if mask.is_null()
        || w <= 0
        || h <= 0
        || stride < w
        || roi_x < 0
        || roi_y < 0
        || roi_w < 0
        || roi_h < 0
        || roi_x.checked_add(roi_w).map_or(true, |v| v > w)
        || roi_y.checked_add(roi_h).map_or(true, |v| v > h)
        || max_out < 0
        || (max_out > 0 && out_blobs.is_null())
        || pts_cap < 0
        || !min_area.is_finite()
        || !max_area.is_finite()
        || !min_radius.is_finite()
        || !max_radius.is_finite()
        || min_area < 0.0
        || max_area < min_area
        || min_radius < 0.0
        || max_radius < min_radius
    {
        return -1;
    }
    if out_pts.is_null() && !out_pt_offsets.is_null() && pts_cap == 0 && max_out > 0 {
        // Harmless; offsets are only meaningful with a point buffer.
    }

    let w_u = w as usize;
    let stride_u = stride as usize;
    let rx0 = roi_x as usize;
    let rx1 = (roi_x + roi_w) as usize;
    let ry0 = roi_y as usize;
    let ry1 = (roi_y + roi_h) as usize;
    if rx1 <= rx0 || ry1 <= ry0 {
        return 0;
    }

    let mut runs: Vec<Run> = Vec::with_capacity(256);
    let mut parent: Vec<u32> = Vec::with_capacity(256);
    let mut comps: Vec<Comp> = Vec::with_capacity(256);
    let mut row_buf: Vec<(u32, u32)> = Vec::new();
    let mut prev_start = 0usize;
    let mut prev_end = 0usize;
    let mut total_nz: u64 = 0;

    for y in ry0..ry1 {
        let row = unsafe { std::slice::from_raw_parts(mask.add(y * stride_u), w_u) };
        row_buf.clear();
        let mut x = rx0;
        while x < rx1 {
            x = find_nonzero(row, x, rx1);
            if x >= rx1 {
                break;
            }
            let start = x;
            x = find_zero(row, x, rx1);
            row_buf.push((start as u32, x as u32));
            total_nz += (x - start) as u64;
        }
        if row_buf.is_empty() {
            prev_start = runs.len();
            prev_end = runs.len();
            continue;
        }
        let cur_start = runs.len();
        let mut j = prev_start;
        for &(x0, x1) in row_buf.iter() {
            while j < prev_end && runs[j].x1 < x0 {
                j += 1;
            }
            let mut cur_comp: Option<u32> = None;
            let mut k = j;
            while k < prev_end && runs[k].x0 <= x1 {
                let pc = uf_find(&mut parent, runs[k].comp);
                if let Some(cc) = cur_comp {
                    if cc != pc {
                        cur_comp = Some(uf_union(&mut parent, &mut comps, cc, pc));
                    }
                } else {
                    cur_comp = Some(pc);
                }
                k += 1;
            }
            let comp = match cur_comp {
                Some(c) => c,
                None => {
                    let id = comps.len() as u32;
                    parent.push(id);
                    comps.push(Comp::default());
                    id
                }
            };
            let len = (x1 - x0) as u64;
            let c = &mut comps[comp as usize];
            c.area += len;
            c.sum_x += ((x0 as u64 + x1 as u64 - 1) * len) >> 1;
            c.sum_y += (y as u64) * len;
            c.min_x = c.min_x.min(x0);
            c.max_x = c.max_x.max(x1 - 1);
            c.min_y = c.min_y.min(y as u32);
            c.max_y = c.max_y.max(y as u32);
            runs.push(Run {
                y: y as u32,
                x0,
                x1,
                comp,
            });
        }
        prev_start = cur_start;
        prev_end = runs.len();
    }

    if !out_total_nz.is_null() {
        *out_total_nz = total_nz as i64;
    }
    if total_nz == 0 || comps.is_empty() {
        return 0;
    }

    // ---- candidate roots (cheap bbox/radius prefilter before tracing) ------
    let mut cand_slot: Vec<i32> = vec![-1i32; comps.len()];
    let mut cand_roots: Vec<usize> = Vec::new();
    let unbounded = 1e29f64;
    for (idx, c) in comps.iter().enumerate() {
        if parent[idx] != idx as u32 || c.area == 0 {
            continue;
        }
        let bw = (c.max_x - c.min_x + 1) as f64;
        let bh = (c.max_y - c.min_y + 1) as f64;
        // contourArea <= bbox_area, so a bbox smaller than min_area is hopeless
        if bw * bh < min_area {
            continue;
        }
        let span_max = (bw - 1.0).max(bh - 1.0);
        // MEC radius of a point set spanning `span_max` is at least span_max/2
        if max_radius < unbounded && span_max * 0.5 > max_radius {
            continue;
        }
        // MEC radius of any set inside its bbox is at most bbox diagonal / 2
        if min_radius > 0.0 {
            let diag = ((bw - 1.0) * (bw - 1.0) + (bh - 1.0) * (bh - 1.0)).sqrt();
            if diag * 0.5 < min_radius {
                continue;
            }
        }
        cand_slot[idx] = cand_roots.len() as i32;
        cand_roots.push(idx);
    }
    if cand_roots.is_empty() {
        return 0;
    }

    // ---- bucket runs per candidate component (counting sort) -------------
    let n_cand = cand_roots.len();
    let mut counts: Vec<u32> = vec![0u32; n_cand];
    for run in runs.iter() {
        let root = uf_find(&mut parent, run.comp) as usize;
        let slot = cand_slot[root];
        if slot >= 0 {
            counts[slot as usize] += 1;
        }
    }
    let mut offsets: Vec<usize> = vec![0usize; n_cand + 1];
    for i in 0..n_cand {
        offsets[i + 1] = offsets[i] + counts[i] as usize;
    }
    let total_bucket = offsets[n_cand];
    let mut bucket: Vec<Run> = vec![Run::default(); total_bucket];
    let mut cursor: Vec<usize> = offsets[..n_cand].to_vec();
    for run in runs.iter() {
        let root = uf_find(&mut parent, run.comp) as usize;
        let slot = cand_slot[root];
        if slot >= 0 {
            let s = slot as usize;
            bucket[cursor[s]] = *run;
            cursor[s] += 1;
        }
    }

    let mut written: usize = 0usize;
    let mut capacity_overflow = false;
    let mut contour_overflow = false;
    let mut pt_offset: usize = 0usize;
    let mut contour: Vec<(i32, i32)> = Vec::new();
    let mut pts_f: Vec<(f64, f64)> = Vec::new();

    for slot in 0..n_cand {
        let root = cand_roots[slot];
        let comp = comps[root];
        let c_runs = &bucket[offsets[slot]..offsets[slot + 1]];
        if c_runs.is_empty() {
            continue;
        }
        let bw = (comp.max_x - comp.min_x + 1) as usize;
        let bh = (comp.max_y - comp.min_y + 1) as usize;
        let lw = bw + 2;
        let lh = bh + 2;
        let mut bm = vec![0u8; lw * lh];
        for r in c_runs.iter() {
            let ly = (r.y - comp.min_y + 1) as usize;
            let lx0 = (r.x0 - comp.min_x + 1) as usize;
            let lx1 = (r.x1 - comp.min_x + 1) as usize;
            bm[ly * lw + lx0..ly * lw + lx1].fill(1);
        }
        let first = c_runs[0];
        let sx = (first.x0 - comp.min_x + 1) as usize;
        let sy = (first.y - comp.min_y + 1) as usize;
        let gx0 = comp.min_x as i32 - 1;
        let gy0 = comp.min_y as i32 - 1;
        if !trace_moore(&bm, lw, lh, sx, sy, gx0, gy0, &mut contour) {
            return -4;
        }
        let n = contour.len();
        // shoelace signed area + polygon centroid (cv2.contourArea / moments)
        let mut area2 = 0.0f64;
        let mut cx_sum = 0.0f64;
        let mut cy_sum = 0.0f64;
        if n >= 3 {
            for i in 0..n {
                let (x1, y1) = contour[i];
                let (x2, y2) = contour[(i + 1) % n];
                let x1f = x1 as f64;
                let y1f = y1 as f64;
                let x2f = x2 as f64;
                let y2f = y2 as f64;
                let cr = x1f * y2f - x2f * y1f;
                area2 += cr;
                cx_sum += (x1f + x2f) * cr;
                cy_sum += (y1f + y2f) * cr;
            }
        }
        let signed_area2 = area2;
        let area = (signed_area2 * 0.5).abs();
        let mut perim = 0.0f64;
        if n >= 2 {
            for i in 0..n {
                let (x1, y1) = contour[i];
                let (x2, y2) = contour[(i + 1) % n];
                let dx = (x2 - x1) as f64;
                let dy = (y2 - y1) as f64;
                perim += (dx * dx + dy * dy).sqrt();
            }
        }
        if area < min_area || area > max_area {
            continue;
        }
        // boundingRect of the contour vertices
        let mut minx = i32::MAX;
        let mut maxx = i32::MIN;
        let mut miny = i32::MAX;
        let mut maxy = i32::MIN;
        for &(x, y) in contour.iter() {
            if x < minx { minx = x; }
            if x > maxx { maxx = x; }
            if y < miny { miny = y; }
            if y > maxy { maxy = y; }
        }
        let bbox_x = minx;
        let bbox_y = miny;
        let bbox_w = maxx - minx + 1;
        let bbox_h = maxy - miny + 1;

        pts_f.clear();
        pts_f.reserve(n);
        for &(x, y) in contour.iter() {
            pts_f.push((x as f64, y as f64));
        }
        let mec = min_enclosing_circle(&pts_f);
        let mec_r = mec.r;
        if mec_r < min_radius || mec_r > max_radius {
            continue;
        }
        // moments centroid (fallback MEC centre when degenerate / zero area)
        let (cx, cy) = if n >= 3 && signed_area2.abs() > 1e-12 {
            (
                cx_sum / (3.0 * signed_area2),
                cy_sum / (3.0 * signed_area2),
            )
        } else {
            (mec.x, mec.y)
        };
        let circularity = if perim > 1e-6 && area > 0.0 {
            (4.0 * PI * area / (perim * perim)).min(1.0)
        } else {
            0.0
        };
        let fill_ratio = if mec_r > 0.0 {
            area / (PI * mec_r * mec_r)
        } else {
            0.0
        };
        let (fit_cx, fit_cy, fit_r) = if n >= 5 {
            match fit_circle_robust_points(&pts_f, 3, 2.0) {
                Some(v) => v,
                None => (mec.x, mec.y, mec_r),
            }
        } else {
            (mec.x, mec.y, mec_r)
        };
        let mut radial = radial_consistency_slice(&pts_f, fit_cx, fit_cy, fit_r);
        if !radial.is_finite() {
            radial = 0.0;
        }

        if written >= max_out as usize {
            capacity_overflow = true;
            break;
        }
        let stats: [f64; BLOB_STATS] = [
            cx,
            cy,
            mec_r,
            area,
            perim,
            bbox_x as f64,
            bbox_y as f64,
            bbox_w as f64,
            bbox_h as f64,
            circularity,
            fill_ratio,
            fit_cx,
            fit_cy,
            fit_r,
            radial,
            comp.area as f64,
            n as f64,
            mec.x,
            mec.y,
        ];
        if !out_blobs.is_null() {
            let dst = out_blobs.add(written * BLOB_STATS);
            for (i, v) in stats.iter().enumerate() {
                *dst.add(i) = *v;
            }
        }
        if !out_pt_counts.is_null() {
            *out_pt_counts.add(written) = n as i32;
        }
        if !out_pt_offsets.is_null() {
            *out_pt_offsets.add(written) = pt_offset as i32;
        }
        if !out_pts.is_null() {
            if pt_offset + n <= pts_cap as usize {
                let base = out_pts.add(pt_offset * 2);
                for (i, &(x, y)) in contour.iter().enumerate() {
                    *base.add(i * 2) = x;
                    *base.add(i * 2 + 1) = y;
                }
            } else {
                contour_overflow = true;
            }
        }
        pt_offset += n;
        written += 1;
    }

    if capacity_overflow {
        return -2;
    }
    if contour_overflow {
        return -3;
    }
    written as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_mask(w: usize, h: usize) -> Vec<u8> {
        vec![0u8; w * h]
    }

    fn fill_disk(mask: &mut [u8], w: usize, h: usize, cx: i32, cy: i32, r: i32) {
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let dx = x - cx;
                let dy = y - cy;
                if dx * dx + dy * dy <= r * r {
                    mask[(y as usize) * w + x as usize] = 255;
                }
            }
        }
    }

    fn call_blobs(
        mask: &[u8],
        w: i32,
        h: i32,
        min_area: f64,
        min_radius: f64,
        max_radius: f64,
        max_out: usize,
    ) -> (i32, i64, Vec<[f64; BLOB_STATS]>, Vec<Vec<(i32, i32)>>) {
        let mut out = vec![0.0f64; max_out.max(1) * BLOB_STATS];
        let mut total: i64 = -1;
        let mut pts_buf = vec![0i32; 65536 * 2];
        let mut offsets = vec![0i32; max_out.max(1)];
        let mut counts = vec![0i32; max_out.max(1)];
        let rc = unsafe {
            sm_binary_circle_blobs_u8(
                mask.as_ptr(),
                w,
                h,
                w,
                0,
                0,
                w,
                h,
                min_area,
                1e30,
                min_radius,
                max_radius,
                out.as_mut_ptr(),
                max_out as i32,
                &mut total,
                pts_buf.as_mut_ptr(),
                pts_buf.len() as i32 / 2,
                offsets.as_mut_ptr(),
                counts.as_mut_ptr(),
            )
        };
        let mut blobs = Vec::new();
        let mut contours = Vec::new();
        if rc >= 0 {
            for i in 0..rc as usize {
                let mut row = [0.0f64; BLOB_STATS];
                row.copy_from_slice(&out[i * BLOB_STATS..(i + 1) * BLOB_STATS]);
                blobs.push(row);
                let off = offsets[i] as usize;
                let cnt = counts[i] as usize;
                let mut pts = Vec::with_capacity(cnt);
                for k in 0..cnt {
                    pts.push((pts_buf[(off + k) * 2], pts_buf[(off + k) * 2 + 1]));
                }
                contours.push(pts);
            }
        }
        (rc, total, blobs, contours)
    }

    #[test]
    fn empty_mask_fast_path_returns_zero() {
        let mask = make_mask(320, 200);
        let (rc, total, blobs, contours) = call_blobs(&mask, 320, 200, 10.0, 0.0, 1e30, 8);
        assert_eq!(rc, 0);
        assert_eq!(total, 0);
        assert!(blobs.is_empty() && contours.is_empty());
    }

    #[test]
    fn single_disk_metrics_and_contour() {
        let (w, h) = (200usize, 160usize);
        let mut mask = make_mask(w, h);
        fill_disk(&mut mask, w, h, 100, 80, 30);
        let (rc, total, blobs, contours) =
            call_blobs(&mask, w as i32, h as i32, 100.0, 5.0, 100.0, 8);
        assert_eq!(rc, 1);
        let expected_nz = mask.iter().filter(|&&v| v != 0).count() as i64;
        assert_eq!(total, expected_nz);
        let b = &blobs[0];
        assert!((b[BLOB_CX] - 100.0).abs() < 0.05, "cx={}", b[BLOB_CX]);
        assert!((b[BLOB_CY] - 80.0).abs() < 0.05, "cy={}", b[BLOB_CY]);
        assert!((b[BLOB_RADIUS] - 30.0).abs() < 0.3, "r={}", b[BLOB_RADIUS]);
        assert!(b[BLOB_AREA] > 2600.0 && b[BLOB_AREA] < 3000.0, "area={}", b[BLOB_AREA]);
        assert!(b[BLOB_CIRCULARITY] > 0.85, "circ={}", b[BLOB_CIRCULARITY]);
        assert!(b[BLOB_FILL_RATIO] > 0.85, "fill={}", b[BLOB_FILL_RATIO]);
        assert!(b[BLOB_RADIAL] > 0.9, "radial={}", b[BLOB_RADIAL]);
        assert!((b[BLOB_PIXEL_AREA] - expected_nz as f64).abs() < 1e-9);
        assert!((b[BLOB_BBOX_W] - 61.0).abs() < 1e-9);
        assert!((b[BLOB_BBOX_H] - 61.0).abs() < 1e-9);
        assert!(b[BLOB_CONTOUR_NPTS] > 100.0);
        assert_eq!(contours[0].len() as f64, b[BLOB_CONTOUR_NPTS]);
        assert!(b[BLOB_FIT_CX] > 99.5 && b[BLOB_FIT_CX] < 100.5);
        assert!((b[BLOB_FIT_RADIUS] - 29.52).abs() < 0.6);
    }

    #[test]
    fn multi_blob_filter_and_capacity() {
        let (w, h) = (240usize, 120usize);
        let mut mask = make_mask(w, h);
        fill_disk(&mut mask, w, h, 50, 60, 18);
        fill_disk(&mut mask, w, h, 180, 60, 22);
        mask[5 * w + 5] = 255; // tiny speck filtered by min_area
        let (rc, _total, blobs, _contours) =
            call_blobs(&mask, w as i32, h as i32, 50.0, 5.0, 100.0, 8);
        assert_eq!(rc, 2);
        let mut xs: Vec<f64> = blobs.iter().map(|b| b[BLOB_CX]).collect();
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((xs[0] - 50.0).abs() < 0.2);
        assert!((xs[1] - 180.0).abs() < 0.2);
        // capacity too small -> -2 while still reporting total_nz
        let (rc2, total2, _b, _c) =
            call_blobs(&mask, w as i32, h as i32, 50.0, 5.0, 100.0, 1);
        assert_eq!(rc2, -2);
        assert_eq!(total2, mask.iter().filter(|&&v| v != 0).count() as i64);
        // min_radius filter removes small disk
        let (rc3, _t, blobs3, _c) =
            call_blobs(&mask, w as i32, h as i32, 50.0, 20.0, 100.0, 8);
        assert_eq!(rc3, 1);
        assert!((blobs3[0][BLOB_RADIUS] - 22.0).abs() < 0.5);
    }

    #[test]
    fn hollow_ring_uses_outer_contour_area() {
        let (w, h) = (160usize, 160usize);
        let mut mask = make_mask(w, h);
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let d2 = (x - 80) * (x - 80) + (y - 80) * (y - 80);
                if d2 <= 40 * 40 && d2 >= 32 * 32 {
                    mask[(y as usize) * w + x as usize] = 255;
                }
            }
        }
        let pixel_area = mask.iter().filter(|&&v| v != 0).count() as f64;
        let (rc, _t, blobs, _c) = call_blobs(&mask, w as i32, h as i32, 100.0, 20.0, 60.0, 8);
        assert_eq!(rc, 1);
        let b = &blobs[0];
        assert!(b[BLOB_AREA] > pixel_area * 2.0, "outer area={} pixel={}", b[BLOB_AREA], pixel_area);
        assert!((b[BLOB_RADIUS] - 40.0).abs() < 1.0, "r={}", b[BLOB_RADIUS]);
        assert!((b[BLOB_PIXEL_AREA] - pixel_area).abs() < 1e-9);
    }

    #[test]
    fn roi_and_invalid_arguments() {
        let (w, h) = (120usize, 100usize);
        let mut mask = make_mask(w, h);
        fill_disk(&mut mask, w, h, 25, 50, 12);
        fill_disk(&mut mask, w, h, 95, 50, 12);
        // ROI only the left half
        let mut out = vec![0.0f64; BLOB_STATS * 4];
        let mut total = 0i64;
        let rc = unsafe {
            sm_binary_circle_blobs_u8(
                mask.as_ptr(), w as i32, h as i32, w as i32, 0, 0, 60, h as i32,
                10.0, 1e30, 0.0, 1e30, out.as_mut_ptr(), 4, &mut total,
                std::ptr::null_mut(), 0, std::ptr::null_mut(), std::ptr::null_mut(),
            )
        };
        assert_eq!(rc, 1);
        assert!(out[BLOB_CX] < 60.0);
        assert!(total > 0);
        // invalid arguments
        let bad = |mask_ptr: *const u8, ww: i32, hh: i32, st: i32, rx: i32, rw: i32,
                   min_a: f64, max_a: f64, min_r: f64, max_r: f64, max_out: i32| unsafe {
            sm_binary_circle_blobs_u8(
                mask_ptr, ww, hh, st, rx, 0, rw, hh, min_a, max_a, min_r, max_r,
                std::ptr::null_mut(), max_out, std::ptr::null_mut(),
                std::ptr::null_mut(), 0, std::ptr::null_mut(), std::ptr::null_mut(),
            )
        };
        assert_eq!(bad(std::ptr::null(), 10, 10, 10, 0, 10, 1.0, 1e30, 0.0, 1e30, 0), -1);
        assert_eq!(bad(mask.as_ptr(), 10, 10, 5, 0, 10, 1.0, 1e30, 0.0, 1e30, 0), -1);
        assert_eq!(bad(mask.as_ptr(), 10, 10, 10, -1, 10, 1.0, 1e30, 0.0, 1e30, 0), -1);
        assert_eq!(bad(mask.as_ptr(), 10, 10, 10, 0, 10, 5.0, 1.0, 0.0, 1e30, 0), -1);
        assert_eq!(bad(mask.as_ptr(), 10, 10, 10, 0, 10, 1.0, 1e30, 5.0, 2.0, 0), -1);
        assert_eq!(bad(mask.as_ptr(), 10, 10, 10, 0, 10, 1.0, 1e30, 0.0, 1e30, -1), -1);
    }

    #[test]
    fn tiny_contour_point_buffer_returns_minus_three() {
        let (w, h) = (120usize, 120usize);
        let mut mask = make_mask(w, h);
        fill_disk(&mut mask, w, h, 60, 60, 25);
        let mut out = vec![0.0f64; BLOB_STATS * 4];
        let mut total = 0i64;
        let mut pts = vec![0i32; 4]; // 2 points capacity -> too small
        let mut offsets = [0i32; 4];
        let mut counts = [0i32; 4];
        let rc = unsafe {
            sm_binary_circle_blobs_u8(
                mask.as_ptr(), w as i32, h as i32, w as i32, 0, 0, w as i32, h as i32,
                10.0, 1e30, 0.0, 1e30, out.as_mut_ptr(), 4, &mut total,
                pts.as_mut_ptr(), 2, offsets.as_mut_ptr(), counts.as_mut_ptr(),
            )
        };
        assert_eq!(rc, -3);
        assert!(counts[0] > 100);
    }
}
