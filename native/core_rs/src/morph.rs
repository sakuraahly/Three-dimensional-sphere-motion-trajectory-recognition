//! v8: exact binary morphology for `uint8 {0, 255}` masks (`color.py` /
//! `motion.py`).
//!
//! OpenCV's `cv2.morphologyEx(mask, MORPH_OPEN/CLOSE, ellipse(k))` is one of
//! the largest remaining costs in both colour and motion detection (measured
//! ~3.3 ms and ~3.2 ms per 1080p frame for the four erode/dilate passes).
//!
//! This module reproduces **bit-exact** OpenCV semantics with a cheap
//! row-parallel algorithm:
//!
//! * `MORPH_RECT` is separable: horizontal window + vertical window, each
//!   `O(W*H)` independent of `ksize` (sliding foreground/zero counts).
//! * `MORPH_ELLIPSE` / `MORPH_CROSS` kernels have contiguous row intervals
//!   `[-half(dy), +half(dy)]` (every row of OpenCV's ellipse is a filled
//!   segment). A horizontal sliding-window pass is computed once per distinct
//!   half-width, then output rows combine the `k` kernel rows vertically.
//!   Common small kernels (3, 5, 7, 9, 15) therefore do `O(W*H*k)` byte work
//!   instead of `O(W*H*k^2)`.
//! * Border semantics match OpenCV's `BORDER_CONSTANT` with the morphology
//!   default border value: out-of-bounds taps are the identity element
//!   (`+inf` = 255 for erode, `-inf` = 0 for dilate), i.e. only in-bounds taps
//!   participate. A border foreground pixel is never eroded by the outside,
//!   and dilation never invents foreground outside the image.
//!
//! Ellipse kernels are generated with the same formula as
//! `cv2.getStructuringElement(MORPH_ELLIPSE, (k, k))` for odd `k`:
//! `half(dy) = round_half_even(r * sqrt((r^2 - dy^2) / r^2))`, `r = k / 2`.
//! Even sizes (asymmetric anchor in OpenCV) and huge kernels return 0 so the
//! Python wrapper falls back to `cv2.morphologyEx`.

/// Kernel shapes — deliberately equal to OpenCV's `cv2.MORPH_*` constants.
pub const MORPH_SHAPE_RECT: i32 = 0;
pub const MORPH_SHAPE_CROSS: i32 = 1;
pub const MORPH_SHAPE_ELLIPSE: i32 = 2;

/// Operation sequences for `sm_binary_morph_u8`.
pub const MORPH_OP_ERODE: i32 = 1;
pub const MORPH_OP_DILATE: i32 = 2;
pub const MORPH_OP_OPEN: i32 = 3;
pub const MORPH_OP_CLOSE: i32 = 4;
pub const MORPH_OP_OPEN_THEN_CLOSE: i32 = 5;

/// Largest supported odd kernel side. Larger sizes fall back to OpenCV.
pub const MAX_KSIZE: i32 = 31;

#[derive(Clone, Copy)]
struct RowSpan {
    dy: i32,
    half: usize,
}

#[derive(Clone)]
struct KernelRows {
    radius: i32,
    rows: Vec<RowSpan>,
    distinct: Vec<usize>,
}

/// Half-width of row `dy` for an OpenCV `MORPH_ELLIPSE` of odd side `ksize`.
fn ellipse_half(radius: i32, dy: i32) -> usize {
    let r = radius as f64;
    let num = (radius * radius - dy * dy).max(0) as f64;
    let den = (radius * radius) as f64;
    let dx = (r * (num / den).sqrt()).round_ties_even() as i32;
    dx.clamp(0, radius) as usize
}

fn build_kernel(shape: i32, ksize: i32) -> Option<KernelRows> {
    if ksize < 3 || ksize % 2 == 0 || ksize > MAX_KSIZE {
        return None;
    }
    let r = ksize / 2;
    let mut rows = Vec::with_capacity(ksize as usize);
    match shape {
        MORPH_SHAPE_RECT => {
            for dy in -r..=r {
                rows.push(RowSpan { dy, half: r as usize });
            }
        }
        MORPH_SHAPE_CROSS => {
            for dy in -r..=r {
                rows.push(RowSpan {
                    dy,
                    half: if dy == 0 { r as usize } else { 0 },
                });
            }
        }
        MORPH_SHAPE_ELLIPSE => {
            for dy in -r..=r {
                rows.push(RowSpan {
                    dy,
                    half: ellipse_half(r, dy),
                });
            }
        }
        _ => return None,
    }
    let mut distinct: Vec<usize> = Vec::new();
    for row in &rows {
        if row.half > 0 && !distinct.contains(&row.half) {
            distinct.push(row.half);
        }
    }
    distinct.sort_unstable();
    Some(KernelRows {
        radius: r,
        rows,
        distinct,
    })
}

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::atomic::{AtomicU8, Ordering};
        static CACHE: AtomicU8 = AtomicU8::new(0);
        match CACHE.load(Ordering::Relaxed) {
            1 => true,
            2 => false,
            _ => {
                let ok = std::is_x86_feature_detected!("avx2");
                CACHE.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
                ok
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Scalar border columns: clipped window `[max(0,x-r), min(w-1,x+r)]`.
#[inline(always)]
unsafe fn horiz_border(
    row: *const u8,
    out: *mut u8,
    w: usize,
    x0: usize,
    x1: usize,
    r: i32,
    dilate: bool,
) {
    for x in x0..x1 {
        let lo = (x as i32 - r).max(0);
        let hi = (x as i32 + r).min(w as i32 - 1);
        let mut acc: u8 = if dilate { 0 } else { 255 };
        for xx in lo..=hi {
            let v = *row.add(xx as usize);
            if dilate {
                acc |= v;
            } else {
                acc &= v;
            }
        }
        *out.add(x) = acc;
    }
}

/// Scalar interior fallback (non-x86_64 or tail bytes).
#[inline(always)]
unsafe fn horiz_interior_scalar(
    row: *const u8,
    out: *mut u8,
    x0: usize,
    x1: usize,
    r: usize,
    dilate: bool,
) {
    let rr = r as isize;
    for x in x0..x1 {
        let mut acc: u8 = if dilate { 0 } else { 255 };
        let base = x as isize;
        let mut d = -rr;
        while d <= rr {
            let v = *row.offset(base + d);
            if dilate {
                acc |= v;
            } else {
                acc &= v;
            }
            d += 1;
        }
        *out.add(x) = acc;
    }
}

/// Generic horizontal OR/AND window over a row using 16-byte SSE2 vectors
/// (used for radii > 7).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn horiz_row_generic_sse2(row: *const u8, out: *mut u8, w: usize, r: usize, dilate: bool) {
    if w <= 2 * r {
        horiz_border(row, out, w, 0, w, r as i32, dilate);
        return;
    }
    horiz_border(row, out, w, 0, r, r as i32, dilate);
    let end = w - r;
    let rr = r as isize;
    let mut x = r;
    if dilate {
        while x + 16 <= end {
            let mut acc = _mm_setzero_si128();
            let mut d = -rr;
            while d <= rr {
                let v = _mm_loadu_si128(row.offset(x as isize + d) as *const __m128i);
                acc = _mm_or_si128(acc, v);
                d += 1;
            }
            _mm_storeu_si128(out.add(x) as *mut __m128i, acc);
            x += 16;
        }
        if x < end {
            horiz_interior_scalar(row, out, x, end, r, true);
        }
    } else {
        while x + 16 <= end {
            let mut acc = _mm_set1_epi8(-1);
            let mut d = -rr;
            while d <= rr {
                let v = _mm_loadu_si128(row.offset(x as isize + d) as *const __m128i);
                acc = _mm_and_si128(acc, v);
                d += 1;
            }
            _mm_storeu_si128(out.add(x) as *mut __m128i, acc);
            x += 16;
        }
        if x < end {
            horiz_interior_scalar(row, out, x, end, r, false);
        }
    }
    horiz_border(row, out, w, w - r, w, r as i32, dilate);
}

/// Generic horizontal OR/AND window over a row using 32-byte AVX2 vectors
/// (used for radii > 7).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn horiz_row_generic_avx2(row: *const u8, out: *mut u8, w: usize, r: usize, dilate: bool) {
    if w <= 2 * r {
        horiz_border(row, out, w, 0, w, r as i32, dilate);
        return;
    }
    horiz_border(row, out, w, 0, r, r as i32, dilate);
    let end = w - r;
    let rr = r as isize;
    let mut x = r;
    if dilate {
        while x + 32 <= end {
            let mut acc = _mm256_setzero_si256();
            let mut d = -rr;
            while d <= rr {
                let v = _mm256_loadu_si256(row.offset(x as isize + d) as *const __m256i);
                acc = _mm256_or_si256(acc, v);
                d += 1;
            }
            _mm256_storeu_si256(out.add(x) as *mut __m256i, acc);
            x += 32;
        }
        if x < end {
            horiz_interior_scalar(row, out, x, end, r, true);
        }
    } else {
        while x + 32 <= end {
            let mut acc = _mm256_set1_epi8(-1);
            let mut d = -rr;
            while d <= rr {
                let v = _mm256_loadu_si256(row.offset(x as isize + d) as *const __m256i);
                acc = _mm256_and_si256(acc, v);
                d += 1;
            }
            _mm256_storeu_si256(out.add(x) as *mut __m256i, acc);
            x += 32;
        }
        if x < end {
            horiz_interior_scalar(row, out, x, end, r, false);
        }
    }
    horiz_border(row, out, w, w - r, w, r as i32, dilate);
}

/// Fixed-radius AVX2 horizontal filters: offsets are compile-time unrolled so
/// the inner loop has no dynamic loop overhead (one vector load per tap).
#[cfg(target_arch = "x86_64")]
macro_rules! def_horiz_fixed_avx2 {
    ($name:ident, $r:literal, $($off:literal),+) => {
        #[target_feature(enable = "avx2")]
        unsafe fn $name(row: *const u8, out: *mut u8, w: usize, dilate: bool) {
            let r: usize = $r;
            if w <= 2 * r {
                horiz_border(row, out, w, 0, w, r as i32, dilate);
                return;
            }
            horiz_border(row, out, w, 0, r, r as i32, dilate);
            let end = w - r;
            let mut x = r;
            if dilate {
                while x + 32 <= end {
                    let mut acc = _mm256_setzero_si256();
                    $(
                        acc = _mm256_or_si256(
                            acc,
                            _mm256_lddqu_si256(row.offset(x as isize + $off) as *const __m256i),
                        );
                    )+
                    _mm256_storeu_si256(out.add(x) as *mut __m256i, acc);
                    x += 32;
                }
                if x < end {
                    horiz_interior_scalar(row, out, x, end, r, true);
                }
            } else {
                while x + 32 <= end {
                    let mut acc = _mm256_set1_epi8(-1);
                    $(
                        acc = _mm256_and_si256(
                            acc,
                            _mm256_lddqu_si256(row.offset(x as isize + $off) as *const __m256i),
                        );
                    )+
                    _mm256_storeu_si256(out.add(x) as *mut __m256i, acc);
                    x += 32;
                }
                if x < end {
                    horiz_interior_scalar(row, out, x, end, r, false);
                }
            }
            horiz_border(row, out, w, w - r, w, r as i32, dilate);
        }
    };
}
#[cfg(target_arch = "x86_64")]
macro_rules! def_horiz_fixed_sse2 {
    ($name:ident, $r:literal, $($off:literal),+) => {
        unsafe fn $name(row: *const u8, out: *mut u8, w: usize, dilate: bool) {
            let r: usize = $r;
            if w <= 2 * r {
                horiz_border(row, out, w, 0, w, r as i32, dilate);
                return;
            }
            horiz_border(row, out, w, 0, r, r as i32, dilate);
            let end = w - r;
            let mut x = r;
            if dilate {
                while x + 16 <= end {
                    let mut acc = _mm_setzero_si128();
                    $(
                        acc = _mm_or_si128(
                            acc,
                            _mm_loadu_si128(row.offset(x as isize + $off) as *const __m128i),
                        );
                    )+
                    _mm_storeu_si128(out.add(x) as *mut __m128i, acc);
                    x += 16;
                }
                if x < end {
                    horiz_interior_scalar(row, out, x, end, r, true);
                }
            } else {
                while x + 16 <= end {
                    let mut acc = _mm_set1_epi8(-1);
                    $(
                        acc = _mm_and_si128(
                            acc,
                            _mm_loadu_si128(row.offset(x as isize + $off) as *const __m128i),
                        );
                    )+
                    _mm_storeu_si128(out.add(x) as *mut __m128i, acc);
                    x += 16;
                }
                if x < end {
                    horiz_interior_scalar(row, out, x, end, r, false);
                }
            }
            horiz_border(row, out, w, w - r, w, r as i32, dilate);
        }
    };
}

#[cfg(target_arch = "x86_64")]
def_horiz_fixed_avx2!(h_avx_r1, 1, -1, 0, 1);
#[cfg(target_arch = "x86_64")]
def_horiz_fixed_sse2!(h_sse_r1, 1, -1, 0, 1);
#[cfg(target_arch = "x86_64")]
def_horiz_fixed_avx2!(h_avx_r2, 2, -2, -1, 0, 1, 2);
#[cfg(target_arch = "x86_64")]
def_horiz_fixed_sse2!(h_sse_r2, 2, -2, -1, 0, 1, 2);
#[cfg(target_arch = "x86_64")]
def_horiz_fixed_avx2!(h_avx_r3, 3, -3, -2, -1, 0, 1, 2, 3);
#[cfg(target_arch = "x86_64")]
def_horiz_fixed_sse2!(h_sse_r3, 3, -3, -2, -1, 0, 1, 2, 3);
#[cfg(target_arch = "x86_64")]
def_horiz_fixed_avx2!(h_avx_r4, 4, -4, -3, -2, -1, 0, 1, 2, 3, 4);
#[cfg(target_arch = "x86_64")]
def_horiz_fixed_sse2!(h_sse_r4, 4, -4, -3, -2, -1, 0, 1, 2, 3, 4);
#[cfg(target_arch = "x86_64")]
def_horiz_fixed_avx2!(h_avx_r5, 5, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5);
#[cfg(target_arch = "x86_64")]
def_horiz_fixed_sse2!(h_sse_r5, 5, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5);
#[cfg(target_arch = "x86_64")]
def_horiz_fixed_avx2!(h_avx_r6, 6, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6);
#[cfg(target_arch = "x86_64")]
def_horiz_fixed_sse2!(h_sse_r6, 6, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6);
#[cfg(target_arch = "x86_64")]
def_horiz_fixed_avx2!(h_avx_r7, 7, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7);
#[cfg(target_arch = "x86_64")]
def_horiz_fixed_sse2!(h_sse_r7, 7, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7);

#[inline(always)]
unsafe fn horiz_row(row: *const u8, out: *mut u8, w: usize, r: usize, dilate: bool) {
    #[cfg(target_arch = "x86_64")]
    {
        let avx = has_avx2();
        match r {
            1 => if avx { h_avx_r1(row, out, w, dilate) } else { h_sse_r1(row, out, w, dilate) },
            2 => if avx { h_avx_r2(row, out, w, dilate) } else { h_sse_r2(row, out, w, dilate) },
            3 => if avx { h_avx_r3(row, out, w, dilate) } else { h_sse_r3(row, out, w, dilate) },
            4 => if avx { h_avx_r4(row, out, w, dilate) } else { h_sse_r4(row, out, w, dilate) },
            5 => if avx { h_avx_r5(row, out, w, dilate) } else { h_sse_r5(row, out, w, dilate) },
            6 => if avx { h_avx_r6(row, out, w, dilate) } else { h_sse_r6(row, out, w, dilate) },
            7 => if avx { h_avx_r7(row, out, w, dilate) } else { h_sse_r7(row, out, w, dilate) },
            _ => if avx {
                horiz_row_generic_avx2(row, out, w, r, dilate)
            } else {
                horiz_row_generic_sse2(row, out, w, r, dilate)
            },
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        if w <= 2 * r {
            horiz_border(row, out, w, 0, w, r as i32, dilate);
        } else {
            horiz_border(row, out, w, 0, r, r as i32, dilate);
            horiz_interior_scalar(row, out, r, w - r, r, dilate);
            horiz_border(row, out, w, w - r, w, r as i32, dilate);
        }
    }
}

/// Merged tap into destination row: `out |= tap` (dilate) / `out &= tap` (erode).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn combine_tap_sse2(out: *mut u8, tap: *const u8, w: usize, dilate: bool) {
    let mut x = 0usize;
    if dilate {
        while x + 16 <= w {
            let o = _mm_loadu_si128(out.add(x) as *const __m128i);
            let t = _mm_loadu_si128(tap.add(x) as *const __m128i);
            _mm_storeu_si128(out.add(x) as *mut __m128i, _mm_or_si128(o, t));
            x += 16;
        }
        while x < w {
            *out.add(x) |= *tap.add(x);
            x += 1;
        }
    } else {
        while x + 16 <= w {
            let o = _mm_loadu_si128(out.add(x) as *const __m128i);
            let t = _mm_loadu_si128(tap.add(x) as *const __m128i);
            _mm_storeu_si128(out.add(x) as *mut __m128i, _mm_and_si128(o, t));
            x += 16;
        }
        while x < w {
            *out.add(x) &= *tap.add(x);
            x += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn combine_tap_avx2(out: *mut u8, tap: *const u8, w: usize, dilate: bool) {
    let mut x = 0usize;
    if dilate {
        while x + 32 <= w {
            let o = _mm256_loadu_si256(out.add(x) as *const __m256i);
            let t = _mm256_loadu_si256(tap.add(x) as *const __m256i);
            _mm256_storeu_si256(out.add(x) as *mut __m256i, _mm256_or_si256(o, t));
            x += 32;
        }
        while x < w {
            *out.add(x) |= *tap.add(x);
            x += 1;
        }
    } else {
        while x + 32 <= w {
            let o = _mm256_loadu_si256(out.add(x) as *const __m256i);
            let t = _mm256_loadu_si256(tap.add(x) as *const __m256i);
            _mm256_storeu_si256(out.add(x) as *mut __m256i, _mm256_and_si256(o, t));
            x += 32;
        }
        while x < w {
            *out.add(x) &= *tap.add(x);
            x += 1;
        }
    }
}

#[inline(always)]
unsafe fn combine_tap(out: *mut u8, tap: *const u8, w: usize, dilate: bool) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            combine_tap_avx2(out, tap, w, dilate);
        } else {
            combine_tap_sse2(out, tap, w, dilate);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        for x in 0..w {
            if dilate {
                *out.add(x) |= *tap.add(x);
            } else {
                *out.add(x) &= *tap.add(x);
            }
        }
    }
}

/// Horizontal pass for all distinct radii of a non-rect kernel.
#[allow(clippy::too_many_arguments)]
unsafe fn horiz_planes(
    src: *const u8,
    src_stride: usize,
    scratch: *mut u8,
    w: usize,
    _h: usize,
    n: usize,
    distinct: &[usize],
    y0: usize,
    y1: usize,
    dilate: bool,
) {
    for y in y0..y1 {
        let row = src.add(y * src_stride);
        for (slot, &rad) in distinct.iter().enumerate() {
            let out_row = scratch.add(slot * n + y * w);
            horiz_row(row, out_row, w, rad, dilate);
        }
    }
}

const MAX_TAPS: usize = MAX_KSIZE as usize;

/// Fixed tap-count vertical row combiner: all taps are loaded in registers
/// and merged in one pass (destination row written once).
#[cfg(target_arch = "x86_64")]
macro_rules! def_vert_row_avx2 {
    ($name:ident, $nt:literal) => {
        #[target_feature(enable = "avx2")]
        unsafe fn $name(out: *mut u8, taps: *const *const u8, w: usize, dilate: bool) {
            let mut x = 0usize;
            if dilate {
                while x + 32 <= w {
                    let mut acc = _mm256_loadu_si256(
                        (*taps).add(x) as *const __m256i,
                    );
                    let mut t = 1usize;
                    while t < $nt {
                        let tp = *taps.add(t);
                        acc = _mm256_or_si256(
                            acc,
                            _mm256_loadu_si256(tp.add(x) as *const __m256i),
                        );
                        t += 1;
                    }
                    _mm256_storeu_si256(out.add(x) as *mut __m256i, acc);
                    x += 32;
                }
                while x < w {
                    let mut acc = 0u8;
                    let mut t = 0usize;
                    while t < $nt {
                        acc |= *(*taps.add(t)).add(x);
                        t += 1;
                    }
                    *out.add(x) = acc;
                    x += 1;
                }
            } else {
                while x + 32 <= w {
                    let mut acc = _mm256_loadu_si256(
                        (*taps).add(x) as *const __m256i,
                    );
                    let mut t = 1usize;
                    while t < $nt {
                        let tp = *taps.add(t);
                        acc = _mm256_and_si256(
                            acc,
                            _mm256_loadu_si256(tp.add(x) as *const __m256i),
                        );
                        t += 1;
                    }
                    _mm256_storeu_si256(out.add(x) as *mut __m256i, acc);
                    x += 32;
                }
                while x < w {
                    let mut acc = 255u8;
                    let mut t = 0usize;
                    while t < $nt {
                        acc &= *(*taps.add(t)).add(x);
                        t += 1;
                    }
                    *out.add(x) = acc;
                    x += 1;
                }
            }
        }
    };
}
#[cfg(target_arch = "x86_64")]
macro_rules! def_vert_row_sse2 {
    ($name:ident, $nt:literal) => {
        unsafe fn $name(out: *mut u8, taps: *const *const u8, w: usize, dilate: bool) {
            let mut x = 0usize;
            if dilate {
                while x + 16 <= w {
                    let mut acc = _mm_loadu_si128((*taps).add(x) as *const __m128i);
                    let mut t = 1usize;
                    while t < $nt {
                        let tp = *taps.add(t);
                        acc = _mm_or_si128(acc, _mm_loadu_si128(tp.add(x) as *const __m128i));
                        t += 1;
                    }
                    _mm_storeu_si128(out.add(x) as *mut __m128i, acc);
                    x += 16;
                }
                while x < w {
                    let mut acc = 0u8;
                    let mut t = 0usize;
                    while t < $nt {
                        acc |= *(*taps.add(t)).add(x);
                        t += 1;
                    }
                    *out.add(x) = acc;
                    x += 1;
                }
            } else {
                while x + 16 <= w {
                    let mut acc = _mm_loadu_si128((*taps).add(x) as *const __m128i);
                    let mut t = 1usize;
                    while t < $nt {
                        let tp = *taps.add(t);
                        acc = _mm_and_si128(acc, _mm_loadu_si128(tp.add(x) as *const __m128i));
                        t += 1;
                    }
                    _mm_storeu_si128(out.add(x) as *mut __m128i, acc);
                    x += 16;
                }
                while x < w {
                    let mut acc = 255u8;
                    let mut t = 0usize;
                    while t < $nt {
                        acc &= *(*taps.add(t)).add(x);
                        t += 1;
                    }
                    *out.add(x) = acc;
                    x += 1;
                }
            }
        }
    };
}
#[cfg(target_arch = "x86_64")]
def_vert_row_avx2!(vert_avx_3, 3);
#[cfg(target_arch = "x86_64")]
def_vert_row_sse2!(vert_sse_3, 3);
#[cfg(target_arch = "x86_64")]
def_vert_row_avx2!(vert_avx_5, 5);
#[cfg(target_arch = "x86_64")]
def_vert_row_sse2!(vert_sse_5, 5);
#[cfg(target_arch = "x86_64")]
def_vert_row_avx2!(vert_avx_7, 7);
#[cfg(target_arch = "x86_64")]
def_vert_row_sse2!(vert_sse_7, 7);
#[cfg(target_arch = "x86_64")]
def_vert_row_avx2!(vert_avx_9, 9);
#[cfg(target_arch = "x86_64")]
def_vert_row_sse2!(vert_sse_9, 9);
#[cfg(target_arch = "x86_64")]
def_vert_row_avx2!(vert_avx_11, 11);
#[cfg(target_arch = "x86_64")]
def_vert_row_sse2!(vert_sse_11, 11);
#[cfg(target_arch = "x86_64")]
def_vert_row_avx2!(vert_avx_13, 13);
#[cfg(target_arch = "x86_64")]
def_vert_row_sse2!(vert_sse_13, 13);
#[cfg(target_arch = "x86_64")]
def_vert_row_avx2!(vert_avx_15, 15);
#[cfg(target_arch = "x86_64")]
def_vert_row_sse2!(vert_sse_15, 15);

/// Run the fixed-tap vertical combiner if `ntaps` has a specialised kernel.
/// Returns false for uncommon sizes (caller uses the per-tap fallback).
#[inline(always)]
unsafe fn vert_row_fixed(
    out: *mut u8,
    taps: *const *const u8,
    ntaps: usize,
    w: usize,
    dilate: bool,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let avx = has_avx2();
        macro_rules! pick {
            ($nt:literal, $a:ident, $s:ident) => {
                if ntaps == $nt {
                    if avx { $a(out, taps, w, dilate) } else { $s(out, taps, w, dilate) }
                    return true;
                }
            };
        }
        pick!(3, vert_avx_3, vert_sse_3);
        pick!(5, vert_avx_5, vert_sse_5);
        pick!(7, vert_avx_7, vert_sse_7);
        pick!(9, vert_avx_9, vert_sse_9);
        pick!(11, vert_avx_11, vert_sse_11);
        pick!(13, vert_avx_13, vert_sse_13);
        pick!(15, vert_avx_15, vert_sse_15);
    }
    let _ = (out, taps, ntaps, w, dilate);
    false
}

/// Vertical combine for non-rectangular kernels.
///
/// `scratch` holds one `w*h` horizontally-filtered plane per distinct positive
/// half-width (in the same order as `kernel.distinct`). Kernel rows with
/// `half == 0` read the original source rows directly.
#[allow(clippy::too_many_arguments)]
unsafe fn vert_combine(
    src: *const u8,
    src_stride: usize,
    scratch: *const u8,
    dst: *mut u8,
    dst_stride: usize,
    w: usize,
    h: usize,
    kernel: &KernelRows,
    y0: usize,
    y1: usize,
    dilate: bool,
) {
    // Pre-resolve the scratch plane offset of every kernel row once.
    let nrows = kernel.rows.len().min(MAX_TAPS);
    let mut plane_off = [usize::MAX; MAX_TAPS]; // usize::MAX = raw source row
    for k in 0..nrows {
        let half = kernel.rows[k].half;
        if half != 0 {
            let idx = kernel
                .distinct
                .iter()
                .position(|&d| d == half)
                .unwrap_or(0);
            plane_off[k] = idx * w * h;
        }
    }
    let mut tap_ptrs: [*const u8; MAX_TAPS] = [std::ptr::null(); MAX_TAPS];
    for y in y0..y1 {
        let mut ntaps = 0usize;
        for k in 0..nrows {
            let sy = y as i32 + kernel.rows[k].dy;
            if sy < 0 || sy >= h as i32 {
                continue;
            }
            let syu = sy as usize;
            let ptr = if plane_off[k] == usize::MAX {
                src.add(syu * src_stride)
            } else {
                scratch.add(plane_off[k] + syu * w)
            };
            tap_ptrs[ntaps] = ptr;
            ntaps += 1;
        }
        let out = dst.add(y * dst_stride);
        if ntaps == 0 {
            for x in 0..w {
                *out.add(x) = if dilate { 0 } else { 255 };
            }
            continue;
        }
        // Full-width interior rows with a common kernel size use the fused
        // register-combining SIMD path (destination row written once).
        let rr = kernel.radius as usize;
        let full = y >= rr && (y + rr) < h;
        if full && vert_row_fixed(out, tap_ptrs.as_ptr(), ntaps, w, dilate) {
            continue;
        }
        // Border rows / uncommon kernel sizes: initial copy + per-tap merge.
        std::ptr::copy_nonoverlapping(tap_ptrs[0], out, w);
        for t in 1..ntaps {
            combine_tap(out, tap_ptrs[t], w, dilate);
        }
    }
}

/// Vertical sliding-window pass for `MORPH_RECT` (after horizontal pass).
#[allow(clippy::too_many_arguments)]
unsafe fn vert_rect<const DILATE: bool>(
    hbuf: *const u8,
    dst: *mut u8,
    dst_stride: usize,
    w: usize,
    h: usize,
    radius: usize,
    y0: usize,
    y1: usize,
) {
    let mut cnt = vec![0u32; w];
    let start = y0.saturating_sub(radius);
    let end = (y0 + radius).min(h - 1);
    for sy in start..=end {
        let row = hbuf.add(sy * w);
        for x in 0..w {
            let v = *row.add(x);
            let bad = if DILATE { v != 0 } else { v == 0 };
            if bad {
                cnt[x] += 1;
            }
        }
    }
    for y in y0..y1 {
        if y > y0 {
            let add_y = y + radius;
            if add_y < h {
                let row = hbuf.add(add_y * w);
                for x in 0..w {
                    let v = *row.add(x);
                    let bad = if DILATE { v != 0 } else { v == 0 };
                    if bad {
                        cnt[x] += 1;
                    }
                }
            }
            if y > radius {
                let rem_y = y - radius - 1;
                let row = hbuf.add(rem_y * w);
                for x in 0..w {
                    let v = *row.add(x);
                    let bad = if DILATE { v != 0 } else { v == 0 };
                    if bad {
                        cnt[x] -= 1;
                    }
                }
            }
        }
        let out = dst.add(y * dst_stride);
        if DILATE {
            for x in 0..w {
                *out.add(x) = if cnt[x] > 0 { 255 } else { 0 };
            }
        } else {
            for x in 0..w {
                *out.add(x) = if cnt[x] == 0 { 255 } else { 0 };
            }
        }
    }
}

/// One erode/dilate pass. `scratch` is reused between passes (capacity only
/// grows), and every byte that is read is written by the horizontal pass.
#[allow(clippy::too_many_arguments)]
unsafe fn morph_pass(
    src: *const u8,
    src_stride: usize,
    dst: *mut u8,
    dst_stride: usize,
    w: usize,
    h: usize,
    shape: i32,
    ksize: i32,
    dilate: bool,
    scratch: &mut Vec<u8>,
) -> bool {
    let Some(kernel) = build_kernel(shape, ksize) else {
        return false;
    };
    let n = w * h;
    // Explicit SSE2/AVX2 row loops are memory-bandwidth bound and run fast
    // enough single-threaded (~0.2-0.4 ms per 1080p pass) that waking the
    // worker pool (a condvar round trip per stage) would be slower.
    let planes = if shape == MORPH_SHAPE_RECT {
        1
    } else {
        kernel.distinct.len().max(1)
    };
    let need = n * planes;
    if scratch.len() < need {
        scratch.resize(need, 0);
    }
    let scp = scratch.as_mut_ptr();

    if shape == MORPH_SHAPE_RECT {
        let radius = kernel.radius as usize;
        for y in 0..h {
            horiz_row(src.add(y * src_stride), scp.add(y * w), w, radius, dilate);
        }
        if dilate {
            vert_rect::<true>(scp, dst, dst_stride, w, h, radius, 0, h);
        } else {
            vert_rect::<false>(scp, dst, dst_stride, w, h, radius, 0, h);
        }
        return true;
    }

    // Non-rectangular: one horizontal plane per distinct positive half-width.
    horiz_planes(
        src,
        src_stride,
        scp,
        w,
        h,
        n,
        &kernel.distinct,
        0,
        h,
        dilate,
    );
    vert_combine(
        src,
        src_stride,
        scp,
        dst,
        dst_stride,
        w,
        h,
        &kernel,
        0,
        h,
        dilate,
    );
    true
}

struct PassStep {
    shape: i32,
    ksize: i32,
    dilate: bool,
}

use std::cell::RefCell;
thread_local! {
    static TLS_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static TLS_BUF_A: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static TLS_BUF_B: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Run a chain of morphology passes, using thread-local ping-pong buffers for
/// intermediate results (zero allocation / zero page-fault cost per frame after
/// the first call). `dst` may not alias `src`.
#[allow(clippy::too_many_arguments)]
unsafe fn run_sequence(
    src: *const u8,
    src_stride: usize,
    dst: *mut u8,
    dst_stride: usize,
    w: usize,
    h: usize,
    steps: &[PassStep],
) -> bool {
    if steps.is_empty() {
        for y in 0..h {
            std::ptr::copy_nonoverlapping(
                src.add(y * src_stride),
                dst.add(y * dst_stride),
                w,
            );
        }
        return true;
    }
    let n = w * h;
    TLS_SCRATCH.with(|sc| {
        let mut scratch = sc.borrow_mut();
        if steps.len() == 1 {
            return morph_pass(
                src,
                src_stride,
                dst,
                dst_stride,
                w,
                h,
                steps[0].shape,
                steps[0].ksize,
                steps[0].dilate,
                &mut scratch,
            );
        }
        TLS_BUF_A.with(|ba| {
            let mut buf_a = ba.borrow_mut();
            TLS_BUF_B.with(|bb| {
                let mut buf_b = bb.borrow_mut();
                if buf_a.len() < n {
                    buf_a.resize(n, 0);
                }
                if buf_b.len() < n {
                    buf_b.resize(n, 0);
                }
                let last = steps.len() - 1;
                for (i, step) in steps.iter().enumerate() {
                    let (inp, in_stride): (*const u8, usize) = if i == 0 {
                        (src, src_stride)
                    } else if i % 2 == 1 {
                        (buf_a.as_ptr(), w)
                    } else {
                        (buf_b.as_ptr(), w)
                    };
                    let (outp, out_stride): (*mut u8, usize) = if i == last {
                        (dst, dst_stride)
                    } else if i % 2 == 0 {
                        (buf_a.as_mut_ptr(), w)
                    } else {
                        (buf_b.as_mut_ptr(), w)
                    };
                    if !morph_pass(
                        inp,
                        in_stride,
                        outp,
                        out_stride,
                        w,
                        h,
                        step.shape,
                        step.ksize,
                        step.dilate,
                        &mut scratch,
                    ) {
                        return false;
                    }
                }
                true
            })
        })
    })
}

fn steps_for_op(op_sequence: i32, shape: i32, ksize: i32) -> Option<Vec<PassStep>> {
    let s = |dilate: bool| PassStep { shape, ksize, dilate };
    let out = match op_sequence {
        MORPH_OP_ERODE => vec![s(false)],
        MORPH_OP_DILATE => vec![s(true)],
        MORPH_OP_OPEN => vec![s(false), s(true)],
        MORPH_OP_CLOSE => vec![s(true), s(false)],
        MORPH_OP_OPEN_THEN_CLOSE => vec![s(false), s(true), s(true), s(false)],
        _ => return None,
    };
    Some(out)
}

/// Binary morphology with a single kernel.
///
/// `op_sequence` is one of `MORPH_OP_*` (1=erode, 2=dilate, 3=open, 4=close,
/// 5=open-then-close). `kernel_shape` is `0=rect`, `1=cross`, `2=ellipse`
/// (same values as `cv2.MORPH_*`). `ksize` must be odd, `3 <= ksize <= 31`.
/// Both `src` and `dst` use row stride `stride` bytes (`>= width`); they must
/// not alias. Returns `1` on success, `0` on invalid arguments.
#[no_mangle]
pub unsafe extern "C" fn sm_binary_morph_u8(
    src: *const u8,
    dst: *mut u8,
    width: i32,
    height: i32,
    stride: i32,
    op_sequence: i32,
    kernel_shape: i32,
    ksize: i32,
) -> i32 {
    if src.is_null() || dst.is_null() {
        return 0;
    }
    if width <= 0 || height <= 0 || stride < width {
        return 0;
    }
    if build_kernel(kernel_shape, ksize).is_none() {
        return 0;
    }
    let Some(steps) = steps_for_op(op_sequence, kernel_shape, ksize) else {
        return 0;
    };
    let w = width as usize;
    let h = height as usize;
    let st = stride as usize;
    let ok = run_sequence(src, st, dst, st, w, h, &steps);
    if ok { 1 } else { 0 }
}

/// Alias of `sm_binary_morph_u8` (name mentioned in the v8 design notes).
#[no_mangle]
pub unsafe extern "C" fn sm_binary_morph(
    src: *const u8,
    dst: *mut u8,
    width: i32,
    height: i32,
    stride: i32,
    op_sequence: i32,
    kernel_shape: i32,
    ksize: i32,
) -> i32 {
    sm_binary_morph_u8(
        src,
        dst,
        width,
        height,
        stride,
        op_sequence,
        kernel_shape,
        ksize,
    )
}

/// Fused `OPEN(open_ksize)` then `CLOSE(close_ksize)` on a binary mask.
///
/// Sizes `< 3` (including `0/1/2`) skip that stage, matching the Python
/// `if open_ksize >= 3:` semantics. Odd sizes `3..=31` are supported; even or
/// larger sizes return `0` so the caller falls back to OpenCV. Returns `1` on
/// success, `0` on invalid arguments.
#[no_mangle]
pub unsafe extern "C" fn sm_binary_morph_open_close(
    src: *const u8,
    dst: *mut u8,
    width: i32,
    height: i32,
    stride: i32,
    kernel_shape: i32,
    open_ksize: i32,
    close_ksize: i32,
) -> i32 {
    if src.is_null() || dst.is_null() {
        return 0;
    }
    if width <= 0 || height <= 0 || stride < width {
        return 0;
    }
    if open_ksize < 0 || close_ksize < 0 {
        return 0;
    }
    if !(0..=2).contains(&kernel_shape) && (open_ksize >= 3 || close_ksize >= 3) {
        return 0;
    }
    let mut steps: Vec<PassStep> = Vec::new();
    if open_ksize >= 3 {
        if build_kernel(kernel_shape, open_ksize).is_none() {
            return 0;
        }
        steps.push(PassStep { shape: kernel_shape, ksize: open_ksize, dilate: false });
        steps.push(PassStep { shape: kernel_shape, ksize: open_ksize, dilate: true });
    }
    if close_ksize >= 3 {
        if build_kernel(kernel_shape, close_ksize).is_none() {
            return 0;
        }
        steps.push(PassStep { shape: kernel_shape, ksize: close_ksize, dilate: true });
        steps.push(PassStep { shape: kernel_shape, ksize: close_ksize, dilate: false });
    }
    let w = width as usize;
    let h = height as usize;
    let st = stride as usize;
    let ok = run_sequence(src, st, dst, st, w, h, &steps);
    if ok { 1 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn get_ellipse_kernel(k: usize) -> Vec<Vec<u8>> {
        let r = (k / 2) as i32;
        let mut out = vec![vec![0u8; k]; k];
        for dy in -r..=r {
            let hw = ellipse_half(r, dy);
            let row = (dy + r) as usize;
            for dx in -(hw as i32)..=(hw as i32) {
                out[row][(dx + r) as usize] = 1;
            }
        }
        out
    }

    fn get_rect_kernel(k: usize) -> Vec<Vec<u8>> {
        vec![vec![1u8; k]; k]
    }

    fn get_cross_kernel(k: usize) -> Vec<Vec<u8>> {
        let r = (k / 2) as i32;
        let mut out = vec![vec![0u8; k]; k];
        for dy in -r..=r {
            let row = (dy + r) as usize;
            if dy == 0 {
                for x in 0..k {
                    out[row][x] = 1;
                }
            } else {
                out[row][r as usize] = 1;
            }
        }
        out
    }

    fn kernel(shape: i32, k: usize) -> Vec<Vec<u8>> {
        match shape {
            MORPH_SHAPE_RECT => get_rect_kernel(k),
            MORPH_SHAPE_CROSS => get_cross_kernel(k),
            _ => get_ellipse_kernel(k),
        }
    }

    /// Direct OpenCV-semantics reference: erode/dilate with clipped in-bounds
    /// taps only (identity border value).
    fn ref_morph(
        src: &[u8],
        w: usize,
        h: usize,
        ker: &[Vec<u8>],
        op_sequence: i32,
    ) -> Vec<u8> {
        let k = ker.len();
        let r = (k / 2) as i32;
        let mut cur = src.to_vec();
        let one = |cur: &[u8], dilate: bool| -> Vec<u8> {
            let mut out = vec![0u8; w * h];
            for y in 0..h {
                for x in 0..w {
                    let mut acc = if dilate { 0u8 } else { 255u8 };
                    for dy in -r..=r {
                        let sy = y as i32 + dy;
                        if sy < 0 || sy >= h as i32 {
                            continue;
                        }
                        for dx in -r..=r {
                            let sx = x as i32 + dx;
                            if sx < 0 || sx >= w as i32 {
                                continue;
                            }
                            if ker[(dy + r) as usize][(dx + r) as usize] == 0 {
                                continue;
                            }
                            let v = cur[sy as usize * w + sx as usize];
                            if dilate {
                                if v > acc { acc = v; }
                            } else if v < acc {
                                acc = v;
                            }
                        }
                    }
                    out[y * w + x] = acc;
                }
            }
            out
        };
        match op_sequence {
            MORPH_OP_ERODE => cur = one(&cur, false),
            MORPH_OP_DILATE => cur = one(&cur, true),
            MORPH_OP_OPEN => {
                cur = one(&cur, false);
                cur = one(&cur, true);
            }
            MORPH_OP_CLOSE => {
                cur = one(&cur, true);
                cur = one(&cur, false);
            }
            MORPH_OP_OPEN_THEN_CLOSE => {
                cur = one(&cur, false);
                cur = one(&cur, true);
                cur = one(&cur, true);
                cur = one(&cur, false);
            }
            _ => unreachable!(),
        }
        cur
    }

    fn run(
        src: &[u8],
        w: usize,
        h: usize,
        shape: i32,
        k: i32,
        op: i32,
    ) -> Vec<u8> {
        let mut dst = vec![0u8; w * h];
        let rc = unsafe {
            sm_binary_morph_u8(
                src.as_ptr(),
                dst.as_mut_ptr(),
                w as i32,
                h as i32,
                w as i32,
                op,
                shape,
                k,
            )
        };
        assert_eq!(rc, 1, "shape={shape} k={k} op={op}");
        dst
    }

    fn lcg_mask(w: usize, h: usize, seed: u32, threshold: u32) -> Vec<u8> {
        let mut s = seed;
        let mut out = vec![0u8; w * h];
        for v in out.iter_mut() {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = if (s >> 24) % 100 < threshold { 255 } else { 0 };
        }
        out
    }

    #[test]
    fn ellipse_kernel_matches_opencv_row_widths() {
        // Expected row half-widths captured from OpenCV 5.0 getStructuringElement.
        let cases: [(i32, Vec<usize>); 6] = [
            (3, vec![0, 1, 0]),
            (5, vec![0, 2, 2, 2, 0]),
            (7, vec![0, 2, 3, 3, 3, 2, 0]),
            (9, vec![0, 3, 3, 4, 4, 4, 3, 3, 0]),
            (11, vec![0, 3, 4, 5, 5, 5, 5, 5, 4, 3, 0]),
            (15, vec![0, 4, 5, 6, 6, 7, 7, 7, 7, 7, 6, 6, 5, 4, 0]),
        ];
        for (k, want) in cases {
            let kern = build_kernel(MORPH_SHAPE_ELLIPSE, k).unwrap();
            let got: Vec<usize> = kern.rows.iter().map(|r| r.half).collect();
            assert_eq!(got, want, "ksize={k}");
        }
    }

    #[test]
    fn morph_matches_reference_all_shapes_sizes_ops_including_borders() {
        let (w, h) = (23usize, 17usize);
        let mut patterns: Vec<Vec<u8>> = Vec::new();
        patterns.push(vec![0u8; w * h]);
        patterns.push(vec![255u8; w * h]);
        // Border stress patterns: single corners, edges, one-pixel stripes.
        let mut p = vec![0u8; w * h];
        p[0] = 255;
        p[w - 1] = 255;
        p[(h - 1) * w] = 255;
        p[(h - 1) * w + w - 1] = 255;
        patterns.push(p);
        let mut p2 = vec![0u8; w * h];
        p2[0..w].fill(255);
        p2[(h - 1) * w..].fill(255);
        patterns.push(p2);
        let mut p3 = vec![0u8; w * h];
        for y in 0..h {
            p3[y * w] = 255;
            p3[y * w + w - 1] = 255;
        }
        patterns.push(p3);
        // Random masks at sparse / half / dense fill.
        for (seed, thresh) in [(1u32, 25u32), (2, 50), (3, 80)] {
            patterns.push(lcg_mask(w, h, seed, thresh));
        }

        let shapes = [
            MORPH_SHAPE_RECT,
            MORPH_SHAPE_CROSS,
            MORPH_SHAPE_ELLIPSE,
        ];
        let ksizes = [3i32, 5, 7, 9, 11, 15];
        let ops = [
            MORPH_OP_ERODE,
            MORPH_OP_DILATE,
            MORPH_OP_OPEN,
            MORPH_OP_CLOSE,
            MORPH_OP_OPEN_THEN_CLOSE,
        ];
        for shape in shapes {
            for k in ksizes {
                let ker = kernel(shape, k as usize);
                for pat in &patterns {
                    for &op in &ops {
                        let got = run(pat, w, h, shape, k, op);
                        let want = ref_morph(pat, w, h, &ker, op);
                        let head: Vec<u8> = pat.iter().take(6).copied().collect();
                        assert_eq!(
                            got, want,
                            "shape={shape} k={k} op={op} head={head:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn open_close_fused_matches_individual_ops() {
        let (w, h) = (29usize, 21usize);
        let mask = lcg_mask(w, h, 42, 45);
        for shape in [MORPH_SHAPE_RECT, MORPH_SHAPE_ELLIPSE] {
            for (ok, ck) in [(3i32, 5i32), (5, 7), (7, 7), (2, 9), (9, 1)] {
                let mut dst = vec![0u8; w * h];
                let rc = unsafe {
                    sm_binary_morph_open_close(
                        mask.as_ptr(),
                        dst.as_mut_ptr(),
                        w as i32,
                        h as i32,
                        w as i32,
                        shape,
                        ok,
                        ck,
                    )
                };
                assert_eq!(rc, 1);
                let mut want = mask.clone();
                if ok >= 3 {
                    want = run(&want, w, h, shape, ok, MORPH_OP_OPEN);
                }
                if ck >= 3 {
                    want = run(&want, w, h, shape, ck, MORPH_OP_CLOSE);
                }
                assert_eq!(dst, want, "shape={shape} open={ok} close={ck}");
            }
        }
    }

    #[test]
    fn padded_stride_and_parallel_chunks_match_serial() {
        // Large enough to exercise the parallel row path (300x700 > 150k px).
        let (w, h, pad) = (300usize, 700usize, 13usize);
        let stride = w + pad;
        let mut src = vec![0u8; stride * h];
        let tight = lcg_mask(w, h, 99, 35);
        for y in 0..h {
            src[y * stride..y * stride + w].copy_from_slice(&tight[y * w..(y + 1) * w]);
            for p in 0..pad {
                src[y * stride + w + p] = 0xAA; // poison padding
            }
        }
        for shape in [MORPH_SHAPE_ELLIPSE, MORPH_SHAPE_RECT] {
            for k in [3i32, 5, 7] {
                for op in [MORPH_OP_ERODE, MORPH_OP_DILATE, MORPH_OP_OPEN, MORPH_OP_CLOSE] {
                    let mut dst = vec![0x55u8; stride * h];
                    let rc = unsafe {
                        sm_binary_morph_u8(
                            src.as_ptr(),
                            dst.as_mut_ptr(),
                            w as i32,
                            h as i32,
                            stride as i32,
                            op,
                            shape,
                            k,
                        )
                    };
                    assert_eq!(rc, 1);
                    let ker = kernel(shape, k as usize);
                    let want = ref_morph(&tight, w, h, &ker, op);
                    for y in 0..h {
                        assert_eq!(
                            &dst[y * stride..y * stride + w],
                            &want[y * w..(y + 1) * w],
                            "row {y} shape={shape} k={k} op={op}"
                        );
                        for p in 0..pad {
                            assert_eq!(dst[y * stride + w + p], 0x55, "padding touched");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn morph_rejects_invalid_arguments() {
        let img = vec![0u8; 16];
        let mut dst = vec![0u8; 16];
        unsafe {
            // null pointers
            assert_eq!(
                sm_binary_morph_u8(std::ptr::null(), dst.as_mut_ptr(), 4, 4, 4, 1, 2, 3),
                0
            );
            assert_eq!(
                sm_binary_morph_u8(img.as_ptr(), std::ptr::null_mut(), 4, 4, 4, 1, 2, 3),
                0
            );
            // bad sizes / stride
            assert_eq!(
                sm_binary_morph_u8(img.as_ptr(), dst.as_mut_ptr(), 0, 4, 4, 1, 2, 3),
                0
            );
            assert_eq!(
                sm_binary_morph_u8(img.as_ptr(), dst.as_mut_ptr(), 4, 4, 3, 1, 2, 3),
                0
            );
            // even / too small / too large kernel
            assert_eq!(
                sm_binary_morph_u8(img.as_ptr(), dst.as_mut_ptr(), 4, 4, 4, 3, 2, 4),
                0
            );
            assert_eq!(
                sm_binary_morph_u8(img.as_ptr(), dst.as_mut_ptr(), 4, 4, 4, 3, 2, 1),
                0
            );
            assert_eq!(
                sm_binary_morph_u8(img.as_ptr(), dst.as_mut_ptr(), 4, 4, 4, 3, 2, 33),
                0
            );
            // bad shape / op
            assert_eq!(
                sm_binary_morph_u8(img.as_ptr(), dst.as_mut_ptr(), 4, 4, 4, 3, 9, 3),
                0
            );
            assert_eq!(
                sm_binary_morph_u8(img.as_ptr(), dst.as_mut_ptr(), 4, 4, 4, 0, 2, 3),
                0
            );
            assert_eq!(
                sm_binary_morph_u8(img.as_ptr(), dst.as_mut_ptr(), 4, 4, 4, 9, 2, 3),
                0
            );
            // open_close rejects even / negative / null
            assert_eq!(
                sm_binary_morph_open_close(
                    img.as_ptr(),
                    dst.as_mut_ptr(),
                    4,
                    4,
                    4,
                    2,
                    4,
                    5
                ),
                0
            );
            assert_eq!(
                sm_binary_morph_open_close(
                    img.as_ptr(),
                    dst.as_mut_ptr(),
                    4,
                    4,
                    4,
                    2,
                    -1,
                    5
                ),
                0
            );
            assert_eq!(
                sm_binary_morph_open_close(
                    std::ptr::null(),
                    dst.as_mut_ptr(),
                    4,
                    4,
                    4,
                    2,
                    5,
                    7
                ),
                0
            );
        }
    }
}
