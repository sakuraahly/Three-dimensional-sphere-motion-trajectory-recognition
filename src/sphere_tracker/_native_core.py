"""Python ctypes bridge to the native Rust geometry core (`sphere_core.dll`).

Zero external Python dependencies beyond `ctypes` and `numpy`.
If `sphere_core.dll` is absent or cannot be loaded, `available()` returns
`False` and callers transparently fall back to the pure-Python/OpenCV path.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from sphere_tracker.paths import ROOT

_C_U8_PTR = ctypes.POINTER(ctypes.c_uint8)
_C_I32_PTR = ctypes.POINTER(ctypes.c_int32)
_C_F64_PTR = ctypes.POINTER(ctypes.c_double)

_CANDIDATE_DLLS: tuple[Path, ...] = (
    ROOT / "native" / "core_rs" / "target" / "release" / "sphere_core.dll",
    ROOT / "native" / "core_rs" / "target" / "x86_64-pc-windows-gnu" / "release" / "sphere_core.dll",
)

_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None
_LIB_VERSION: int = 0
_INIT_DONE: bool = False


def _configure_lib(lib: ctypes.CDLL) -> None:
    lib.sm_core_version.argtypes = []
    lib.sm_core_version.restype = ctypes.c_uint32

    lib.sm_circle_radial_gradient_stats.argtypes = [
        _C_U8_PTR,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        _C_F64_PTR,
        _C_F64_PTR,
    ]
    lib.sm_circle_radial_gradient_stats.restype = ctypes.c_int32

    if hasattr(lib, "sm_circle_radial_gradient_stats_ex"):
        lib.sm_circle_radial_gradient_stats_ex.argtypes = [
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            _C_F64_PTR,
            _C_F64_PTR,
        ]
        lib.sm_circle_radial_gradient_stats_ex.restype = ctypes.c_int32

    lib.sm_refine_circle_subpixel.argtypes = [
        _C_U8_PTR,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        _C_F64_PTR,
        _C_F64_PTR,
        _C_F64_PTR,
    ]
    lib.sm_refine_circle_subpixel.restype = ctypes.c_int32

    if hasattr(lib, "sm_refine_circle_subpixel_ex"):
        lib.sm_refine_circle_subpixel_ex.argtypes = [
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            _C_F64_PTR,
            _C_F64_PTR,
            _C_F64_PTR,
        ]
        lib.sm_refine_circle_subpixel_ex.restype = ctypes.c_int32

    lib.sm_triangulate_rays.argtypes = [
        _C_F64_PTR,
        _C_F64_PTR,
        _C_F64_PTR,
        _C_F64_PTR,
        _C_F64_PTR,
        _C_F64_PTR,
        _C_F64_PTR,
    ]
    lib.sm_triangulate_rays.restype = ctypes.c_int32

    if hasattr(lib, "sm_triangulate_rays_batch"):
        lib.sm_triangulate_rays_batch.argtypes = [
            ctypes.c_int32,
            _C_F64_PTR,
            _C_F64_PTR,
            _C_F64_PTR,
            _C_F64_PTR,
            _C_F64_PTR,
            _C_F64_PTR,
            _C_F64_PTR,
            _C_U8_PTR,
        ]
        lib.sm_triangulate_rays_batch.restype = ctypes.c_int32

    if hasattr(lib, "sm_lattice_bfs_grow"):
        lib.sm_lattice_bfs_grow.argtypes = [
            ctypes.c_int32,
            _C_F64_PTR,
            _C_F64_PTR,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            _C_I32_PTR,
            _C_I32_PTR,
            _C_I32_PTR,
            ctypes.c_int32,
        ]
        lib.sm_lattice_bfs_grow.restype = ctypes.c_int32

    if hasattr(lib, "sm_color_mask_centroid"):
        lib.sm_color_mask_centroid.argtypes = [
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_double,
            ctypes.c_double,
            _C_F64_PTR,
            _C_F64_PTR,
            _C_F64_PTR,
            _C_I32_PTR,
            _C_F64_PTR,
        ]
        lib.sm_color_mask_centroid.restype = ctypes.c_int32

    if hasattr(lib, "sm_saddle_hessian_peaks"):
        lib.sm_saddle_hessian_peaks.argtypes = [
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            _C_I32_PTR,
            _C_I32_PTR,
            ctypes.c_int32,
        ]
        lib.sm_saddle_hessian_peaks.restype = ctypes.c_int32

    if hasattr(lib, "sm_saddle_nms_peaks"):
        lib.sm_saddle_nms_peaks.argtypes = [
            _C_F64_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            _C_I32_PTR,
            _C_I32_PTR,
            ctypes.c_int32,
        ]
        lib.sm_saddle_nms_peaks.restype = ctypes.c_int32


def _ensure_loaded() -> ctypes.CDLL | None:
    global _LIB, _LIB_PATH, _LIB_VERSION, _INIT_DONE
    if _INIT_DONE:
        return _LIB
    _INIT_DONE = True
    for candidate in _CANDIDATE_DLLS:
        if not candidate.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(candidate))
            _configure_lib(lib)
            ver = int(lib.sm_core_version())
            if ver <= 0:
                continue
            _LIB = lib
            _LIB_PATH = candidate
            _LIB_VERSION = ver
            return _LIB
        except OSError:
            continue
    return None


def available() -> bool:
    """Return True iff `sphere_core.dll` is loaded and ready."""
    return _ensure_loaded() is not None


def version() -> int:
    """Return the native core ABI version (0 if unavailable)."""
    _ensure_loaded()
    return _LIB_VERSION


def dll_path() -> Path | None:
    """Return the loaded DLL path, or None if unavailable."""
    _ensure_loaded()
    return _LIB_PATH


def _as_u8_view(gray: np.ndarray) -> tuple[np.ndarray, int, int, int] | None:
    """Return `(buf, w, h, stride)` for a 2D uint8 image with unit pixel stride."""
    if not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.dtype != np.uint8:
        return None
    h, w = int(gray.shape[0]), int(gray.shape[1])
    if h <= 0 or w <= 0:
        return None
    if gray.strides[1] == 1 and gray.strides[0] >= w:
        return gray, w, h, int(gray.strides[0])
    contig = np.ascontiguousarray(gray, dtype=np.uint8)
    return contig, w, h, int(contig.strides[0])


def circle_radial_gradient_stats(
    gray: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    n_samples: int = 96,
    min_magnitude: float = 40.0,
    min_alignment: float = 0.65,
) -> tuple[float, float] | None:
    """Compute `(support, consistency)` via Rust DLL, or `None` if unavailable."""
    lib = _ensure_loaded()
    if lib is None:
        return None
    view = _as_u8_view(gray)
    if view is None:
        return None
    buf, w, h, stride = view
    ptr = buf.ctypes.data_as(_C_U8_PTR)
    out_support = ctypes.c_double(0.0)
    out_consistency = ctypes.c_double(0.0)

    if (
        min_magnitude == 40.0
        and min_alignment == 0.65
    ) or not hasattr(lib, "sm_circle_radial_gradient_stats_ex"):
        ok = lib.sm_circle_radial_gradient_stats(
            ptr,
            w,
            h,
            stride,
            float(cx),
            float(cy),
            float(radius),
            int(n_samples),
            ctypes.byref(out_support),
            ctypes.byref(out_consistency),
        )
    else:
        ok = lib.sm_circle_radial_gradient_stats_ex(
            ptr,
            w,
            h,
            stride,
            float(cx),
            float(cy),
            float(radius),
            int(n_samples),
            float(min_magnitude),
            float(min_alignment),
            ctypes.byref(out_support),
            ctypes.byref(out_consistency),
        )
    if not ok:
        return None
    return float(out_support.value), float(out_consistency.value)


def refine_circle_subpixel(
    gray: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    search_band: float = 2.5,
    n_rays: int = 72,
    step: float = 0.25,
    min_gradient: float = 15.0,
) -> tuple[float, float, float, bool] | None:
    """Refine `(cx, cy, radius)` via Rust DLL; returns `(fx, fy, fr, accepted)` or `None` if unavailable."""
    lib = _ensure_loaded()
    if lib is None:
        return None
    view = _as_u8_view(gray)
    if view is None:
        return None
    buf, w, h, stride = view
    ptr = buf.ctypes.data_as(_C_U8_PTR)
    out_cx = ctypes.c_double(float(cx))
    out_cy = ctypes.c_double(float(cy))
    out_r = ctypes.c_double(float(radius))

    if (
        step == 0.25
        and min_gradient == 15.0
    ) or not hasattr(lib, "sm_refine_circle_subpixel_ex"):
        accepted = lib.sm_refine_circle_subpixel(
            ptr,
            w,
            h,
            stride,
            float(cx),
            float(cy),
            float(radius),
            float(search_band),
            int(n_rays),
            ctypes.byref(out_cx),
            ctypes.byref(out_cy),
            ctypes.byref(out_r),
        )
    else:
        accepted = lib.sm_refine_circle_subpixel_ex(
            ptr,
            w,
            h,
            stride,
            float(cx),
            float(cy),
            float(radius),
            float(search_band),
            float(step),
            float(min_gradient),
            int(n_rays),
            ctypes.byref(out_cx),
            ctypes.byref(out_cy),
            ctypes.byref(out_r),
        )
    if accepted:
        return float(out_cx.value), float(out_cy.value), float(out_r.value), True
    return float(cx), float(cy), float(radius), False


def triangulate_rays(
    o1: np.ndarray | tuple[float, float, float] | list[float],
    d1: np.ndarray | tuple[float, float, float] | list[float],
    o2: np.ndarray | tuple[float, float, float] | list[float],
    d2: np.ndarray | tuple[float, float, float] | list[float],
) -> tuple[np.ndarray, float, float] | None:
    """Triangulate two 3D rays via Rust DLL.

    Returns `(midpoint_3d, ray_dist, angle_deg)` or `None` if unavailable or degenerate.
    """
    lib = _ensure_loaded()
    if lib is None:
        return None
    a_o1 = np.ascontiguousarray(o1, dtype=np.float64).reshape(3)
    a_d1 = np.ascontiguousarray(d1, dtype=np.float64).reshape(3)
    a_o2 = np.ascontiguousarray(o2, dtype=np.float64).reshape(3)
    a_d2 = np.ascontiguousarray(d2, dtype=np.float64).reshape(3)
    out_pt = np.empty(3, dtype=np.float64)
    out_dist = ctypes.c_double(0.0)
    out_angle = ctypes.c_double(0.0)

    ok = lib.sm_triangulate_rays(
        a_o1.ctypes.data_as(_C_F64_PTR),
        a_d1.ctypes.data_as(_C_F64_PTR),
        a_o2.ctypes.data_as(_C_F64_PTR),
        a_d2.ctypes.data_as(_C_F64_PTR),
        out_pt.ctypes.data_as(_C_F64_PTR),
        ctypes.byref(out_dist),
        ctypes.byref(out_angle),
    )
    if not ok:
        return None
    return out_pt, float(out_dist.value), float(out_angle.value)


def triangulate_rays_batch(
    o1: np.ndarray,
    d1: np.ndarray,
    o2: np.ndarray,
    d2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Batch-triangulate ``(N, 3)`` 3D ray pairs in a single Rust FFI call.

    Returns ``(pts, dists, angles, ok)`` where ``pts`` has shape ``(N, 3)``,
    ``dists`` and ``angles`` have shape ``(N,)`` (float64), and ``ok`` has
    shape ``(N,)`` (bool). Returns ``None`` if unavailable or invalid shape.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_triangulate_rays_batch"):
        return None
    a_o1 = np.ascontiguousarray(o1, dtype=np.float64)
    a_d1 = np.ascontiguousarray(d1, dtype=np.float64)
    a_o2 = np.ascontiguousarray(o2, dtype=np.float64)
    a_d2 = np.ascontiguousarray(d2, dtype=np.float64)
    if (
        a_o1.ndim != 2
        or a_o1.shape[1] != 3
        or a_d1.shape != a_o1.shape
        or a_o2.shape != a_o1.shape
        or a_d2.shape != a_o1.shape
    ):
        return None
    n = int(a_o1.shape[0])
    out_pts = np.empty((n, 3), dtype=np.float64)
    out_dists = np.empty(n, dtype=np.float64)
    out_angles = np.empty(n, dtype=np.float64)
    out_ok_u8 = np.empty(n, dtype=np.uint8)
    if n == 0:
        return out_pts, out_dists, out_angles, out_ok_u8.view(np.bool_)

    valid = lib.sm_triangulate_rays_batch(
        n,
        a_o1.ctypes.data_as(_C_F64_PTR),
        a_d1.ctypes.data_as(_C_F64_PTR),
        a_o2.ctypes.data_as(_C_F64_PTR),
        a_d2.ctypes.data_as(_C_F64_PTR),
        out_pts.ctypes.data_as(_C_F64_PTR),
        out_dists.ctypes.data_as(_C_F64_PTR),
        out_angles.ctypes.data_as(_C_F64_PTR),
        out_ok_u8.ctypes.data_as(_C_U8_PTR),
    )
    if valid < 0:
        return None
    return out_pts, out_dists, out_angles, out_ok_u8.view(np.bool_)


def _as_bgr_view(bgr: np.ndarray) -> tuple[np.ndarray, int, int, int] | None:
    """Return ``(buf, w, h, stride)`` for a 3-channel ``(H, W, 3)`` uint8 BGR image."""
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        return None
    h, w = int(bgr.shape[0]), int(bgr.shape[1])
    if h <= 0 or w <= 0:
        return None
    if bgr.strides[2] == 1 and bgr.strides[1] == 3 and bgr.strides[0] >= w * 3:
        return bgr, w, h, int(bgr.strides[0])
    contig = np.ascontiguousarray(bgr, dtype=np.uint8)
    return contig, w, h, int(contig.strides[0])


def color_mask_centroid(
    bgr: np.ndarray,
    h_lo1: int,
    h_hi1: int,
    h_lo2: int = 0,
    h_hi2: int = 0,
    s_min: int = 80,
    v_min: int = 50,
    min_r: float = 4.0,
    max_r: float = 300.0,
) -> tuple[float, float, float, int, float] | None:
    """Native single-pass BGR -> HSV blob detector via Rust DLL.

    Returns ``(cx, cy, radius, area, circularity)`` for the best circular blob
    with equivalent radius in ``[min_r, max_r]``, or ``None`` if not found or
    unavailable.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_color_mask_centroid"):
        return None
    view = _as_bgr_view(bgr)
    if view is None:
        return None
    buf, w, h, stride = view
    out_cx = ctypes.c_double(0.0)
    out_cy = ctypes.c_double(0.0)
    out_r = ctypes.c_double(0.0)
    out_area = ctypes.c_int32(0)
    out_circ = ctypes.c_double(0.0)

    found = lib.sm_color_mask_centroid(
        buf.ctypes.data_as(_C_U8_PTR),
        w,
        h,
        stride,
        int(h_lo1) & 0xFF,
        int(h_hi1) & 0xFF,
        int(h_lo2) & 0xFF,
        int(h_hi2) & 0xFF,
        int(s_min) & 0xFF,
        int(v_min) & 0xFF,
        float(min_r),
        float(max_r),
        ctypes.byref(out_cx),
        ctypes.byref(out_cy),
        ctypes.byref(out_r),
        ctypes.byref(out_area),
        ctypes.byref(out_circ),
    )
    if not found:
        return None
    return (
        float(out_cx.value),
        float(out_cy.value),
        float(out_r.value),
        int(out_area.value),
        float(out_circ.value),
    )


def lattice_bfs_grow(
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    seed_idx: int,
    vx: np.ndarray | tuple[float, float],
    vy: np.ndarray | tuple[float, float],
    est_p: float,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Native 4-neighbour lattice BFS (v3).

    Mirrors ``calib.subgrid_axial`` stage 5 exactly: same seed, neighbour order,
    reverse-neighbour adaptive step and ``dist < tol`` test. Returns
    ``(out_i, out_j, out_pt_idx)`` in BFS insertion order (int32 arrays), or
    ``None`` when the DLL / symbol is unavailable or arguments are invalid —
    callers must then transparently fall back to the pure-Python loop.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_lattice_bfs_grow"):
        return None
    a_x = np.ascontiguousarray(pts_x, dtype=np.float64)
    a_y = np.ascontiguousarray(pts_y, dtype=np.float64)
    if a_x.ndim != 1 or a_y.shape != a_x.shape or a_x.size == 0:
        return None
    n = int(a_x.size)
    seed = int(seed_idx)
    if seed < 0 or seed >= n:
        return None
    a_vx = np.asarray(vx, dtype=np.float64).reshape(2)
    a_vy = np.asarray(vy, dtype=np.float64).reshape(2)
    if not (np.isfinite(est_p) and est_p > 0.0 and np.isfinite(tol) and tol > 0.0):
        return None

    out_i = np.empty(n, dtype=np.int32)
    out_j = np.empty(n, dtype=np.int32)
    out_pt = np.empty(n, dtype=np.int32)
    written = lib.sm_lattice_bfs_grow(
        n,
        a_x.ctypes.data_as(_C_F64_PTR),
        a_y.ctypes.data_as(_C_F64_PTR),
        seed,
        float(a_vx[0]), float(a_vx[1]),
        float(a_vy[0]), float(a_vy[1]),
        float(est_p), float(tol),
        out_i.ctypes.data_as(_C_I32_PTR),
        out_j.ctypes.data_as(_C_I32_PTR),
        out_pt.ctypes.data_as(_C_I32_PTR),
        n,
    )
    if written <= 0:
        return None
    return out_i[:written], out_j[:written], out_pt[:written]


def saddle_hessian_peaks(
    gray: np.ndarray,
    sigma: float,
    margin: int,
    nms_r: int,
    pct_q: float = 0.85,
    thresh_scale: float = 0.25,
) -> np.ndarray | None:
    """Native fused Hessian saddle peaks (v4).

    Returns ``(N, 2) float32`` of ``(x, y)`` in ``np.where(mask)`` order
    (y ascending, x ascending), or ``None`` when the DLL/symbol is
    unavailable, the image is not a ``uint8`` 2-D array, the arguments are
    invalid, or no positive saddle response exists (callers must then
    transparently fall back to the OpenCV path).
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_saddle_hessian_peaks"):
        return None
    view = _as_u8_view(gray)
    if view is None:
        return None
    buf, w, h, stride = view
    if not (
        np.isfinite(sigma) and sigma > 0.0
        and int(margin) >= 0
        and int(nms_r) >= 0
        and np.isfinite(pct_q) and 0.0 <= pct_q <= 1.0
        and np.isfinite(thresh_scale)
    ):
        return None

    capacity = min(w * h, 8192)
    while True:
        out_x = np.empty(capacity, dtype=np.int32)
        out_y = np.empty(capacity, dtype=np.int32)
        written = lib.sm_saddle_hessian_peaks(
            buf.ctypes.data_as(_C_U8_PTR),
            w, h, stride,
            float(sigma), int(margin), int(nms_r),
            float(pct_q), float(thresh_scale),
            out_x.ctypes.data_as(_C_I32_PTR),
            out_y.ctypes.data_as(_C_I32_PTR),
            capacity,
        )
        if written == -2:
            capacity *= 2
            if capacity > w * h:
                return None
            continue
        if written <= 0:
            return None
        return np.stack([out_x[:written], out_y[:written]], axis=1).astype(np.float32)


def saddle_nms_peaks(
    saddle: np.ndarray,
    margin: int,
    nms_r: int,
    pct_q: float = 0.85,
    thresh_scale: float = 0.25,
) -> np.ndarray | None:
    """v5 混合分流：对已算好的 Hessian 鞍点响应做 O(N) 分位阈值 + NMS + 峰收集。

    输入必须是 2-D ``float64``（内部保证 C 连续，不修改原缓冲）。对外契约与
    :func:`saddle_hessian_peaks` 相同：返回 ``(N, 2) float32`` 的 ``(x, y)``
    （y 升序、x 升序），DLL/符号缺失、参数非法、无正响应时返回 ``None``，
    调用方据此透明回退纯 OpenCV 路径。
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_saddle_nms_peaks"):
        return None
    if (not isinstance(saddle, np.ndarray) or saddle.ndim != 2
            or saddle.dtype != np.float64 or saddle.size == 0):
        return None
    if not (
        int(margin) >= 0
        and int(nms_r) >= 0
        and np.isfinite(pct_q) and 0.0 <= pct_q <= 1.0
        and np.isfinite(thresh_scale)
    ):
        return None

    buf = np.ascontiguousarray(saddle, dtype=np.float64)
    h, w = int(buf.shape[0]), int(buf.shape[1])
    capacity = min(w * h, 8192)
    while True:
        out_x = np.empty(capacity, dtype=np.int32)
        out_y = np.empty(capacity, dtype=np.int32)
        written = lib.sm_saddle_nms_peaks(
            buf.ctypes.data_as(_C_F64_PTR),
            w, h, int(margin), int(nms_r),
            float(pct_q), float(thresh_scale),
            out_x.ctypes.data_as(_C_I32_PTR),
            out_y.ctypes.data_as(_C_I32_PTR),
            capacity,
        )
        if written == -2:
            capacity *= 2
            if capacity > w * h:
                return None
            continue
        if written <= 0:
            return None
        return np.stack([out_x[:written], out_y[:written]], axis=1).astype(np.float32)
