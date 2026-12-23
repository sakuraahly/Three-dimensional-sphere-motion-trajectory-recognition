"""Python ctypes bridge to the native Rust geometry core (`sphere_core.dll`).

Zero external Python dependencies beyond `ctypes` and `numpy`.
If `sphere_core.dll` is absent or cannot be loaded, `available()` returns
`False` and callers transparently fall back to the pure-Python/OpenCV path.
"""

from __future__ import annotations

import ctypes
import math
import threading
from pathlib import Path

import numpy as np

from sphere_tracker.paths import ROOT

_C_U8_PTR = ctypes.POINTER(ctypes.c_uint8)
_C_I32_PTR = ctypes.POINTER(ctypes.c_int32)
_C_F32_PTR = ctypes.POINTER(ctypes.c_float)
_C_F64_PTR = ctypes.POINTER(ctypes.c_double)

#: Number of doubles written by :func:`color_mask_centroid_multi` (mirrors the
#: Rust `color_blob::N_STATS` contract; keep the two in sync).
COLOR_MULTI_STATS = 12

_CANDIDATE_DLLS: tuple[Path, ...] = (
    ROOT / "native" / "core_rs" / "target" / "release" / "sphere_core.dll",
    ROOT / "native" / "core_rs" / "target" / "x86_64-pc-windows-gnu" / "release" / "sphere_core.dll",
)

_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None
_LIB_VERSION: int = 0
_INIT_DONE: bool = False
_LOAD_LOCK = threading.Lock()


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

    # ---- v6 -----------------------------------------------------------------
    if hasattr(lib, "sm_saddle_hessian_peaks_f32"):
        lib.sm_saddle_hessian_peaks_f32.argtypes = [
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
        lib.sm_saddle_hessian_peaks_f32.restype = ctypes.c_int32

    if hasattr(lib, "sm_median_blur_u8"):
        lib.sm_median_blur_u8.argtypes = [
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            _C_U8_PTR,
        ]
        lib.sm_median_blur_u8.restype = ctypes.c_int32

    if hasattr(lib, "sm_circle_edge_support"):
        lib.sm_circle_edge_support.argtypes = [
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
        ]
        lib.sm_circle_edge_support.restype = ctypes.c_int32

    if hasattr(lib, "sm_fit_circle_robust"):
        lib.sm_fit_circle_robust.argtypes = [
            ctypes.c_int32,
            _C_F64_PTR,
            _C_F64_PTR,
            ctypes.c_int32,
            ctypes.c_double,
            _C_F64_PTR,
            _C_F64_PTR,
            _C_F64_PTR,
        ]
        lib.sm_fit_circle_robust.restype = ctypes.c_int32

    if hasattr(lib, "sm_radial_consistency"):
        lib.sm_radial_consistency.argtypes = [
            ctypes.c_int32,
            _C_F64_PTR,
            _C_F64_PTR,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        lib.sm_radial_consistency.restype = ctypes.c_double

    if hasattr(lib, "sm_circle_ring_scores"):
        lib.sm_circle_ring_scores.argtypes = [
            _C_F32_PTR,
            _C_F32_PTR,
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            _C_F64_PTR,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            _C_F32_PTR,
            ctypes.c_int32,
        ]
        lib.sm_circle_ring_scores.restype = ctypes.c_int32

    if hasattr(lib, "sm_bg_median_bgr"):
        lib.sm_bg_median_bgr.argtypes = [
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            _C_F64_PTR,
        ]
        lib.sm_bg_median_bgr.restype = ctypes.c_int32

    if hasattr(lib, "sm_solid_diff_mask"):
        lib.sm_solid_diff_mask.argtypes = [
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            _C_U8_PTR,
        ]
        lib.sm_solid_diff_mask.restype = ctypes.c_int32

    if hasattr(lib, "sm_color_mask_centroid_multi"):
        lib.sm_color_mask_centroid_multi.argtypes = [
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            _C_U8_PTR,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            _C_F64_PTR,
        ]
        lib.sm_color_mask_centroid_multi.restype = ctypes.c_int32

    # ---- v7 -----------------------------------------------------------------
    if hasattr(lib, "sm_color_hsv_mask_multi"):
        lib.sm_color_hsv_mask_multi.argtypes = [
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            _C_U8_PTR,
            _C_U8_PTR,
        ]
        lib.sm_color_hsv_mask_multi.restype = ctypes.c_int32

    if hasattr(lib, "sm_ring_energy_ratio"):
        lib.sm_ring_energy_ratio.argtypes = [
            _C_F32_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            _C_F64_PTR,
        ]
        lib.sm_ring_energy_ratio.restype = ctypes.c_int32

    if hasattr(lib, "sm_u8_percentile"):
        lib.sm_u8_percentile.argtypes = [
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            _C_F64_PTR,
        ]
        lib.sm_u8_percentile.restype = ctypes.c_int32

    # ---- v8 -----------------------------------------------------------------
    if hasattr(lib, "sm_frame_quality_u8"):
        lib.sm_frame_quality_u8.argtypes = [
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            _C_F64_PTR,
        ]
        lib.sm_frame_quality_u8.restype = ctypes.c_int32

    if hasattr(lib, "sm_frames_quality_u8_batch"):
        lib.sm_frames_quality_u8_batch.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            _C_I32_PTR,
            _C_I32_PTR,
            _C_I32_PTR,
            _C_F64_PTR,
        ]
        lib.sm_frames_quality_u8_batch.restype = ctypes.c_int32

    if hasattr(lib, "sm_binary_morph_u8"):
        lib.sm_binary_morph_u8.argtypes = [
            _C_U8_PTR,
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.sm_binary_morph_u8.restype = ctypes.c_int32

    if hasattr(lib, "sm_binary_morph_open_close"):
        lib.sm_binary_morph_open_close.argtypes = [
            _C_U8_PTR,
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.sm_binary_morph_open_close.restype = ctypes.c_int32

    # ---- v9 -----------------------------------------------------------------
    if hasattr(lib, "sm_binary_circle_blobs_u8"):
        lib.sm_binary_circle_blobs_u8.argtypes = [
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            _C_F64_PTR,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            _C_I32_PTR,
            ctypes.c_int32,
            _C_I32_PTR,
            _C_I32_PTR,
        ]
        lib.sm_binary_circle_blobs_u8.restype = ctypes.c_int32

    if hasattr(lib, "sm_hough_circles_u8"):
        lib.sm_hough_circles_u8.argtypes = [
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_int32,
            _C_U8_PTR,
            _C_F64_PTR,
            ctypes.c_int32,
        ]
        lib.sm_hough_circles_u8.restype = ctypes.c_int32

    # ---- v10 ----------------------------------------------------------------
    if hasattr(lib, "sm_static_scene_diff_stats_u8"):
        lib.sm_static_scene_diff_stats_u8.argtypes = [
            _C_U8_PTR,
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            _C_F64_PTR,
        ]
        lib.sm_static_scene_diff_stats_u8.restype = ctypes.c_int32

    if hasattr(lib, "sm_signed_diff_otsu_pair_u8"):
        lib.sm_signed_diff_otsu_pair_u8.argtypes = [
            _C_U8_PTR,
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            _C_U8_PTR,
            _C_U8_PTR,
            _C_F64_PTR,
            _C_F64_PTR,
        ]
        lib.sm_signed_diff_otsu_pair_u8.restype = ctypes.c_int32

    if hasattr(lib, "sm_gray_bg_diff_mask_u8"):
        lib.sm_gray_bg_diff_mask_u8.argtypes = [
            _C_U8_PTR,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_int32,
            _C_U8_PTR,
        ]
        lib.sm_gray_bg_diff_mask_u8.restype = ctypes.c_int32

    # ---- v11 ----------------------------------------------------------------
    if hasattr(lib, "sm_lighting_stats_bgr_u8"):
        lib.sm_lighting_stats_bgr_u8.argtypes = [
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            _C_F64_PTR,
        ]
        lib.sm_lighting_stats_bgr_u8.restype = ctypes.c_int32

    if hasattr(lib, "sm_adaptive_wb_hsv_mask_u8"):
        lib.sm_adaptive_wb_hsv_mask_u8.argtypes = [
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            _C_U8_PTR,
            ctypes.c_int32,
            _C_U8_PTR,
            ctypes.c_int32,
        ]
        lib.sm_adaptive_wb_hsv_mask_u8.restype = ctypes.c_int32

    if hasattr(lib, "sm_denoise_enhance_gray_u8"):
        lib.sm_denoise_enhance_gray_u8.argtypes = [
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            _C_U8_PTR,
            ctypes.c_int32,
        ]
        lib.sm_denoise_enhance_gray_u8.restype = ctypes.c_int32

    if hasattr(lib, "sm_photometric_diff_mask_u8"):
        lib.sm_photometric_diff_mask_u8.argtypes = [
            _C_U8_PTR,
            _C_U8_PTR,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            _C_U8_PTR,
            ctypes.c_int32,
        ]
        lib.sm_photometric_diff_mask_u8.restype = ctypes.c_int32


def _ensure_loaded() -> ctypes.CDLL | None:
    global _LIB, _LIB_PATH, _LIB_VERSION, _INIT_DONE
    if _INIT_DONE:
        return _LIB
    with _LOAD_LOCK:
        if _INIT_DONE:
            return _LIB
        try:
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
        finally:
            # Published LAST so a concurrent thread that sees `_INIT_DONE == True`
            # without taking the lock always observes the fully-assigned `_LIB`.
            _INIT_DONE = True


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


# ===========================================================================
# v6 kernels
# ===========================================================================
def saddle_hessian_peaks_f32(
    gray: np.ndarray,
    sigma: float,
    margin: int,
    nms_r: int,
    pct_q: float = 0.85,
    thresh_scale: float = 0.25,
) -> np.ndarray | None:
    """v6 fused **f32** Hessian saddle peaks (multi-threaded rows).

    Same contract as :func:`saddle_hessian_peaks`, but every intermediate is
    ``f32`` and the Gaussian / Sobel / NMS passes are split across a few worker
    threads. Measured 2026-12-14 on the calibration checkerboard render:

    ============  =========  =========
    frame         f64 path   f32 path
    ============  =========  =========
    720x540       17.7 ms     6.2 ms
    1280x720      53.3 ms    14.7 ms
    1920x1080     75.9 ms    39.7 ms
    ============  =========  =========

    The candidate set is a **positional superset** of the f64 set: every f64
    candidate lies within 1.41 px of an f32 candidate (verified on all three
    sizes, none beyond 1.5 px), and every f32 candidate lies within 1.41 px of
    an f64 one. Since `cornerSubPix` re-locates each candidate on the true
    corner, the lattice is unchanged.

    Returns ``(N, 2) float32`` ``(x, y)`` (y ascending, x ascending), or
    ``None`` when the DLL/symbol is unavailable, the image is not a 2-D
    ``uint8`` array, the arguments are invalid, or no positive saddle response
    exists — callers then fall back transparently.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_saddle_hessian_peaks_f32"):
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
        written = lib.sm_saddle_hessian_peaks_f32(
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


def median_blur(gray: np.ndarray, ksize: int) -> np.ndarray | None:
    """v6 exact 8-bit median blur, bit-identical to ``cv2.medianBlur``.

    Only worth the call for ``ksize >= 7``: OpenCV's sorting-network path for
    ``ksize <= 5`` is faster than any histogram walk (0.47 ms vs 5.6 ms at
    1080p). Returns ``None`` when the DLL/symbol is unavailable or the input is
    not a 2-D ``uint8`` array, so callers fall back to OpenCV.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_median_blur_u8"):
        return None
    view = _as_u8_view(gray)
    if view is None:
        return None
    buf, w, h, stride = view
    k = int(ksize)
    if k < 3 or k % 2 == 0 or k > 255:
        return None
    out = np.empty((h, w), dtype=np.uint8)
    ok = lib.sm_median_blur_u8(
        buf.ctypes.data_as(_C_U8_PTR),
        w, h, stride, k,
        out.ctypes.data_as(_C_U8_PTR),
    )
    if not ok:
        return None
    return out


def circle_edge_support(
    edges: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    samples: int = 72,
) -> float | None:
    """v6 hit count of a circle against an edge map, as a 0..1 fraction.

    Mirrors ``geometry.circle_edge_support`` exactly (3x3 ``any()``
    neighbourhood, 1-pixel inset, ``np.rint`` sample positions). Returns
    ``None`` when the DLL/symbol is unavailable or the input is invalid.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_circle_edge_support"):
        return None
    view = _as_u8_view(edges)
    if view is None:
        return None
    buf, w, h, stride = view
    n = int(samples)
    if n <= 0 or not np.isfinite(radius):
        return None
    hit = lib.sm_circle_edge_support(
        buf.ctypes.data_as(_C_U8_PTR),
        w, h, stride,
        float(cx), float(cy), float(radius), n,
    )
    if hit < 0:
        return None
    return float(hit) / float(n)


def fit_circle_robust(
    points: np.ndarray,
    iterations: int = 3,
    trim_sigma: float = 2.0,
) -> tuple[float, float, float] | None:
    """v6 Taubin + iterative sigma-trim circle fit (``geometry.fit_circle_robust``).

    Returns ``(cx, cy, r)`` or ``None`` when the DLL/symbol is unavailable or
    the input has fewer than 3 points / non-finite values.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_fit_circle_robust"):
        return None
    pts = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 2)
    n = int(pts.shape[0])
    if n < 3:
        return None
    xs = np.ascontiguousarray(pts[:, 0])
    ys = np.ascontiguousarray(pts[:, 1])
    out_cx = ctypes.c_double(0.0)
    out_cy = ctypes.c_double(0.0)
    out_r = ctypes.c_double(0.0)
    ok = lib.sm_fit_circle_robust(
        n,
        xs.ctypes.data_as(_C_F64_PTR),
        ys.ctypes.data_as(_C_F64_PTR),
        int(iterations), float(trim_sigma),
        ctypes.byref(out_cx), ctypes.byref(out_cy), ctypes.byref(out_r),
    )
    if not ok:
        return None
    return float(out_cx.value), float(out_cy.value), float(out_r.value)


def radial_consistency(
    points: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
) -> float | None:
    """v6 ``geometry.radial_consistency`` (population sigma, clamped at 0)."""
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_radial_consistency"):
        return None
    pts = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 2)
    n = int(pts.shape[0])
    if n < 3:
        return None
    xs = np.ascontiguousarray(pts[:, 0])
    ys = np.ascontiguousarray(pts[:, 1])
    val = lib.sm_radial_consistency(
        n,
        xs.ctypes.data_as(_C_F64_PTR),
        ys.ctypes.data_as(_C_F64_PTR),
        float(cx), float(cy), float(radius),
    )
    if not np.isfinite(val):
        return None
    return float(val)


def circle_ring_scores(
    gx: np.ndarray,
    gy: np.ndarray,
    edges: np.ndarray,
    centers: np.ndarray,
    radius: float,
    n_angles: int = 72,
    min_magnitude: float = 20.0,
    min_alignment: float = 0.5,
) -> np.ndarray | None:
    """v6 batch ring scores for ``metal._ring_scores`` (same radius, N centres).

    ``gx`` / ``gy`` must be contiguous ``float32`` ``(h, w)``, ``edges``
    contiguous ``uint8`` ``(h, w)``, ``centers`` ``(N, 2)``. Returns a
    ``(N,) float32`` array or ``None`` when the DLL/symbol is unavailable or the
    shapes do not match.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_circle_ring_scores"):
        return None
    if not (
        isinstance(gx, np.ndarray) and isinstance(gy, np.ndarray)
        and isinstance(edges, np.ndarray)
        and gx.dtype == np.float32 and gy.dtype == np.float32
        and edges.dtype == np.uint8
        and gx.ndim == 2 and gy.shape == gx.shape and edges.shape == gx.shape
        and gx.flags["C_CONTIGUOUS"] and gy.flags["C_CONTIGUOUS"]
        and edges.flags["C_CONTIGUOUS"]
    ):
        return None
    h, w = int(gx.shape[0]), int(gx.shape[1])
    ctr = np.ascontiguousarray(centers, dtype=np.float64).reshape(-1, 2)
    n = int(ctr.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    out = np.empty(n, dtype=np.float32)
    ok = lib.sm_circle_ring_scores(
        gx.ctypes.data_as(_C_F32_PTR),
        gy.ctypes.data_as(_C_F32_PTR),
        edges.ctypes.data_as(_C_U8_PTR),
        w, h,
        ctr.ctypes.data_as(_C_F64_PTR),
        float(radius), int(n_angles),
        float(min_magnitude), float(min_alignment),
        out.ctypes.data_as(_C_F32_PTR),
        n,
    )
    if not ok:
        return None
    return out


def bg_median_bgr(frame: np.ndarray, band: int) -> np.ndarray | None:
    """v6 median BGR colour of the four border bands (``metal._background_color``).

    Reproduces the NumPy reference exactly, corner double-counting included.
    Returns ``(3,) float64`` as ``(B, G, R)`` or ``None``.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_bg_median_bgr"):
        return None
    if (
        not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
        or frame.dtype != np.uint8
    ):
        return None
    img = np.ascontiguousarray(frame, dtype=np.uint8)
    h, w = int(img.shape[0]), int(img.shape[1])
    if int(band) <= 0 or int(band) > h or int(band) > w:
        return None
    out = np.zeros(3, dtype=np.float64)
    ok = lib.sm_bg_median_bgr(
        img.ctypes.data_as(_C_U8_PTR),
        w, h, int(img.strides[0]), int(band),
        out.ctypes.data_as(_C_F64_PTR),
    )
    if not ok:
        return None
    return out


def solid_diff_mask(
    frame: np.ndarray,
    bg: np.ndarray,
    thresh: float,
) -> np.ndarray | None:
    """v6 foreground mask = ``sqrt(sum((pixel - bg)^2)) > thresh`` in one pass.

    ``bg`` is rounded with ``np.rint`` here so the (banker's) rounding lives in
    exactly one place, matching ``metal._from_solid_background``.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_solid_diff_mask"):
        return None
    if (
        not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
        or frame.dtype != np.uint8
    ):
        return None
    bg_arr = np.rint(np.asarray(bg, dtype=np.float64).reshape(3)).astype(np.int32)
    img = np.ascontiguousarray(frame, dtype=np.uint8)
    h, w = int(img.shape[0]), int(img.shape[1])
    out = np.empty((h, w), dtype=np.uint8)
    ok = lib.sm_solid_diff_mask(
        img.ctypes.data_as(_C_U8_PTR),
        w, h, int(img.strides[0]),
        int(bg_arr[0]), int(bg_arr[1]), int(bg_arr[2]),
        float(thresh),
        out.ctypes.data_as(_C_U8_PTR),
    )
    if not ok:
        return None
    return out


def color_mask_centroid_multi(
    bgr: np.ndarray,
    ranges: list[tuple[int, int, int, int]],
    min_r: float,
    max_r: float,
    seed: tuple[float, float] | None = None,
    seed_gate: float = 0.0,
    want_stats: bool = True,
) -> tuple[float, float, float, int, float, dict] | None:
    """v6 single-pass N-range HSV blob detector with optional shape statistics.

    ``ranges`` is a list of ``(h_lo, h_hi, s_min, v_min)`` tuples (per-range
    S/V minima, up to 8 ranges). With ``seed`` + ``seed_gate > 0`` blobs whose
    centroid is within ``seed_gate`` pixels of the seed win over far-away ones
    (never rejects: if nothing is near the seed the global best is returned).

    ``want_stats=False`` skips the bbox / saturation / hue accumulators, which
    makes the call cost the same as the lean v2 kernel — use it on the tracked
    ROI path where only centroid + radius are needed.

    Returns ``(cx, cy, r, area, circularity, stats)`` where ``stats`` carries
    ``aspect`` / ``extent`` / ``mean_sat`` / ``hue_mean`` / ``hue_std`` /
    ``bbox_w`` / ``bbox_h`` (all zero when ``want_stats`` is False), or ``None``
    when unavailable / nothing matched.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_color_mask_centroid_multi"):
        return None
    view = _as_bgr_view(bgr)
    if view is None:
        return None
    buf, w, h, stride = view
    if not ranges or len(ranges) > 8:
        return None
    spec = np.zeros((len(ranges), 4), dtype=np.uint8)
    for i, (h_lo, h_hi, s_min, v_min) in enumerate(ranges):
        spec[i, 0] = int(h_lo) & 0xFF
        spec[i, 1] = int(h_hi) & 0xFF
        spec[i, 2] = int(s_min) & 0xFF
        spec[i, 3] = int(v_min) & 0xFF
    spec = np.ascontiguousarray(spec)
    sx, sy = (0.0, 0.0) if seed is None else (float(seed[0]), float(seed[1]))
    gate = float(seed_gate) if seed is not None else 0.0
    stats = np.zeros(COLOR_MULTI_STATS, dtype=np.float64)
    found = lib.sm_color_mask_centroid_multi(
        buf.ctypes.data_as(_C_U8_PTR),
        w, h, stride,
        len(ranges),
        spec.ctypes.data_as(_C_U8_PTR),
        float(min_r), float(max_r),
        sx, sy, gate,
        1 if want_stats else 0,
        stats.ctypes.data_as(_C_F64_PTR),
    )
    if not found:
        return None
    return (
        float(stats[0]),
        float(stats[1]),
        float(stats[2]),
        int(stats[3]),
        float(stats[4]),
        {
            "aspect": float(stats[5]),
            "extent": float(stats[6]),
            "mean_sat": float(stats[7]),
            "hue_mean": float(stats[8]),
            "hue_std": float(stats[9]),
            "bbox_w": float(stats[10]),
            "bbox_h": float(stats[11]),
        },
    )


def color_hsv_mask_multi(
    bgr: np.ndarray,
    ranges: list[tuple[int, int, int, int, int, int]],
) -> np.ndarray | None:
    """v7 fused ``BGR2HSV`` + N-range ``inRange`` + OR mask (row-parallel).

    ``ranges`` is a list of ``(h_lo, h_hi, s_lo, s_hi, v_lo, v_hi)`` tuples —
    exactly the ``lower`` / ``upper`` triples an OpenCV caller would pass to
    ``cv2.inRange`` (bounds inclusive, up to 8 ranges, OR-ed).

    Returns a contiguous ``(h, w) uint8`` mask of ``0 / 255`` that is
    **bit-identical** to::

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, lo, hi)

    or ``None`` when the DLL/symbol is unavailable, the input is not a 3-channel
    ``uint8`` image, or the range count is outside ``1..=8`` (callers fall back
    to the OpenCV path). The kernel writes the mask directly, so it never
    allocates the ``h x w x 3`` HSV intermediate.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_color_hsv_mask_multi"):
        return None
    view = _as_bgr_view(bgr)
    if view is None:
        return None
    if not ranges or len(ranges) > 8:
        return None
    buf, w, h, stride = view
    spec = np.zeros((len(ranges), 6), dtype=np.uint8)
    for i, (h_lo, h_hi, s_lo, s_hi, v_lo, v_hi) in enumerate(ranges):
        spec[i, 0] = int(h_lo) & 0xFF
        spec[i, 1] = int(h_hi) & 0xFF
        spec[i, 2] = int(s_lo) & 0xFF
        spec[i, 3] = int(s_hi) & 0xFF
        spec[i, 4] = int(v_lo) & 0xFF
        spec[i, 5] = int(v_hi) & 0xFF
    out = np.empty((h, w), dtype=np.uint8)
    ok = lib.sm_color_hsv_mask_multi(
        buf.ctypes.data_as(_C_U8_PTR),
        w, h, stride,
        len(ranges),
        spec.ctypes.data_as(_C_U8_PTR),
        out.ctypes.data_as(_C_U8_PTR),
    )
    if not ok:
        return None
    return out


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

def ring_energy_ratio(
    energy: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
) -> float | None:
    """v6 `metal._interior_smoothness` 的比值：内圈均值 / (外环均值 + 1e-6)。

    `energy` 是 `float32` 的 `(h, w)` 高频能量图（`|Laplacian|`）。
    内圈是 `d <= 0.82r`、外环是 `1.15r <= d <= 1.6r`。任一圈不足 20 像素
    （球太小/贴边）时返回 `None`，调用方按"不平滑"处理（比值 1.0）。
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_ring_energy_ratio"):
        return None
    if (not isinstance(energy, np.ndarray) or energy.ndim != 2
            or energy.dtype != np.float32 or not energy.flags["C_CONTIGUOUS"]):
        return None
    h, w = int(energy.shape[0]), int(energy.shape[1])
    if h <= 0 or w <= 0:
        return None
    out = ctypes.c_double(0.0)
    ok = lib.sm_ring_energy_ratio(
        energy.ctypes.data_as(_C_F32_PTR), w, h,
        float(cx), float(cy), float(radius), ctypes.byref(out))
    if not ok:
        return None
    return float(out.value)


def u8_percentile(gray: np.ndarray, q: float) -> float | None:
    """v6 精确 `np.percentile(uint8_image, q)`（256 桶直方图，无排序）。

    `uint8` 数据是整数，NumPy 的分位数就是"两个相邻序值的线性插值"，
    直方图能把它逐位还原。返回 `None` 表示 DLL/符号不可用或参数非法。
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_u8_percentile"):
        return None
    view = _as_u8_view(gray)
    if view is None:
        return None
    buf, w, h, stride = view
    if not np.isfinite(q) or not (0.0 <= q <= 100.0):
        return None
    out = ctypes.c_double(0.0)
    ok = lib.sm_u8_percentile(
        buf.ctypes.data_as(_C_U8_PTR), w, h, stride, float(q), ctypes.byref(out))
    if not ok:
        return None
    return float(out.value)


# ===========================================================================
# v8 kernels: image quality metrics + exact binary morphology
# ===========================================================================
#: Number of f64 metrics per frame in `frame_quality` / `frames_quality`.
QUALITY_METRICS = 5

#: Kernel shapes (same integers as `cv2.MORPH_RECT` / `MORPH_CROSS` / `MORPH_ELLIPSE`).
MORPH_SHAPE_RECT = 0
MORPH_SHAPE_CROSS = 1
MORPH_SHAPE_ELLIPSE = 2

#: Operation sequences for `binary_morph`.
MORPH_OP_ERODE = 1
MORPH_OP_DILATE = 2
MORPH_OP_OPEN = 3
MORPH_OP_CLOSE = 4
MORPH_OP_OPEN_THEN_CLOSE = 5

#: Largest odd kernel side supported by the Rust morphology kernels.
MORPH_MAX_KSIZE = 31


def frame_quality(gray: np.ndarray) -> tuple[float, float, float, float, float] | None:
    """v8 single-pass centre-crop quality metrics for one uint8 gray frame.

    Returns ``(sharp, bright, contrast, over, under)`` matching
    ``quality.frames_quality`` semantics (25%..75% centre crop, Laplacian
    variance, population mean/std, >245 / <12 fractions), or ``None`` when the
    DLL/symbol is unavailable or the input/crop is invalid.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_frame_quality_u8"):
        return None
    view = _as_u8_view(gray)
    if view is None:
        return None
    buf, w, h, stride = view
    cx0, cx1 = int(w * 0.25), int(w * 0.75)
    cy0, cy1 = int(h * 0.25), int(h * 0.75)
    if cx1 - cx0 < 2 or cy1 - cy0 < 2:
        return None
    out = np.empty(QUALITY_METRICS, dtype=np.float64)
    ok = lib.sm_frame_quality_u8(
        buf.ctypes.data_as(_C_U8_PTR),
        w, h, stride,
        out.ctypes.data_as(_C_F64_PTR),
    )
    if not ok:
        return None
    return (float(out[0]), float(out[1]), float(out[2]),
            float(out[3]), float(out[4]))


def frames_quality(
    grays: list[np.ndarray],
) -> list[tuple[float, float, float, float, float]] | None:
    """v8 batch version of :func:`frame_quality` (parallel across frames).

    Returns one ``(sharp, bright, contrast, over, under)`` tuple per frame, or
    ``None`` if any input is invalid / the DLL or symbol is unavailable, so the
    caller can fall back cleanly to the Python/OpenCV path.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_frames_quality_u8_batch"):
        return None
    if not grays:
        return []
    views: list[tuple[np.ndarray, int, int, int]] = []
    for gray in grays:
        view = _as_u8_view(gray)
        if view is None:
            return None
        buf, w, h, stride = view
        cx0, cx1 = int(w * 0.25), int(w * 0.75)
        cy0, cy1 = int(h * 0.25), int(h * 0.75)
        if cx1 - cx0 < 2 or cy1 - cy0 < 2:
            return None
        views.append(view)
    n = len(views)
    ptrs = (ctypes.c_void_p * n)(
        *[ctypes.c_void_p(int(v[0].ctypes.data)) for v in views]
    )
    widths = np.ascontiguousarray([v[1] for v in views], dtype=np.int32)
    heights = np.ascontiguousarray([v[2] for v in views], dtype=np.int32)
    strides = np.ascontiguousarray([v[3] for v in views], dtype=np.int32)
    out = np.empty(n * QUALITY_METRICS, dtype=np.float64)
    ok = lib.sm_frames_quality_u8_batch(
        n,
        ptrs,
        widths.ctypes.data_as(_C_I32_PTR),
        heights.ctypes.data_as(_C_I32_PTR),
        strides.ctypes.data_as(_C_I32_PTR),
        out.ctypes.data_as(_C_F64_PTR),
    )
    if not ok:
        return None
    return [
        (
            float(out[i * QUALITY_METRICS + 0]),
            float(out[i * QUALITY_METRICS + 1]),
            float(out[i * QUALITY_METRICS + 2]),
            float(out[i * QUALITY_METRICS + 3]),
            float(out[i * QUALITY_METRICS + 4]),
        )
        for i in range(n)
    ]


def _morph_ksize(k: int) -> int | None:
    """Validate an odd kernel side in ``3..=MORPH_MAX_KSIZE``; else ``None``."""
    if isinstance(k, bool):
        return None
    try:
        ki = int(k)
    except (TypeError, ValueError, OverflowError):
        return None
    try:
        if ki != k:
            return None
    except Exception:  # noqa: BLE001 - exotic comparison objects
        return None
    if ki < 3 or ki % 2 == 0 or ki > MORPH_MAX_KSIZE:
        return None
    return ki


def _prep_morph_input(src: np.ndarray) -> tuple[np.ndarray, int, int] | None:
    if not isinstance(src, np.ndarray) or src.ndim != 2 or src.dtype != np.uint8:
        return None
    h, w = int(src.shape[0]), int(src.shape[1])
    if h <= 0 or w <= 0:
        return None
    if src.strides[1] == 1 and src.strides[0] == w:
        return src, w, h
    return np.ascontiguousarray(src, dtype=np.uint8), w, h


def binary_morph_u8(
    src: np.ndarray,
    op_sequence: int,
    kernel_shape: int = MORPH_SHAPE_ELLIPSE,
    ksize: int = 5,
) -> np.ndarray | None:
    """v8 exact binary erode/dilate/open/close via Rust DLL.

    Mirrors OpenCV ``morphologyEx`` with default morphology border semantics on
    ``0 / 255`` uint8 masks. Supported: ``RECT`` (0), ``CROSS`` (1) and
    ``ELLIPSE`` (2), odd ``3 <= ksize <= 31``. Returns a new ``(h, w)`` uint8
    array (bit-identical to OpenCV), or ``None`` when unavailable/unsupported.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_binary_morph_u8"):
        return None
    if op_sequence not in (
        MORPH_OP_ERODE, MORPH_OP_DILATE, MORPH_OP_OPEN,
        MORPH_OP_CLOSE, MORPH_OP_OPEN_THEN_CLOSE,
    ):
        return None
    if kernel_shape not in (MORPH_SHAPE_RECT, MORPH_SHAPE_CROSS, MORPH_SHAPE_ELLIPSE):
        return None
    k = _morph_ksize(ksize)
    if k is None:
        return None
    prep = _prep_morph_input(src)
    if prep is None:
        return None
    buf, w, h = prep
    out = np.empty((h, w), dtype=np.uint8)
    ok = lib.sm_binary_morph_u8(
        buf.ctypes.data_as(_C_U8_PTR),
        out.ctypes.data_as(_C_U8_PTR),
        w, h, w,
        int(op_sequence), int(kernel_shape), int(k),
    )
    if not ok:
        return None
    return out


def _open_close_ksize(k: int) -> tuple[bool, int]:
    """Parse open/close ksize for the fused kernel.

    Returns ``(ok, value)``: ``(True, 0)`` means skip the stage (matches Python's
    ``if ksize >= 3:`` including negative/NaN config values); ``(False, 0)``
    means unsupported (even / > MAX / non-integer) and the caller must fall
    back to OpenCV.
    """
    if isinstance(k, bool):
        return False, 0
    try:
        fk = float(k)
    except (TypeError, ValueError, OverflowError):
        return True, 0
    if not math.isfinite(fk) or fk < 3.0:
        return True, 0
    if fk != int(fk):
        return False, 0
    ki = int(fk)
    if ki % 2 == 0 or ki > MORPH_MAX_KSIZE:
        return False, 0
    return True, ki


def binary_morph_open_close(
    src: np.ndarray,
    kernel_shape: int = MORPH_SHAPE_ELLIPSE,
    open_ksize: int = 5,
    close_ksize: int = 7,
) -> np.ndarray | None:
    """v8 fused ``OPEN(open_ksize)`` then ``CLOSE(close_ksize)`` on a binary mask.

    Sizes ``< 3`` skip that stage (same semantics as the Python callers).
    Returns a new ``(h, w)`` uint8 mask bit-identical to OpenCV's
    ``morphologyEx`` calls, or ``None`` when unsupported / unavailable so the
    caller falls back to OpenCV.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_binary_morph_open_close"):
        return None
    if kernel_shape not in (MORPH_SHAPE_RECT, MORPH_SHAPE_CROSS, MORPH_SHAPE_ELLIPSE):
        return None
    ok_o, ko = _open_close_ksize(open_ksize)
    ok_c, kc = _open_close_ksize(close_ksize)
    if not ok_o or not ok_c:
        return None
    prep = _prep_morph_input(src)
    if prep is None:
        return None
    buf, w, h = prep
    out = np.empty((h, w), dtype=np.uint8)
    rc = lib.sm_binary_morph_open_close(
        buf.ctypes.data_as(_C_U8_PTR),
        out.ctypes.data_as(_C_U8_PTR),
        w, h, w,
        int(kernel_shape), int(ko), int(kc),
    )
    if not rc:
        return None
    return out


# ===========================================================================
# v9 kernels: binary circle blobs + fused gradient-Hough circles
# ===========================================================================
#: Number of f64 fields per blob in `binary_circle_blobs_u8` (mirrors
#: `blob_circle::BLOB_STATS`; keep the two in sync).
BLOB_STATS = 19

_BLOB_FIELDS: tuple[tuple[str, str], ...] = (
    ("cx", "f"),
    ("cy", "f"),
    ("radius", "f"),
    ("area", "f"),
    ("perimeter", "f"),
    ("bbox_x", "i"),
    ("bbox_y", "i"),
    ("bbox_w", "i"),
    ("bbox_h", "i"),
    ("circularity", "f"),
    ("fill_ratio", "f"),
    ("fit_cx", "f"),
    ("fit_cy", "f"),
    ("fit_radius", "f"),
    ("radial_consistency", "f"),
    ("pixel_area", "i"),
    ("contour_npts", "i"),
    ("mec_cx", "f"),
    ("mec_cy", "f"),
)


def binary_circle_blobs_u8(
    mask: np.ndarray,
    *,
    min_area: float = 0.0,
    max_area: float | None = None,
    min_radius: float = 0.0,
    max_radius: float | None = None,
    roi: tuple[int, int, int, int] | None = None,
    want_contours: bool = False,
) -> tuple[list[dict], int] | None:
    """v9 binary mask -> 8-connected external blobs with OpenCV-parity stats.

    Single RLE scanline union-find pass (exact ``countNonZero`` returned as the
    second tuple element) plus Moore outer-contour tracing for components that
    pass the area / radius filters. Each blob dict carries:

    ``cx, cy`` (contour moments centroid, fallback MEC centre), ``radius``
    (minEnclosingCircle radius), ``area`` (contourArea), ``perimeter``
    (arcLength closed), ``bbox_x/y/w/h`` (boundingRect), ``circularity``
    (``4*pi*area/perimeter^2`` clamped to 1), ``fill_ratio``
    (``area/(pi*radius^2)``), ``fit_cx/fit_cy/fit_radius`` (robust circle fit
    when ``contour_npts >= 5`` else MEC), ``radial_consistency``,
    ``pixel_area`` (exact foreground pixel count of the component),
    ``contour_npts``, ``mec_cx/mec_cy`` and, when ``want_contours=True``,
    ``contour`` (int32 ``(n, 2)`` outer contour vertices).

    Filters are inclusive: keep blobs with ``min_area <= area <= max_area`` and
    ``min_radius <= minEnclosingCircle radius <= max_radius``.  ``roi`` is an
    optional ``(x, y, w, h)`` sub-rectangle (coordinates inside the ROI are
    treated as background and output coordinates remain in the full mask).
    Returns ``None`` when the DLL/symbol is unavailable, arguments are invalid,
    or the blob / contour count exceeds the internal caps (callers then fall
    back to OpenCV ``findContours``).
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_binary_circle_blobs_u8"):
        return None
    view = _as_u8_view(mask)
    if view is None:
        return None
    buf, w, h, stride = view
    try:
        min_area_f = float(min_area)
        max_area_f = 1e30 if max_area is None else float(max_area)
        min_radius_f = float(min_radius)
        max_radius_f = 1e30 if max_radius is None else float(max_radius)
    except (TypeError, ValueError, OverflowError):
        return None
    for v in (min_area_f, max_area_f, min_radius_f, max_radius_f):
        if not math.isfinite(v) or v < 0.0:
            return None
    if max_area_f < min_area_f or max_radius_f < min_radius_f:
        return None
    if roi is None:
        rx, ry, rw, rh = 0, 0, w, h
    else:
        try:
            rx_i, ry_i, rw_i, rh_i = (int(v) for v in roi)
        except (TypeError, ValueError, OverflowError):
            return None
        rx, ry, rw, rh = rx_i, ry_i, rw_i, rh_i
        if (rx < 0 or ry < 0 or rw < 0 or rh < 0
                or rx + rw > w or ry + rh > h):
            return None

    cap = 64
    pts_cap = 16384 if want_contours else 0
    while True:
        out = np.empty((cap, BLOB_STATS), dtype=np.float64)
        total = ctypes.c_int64(0)
        if want_contours:
            offs = np.zeros(cap, dtype=np.int32)
            counts = np.zeros(cap, dtype=np.int32)
            pts_buf = np.empty(max(1, pts_cap) * 2, dtype=np.int32)
            pts_ptr = pts_buf.ctypes.data_as(_C_I32_PTR)
            offs_ptr = offs.ctypes.data_as(_C_I32_PTR)
            counts_ptr = counts.ctypes.data_as(_C_I32_PTR)
        else:
            offs = counts = pts_buf = None
            pts_ptr = offs_ptr = counts_ptr = None
        rc = lib.sm_binary_circle_blobs_u8(
            buf.ctypes.data_as(_C_U8_PTR),
            w, h, stride,
            rx, ry, rw, rh,
            min_area_f, max_area_f, min_radius_f, max_radius_f,
            out.ctypes.data_as(_C_F64_PTR),
            cap,
            ctypes.byref(total),
            pts_ptr,
            pts_cap if want_contours else 0,
            offs_ptr,
            counts_ptr,
        )
        if rc == -2:
            if cap >= 4096:
                return None
            cap = min(4096, cap * 4)
            continue
        if rc == -3:
            if pts_cap >= 262144:
                return None
            pts_cap *= 2
            continue
        if rc < 0:
            return None
        blobs: list[dict] = []
        for i in range(rc):
            row = out[i]
            d: dict = {}
            for j, (name, kind) in enumerate(_BLOB_FIELDS):
                d[name] = int(round(float(row[j]))) if kind == "i" else float(row[j])
            if want_contours:
                off = int(offs[i])
                cnt = int(counts[i])
                d["contour"] = np.ascontiguousarray(
                    pts_buf[off * 2:(off + cnt) * 2].reshape(cnt, 2), dtype=np.int32)
            blobs.append(d)
        return blobs, int(total.value)


def hough_circles_u8(
    gray: np.ndarray,
    *,
    dp: float = 1.2,
    min_dist: float = 60.0,
    canny_low: float = 48.0,
    canny_high: float = 120.0,
    param2: float = 30.0,
    min_radius: int = 8,
    max_radius: int = 80,
    want_edges: bool = True,
    max_circles: int = 64,
    want_stats: bool = False,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """v9 fused Canny edge map + gradient-Hough circle detector.

    ``gray`` is the already-blurred 2-D uint8 image. Returns
    ``(circles, edges)`` where ``circles`` is a ``(N, 3) float64`` array of raw
    ``(cx, cy, radius)`` candidates (same convention as ``cv2.HoughCircles``;
    the caller rounds and scores them) and ``edges`` is the ``(h, w) uint8``
    ``0/255`` Canny edge map (or ``None`` when ``want_edges=False``).  With
    ``want_stats=True`` ``circles`` is ``(N, 6)``: the extra three columns are
    ``gradient_support``, ``sign_consistency`` and ``edge_support`` computed on
    the rounded candidate exactly like
    ``geometry.circle_radial_gradient_stats`` / ``circle_edge_support``.
    Returns ``None`` on unavailable DLL/symbol or invalid arguments so callers
    fall back transparently to OpenCV.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_hough_circles_u8"):
        return None
    view = _as_u8_view(gray)
    if view is None:
        return None
    buf, w, h, stride = view
    if isinstance(min_radius, bool) or isinstance(max_radius, bool):
        return None
    try:
        min_r_i = int(min_radius)
        max_r_i = int(max_radius)
        max_c_i = int(max_circles)
        dp_f = float(dp)
        min_dist_f = float(min_dist)
        low_f = float(canny_low)
        high_f = float(canny_high)
        p2_f = float(param2)
    except (TypeError, ValueError, OverflowError):
        return None
    for v in (dp_f, min_dist_f, low_f, high_f, p2_f):
        if not math.isfinite(v):
            return None
    if (dp_f <= 0.0 or min_dist_f < 0.0 or low_f < 0.0 or high_f < 0.0
            or p2_f <= 0.0 or min_r_i < 0 or max_r_i < min_r_i or max_c_i < 1):
        return None
    if isinstance(min_radius, float) and float(min_radius) != float(min_r_i):
        return None
    if isinstance(max_radius, float) and float(max_radius) != float(max_r_i):
        return None
    edges = np.empty((h, w), dtype=np.uint8) if want_edges else None
    out = np.empty((max_c_i, 6), dtype=np.float64)
    rc = lib.sm_hough_circles_u8(
        buf.ctypes.data_as(_C_U8_PTR),
        w, h, stride,
        dp_f, min_dist_f, low_f, high_f, p2_f,
        min_r_i, max_r_i,
        edges.ctypes.data_as(_C_U8_PTR) if edges is not None else None,
        out.ctypes.data_as(_C_F64_PTR),
        max_c_i,
    )
    if rc < 0:
        return None
    if want_stats:
        return out[:rc], edges
    return np.ascontiguousarray(out[:rc, :3]), edges


# ===========================================================================
# v10 kernels: static-scene diff stats + fused dual-polarity Otsu signed diff
# ===========================================================================
def static_scene_diff_stats_u8(
    curr: np.ndarray,
    prev: np.ndarray,
    diff_thr: int = 6,
) -> tuple[int, float] | None:
    """v10 parallel ``|curr - prev| > diff_thr`` count + sum of abs diffs.

    Both inputs must be ``uint8`` arrays of the same shape (any number of
    dimensions; data is processed as a contiguous flat buffer). Threshold is
    strict ``>`` (changed iff ``|curr - prev| > diff_thr``), including equality
    excluded — exactly matching ``np.count_nonzero(np.abs(c - p) > thr)``.

    Returns ``(changed_count: int, sum_abs_diff: float)``, or ``None`` when
    the DLL/symbol is unavailable or arguments are invalid (callers fall back
    to NumPy).
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_static_scene_diff_stats_u8"):
        return None
    if (
        not isinstance(curr, np.ndarray) or not isinstance(prev, np.ndarray)
        or curr.dtype != np.uint8 or prev.dtype != np.uint8
        or curr.shape != prev.shape
        or curr.ndim < 1
    ):
        return None
    if isinstance(diff_thr, bool):
        return None
    try:
        thr_i = int(diff_thr)
        if float(diff_thr) != float(thr_i):
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    if thr_i < 0 or thr_i > 255:
        return None
    c = np.ascontiguousarray(curr, dtype=np.uint8).reshape(-1)
    p = np.ascontiguousarray(prev, dtype=np.uint8).reshape(-1)
    n = int(c.size)
    if n > 0x7FFFFFFF:
        return None
    out_changed = ctypes.c_int64(0)
    out_sum = ctypes.c_double(0.0)
    rc = lib.sm_static_scene_diff_stats_u8(
        c.ctypes.data_as(_C_U8_PTR),
        p.ctypes.data_as(_C_U8_PTR),
        n,
        thr_i,
        ctypes.byref(out_changed),
        ctypes.byref(out_sum),
    )
    if rc != 0:
        return None
    return int(out_changed.value), float(out_sum.value)


def signed_diff_otsu_pair_u8(
    curr_gray: np.ndarray,
    prev_gray: np.ndarray,
    min_threshold: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """v10 fused dual-polarity signed diff + exact OpenCV Otsu pair.

    Equivalent, bit-for-bit on the masks, to::

        pos = cv2.subtract(curr, prev)
        neg = cv2.subtract(prev, curr)
        for signed in (pos, neg):
            t, _ = cv2.threshold(signed, 0, 255,
                                 cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            t = max(float(t), float(min_threshold))
            _, m = cv2.threshold(signed, t, 255, cv2.THRESH_BINARY)

    OpenCV's 8U ``THRESH_BINARY`` compares against ``floor(thresh)`` (verified
    for 12.0 / 12.3 / 12.7 / 11.5), and the Otsu loop copies OpenCV's
    ``getThreshVal_Otsu_8u`` exactly (same formula, loop order, ``FLT_EPSILON``
    skip gate and strict ``sigma > max_sigma`` tie-break; uniform histograms
    return 0 and are then clamped by ``min_threshold``).

    Returns ``(pos_mask, neg_mask, pos_thr, neg_thr)`` with contiguous ``(h, w)``
    ``uint8`` masks of 0/255 and the clamped float thresholds, or ``None`` when
    the DLL/symbol is unavailable or arguments are invalid.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_signed_diff_otsu_pair_u8"):
        return None
    if (
        not isinstance(curr_gray, np.ndarray) or not isinstance(prev_gray, np.ndarray)
        or curr_gray.ndim != 2 or prev_gray.ndim != 2
        or curr_gray.dtype != np.uint8 or prev_gray.dtype != np.uint8
        or curr_gray.shape != prev_gray.shape
    ):
        return None
    h, w = int(curr_gray.shape[0]), int(curr_gray.shape[1])
    if h <= 0 or w <= 0:
        return None
    try:
        min_thr = float(min_threshold)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(min_thr):
        return None
    c = np.ascontiguousarray(curr_gray, dtype=np.uint8)
    p = np.ascontiguousarray(prev_gray, dtype=np.uint8)
    out_pos = np.empty((h, w), dtype=np.uint8)
    out_neg = np.empty((h, w), dtype=np.uint8)
    out_pos_thr = ctypes.c_double(0.0)
    out_neg_thr = ctypes.c_double(0.0)
    rc = lib.sm_signed_diff_otsu_pair_u8(
        c.ctypes.data_as(_C_U8_PTR),
        p.ctypes.data_as(_C_U8_PTR),
        w,
        h,
        min_thr,
        out_pos.ctypes.data_as(_C_U8_PTR),
        out_neg.ctypes.data_as(_C_U8_PTR),
        ctypes.byref(out_pos_thr),
        ctypes.byref(out_neg_thr),
    )
    if rc != 0:
        return None
    return out_pos, out_neg, float(out_pos_thr.value), float(out_neg_thr.value)


def gray_bg_diff_mask_u8(
    gray: np.ndarray,
    bg16: np.ndarray,
    threshold: float,
    alpha_q: int,
) -> np.ndarray | None:
    """v10 fast gray background diff mask + in-place 8.8 fixed-point EMA update.

    ``gray`` is contiguous ``(h, w) uint8``; ``bg16`` is a **contiguous**
    ``(h, w) uint16`` 8.8 fixed-point background updated in place for
    background pixels only (foreground pixels keep their old background value).
    Mask value is ``255`` where ``|(gray << 8) - bg16| > round(threshold * 256)``
    else ``0``. Returns the new mask, or ``None`` when the DLL/symbol is
    unavailable, ``bg16`` is not contiguous (avoid silent copy-on-write in the
    wrapper) or arguments are invalid — callers then fall back to NumPy.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_gray_bg_diff_mask_u8"):
        return None
    if (
        not isinstance(gray, np.ndarray) or not isinstance(bg16, np.ndarray)
        or gray.ndim != 2 or bg16.ndim != 2
        or gray.dtype != np.uint8 or bg16.dtype != np.uint16
        or gray.shape != bg16.shape
        or not gray.flags["C_CONTIGUOUS"] or not bg16.flags["C_CONTIGUOUS"]
    ):
        return None
    h, w = int(gray.shape[0]), int(gray.shape[1])
    if h <= 0 or w <= 0:
        return None
    try:
        thr = float(threshold)
        aq = int(alpha_q)
        if isinstance(alpha_q, bool) or float(alpha_q) != float(aq):
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(thr) or thr < 0.0 or thr > 255.0 or aq < 0 or aq > 65535:
        return None
    out = np.empty((h, w), dtype=np.uint8)
    rc = lib.sm_gray_bg_diff_mask_u8(
        gray.ctypes.data_as(_C_U8_PTR),
        bg16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        w,
        h,
        thr,
        aq,
        out.ctypes.data_as(_C_U8_PTR),
    )
    if rc != 0:
        return None
    return out


# ===========================================================================
# v11 kernels: adaptive lighting profile, WB+HSV mask, denoise/enhance,
# photometric difference mask
# ===========================================================================
def lighting_stats_bgr_u8(bgr: np.ndarray, step: int = 8) -> dict | None:
    """v11 strided BGR lighting profile via Rust DLL.

    Samples ``bgr[::step, ::step]`` (default ``step=8``) and returns a dict
    with keys ``mean_luma``, ``p10_luma``, ``p50_luma``, ``p90_luma``,
    ``std_luma``, ``dark_ratio`` (luma < 40), ``clip_ratio`` (luma >= 242),
    ``unevenness`` (3x3 coarse tile mean range), ``wb_gains`` ``(b, g, r)``
    (gray-world gains over non-clipped pixels, clamped to ``[0.75, 1.35]``)
    and ``noise_sigma`` (median absolute 3x3 Laplacian / 3.016394 on interior
    samples). Returns ``None`` when the DLL/symbol is unavailable or arguments
    are invalid.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_lighting_stats_bgr_u8"):
        return None
    view = _as_bgr_view(bgr)
    if view is None:
        return None
    if isinstance(step, bool):
        return None
    try:
        step_i = int(step)
        if float(step) != float(step_i):
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    if step_i < 1:
        return None
    buf, w, h, stride = view
    out = np.empty(15, dtype=np.float64)
    rc = lib.sm_lighting_stats_bgr_u8(
        buf.ctypes.data_as(_C_U8_PTR),
        w,
        h,
        stride,
        step_i,
        out.ctypes.data_as(_C_F64_PTR),
    )
    if rc != 0:
        return None
    return {
        "mean_luma": float(out[0]),
        "p10_luma": float(out[1]),
        "p50_luma": float(out[2]),
        "p90_luma": float(out[3]),
        "std_luma": float(out[4]),
        "dark_ratio": float(out[5]),
        "clip_ratio": float(out[6]),
        "unevenness": float(out[7]),
        "wb_gains": (float(out[8]), float(out[9]), float(out[10])),
        "noise_sigma": float(out[11]),
    }


def adaptive_wb_hsv_mask_u8(
    bgr: np.ndarray,
    b_gain: float,
    g_gain: float,
    r_gain: float,
    ranges_u8: np.ndarray,
) -> np.ndarray | None:
    """v11 fused WB gain LUT + OpenCV-exact HSV N-range OR mask.

    ``ranges_u8`` holds ``n_ranges * 6`` uint8 values laid out
    ``[h_lo, s_lo, v_lo, h_hi, s_hi, v_hi]`` per range (1..=8 ranges; a
    ``(N, 6)`` or ``(N, 2, 3)`` array both flatten to this order). Each BGR
    pixel is mapped through the per-channel WB LUT ``clamp(round(v*gain))``,
    converted with the exact OpenCV 8-bit ``BGR2HSV`` fixed-point formula and
    compared inclusively against every range (OR-ed). Returns a contiguous
    ``(h, w) uint8`` mask of ``0 / 255`` written directly (no full-frame HSV
    intermediate), or ``None`` when unavailable / invalid.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_adaptive_wb_hsv_mask_u8"):
        return None
    view = _as_bgr_view(bgr)
    if view is None:
        return None
    try:
        gb = float(b_gain)
        gg = float(g_gain)
        gr = float(r_gain)
    except (TypeError, ValueError, OverflowError):
        return None
    if not (math.isfinite(gb) and math.isfinite(gg) and math.isfinite(gr)):
        return None
    if gb <= 0.0 or gg <= 0.0 or gr <= 0.0:
        return None
    # Match `lighting.apply_wb_gain_bgr` / `_wb_lut`, which quantise gains to
    # 4 decimal places before building the 256-entry LUT.
    gb = round(gb, 4)
    gg = round(gg, 4)
    gr = round(gr, 4)
    if (
        isinstance(ranges_u8, np.ndarray)
        and ranges_u8.dtype == np.uint8
        and ranges_u8.flags["C_CONTIGUOUS"]
    ):
        arr = ranges_u8.reshape(-1)
    else:
        try:
            arr = np.ascontiguousarray(ranges_u8, dtype=np.uint8).reshape(-1)
        except (TypeError, ValueError, OverflowError):
            return None
    size = int(arr.size)
    if size == 0 or size % 6 != 0:
        return None
    n_ranges = size // 6
    if n_ranges < 1 or n_ranges > 8:
        return None
    buf, w, h, stride = view
    out = np.empty((h, w), dtype=np.uint8)
    rc = lib.sm_adaptive_wb_hsv_mask_u8(
        buf.ctypes.data_as(_C_U8_PTR),
        w,
        h,
        stride,
        gb,
        gg,
        gr,
        arr.ctypes.data_as(_C_U8_PTR),
        n_ranges,
        out.ctypes.data_as(_C_U8_PTR),
        w,
    )
    if rc != 0:
        return None
    return out


def denoise_enhance_gray_u8(
    gray: np.ndarray,
    noise_sigma: float = 0.0,
    target_contrast: float = 48.0,
    max_gain: float = 2.5,
) -> np.ndarray | None:
    """v11 gray denoise + 8x8 tile-adaptive local contrast enhancement.

    When ``noise_sigma >= 1.5`` a 3x3 binomial ``[1,2,1]x[1,2,1]/16``
    denoise runs with rolling 3-row buffers (no full-frame copy). Local tile
    mean/std are bilinearly interpolated; the noise gate
    ``((local_std - 1.5*sig) / (2.5*sig)).clamp(0, 1)`` keeps sensor noise on
    flat walls from being amplified while edges receive up to ``max_gain``
    contrast boost; dark tile means are gently lifted toward mid-range.
    Returns a contiguous ``(h, w) uint8`` image, or ``None`` on invalid input
    / unavailable DLL.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_denoise_enhance_gray_u8"):
        return None
    view = _as_u8_view(gray)
    if view is None:
        return None
    try:
        ns = float(noise_sigma)
        tc = float(target_contrast)
        mg = float(max_gain)
    except (TypeError, ValueError, OverflowError):
        return None
    if not (math.isfinite(ns) and math.isfinite(tc) and math.isfinite(mg)):
        return None
    if ns < 0.0 or tc <= 0.0 or mg <= 0.0:
        return None
    buf, w, h, stride = view
    out = np.empty((h, w), dtype=np.uint8)
    rc = lib.sm_denoise_enhance_gray_u8(
        buf.ctypes.data_as(_C_U8_PTR),
        w,
        h,
        stride,
        ns,
        tc,
        mg,
        out.ctypes.data_as(_C_U8_PTR),
        w,
    )
    if rc != 0:
        return None
    return out


def photometric_diff_mask_u8(
    cur: np.ndarray,
    ref_gray: np.ndarray,
    gain: float = 1.0,
    offset: float = 0.0,
    min_diff: float = 18.0,
    noise_sigma: float = 0.0,
) -> np.ndarray | None:
    """v11 photometric difference mask ``|cur*gain + offset - ref| >= thr``.

    ``thr = max(min_diff, 2.6 * noise_sigma)`` (integer comparison against
    ``ceil(thr)``). When ``noise_sigma >= 2.0`` both images are smoothed with
    a 3x3 binomial ``[1,2,1]x[1,2,1]/16`` kernel via rolling 3-row buffers
    before differencing; otherwise the raw LUT-mapped pixels are compared.
    Returns a contiguous ``(h, w) uint8`` mask of ``0 / 255``, or ``None``
    when unavailable / shapes mismatch / arguments invalid.
    """
    lib = _ensure_loaded()
    if lib is None or not hasattr(lib, "sm_photometric_diff_mask_u8"):
        return None
    view_c = _as_u8_view(cur)
    view_r = _as_u8_view(ref_gray)
    if view_c is None or view_r is None:
        return None
    buf_c, w, h, stride_c = view_c
    buf_r, w_r, h_r, stride_r = view_r
    if w_r != w or h_r != h:
        return None
    try:
        gn = float(gain)
        off = float(offset)
        md = float(min_diff)
        ns = float(noise_sigma)
    except (TypeError, ValueError, OverflowError):
        return None
    if not (
        math.isfinite(gn)
        and math.isfinite(off)
        and math.isfinite(md)
        and math.isfinite(ns)
    ):
        return None
    if ns < 0.0:
        return None
    out = np.empty((h, w), dtype=np.uint8)
    rc = lib.sm_photometric_diff_mask_u8(
        buf_c.ctypes.data_as(_C_U8_PTR),
        buf_r.ctypes.data_as(_C_U8_PTR),
        w,
        h,
        stride_c,
        stride_r,
        gn,
        off,
        md,
        ns,
        out.ctypes.data_as(_C_U8_PTR),
        w,
    )
    if rc != 0:
        return None
    return out
