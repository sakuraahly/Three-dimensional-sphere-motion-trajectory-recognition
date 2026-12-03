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
