"""Geometry for wide-angle ("angled") stereo without image rectification.

The parallel pipeline rectifies both images and triangulates in the
rectified frames.  This module is the independent geometry kernel for the
angled mode: it uses the original pixels plus ``K/D/R/T`` directly.

Conventions
-----------
* OpenCV camera frame: +X right, +Y down, +Z forward.
* ``X_right = R @ X_left + T``; ``R`` is 3x3 and ``T`` is in metres.
* A ray returned here is homogeneous ``[x, y, 1]`` in normalised camera
  coordinates (the distortion-free pinhole plane), not a rectified pixel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

# 共享公式下沉在 `sphere_tracker.geometry`：`calib/` 低于 `stereo/`（AGENTS.md §5），
# `calib/params.py` 的 angled 复检也要用同一套点线距，不能再各写一份。
# 这里 import 后 re-export，既有调用点（`from .angled_geometry import ...`）不变。
from sphere_tracker import _native_core
from sphere_tracker.geometry import (  # noqa: F401  (re-export)
    epipolar_line,
    point_line_distance,
    skew_symmetric,
)

_EPS = 1e-12
# Relative threshold on sin^2(theta) between the two rays.  This only
# rejects numerically parallel rays; useful-angle policy belongs upstream.
_PARALLEL_SIN2_EPS = 1e-12
# 上层 angled.py 的默认交会角门限是 5°。几何核自己也拒绝小于该角度的射线，
# 这样即使调用方绕过上层门禁，也不会拿到一个被近平行的病态解污染的点。
_MIN_TRIANGULATION_ANGLE_DEG = 5.0
#: 公开别名：上层（CLI/日志）要能说出"真正生效的下限是多少"。
#: 这个 5° 是**数值下限**（低于它两条射线近乎平行，解会被 1/depth² 放大），
#: 不是可调业务阈值；用户把 --min-angle-deg 调到更低时，实际生效的是它。
MIN_TRIANGULATION_ANGLE_DEG = _MIN_TRIANGULATION_ANGLE_DEG
_OPTICAL_AXIS = np.array([0.0, 0.0, 1.0], dtype=np.float64)
_ZERO_ORIGIN = np.zeros(3, dtype=np.float64)


def _closest_rays_numpy(
    d1: np.ndarray,
    origin2: np.ndarray,
    d2: np.ndarray,
) -> tuple[np.ndarray, float, float, float, float] | None:
    """Pure-NumPy closest-point solve for left ray ``(0, d1)`` and right ray ``(origin2, d2)``."""
    try:
        d1 = np.asarray(d1, dtype=np.float64).reshape(-1)
        origin2 = np.asarray(origin2, dtype=np.float64).reshape(-1)
        d2 = np.asarray(d2, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if d1.size != 3 or origin2.size != 3 or d2.size != 3:
        return None
    if not (np.all(np.isfinite(d1)) and np.all(np.isfinite(d2))
            and np.all(np.isfinite(origin2))):
        return None
    a = float(d1 @ d1)
    b = float(d1 @ d2)
    c = float(d2 @ d2)
    if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c)):
        return None
    if a <= _EPS or c <= _EPS:
        return None

    # 交会角先算：上层有 5° 门，这里也拒一次，免得近平行的病态解走到
    # 加权 solve 里被 1/depth^2 放大。0°/1° 在此明确返回 None，不抛异常。
    denom_angle = float(np.sqrt(a * c))
    if not np.isfinite(denom_angle) or denom_angle <= 0.0:
        return None
    cos_angle = b / denom_angle
    if not np.isfinite(cos_angle):
        return None
    cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
    angle_deg = float(np.degrees(np.arccos(cos_angle)))
    if not np.isfinite(angle_deg) or angle_deg < _MIN_TRIANGULATION_ANGLE_DEG:
        return None

    # sin^2(angle) * |d1|^2 * |d2|^2.  Reject both parallel and
    # anti-parallel rays, where the closest-point solve is singular.
    determinant = a * c - b * b
    if not np.isfinite(determinant) or determinant <= _PARALLEL_SIN2_EPS * a * c:
        return None

    # Closest points P1 = s*d1 and P2 = origin2 + t*d2 solve
    # [a -b; b -c] [s, t]^T = [d1.origin2, d2.origin2]^T.
    d = float(d1 @ origin2)
    e = float(d2 @ origin2)
    s = (c * d - b * e) / determinant
    t = (b * d - a * e) / determinant
    if not np.isfinite(s) or not np.isfinite(t):
        return None

    # With normalized rays z=1, s and t are exactly the left/right
    # camera-space depths of the closest points.
    if s <= 0.0 or t <= 0.0:
        return None

    point_left = s * d1
    point_right = origin2 + t * d2
    # residual_m 的语义固定为"两射线最近点间距的一半"，与权重无关：
    # 另一 worker 拿它接门控，必须保持旧含义。
    residual = 0.5 * float(np.linalg.norm(point_left - point_right))
    if not np.isfinite(residual):
        return None
    midpoint = np.asarray(0.5 * (point_left + point_right), dtype=np.float64)
    if not np.all(np.isfinite(midpoint)):
        return None
    return midpoint, residual, angle_deg, s, t


def _closest_rays_scalar(
    d1: np.ndarray,
    origin2: np.ndarray,
    d2: np.ndarray,
) -> tuple[np.ndarray, float, float, float, float] | None:
    """Single-pair closest-point solve in **plain Python floats**.

    Same formulas as :func:`_closest_rays_numpy` (which stays as the readable
    NumPy reference), but every operation runs on Python ``float`` instead of
    ``np.float64`` scalars.  That matters: a 3-vector is far too small for
    NumPy to pay for itself, and the per-call price is visible on the hot path.

    Measured (300 ray pairs, this machine)::

        _closest_rays_numpy     2.40 ms / 300   (8.0 us/call)
        _closest_rays_scalar    0.38 ms / 300   (1.3 us/call)

    Parity with the NumPy reference is asserted by
    ``tests/selftest_pair_source.py`` (max |dxyz| < 1e-12 over random,
    parallel, degenerate and behind-camera pairs).
    """
    try:
        x1, y1, z1 = float(d1[0]), float(d1[1]), float(d1[2])
        x2, y2, z2 = float(d2[0]), float(d2[1]), float(d2[2])
        ox, oy, oz = float(origin2[0]), float(origin2[1]), float(origin2[2])
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(z1)
            and math.isfinite(x2) and math.isfinite(y2) and math.isfinite(z2)
            and math.isfinite(ox) and math.isfinite(oy) and math.isfinite(oz)):
        return None
    a = x1 * x1 + y1 * y1 + z1 * z1
    c = x2 * x2 + y2 * y2 + z2 * z2
    if not (math.isfinite(a) and math.isfinite(c)):
        return None
    if a <= _EPS or c <= _EPS:
        return None

    b = x1 * x2 + y1 * y2 + z1 * z2
    if not math.isfinite(b):
        return None
    denom_angle = math.sqrt(a * c)
    if not math.isfinite(denom_angle) or denom_angle <= 0.0:
        return None
    cos_angle = b / denom_angle
    if not math.isfinite(cos_angle):
        return None
    cos_angle = min(1.0, max(-1.0, cos_angle))
    angle_deg = math.degrees(math.acos(cos_angle))
    if not math.isfinite(angle_deg) or angle_deg < _MIN_TRIANGULATION_ANGLE_DEG:
        return None

    determinant = a * c - b * b
    if not math.isfinite(determinant) or determinant <= _PARALLEL_SIN2_EPS * a * c:
        return None

    d = x1 * ox + y1 * oy + z1 * oz
    e = x2 * ox + y2 * oy + z2 * oz
    s = (c * d - b * e) / determinant
    t = (b * d - a * e) / determinant
    if not math.isfinite(s) or not math.isfinite(t) or s <= 0.0 or t <= 0.0:
        return None

    px, py, pz = s * x1, s * y1, s * z1
    qx, qy, qz = ox + t * x2, oy + t * y2, oz + t * z2
    dx, dy, dz = px - qx, py - qy, pz - qz
    residual = 0.5 * math.sqrt(dx * dx + dy * dy + dz * dz)
    if not math.isfinite(residual):
        return None
    mx, my, mz = 0.5 * (px + qx), 0.5 * (py + qy), 0.5 * (pz + qz)
    if not (math.isfinite(mx) and math.isfinite(my) and math.isfinite(mz)):
        return None
    midpoint = np.array([mx, my, mz], dtype=np.float64)
    return midpoint, residual, angle_deg, s, t


def _closest_rays_native(
    d1: np.ndarray,
    origin2: np.ndarray,
    d2: np.ndarray,
) -> tuple[np.ndarray, float, float, float, float] | None:
    """Single-pair solve through the Rust FFI (kept for parity/explicit opt-in).

    ⚠️ **Not the default** — see :data:`_USE_NATIVE_SINGLE_RAYS`: one FFI call
    costs ~8 us (ctypes marshalling + four ``ascontiguousarray`` + three output
    allocations), i.e. 6x the pure-Python scalar solve for a 3-vector.  The
    native core pays off for *batches* (:func:`triangulate_pixels_batch`,
    ~0.06 us/pair), not for one pair at a time.
    """
    if not _native_core.available():
        return None
    try:
        d1_a = np.asarray(d1, dtype=np.float64).reshape(-1)
        o2_a = np.asarray(origin2, dtype=np.float64).reshape(-1)
        d2_a = np.asarray(d2, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if d1_a.size != 3 or o2_a.size != 3 or d2_a.size != 3:
        return None
    if not (np.all(np.isfinite(d1_a)) and np.all(np.isfinite(o2_a))
            and np.all(np.isfinite(d2_a))):
        return None
    res = _native_core.triangulate_rays(_ZERO_ORIGIN, d1_a, o2_a, d2_a)
    if res is None:
        return None
    midpoint, ray_dist, angle_deg = res
    if not math.isfinite(float(angle_deg)) or angle_deg < _MIN_TRIANGULATION_ANGLE_DEG:
        return None
    x1, y1, z1 = float(d1_a[0]), float(d1_a[1]), float(d1_a[2])
    x2, y2, z2 = float(d2_a[0]), float(d2_a[1]), float(d2_a[2])
    origin2 = o2_a
    a = x1 * x1 + y1 * y1 + z1 * z1
    c = x2 * x2 + y2 * y2 + z2 * z2
    if not (math.isfinite(a) and math.isfinite(c)):
        return None
    if a <= _EPS or c <= _EPS:
        return None
    if not (math.isfinite(float(ray_dist)) and math.isfinite(angle_deg)):
        return None
    # Since (point_left - midpoint) is orthogonal to both d1 and d2,
    # orthogonal projection recovers the exact camera-space depths s and t.
    mx, my, mz = float(midpoint[0]), float(midpoint[1]), float(midpoint[2])
    s = (mx * x1 + my * y1 + mz * z1) / a
    t = ((mx - float(origin2[0])) * x2 + (my - float(origin2[1])) * y2
         + (mz - float(origin2[2])) * z2) / c
    if not math.isfinite(s) or not math.isfinite(t) or s <= 0.0 or t <= 0.0:
        return None
    residual = 0.5 * float(ray_dist)
    if not math.isfinite(residual):
        return None
    return np.asarray(midpoint, dtype=np.float64), residual, float(angle_deg), s, t


#: 单对射线是否走 Rust FFI。默认**关**，依据是实测而不是偏好：
#:
#: ==========================  ================  =============
#: 单对求解路径                 300 对耗时         每对
#: ==========================  ================  =============
#: `_closest_rays_numpy`        2.40 ms           8.0 us
#: `_native_core.triangulate_rays`  2.40 ms*      8.0 us*
#: `_closest_rays_native`       2.52 ms           8.4 us
#: `_closest_rays_scalar`       0.38 ms           1.3 us
#: `triangulate_rays_batch`(N)  0.017 ms          0.06 us
#: ==========================  ================  =============
#:
#: (*) 纯 FFI 调用本身；`_closest_rays_native` 是它 + Python 侧后处理。
#: 3 元素向量的线性代数远小于 ctypes 的打包/解包开销，所以"原生更快"在
#: **单对**上不成立 —— 这正是 `bench_stage8_native_profile.py` 量到的
#: `angled_native_ms_300 (10.95) > angled_numpy_ms_300 (9.24)`。
#: 原生核的用武之地是批量：`triangulate_pixels_batch()` 一次 FFI 吃 N 对。
#:
#: 本开关只用于**判据自证**：测试把它置 True 验证 DLL 路径与标量解一致。
_USE_NATIVE_SINGLE_RAYS = False


def _closest_rays(
    d1: np.ndarray,
    origin2: np.ndarray,
    d2: np.ndarray,
) -> tuple[np.ndarray, float, float, float, float] | None:
    """Closest-point ray solve for **one** pair.

    The Rust FFI is opt-in only (:data:`_USE_NATIVE_SINGLE_RAYS`); the default
    is the pure-Python scalar solve, which is ~6x faster for a single pair and
    bit-for-bit equivalent to the NumPy reference within 1e-12.
    """
    if _USE_NATIVE_SINGLE_RAYS and _native_core.available():
        return _closest_rays_native(d1, origin2, d2)
    return _closest_rays_scalar(d1, origin2, d2)


@dataclass(frozen=True)
class AngledTriangulation:
    """Result of one non-rectified two-view triangulation.

    Attributes
    ----------
    xyz:
        Estimated 3D point in the left camera frame, in metres, shape ``(3,)``.
        With per-view uncertainties this is the weighted least-squares (ML)
        solution; with equal weights it reduces analytically to the midpoint
        of the closest points on the two rays (the legacy behaviour).
    angle_deg:
        Angle between the left viewing ray and the right viewing ray
        after both are expressed in the left camera frame.
    residual_m:
        Half the distance between the two rays' closest points, in metres.
        This is a property of the two (noisy) rays alone: it is deliberately
        independent of the weighting used for ``xyz``, so the upstream gate
        can keep using it with its original meaning.
    reproj_left_px:
        Euclidean reprojection error in the original left image.
    reproj_right_px:
        Euclidean reprojection error in the original right image.
    weighted:
        ``True`` when per-view detection uncertainties were supplied and the
        weighted ML solution was used; ``False`` for the equal-weight
        midpoint fallback.
    """

    xyz: np.ndarray
    angle_deg: float
    residual_m: float
    reproj_left_px: float
    reproj_right_px: float
    weighted: bool = False


def _as_K(K: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(K, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError(f"{name} must have shape (3, 3), got {arr.shape}")
    return arr


def _as_dist_coeffs(D: np.ndarray | None) -> np.ndarray | None:
    if D is None:
        return None
    arr = np.asarray(D, dtype=np.float64).reshape(-1)
    # OpenCV accepts None for "no distortion"; an empty array is not
    # equally portable across versions.
    return arr if arr.size else None


def _dist_coeffs_ok(D: np.ndarray | None) -> bool:
    """Distortion coefficient array: None/empty or a supported finite length.

    OpenCV's ``undistortPoints`` raises ``cv2.error`` for coefficient counts
    such as 1-3; validating up front turns that into a clean rejection/error.
    """
    if D is None:
        return True
    if not isinstance(D, np.ndarray) or not bool(np.all(np.isfinite(D))):
        return False
    return int(D.size) in (4, 5, 8, 12, 14)


def _K_usable(K_arr: np.ndarray) -> bool:
    """Finite, non-singular 3x3 camera matrix (projective pinhole)."""
    if K_arr.shape != (3, 3) or not bool(np.all(np.isfinite(K_arr))):
        return False
    if abs(float(K_arr[2, 2])) <= _EPS:
        return False
    try:
        det = float(np.linalg.det(K_arr))
    except (np.linalg.LinAlgError, ValueError, TypeError):
        return False
    return bool(math.isfinite(det) and abs(det) > _EPS)


def _as_R_T(R: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    R_arr = np.asarray(R, dtype=np.float64)
    if R_arr.shape != (3, 3):
        raise ValueError(f"R must have shape (3, 3), got {R_arr.shape}")
    T_arr = np.asarray(T, dtype=np.float64).reshape(-1)
    if T_arr.size != 3:
        raise ValueError(f"T must contain 3 values, got shape {T_arr.shape}")
    return R_arr, T_arr


def _as_pixel(pixel: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(pixel, dtype=np.float64).reshape(-1)
    if arr.size != 2:
        raise ValueError(f"{name} must contain 2 values, got shape {arr.shape}")
    return arr


def _finite(*arrays: np.ndarray) -> bool:
    return all(bool(np.all(np.isfinite(arr))) for arr in arrays)


def _sigma_covariance(
    K: np.ndarray,
    sigma: float | np.ndarray | None,
    name: str,
) -> np.ndarray | None:
    """把一路的像素定位不确定度变成归一化像平面的 2x2 协方差。

    ``sigma`` 以**像素**为单位：标量表示各向同性，长度 2 的序列表示
    ``(sigma_x, sigma_y)`` 各向异性（模糊/拉长的球心在两轴上精度不同）。
    权重是协方差的逆，因此噪声越大的轴自动越不被信任。

    ``None`` 返回 ``None``，表示"没有可用不确定度"；调用方据此走两路
    等权的保守回退，而不是凭空捏造一个权重。
    """
    if sigma is None:
        return None
    arr = np.asarray(sigma, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        arr = np.repeat(arr, 2)
    if arr.size != 2 or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must be a positive scalar or (sigma_x, sigma_y)")
    f = np.array([K[0, 0], K[1, 1]], dtype=np.float64)
    if not np.all(np.isfinite(f)) or np.any(f <= 0.0):
        raise ValueError(f"{name}: camera focal lengths must be positive")
    s = arr / f  # 像素 -> 归一化像平面
    return np.diag(s * s)


def _project_pixel(
    xyz: np.ndarray,
    K: np.ndarray,
    D: np.ndarray | None,
) -> np.ndarray:
    """Project a point in one camera frame with that camera's K/D."""
    image_points, _ = cv2.projectPoints(
        np.asarray(xyz, dtype=np.float64).reshape(1, 1, 3),
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        K,
        D,
    )
    return np.asarray(image_points, dtype=np.float64).reshape(2)


def normalized_ray(
    K: np.ndarray,
    D: np.ndarray | None,
    pixel: np.ndarray,
) -> np.ndarray:
    """Undistort one original pixel and return its normalised ray.

    ``cv2.undistortPoints`` is called **without** a ``P`` argument, so the
    result is in the normalized pinhole plane rather than in a rectified or
    new-camera pixel plane.  The returned homogeneous vector is
    ``[x, y, 1]`` with dtype ``float64`` and shape ``(3,)``.
    """
    K_arr = _as_K(K, "K")
    D_arr = _as_dist_coeffs(D)
    pixel_arr = _as_pixel(pixel, "pixel")
    if not _finite(pixel_arr):
        raise ValueError("pixel values must be finite")
    if not _finite(K_arr):
        raise ValueError("K must contain finite values")
    if not _K_usable(K_arr):
        raise ValueError("K is degenerate/singular")
    if D_arr is not None:
        if not _finite(D_arr):
            raise ValueError("D must contain finite values")
        if not _dist_coeffs_ok(D_arr):
            raise ValueError(f"D has unsupported length {int(D_arr.size)}")

    try:
        undistorted = cv2.undistortPoints(
            pixel_arr.reshape(1, 1, 2),
            K_arr,
            D_arr,
        )
    except cv2.error as exc:
        raise ValueError(f"undistortPoints failed: {exc}") from exc
    x, y = np.asarray(undistorted, dtype=np.float64).reshape(2)
    if not (math.isfinite(float(x)) and math.isfinite(float(y))):
        raise ValueError("normalized ray is not finite")
    return np.array([x, y, 1.0], dtype=np.float64)


def fundamental_from_pose(
    K1: np.ndarray,
    D1: np.ndarray | None,
    K2: np.ndarray,
    D2: np.ndarray | None,
    R: np.ndarray,
    T: np.ndarray,
) -> np.ndarray:
    """Return the 3x3 fundamental matrix for corresponding camera pixels.

    The pose follows ``X_right = R @ X_left + T``.  For ideal pinhole
    pixels this is::

        F = K2^-T @ skew(T) @ R @ K1^-1

    Distortion coefficients are accepted only to keep the call-site
    signature parallel to :func:`triangulate_pixels`; they are deliberately
    **not used**.  Lens distortion is nonlinear and cannot be represented
    by a 3x3 fundamental matrix.  For distorted images, first undistort the
    pixels (for example with ``cv2.undistortPoints(..., P=K)``, which keeps
    them in the K pixel frame) and then apply ``F``.  Applied directly to
    raw distorted pixels, this matrix is only approximate; the metric path
    :func:`triangulate_pixels` handles raw pixels internally.
    """
    K1_arr = _as_K(K1, "K1")
    K2_arr = _as_K(K2, "K2")
    R_arr, T_arr = _as_R_T(R, T)

    for name, arr in (("K1", K1_arr), ("K2", K2_arr)):
        if not _finite(arr):
            raise ValueError(f"{name} must contain finite values")
        if not _K_usable(arr):
            raise np.linalg.LinAlgError(f"{name} is singular/degenerate")
    if D1 is not None:
        D1_arr = _as_dist_coeffs(D1)
        if D1_arr is not None and not _finite(D1_arr):
            raise ValueError("D1 must contain finite values")
        if D1_arr is not None and not _dist_coeffs_ok(D1_arr):
            raise ValueError(f"D1 has unsupported length {int(D1_arr.size)}")
    if D2 is not None:
        D2_arr = _as_dist_coeffs(D2)
        if D2_arr is not None and not _finite(D2_arr):
            raise ValueError("D2 must contain finite values")
        if D2_arr is not None and not _dist_coeffs_ok(D2_arr):
            raise ValueError(f"D2 has unsupported length {int(D2_arr.size)}")
    if not _finite(R_arr):
        raise ValueError("R must contain finite values")
    if not _finite(T_arr):
        raise ValueError("T must contain finite values")
    try:
        det_r = float(np.linalg.det(R_arr))
    except (np.linalg.LinAlgError, ValueError, TypeError) as exc:
        raise ValueError("R is degenerate/singular") from exc
    if not math.isfinite(det_r) or abs(det_r) <= _EPS:
        raise ValueError("R is degenerate/singular")
    if float(np.linalg.norm(T_arr)) <= _EPS:
        raise ValueError("T must be non-zero")

    # 公式本体只有一份，在 sphere_tracker.geometry（calib 也要用）。
    K1_inv = np.linalg.inv(K1_arr)
    K2_inv_t = np.linalg.inv(K2_arr).T
    F = K2_inv_t @ skew_symmetric(T_arr) @ R_arr @ K1_inv
    F_arr = np.asarray(F, dtype=np.float64)
    if not _finite(F_arr):
        raise ValueError("fundamental matrix is not finite (degenerate pose)")
    return F_arr


def triangulate_pixels(
    K1: np.ndarray,
    D1: np.ndarray | None,
    K2: np.ndarray,
    D2: np.ndarray | None,
    R: np.ndarray,
    T: np.ndarray,
    p_left: np.ndarray,
    p_right: np.ndarray,
    *,
    weight_left: float = 1.0,
    weight_right: float = 1.0,
    sigma_left: float | np.ndarray | None = None,
    sigma_right: float | np.ndarray | None = None,
) -> AngledTriangulation | None:
    """Triangulate original left/right pixels without rectification.

    Both pixels are undistorted into normalized rays.  The right ray is
    expressed in the left camera frame with ``R.T``; its origin there is
    ``-R.T @ T``.  The closest points on the two rays are always computed:
    their half-separation is ``residual_m`` (unchanged legacy semantics).

    The 3D point itself uses one of two closed-form solves:

    * **Equal weights / no uncertainty available** (the default) -- the
      midpoint of the two closest points.  This is exactly the old result,
      so existing callers and the noiseless self-test are unaffected.
    * **Per-view uncertainty supplied** -- a 3x3 weighted linear least
      squares on the two rays' normalized reprojection residuals.  With
      ``u, v`` the undistorted pixel and ``d`` the camera-space depth of
      the closest point, the left residual is linearised as
      ``r = [x - u*z, y - v*z] / d``; the right one is the same in the
      right frame (``X2 = R @ X + T``).  Minimising
      ``w1 * r1^T C1^-1 r1 + w2 * r2^T C2^-1 r2`` gives the normal
      equations ``(B1^T W1 B1 + B2^T W2 B2) X = -B2^T W2 c2`` -- a plain
      3x3 solve, no iterative optimiser and no extra dependency.  This is
      the ML estimator for Gaussian, possibly anisotropic, pixel noise
      and is strictly better than the midpoint when one view is noisier.

    ``weight_left/right`` are scalar detection confidences (callers may
    derive them from ball radius / score); ``sigma_left/right`` are pixel
    uncertainties (scalar or ``(sx, sy)``).  Both default to equal, which
    is an explicit, documented "no information" fallback rather than a
    fake weight.

    ``None`` is returned for parallel/degenerate rays (including angles
    below :data:`_MIN_TRIANGULATION_ANGLE_DEG`), non-finite values, or a
    solution that is not in front of both cameras.  It is a normal
    rejection, not an exception, so callers can use it per detection.
    """
    K1_arr = _as_K(K1, "K1")
    K2_arr = _as_K(K2, "K2")
    R_arr, T_arr = _as_R_T(R, T)
    p1 = _as_pixel(p_left, "p_left")
    p2 = _as_pixel(p_right, "p_right")
    try:
        D1_arr = _as_dist_coeffs(D1)
        D2_arr = _as_dist_coeffs(D2)
    except (TypeError, ValueError, OverflowError):
        return None

    if not _finite(K1_arr, K2_arr, R_arr, T_arr, p1, p2):
        return None
    if not (_K_usable(K1_arr) and _K_usable(K2_arr)):
        return None
    if D1_arr is not None and (not _finite(D1_arr)
                               or not _dist_coeffs_ok(D1_arr)):
        return None
    if D2_arr is not None and (not _finite(D2_arr)
                               or not _dist_coeffs_ok(D2_arr)):
        return None
    try:
        det_r = float(np.linalg.det(R_arr))
    except (np.linalg.LinAlgError, ValueError, TypeError):
        return None
    if not math.isfinite(det_r) or abs(det_r) <= _EPS:
        return None
    if float(np.linalg.norm(T_arr)) <= _EPS:
        return None

    try:
        ray1 = normalized_ray(K1_arr, D1_arr, p1)
        ray2 = normalized_ray(K2_arr, D2_arr, p2)
    except (ValueError, cv2.error, TypeError, OverflowError):
        return None
    if not _finite(ray1, ray2):
        return None

    # Left ray: origin 0, direction ray1.
    # Right ray in left coordinates: origin -R.T @ T, direction R.T @ ray2.
    d1 = ray1
    d2 = R_arr.T @ ray2
    origin2 = -R_arr.T @ T_arr
    if not _finite(d1, d2, origin2):
        return None

    solved = _closest_rays(d1, origin2, d2)
    if solved is None:
        return None
    midpoint, residual, angle_deg, s, t = solved

    C1 = _sigma_covariance(K1_arr, sigma_left, "sigma_left")
    C2 = _sigma_covariance(K2_arr, sigma_right, "sigma_right")
    has_uncertainty = (C1 is not None or C2 is not None
                       or weight_left != weight_right)
    if not has_uncertainty:
        # 两路等权（无可用不确定度）=> 闭式退化为最近点中点，和旧实现逐位一致。
        xyz = midpoint
        weighted = False
    else:
        # 加权最小二乘。左路残差 r1 = B1 @ X，右路 r2 = B2 @ X + c2，
        # 其中 B 把 3D 点映射到各相机归一化像平面的像素残差（已除以最近点深度）。
        # 归一化后 ray=[x,y,1]，故像平面坐标就是 ray[0], ray[1]。
        try:
            w1 = float(weight_left)
            w2 = float(weight_right)
            if (not np.isfinite(w1) or not np.isfinite(w2)
                    or w1 <= 0.0 or w2 <= 0.0):
                return None
            C1_use = C1 if C1 is not None else np.eye(2, dtype=np.float64)
            C2_use = C2 if C2 is not None else np.eye(2, dtype=np.float64)
            B1 = np.array([[1.0, 0.0, -ray1[0]],
                           [0.0, 1.0, -ray1[1]]], dtype=np.float64) / s
            Br = np.array([[1.0, 0.0, -ray2[0]],
                           [0.0, 1.0, -ray2[1]]], dtype=np.float64) / t
            B2 = Br @ R_arr
            c2 = Br @ T_arr
            W1 = w1 * np.linalg.inv(C1_use)
            W2 = w2 * np.linalg.inv(C2_use)
            A = B1.T @ W1 @ B1 + B2.T @ W2 @ B2
            rhs = -B2.T @ W2 @ c2
            xyz = np.asarray(np.linalg.solve(A, rhs), dtype=np.float64)
            weighted = True
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return None
    if not _finite(xyz):
        return None

    xyz_right = R_arr @ xyz + T_arr
    if xyz[2] <= 0.0 or xyz_right[2] <= 0.0:
        return None

    try:
        projected_left = _project_pixel(xyz, K1_arr, D1_arr)
        projected_right = _project_pixel(xyz_right, K2_arr, D2_arr)
    except (cv2.error, ValueError, TypeError):
        return None
    reproj_left = float(np.linalg.norm(projected_left - p1))
    reproj_right = float(np.linalg.norm(projected_right - p2))

    if not _finite(np.array([angle_deg, residual, reproj_left, reproj_right])):
        return None

    return AngledTriangulation(
        xyz=xyz,
        angle_deg=angle_deg,
        residual_m=residual,
        reproj_left_px=reproj_left,
        reproj_right_px=reproj_right,
        weighted=weighted,
    )


def triangulate_pixels_batch(
    K1: np.ndarray,
    D1: np.ndarray | None,
    K2: np.ndarray,
    D2: np.ndarray | None,
    R: np.ndarray,
    T: np.ndarray,
    p_left: np.ndarray,
    p_right: np.ndarray,
    *,
    weight_left: float = 1.0,
    weight_right: float = 1.0,
    sigma_left: float | np.ndarray | None = None,
    sigma_right: float | np.ndarray | None = None,
) -> list[AngledTriangulation | None]:
    """Batch version of :func:`triangulate_pixels` for **many** pixel pairs.

    Why this exists: the single-pair Rust FFI is *slower* than the scalar solve
    (one ctypes call costs ~8 us regardless of payload), so the native core only
    pays off when one FFI call handles many pairs.  Measured on this machine
    (300 pairs): 300 x ``triangulate_rays`` = 2.4 ms, one
    ``triangulate_rays_batch(300)`` = 0.017 ms (~140x).

    Contract:

    * returns one entry per input pair, in order; ``None`` means "rejected"
      exactly where the per-pair function would have returned ``None``
      (parallel/degenerate rays, angle below
      :data:`_MIN_TRIANGULATION_ANGLE_DEG`, or a point behind either camera);
    * non-finite **pixels** -> that entry is ``None`` (the per-pair function
      rejects them at its ``_finite`` gate instead of raising);
      non-finite **K/R/T/D** -> every entry is ``None`` (also the same);
    * equal weights / no uncertainty (the hot path) go through one batch
      undistort + one batch FFI call + vectorized filtering/projection;
    * per-view uncertainty or unequal weights share the same batch undistort /
      closest-ray pass, then the weighted ML normal equations are solved for
      all kept pairs in one vectorized ``np.linalg.solve`` call (a rare
      singular batch falls back to the per-pair solver for exact semantics);
    * the DLL being unavailable also falls back to the per-pair NumPy path.

    Numeric parity with :func:`triangulate_pixels` is asserted in
    ``tests/selftest_pair_source.py`` (|dxyz| < 1e-9, identical rejections).
    """
    K1_arr = _as_K(K1, "K1")
    K2_arr = _as_K(K2, "K2")
    R_arr, T_arr = _as_R_T(R, T)

    def _as_rows(arr, name: str) -> np.ndarray:
        try:
            a = np.asarray(arr, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be an (N, 2) array-like") from exc
        if a.ndim == 2 and a.shape[1] == 2:
            return a
        if a.size == 0:
            return a.reshape(0, 2)
        if a.ndim == 1 and a.size % 2 == 0:
            return a.reshape(-1, 2)
        raise ValueError(f"{name} must have shape (N, 2), got {a.shape}")

    left = _as_rows(p_left, "p_left")
    right = _as_rows(p_right, "p_right")
    if len(left) != len(right):
        raise ValueError("p_left 与 p_right 的点数不一致")
    n = int(len(left))
    if n == 0:
        return []
    try:
        D1_arr = _as_dist_coeffs(D1)
        D2_arr = _as_dist_coeffs(D2)
    except (TypeError, ValueError, OverflowError):
        return [None] * n

    try:
        scalar_weights = (float(weight_left), float(weight_right))
    except (TypeError, ValueError, OverflowError):
        return [None] * n
    needs_weighted = (
        sigma_left is not None or sigma_right is not None
        or scalar_weights[0] != scalar_weights[1]
    )

    def per_pair() -> list[AngledTriangulation | None]:
        out_pairs: list[AngledTriangulation | None] = []
        for i in range(n):
            out_pairs.append(triangulate_pixels(
                K1_arr, D1_arr, K2_arr, D2_arr, R_arr, T_arr,
                left[i], right[i],
                weight_left=weight_left, weight_right=weight_right,
                sigma_left=sigma_left, sigma_right=sigma_right,
            ))
        return out_pairs

    if not _finite(K1_arr, K2_arr, R_arr, T_arr):
        return [None] * n
    if not (_K_usable(K1_arr) and _K_usable(K2_arr)):
        return [None] * n
    if (D1_arr is not None and (not _finite(D1_arr)
                                or not _dist_coeffs_ok(D1_arr))) or (
            D2_arr is not None and (not _finite(D2_arr)
                                    or not _dist_coeffs_ok(D2_arr))):
        return [None] * n
    try:
        det_r = float(np.linalg.det(R_arr))
    except (np.linalg.LinAlgError, ValueError, TypeError):
        return [None] * n
    if not math.isfinite(det_r) or abs(det_r) <= _EPS:
        return [None] * n
    if float(np.linalg.norm(T_arr)) <= _EPS:
        return [None] * n

    W1 = W2 = None
    if needs_weighted:
        try:
            C1 = _sigma_covariance(K1_arr, sigma_left, "sigma_left")
            C2 = _sigma_covariance(K2_arr, sigma_right, "sigma_right")
        except ValueError:
            raise
        w1, w2 = scalar_weights
        if not (math.isfinite(w1) and math.isfinite(w2)
                and w1 > 0.0 and w2 > 0.0):
            return [None] * n
        C1_use = C1 if C1 is not None else np.eye(2, dtype=np.float64)
        C2_use = C2 if C2 is not None else np.eye(2, dtype=np.float64)
        try:
            W1 = w1 * np.linalg.inv(C1_use)
            W2 = w2 * np.linalg.inv(C2_use)
        except np.linalg.LinAlgError:
            return [None] * n

    # ---- 1) 一次去畸变 + 一次批量 FFI（等权、无不确定度）-----------------
    # 非有限像素与逐对版**同一条契约**：逐对版在 `_finite(...)` 处就返回 None
    # （不是抛错），批量版因此把那一行判成 None、其余行照算。
    valid = np.isfinite(left).all(axis=1) & np.isfinite(right).all(axis=1)
    out: list[AngledTriangulation | None] = [None] * n
    if not valid.any():
        return out
    try:
        und_left = cv2.undistortPoints(
            np.ascontiguousarray(left[valid]).reshape(-1, 1, 2), K1_arr, D1_arr
        ).reshape(-1, 2)
        und_right = cv2.undistortPoints(
            np.ascontiguousarray(right[valid]).reshape(-1, 1, 2), K2_arr, D2_arr
        ).reshape(-1, 2)
    except cv2.error:
        return [None] * n
    m = int(len(und_left))
    if m != int(len(und_right)):
        return [None] * n
    ones = np.ones((m, 1), dtype=np.float64)
    rays_l = np.ascontiguousarray(np.concatenate([und_left, ones], axis=1))
    rays_r = np.ascontiguousarray(np.concatenate([und_right, ones], axis=1))
    if not (np.isfinite(rays_l).all() and np.isfinite(rays_r).all()):
        # Non-finite rays (extreme distortion/pixel) -> contract: None per row.
        valid_und = np.isfinite(rays_l).all(axis=1) & np.isfinite(rays_r).all(axis=1)
        if not valid_und.any():
            return out
        # Keep the original row mapping by masking these rows out of valid.
        valid_idx = np.flatnonzero(valid)
        for local_i in np.flatnonzero(~valid_und):
            out[int(valid_idx[local_i])] = None
        left_masked = left[valid]
        right_masked = right[valid]
        keep_rows = np.flatnonzero(valid_und)
        # Re-run the same batch core only on finite undistorted rows.
        sub = triangulate_pixels_batch(
            K1_arr, D1_arr, K2_arr, D2_arr, R_arr, T_arr,
            left_masked[keep_rows], right_masked[keep_rows],
            weight_left=weight_left, weight_right=weight_right,
            sigma_left=sigma_left, sigma_right=sigma_right,
        )
        for src_i, local_i in enumerate(keep_rows):
            out[int(valid_idx[local_i])] = sub[src_i]
        return out
    # d2 = R.T @ ray2, row by row; origin2 = -R.T @ T for every pair.
    d2 = rays_r @ R_arr
    origin2 = np.tile(-R_arr.T @ T_arr, (m, 1))
    batch = _native_core.triangulate_rays_batch(
        np.zeros((m, 3), dtype=np.float64), rays_l, origin2, d2)
    if batch is None:
        return per_pair()
    pts, dists, angles, ok = batch

    a = np.einsum("ij,ij->i", rays_l, rays_l)
    c = np.einsum("ij,ij->i", d2, d2)
    safe_a = np.where(a > _EPS, a, 1.0)
    safe_c = np.where(c > _EPS, c, 1.0)
    weighted_flag = False
    if needs_weighted:
        # ---- 等权路径的闭式最近点 + 加权 ML 求解，整批向量化 ----
        # s/t 用与 _closest_rays_scalar 完全相同的闭式公式（连点积的
        # 加法顺序都一致），而不是从 midpoint 反投影 —— 后者在噪声下与前者
        # 有 1e-15 级差异，加权 solve 会把它放大到 1e-9。
        x1, y1, z1 = rays_l[:, 0], rays_l[:, 1], rays_l[:, 2]
        x2, y2, z2 = d2[:, 0], d2[:, 1], d2[:, 2]
        a_w = x1 * x1 + y1 * y1 + z1 * z1
        c_w = x2 * x2 + y2 * y2 + z2 * z2
        b = x1 * x2 + y1 * y2 + z1 * z2
        ox, oy, oz = origin2[:, 0], origin2[:, 1], origin2[:, 2]
        dd = x1 * ox + y1 * oy + z1 * oz
        ee = x2 * ox + y2 * oy + z2 * oz
        det = a_w * c_w - b * b
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            s = (c_w * dd - b * ee) / det
            t = (b * dd - a_w * ee) / det
        base_keep = (
            ok.astype(bool)
            & np.isfinite(pts).all(axis=1)
            & np.isfinite(dists)
            & np.isfinite(angles)
            & (angles >= _MIN_TRIANGULATION_ANGLE_DEG)
            & np.isfinite(a_w) & np.isfinite(c_w) & np.isfinite(b)
            & (a_w > _EPS) & (c_w > _EPS)
            & np.isfinite(det)
            & (det > _PARALLEL_SIN2_EPS * a_w * c_w)
            & np.isfinite(s) & np.isfinite(t) & (s > 0.0) & (t > 0.0)
        )
        w_idx = np.flatnonzero(base_keep)
        if w_idx.size == 0:
            return out
        rl = rays_l[w_idx]
        rr = rays_r[w_idx]
        ss = s[w_idx]
        tt = t[w_idx]
        nw = int(w_idx.size)
        B1 = np.zeros((nw, 2, 3), dtype=np.float64)
        B1[:, 0, 0] = 1.0
        B1[:, 1, 1] = 1.0
        B1[:, 0, 2] = -rl[:, 0]
        B1[:, 1, 2] = -rl[:, 1]
        B1 /= ss[:, None, None]
        Br = np.zeros((nw, 2, 3), dtype=np.float64)
        Br[:, 0, 0] = 1.0
        Br[:, 1, 1] = 1.0
        Br[:, 0, 2] = -rr[:, 0]
        Br[:, 1, 2] = -rr[:, 1]
        Br /= tt[:, None, None]
        B2 = Br @ R_arr
        c2 = Br @ T_arr
        try:
            A1 = B1.transpose(0, 2, 1) @ W1 @ B1
            A2 = B2.transpose(0, 2, 1) @ W2 @ B2
            A_mat = A1 + A2
            W2c2 = np.einsum("ab,nb->na", W2, c2)
            rhs = -np.einsum("nba,nb->na", B2, W2c2)
            # NumPy 2 solves (n, 3) as a *vector* batch when A is (n, 3, 3);
            # add the explicit trailing axis so each pair gets its own solve.
            xyz_s = np.linalg.solve(A_mat, rhs[..., None])[..., 0]
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            # Rare degenerate pair: fall back to the per-pair solver for exact
            # single-pair rejection semantics.
            return per_pair()
        xyz_pts = np.zeros((m, 3), dtype=np.float64)
        xyz_right = np.zeros((m, 3), dtype=np.float64)
        xyz_pts[w_idx] = xyz_s
        xyz_right[w_idx] = xyz_s @ R_arr.T + T_arr
        keep = (
            base_keep
            & np.isfinite(xyz_pts).all(axis=1)
            & (xyz_pts[:, 2] > 0.0)
            & np.isfinite(xyz_right).all(axis=1)
            & (xyz_right[:, 2] > 0.0)
        )
        weighted_flag = True
    else:
        s = np.einsum("ij,ij->i", pts, rays_l) / safe_a
        t = np.einsum("ij,ij->i", pts - origin2, d2) / safe_c
        keep = (
            ok.astype(bool)
            & np.isfinite(pts).all(axis=1)
            & np.isfinite(dists)
            & np.isfinite(angles)
            & (angles >= _MIN_TRIANGULATION_ANGLE_DEG)
            & (a > _EPS) & (c > _EPS)
            & np.isfinite(s) & np.isfinite(t) & (s > 0.0) & (t > 0.0)
        )
        xyz_pts = pts
        xyz_right = pts @ R_arr.T + T_arr
        keep &= (pts[:, 2] > 0.0) & (xyz_right[:, 2] > 0.0)
    keep_idx = np.flatnonzero(keep)
    if keep_idx.size == 0:
        return out

    # ---- 2) 重投影误差：一次批量 projectPoints（K/D 两路各自一份）------
    try:
        proj_left = cv2.projectPoints(
            xyz_pts[keep_idx].reshape(-1, 1, 3),
            np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64),
            K1_arr, D1_arr,
        )[0].reshape(-1, 2)
        proj_right = cv2.projectPoints(
            xyz_right[keep_idx].reshape(-1, 1, 3),
            np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64),
            K2_arr, D2_arr,
        )[0].reshape(-1, 2)
    except cv2.error:
        return per_pair()
    valid_rows = np.flatnonzero(valid)
    valid_left = left[valid]
    valid_right = right[valid]
    err_left = np.linalg.norm(proj_left - valid_left[keep_idx], axis=1)
    err_right = np.linalg.norm(proj_right - valid_right[keep_idx], axis=1)

    # ---- 3) 结果构造：数组先转 Python 标量，逐项位置参数构造（热路径）----
    keep_list = keep_idx.tolist()
    row_list = valid_rows[keep_idx].tolist()
    angles_list = angles[keep_idx].tolist()
    dists_list = dists[keep_idx].tolist()
    err_l_list = err_left.tolist()
    err_r_list = err_right.tolist()
    for j, k in enumerate(keep_list):
        reproj_l = err_l_list[j]
        reproj_r = err_r_list[j]
        if not (math.isfinite(reproj_l) and math.isfinite(reproj_r)):
            continue
        out[row_list[j]] = AngledTriangulation(
            xyz_pts[k].copy(),
            angles_list[j],
            0.5 * dists_list[j],
            reproj_l,
            reproj_r,
            weighted_flag,
        )
    return out


def optical_axes_angle_deg(R: np.ndarray) -> float:
    """Angle between +Z (left axis) and the right axis in the left frame.

    The right optical axis is ``R.T @ [0, 0, 1]`` under the module's pose
    convention.  The result is in ``[0, 180]`` degrees.
    """
    try:
        R_arr = np.asarray(R, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"R must be a numeric 3x3 matrix: {exc}") from exc
    if R_arr.shape != (3, 3):
        raise ValueError(f"R must have shape (3, 3), got {R_arr.shape}")
    if not bool(np.all(np.isfinite(R_arr))):
        raise ValueError("R must contain finite values")
    try:
        det_r = float(np.linalg.det(R_arr))
    except (np.linalg.LinAlgError, ValueError, TypeError) as exc:
        raise ValueError("R is degenerate/singular") from exc
    if not math.isfinite(det_r) or abs(det_r) <= _EPS:
        raise ValueError("R is degenerate/singular")

    right_axis_in_left = R_arr.T @ _OPTICAL_AXIS
    norm = float(np.linalg.norm(right_axis_in_left))
    if not math.isfinite(norm) or norm <= _EPS:
        raise ValueError("R produces a degenerate right optical axis")

    cos_angle = float(right_axis_in_left[2] / norm)
    cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
    angle = float(np.degrees(np.arccos(cos_angle)))
    if not math.isfinite(angle):
        raise ValueError("R produces a non-finite optical-axis angle")
    return angle
