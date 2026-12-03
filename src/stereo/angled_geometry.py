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
    a = float(d1 @ d1)
    b = float(d1 @ d2)
    c = float(d2 @ d2)
    if a <= _EPS or c <= _EPS:
        return None

    # 交会角先算：上层有 5° 门，这里也拒一次，免得近平行的病态解走到
    # 加权 solve 里被 1/depth^2 放大。0°/1° 在此明确返回 None，不抛异常。
    cos_angle = b / float(np.sqrt(a * c))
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
    return midpoint, residual, angle_deg, s, t


def _closest_rays(
    d1: np.ndarray,
    origin2: np.ndarray,
    d2: np.ndarray,
) -> tuple[np.ndarray, float, float, float, float] | None:
    """Closest-point ray solve, using native Rust core when available."""
    if _native_core.available():
        res = _native_core.triangulate_rays(_ZERO_ORIGIN, d1, origin2, d2)
        if res is None:
            return None
        midpoint, ray_dist, angle_deg = res
        if not np.isfinite(angle_deg) or angle_deg < _MIN_TRIANGULATION_ANGLE_DEG:
            return None
        a = float(d1 @ d1)
        c = float(d2 @ d2)
        if a <= _EPS or c <= _EPS:
            return None
        # Since (point_left - midpoint) is orthogonal to both d1 and d2,
        # orthogonal projection recovers the exact camera-space depths s and t.
        s = float(midpoint @ d1) / a
        t = float((midpoint - origin2) @ d2) / c
        if not np.isfinite(s) or not np.isfinite(t) or s <= 0.0 or t <= 0.0:
            return None
        residual = 0.5 * float(ray_dist)
        if not np.isfinite(residual):
            return None
        return np.asarray(midpoint, dtype=np.float64), residual, float(angle_deg), s, t
    return _closest_rays_numpy(d1, origin2, d2)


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

    undistorted = cv2.undistortPoints(
        pixel_arr.reshape(1, 1, 2),
        K_arr,
        D_arr,
    )
    x, y = np.asarray(undistorted, dtype=np.float64).reshape(2)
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

    # Explicit no-op reference: omitting D is intentional, not forgotten.
    _ = (D1, D2)

    # 公式本体只有一份，在 sphere_tracker.geometry（calib 也要用）。
    K1_inv = np.linalg.inv(K1_arr)
    K2_inv_t = np.linalg.inv(K2_arr).T
    F = K2_inv_t @ skew_symmetric(T_arr) @ R_arr @ K1_inv
    return np.asarray(F, dtype=np.float64)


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
    D1_arr = _as_dist_coeffs(D1)
    D2_arr = _as_dist_coeffs(D2)

    if not _finite(K1_arr, K2_arr, R_arr, T_arr, p1, p2):
        return None
    if D1_arr is not None and not _finite(D1_arr):
        return None
    if D2_arr is not None and not _finite(D2_arr):
        return None

    ray1 = normalized_ray(K1_arr, D1_arr, p1)
    ray2 = normalized_ray(K2_arr, D2_arr, p2)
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

    projected_left = _project_pixel(xyz, K1_arr, D1_arr)
    projected_right = _project_pixel(xyz_right, K2_arr, D2_arr)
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


def optical_axes_angle_deg(R: np.ndarray) -> float:
    """Angle between +Z (left axis) and the right axis in the left frame.

    The right optical axis is ``R.T @ [0, 0, 1]`` under the module's pose
    convention.  The result is in ``[0, 180]`` degrees.
    """
    R_arr = np.asarray(R, dtype=np.float64)
    if R_arr.shape != (3, 3):
        raise ValueError(f"R must have shape (3, 3), got {R_arr.shape}")

    right_axis_in_left = R_arr.T @ _OPTICAL_AXIS
    norm = float(np.linalg.norm(right_axis_in_left))
    if not np.isfinite(norm) or norm <= _EPS:
        raise ValueError("R produces a degenerate right optical axis")

    cos_angle = float(right_axis_in_left[2] / norm)
    cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_angle)))
