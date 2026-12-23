"""几何工具：亚像素圆拟合、相机模型、单目测深。"""

from __future__ import annotations

import math

import cv2
import numpy as np

from sphere_tracker import _native_core


def _finite_values(*values) -> bool:
    """所有值都能转成 float 且有限（NaN/Inf/不可转 → False）。"""
    try:
        return all(math.isfinite(float(v)) for v in values)
    except (TypeError, ValueError, OverflowError):
        return False


def _finite_float_or(value, fallback: float = 0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(fallback)
    return v if math.isfinite(v) else float(fallback)


def _refine_fail(cx, cy, radius) -> tuple[float, float, float, bool]:
    """细化失败：返回有限的输入副本 + False（NaN/Inf 输入退回 0.0，不传播 NaN）。"""
    return (_finite_float_or(cx), _finite_float_or(cy),
            _finite_float_or(radius), False)


# --------------------------------------------------------------------------
# 圆的拟合
# --------------------------------------------------------------------------
def fit_circle_taubin(points: np.ndarray) -> tuple[float, float, float]:
    """Taubin 代数圆拟合，返回 (cx, cy, r)。

    比 minEnclosingCircle 精度高得多（亚像素级），是做轨迹预测的关键：
    圆心抖动 1 px，速度就会被放大成很大的噪声。

    输入不足 3 点、含 NaN/Inf、或结果非有限时抛 ``ValueError``（不返回 NaN 圆）。
    """
    try:
        raw = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"圆拟合输入无法解析为点集：{exc}") from exc
    if raw.ndim == 0 or raw.size == 0 or raw.size % 2 != 0:
        raise ValueError("圆拟合需要 Nx2 的点集")
    pts = raw.reshape(-1, 2)
    if pts.shape[0] < 3:
        raise ValueError("圆拟合至少需要 3 个点")
    if not np.all(np.isfinite(pts)):
        raise ValueError("圆拟合输入包含 NaN 或 Inf")
    x, y = pts[:, 0], pts[:, 1]
    x_m, y_m = x.mean(), y.mean()
    u, v = x - x_m, y - y_m
    Suu = float((u * u).sum())
    Svv = float((v * v).sum())
    Suv = float((u * v).sum())
    Suuu = float((u * u * u).sum())
    Svvv = float((v * v * v).sum())
    Suvv = float((u * v * v).sum())
    Svuu = float((v * u * u).sum())
    A = np.array([[Suu, Suv], [Suv, Svv]], dtype=np.float64)
    b = np.array([(Suuu + Suvv) / 2.0, (Svvv + Svuu) / 2.0], dtype=np.float64)
    try:
        uc, vc = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        uc = vc = 0.0
    radicand = uc * uc + vc * vc + (Suu + Svv) / pts.shape[0]
    cx, cy = float(uc + x_m), float(vc + y_m)
    if not (math.isfinite(radicand) and math.isfinite(cx) and math.isfinite(cy)):
        raise ValueError("圆拟合结果非有限")
    r = math.sqrt(max(radicand, 0.0))
    if not math.isfinite(r):
        raise ValueError("圆拟合结果非有限")
    return cx, cy, float(r)


def fit_circle_robust(
    points: np.ndarray,
    iterations: int = 3,
    trim_sigma: float = 2.0,
) -> tuple[float, float, float]:
    """带离群点剔除的圆拟合。

    轮廓点里常混有粘连的噪声点，直接用最小二乘会被拉偏；
    这里反复拟合并把残差超过 trim_sigma 倍标准差的点丢掉。

    v6：优先走 Rust `sm_fit_circle_robust`（同一套 Taubin + sigma 裁剪，
    省掉每轮 `np.hypot` / `std` / 布尔索引的临时数组）；DLL 缺失或输入不合法
    时透明回退纯 NumPy 实现。
    """
    try:
        raw = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("圆拟合输入无法解析为点集") from None
    if raw.ndim == 0 or raw.size == 0 or raw.size % 2 != 0:
        raise ValueError("圆拟合需要 Nx2 的点集")
    pts = raw.reshape(-1, 2)
    if pts.shape[0] < 5:
        return fit_circle_taubin(pts)
    if not np.all(np.isfinite(pts)):
        raise ValueError("圆拟合输入包含 NaN 或 Inf")
    try:
        iterations = max(1, int(iterations))
    except (TypeError, ValueError, OverflowError):
        iterations = 3
    try:
        trim_sigma = float(trim_sigma)
    except (TypeError, ValueError, OverflowError):
        trim_sigma = 2.0
    if not math.isfinite(trim_sigma) or trim_sigma <= 0.0:
        trim_sigma = 2.0
    if _native_core.available():
        native = _native_core.fit_circle_robust(
            pts, iterations=iterations, trim_sigma=trim_sigma)
        if native is not None and all(math.isfinite(float(v)) for v in native):
            return native
    work = pts
    cx = cy = r = 0.0
    for _ in range(iterations):
        try:
            cx, cy, r = fit_circle_taubin(work)
        except ValueError:
            break
        d = np.abs(np.hypot(work[:, 0] - cx, work[:, 1] - cy) - r)
        sigma = float(d.std())
        if sigma < 1e-6:
            break
        keep = d <= trim_sigma * sigma + 1e-6
        if keep.sum() < 5 or keep.all():
            break
        work = work[keep]
    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(r)):
        raise ValueError("圆拟合结果非有限")
    return float(cx), float(cy), float(r)


def _bilinear(image: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """双线性采样（xs/ys 是浮点坐标）。空图/非法坐标安全返回 0。"""
    xs_arr = np.asarray(xs, dtype=np.float64)
    if (image is None or not isinstance(image, np.ndarray)
            or image.ndim < 2 or image.shape[0] < 1 or image.shape[1] < 1):
        return np.zeros_like(xs_arr, dtype=np.float64)
    h, w = int(image.shape[0]), int(image.shape[1])
    if h < 2 or w < 2:
        # 退化到 1 行/1 列时只取唯一的像素（不越界、不产生 NaN）
        x = np.nan_to_num(xs_arr, nan=0.0, posinf=0.0, neginf=0.0)
        y = np.nan_to_num(np.asarray(ys, dtype=np.float64),
                          nan=0.0, posinf=0.0, neginf=0.0)
        xi = np.clip(np.floor(x).astype(np.int32), 0, w - 1)
        yi = np.clip(np.floor(y).astype(np.int32), 0, h - 1)
        return image[yi, xi].astype(np.float64)
    x = np.clip(np.nan_to_num(xs_arr, nan=0.0,
                              posinf=w - 1.001, neginf=0.0), 0.0, w - 1.001)
    y = np.clip(np.nan_to_num(np.asarray(ys, dtype=np.float64), nan=0.0,
                              posinf=h - 1.001, neginf=0.0), 0.0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = x - x0
    fy = y - y0
    return (
        image[y0, x0] * (1 - fx) * (1 - fy)
        + image[y0, x1] * fx * (1 - fy)
        + image[y1, x0] * (1 - fx) * fy
        + image[y1, x1] * fx * fy
    )


def refine_circle_subpixel(
    gray: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    n_rays: int = 72,
    search: float = 2.5,
    step: float = 0.25,
    min_gradient: float = 15.0,
) -> tuple[float, float, float]:
    """亚像素级圆弧细化：沿径向射线找梯度峰值，再重新拟合圆。

    这是"单目测深"最关键的一步。深度 Z = f*R/r 完全由像素半径 r 决定：
      - 阈值分割得到的边缘，误差受二值化阈值影响，典型 0.3-0.5 px；
      - 梯度峰值位置（配合抛物线插值）能到 0.05-0.1 px。
    半径精度提高 4 倍，深度精度也就提高 4 倍。

    做法：从粗略圆心向 72 个方向发射射线，在半径附近采样梯度幅值，
    取峰值并用抛物线插值求亚像素位置，得到 72 个精确边缘点，最后做稳健圆拟合。

    ⚠️ **失败时不抛异常，原样返回输入**（`radius < 3.0`、采样起点越界、
    有效射线不足）。要区分"真的拟合出来了"与"原样退回"，用
    :func:`refine_circle_subpixel_checked`。
    """
    x, y, r, _ = refine_circle_subpixel_checked(
        gray, cx, cy, radius, n_rays=n_rays, search=search, step=step,
        min_gradient=min_gradient)
    return x, y, r


def _sobel_roi(
    gray: np.ndarray,
    cx: float,
    cy: float,
    margin: float,
) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    """仅对 ``(cx, cy)`` 周围 ``±margin`` 的局部 ROI 计算 3x3 Sobel，返回 ``(gx, gy, x0, y0)``。

    ``margin`` 至少比最大采样半径大 2 px 以上（调用方取 ``+ 4.0``），使所有采样点的
    3x3 邻域都落在 ROI 内部（贴图边时 ROI 边与原图边重合，``BORDER_DEFAULT`` 行为一致），
    数值与整帧 Sobel 严格等价，但在 1080p 等大图上避免整帧卷积开销。
    """
    if (gray is None or not isinstance(gray, np.ndarray)
            or gray.ndim != 2 or gray.size == 0):
        return None
    try:
        cx_f, cy_f, margin_f = float(cx), float(cy), float(margin)
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(v) for v in (cx_f, cy_f, margin_f)):
        return None
    h, w = int(gray.shape[0]), int(gray.shape[1])
    if h < 1 or w < 1:
        return None
    x0 = max(0, int(math.floor(cx_f - margin_f)))
    y0 = max(0, int(math.floor(cy_f - margin_f)))
    x1 = min(w, int(math.ceil(cx_f + margin_f)) + 1)
    y1 = min(h, int(math.ceil(cy_f + margin_f)) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    try:
        gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    except cv2.error:
        return None
    return gx, gy, x0, y0


def _refine_circle_subpixel_checked_py(
    gray: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    n_rays: int = 72,
    search: float = 2.5,
    step: float = 0.25,
    min_gradient: float = 15.0,
) -> tuple[float, float, float, bool]:
    """纯 Python / OpenCV 局部 ROI 实现（作为 Rust 原生核心不可用或非 uint8 输入的回退）。"""
    if (not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.size == 0
            or not _finite_values(cx, cy, radius, search, step, min_gradient)):
        return _refine_fail(cx, cy, radius)
    try:
        n_rays_i = int(n_rays)
    except (TypeError, ValueError, OverflowError):
        return _refine_fail(cx, cy, radius)
    if radius < 3.0 or search <= 0.0 or step <= 0.0 or n_rays_i < 3:
        return _refine_fail(cx, cy, radius)
    n_rays = n_rays_i
    n_samples = int(2 * search / step) + 1
    offsets = radius - search + step * np.arange(n_samples)
    if offsets[0] <= 1.0:
        return _refine_fail(cx, cy, radius)
    sobel = _sobel_roi(gray, cx, cy, radius + search + 4.0)
    if sobel is None:
        return _refine_fail(cx, cy, radius)
    gx, gy, rx0, ry0 = sobel
    mag = cv2.magnitude(gx, gy)
    angles = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    # 一次性把所有射线、所有采样点都算出来（向量化，比逐条射线快一个量级）
    xs = (cx - rx0) + np.outer(cos_a, offsets)
    ys = (cy - ry0) + np.outer(sin_a, offsets)
    prof = _bilinear(mag, xs, ys)                      # (n_rays, n_samples)
    peaks = np.argmax(prof, axis=1)
    rows = np.arange(n_rays)
    valid = (peaks > 0) & (peaks < n_samples - 1) & (prof[rows, peaks] >= min_gradient)
    if int(valid.sum()) < max(8, n_rays // 3):
        return _refine_fail(cx, cy, radius)
    rows_v = rows[valid]
    k_v = peaks[valid]
    y0 = prof[rows_v, k_v - 1]
    y1 = prof[rows_v, k_v]
    y2 = prof[rows_v, k_v + 1]
    denom = y0 - 2.0 * y1 + y2
    delta = np.where(np.abs(denom) > 1e-6, 0.5 * (y0 - y2) / np.where(np.abs(denom) > 1e-6, denom, 1.0), 0.0)
    delta = np.clip(delta, -1.0, 1.0)
    s = offsets[k_v] + delta * step
    edge = np.stack([cx + s * cos_a[valid], cy + s * sin_a[valid]], axis=1)
    fx, fy, fr = fit_circle_robust(edge)
    return fx, fy, fr, True


def refine_circle_subpixel_checked(
    gray: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    n_rays: int = 72,
    search: float = 2.5,
    step: float = 0.25,
    min_gradient: float = 15.0,
) -> tuple[float, float, float, bool]:
    """:func:`refine_circle_subpixel` 的实现，末位多一个 **是否真的细化成功**。

    为什么要这个布尔量：原函数的约定是"失败就把输入原样返回"（`docs/API.md`）。
    调用方若想**只取圆心、不要它估的半径**（典型用途：双目要跨视图对应的
    *轮廓圆心*，而半径另有出处），就必须能分辨"真的拟合出了一个圆"与
    "压根没找到足够梯度"。靠比对"输出是否与输入逐位相同"来分辨，是把语义
    压在浮点相等上；这里直接给出判据。
    """
    if (not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.size == 0
            or not _finite_values(cx, cy, radius, search, step, min_gradient)):
        return _refine_fail(cx, cy, radius)
    try:
        n_rays_i = int(n_rays)
    except (TypeError, ValueError, OverflowError):
        return _refine_fail(cx, cy, radius)
    if radius < 3.0 or search <= 0.0 or step <= 0.0 or n_rays_i < 3:
        return _refine_fail(cx, cy, radius)
    n_rays = n_rays_i
    if (
        _native_core.available()
        and isinstance(gray, np.ndarray)
        and gray.ndim == 2
        and gray.dtype == np.uint8
    ):
        res = _native_core.refine_circle_subpixel(
            gray,
            cx,
            cy,
            radius,
            search_band=search,
            n_rays=n_rays,
            step=step,
            min_gradient=min_gradient,
        )
        if res is not None and all(math.isfinite(float(v)) for v in res):
            return res
    return _refine_circle_subpixel_checked_py(
        gray,
        cx,
        cy,
        radius,
        n_rays=n_rays,
        search=search,
        step=step,
        min_gradient=min_gradient,
    )


def contour_circularity(contour: np.ndarray) -> float:
    if contour is None or not isinstance(contour, np.ndarray) or contour.size == 0:
        return 0.0
    try:
        if not np.all(np.isfinite(contour)):
            return 0.0
        if contour.ndim not in (2, 3):
            return 0.0
        area = cv2.contourArea(contour)
        peri = cv2.arcLength(contour, True)
    except (cv2.error, TypeError, ValueError):
        return 0.0
    if not (math.isfinite(area) and math.isfinite(peri)):
        return 0.0
    if peri <= 1e-6 or area <= 0:
        return 0.0
    return float(min(4.0 * math.pi * area / (peri * peri), 1.0))


def radial_consistency(points: np.ndarray, cx: float, cy: float, radius: float) -> float:
    """轮廓点到圆心的距离有多"一致"（0-1，1 = 完美圆）。

    这是区分"圆"和"方块/胶囊/人形"最有效的一个指标：
    圆上所有点到圆心的距离几乎相同（std 很小），方块的顶点比边中点远 41%，
    所以方块的径向一致性明显偏低，而圆度、填充率都可能骗过去。

    v6：优先走 Rust `sm_radial_consistency`（逐点循环 + 两次遍历求标准差，
    省掉 `np.hypot` 的两份临时数组），失败时回退 NumPy。
    """
    try:
        raw = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if raw.ndim == 0 or raw.size == 0 or raw.size % 2 != 0:
        return 0.0
    pts = raw.reshape(-1, 2)
    if not _finite_values(cx, cy, radius):
        return 0.0
    cx_f, cy_f, rad = float(cx), float(cy), float(radius)
    if pts.shape[0] < 3 or rad <= 1e-6 or not np.all(np.isfinite(pts)):
        return 0.0
    if _native_core.available():
        native = _native_core.radial_consistency(pts, cx_f, cy_f, rad)
        if native is not None and math.isfinite(float(native)):
            return float(native)
    d = np.hypot(pts[:, 0] - cx_f, pts[:, 1] - cy_f)
    val = 1.0 - float(d.std()) / rad
    return float(max(0.0, val)) if math.isfinite(val) else 0.0


def _circle_radial_gradient_stats_py(
    gray: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    samples: int = 96,
    min_magnitude: float = 40.0,
    min_alignment: float = 0.65,
) -> tuple[float, float]:
    """纯 Python / OpenCV 局部 ROI 实现（作为 Rust 原生核心不可用或非 uint8 输入的回退）。"""
    if (not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.size == 0
            or not _finite_values(cx, cy, radius, min_magnitude, min_alignment)):
        return 0.0, 0.0
    try:
        samples_i = int(samples)
    except (TypeError, ValueError, OverflowError):
        return 0.0, 0.0
    if radius <= 1.5 or samples_i < 1:
        return 0.0, 0.0
    samples = samples_i
    sobel = _sobel_roi(gray, cx, cy, radius + 4.0)
    if sobel is None:
        return 0.0, 0.0
    gx, gy, rx0, ry0 = sobel
    h, w = gray.shape[:2]
    angles = np.linspace(0.0, 2.0 * math.pi, samples, endpoint=False)
    hit = 0
    valid = 0
    signs: list[int] = []
    for a in angles:
        x = int(round(cx + radius * math.cos(a)))
        y = int(round(cy + radius * math.sin(a)))
        if x < 1 or y < 1 or x >= w - 1 or y >= h - 1:
            continue
        valid += 1
        dx = float(gx[y - ry0, x - rx0])
        dy = float(gy[y - ry0, x - rx0])
        mag = math.hypot(dx, dy)
        if mag < min_magnitude:
            continue
        radial = dx * math.cos(a) + dy * math.sin(a)
        if abs(radial) / (mag + 1e-6) >= min_alignment:
            hit += 1
            signs.append(1 if radial > 0 else -1)
    if valid == 0:
        return 0.0, 0.0
    support = hit / valid
    if not signs:
        return support, 0.0
    arr = np.asarray(signs, dtype=np.float64)
    consistency = float(abs(arr.mean()))
    return support, consistency


def circle_radial_gradient_stats(
    gray: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    samples: int = 96,
    min_magnitude: float = 40.0,
    min_alignment: float = 0.65,
) -> tuple[float, float]:
    """返回 (沿半径方向梯度的比例, 梯度符号一致性)。

    符号一致性是识别"真实物体边界"的关键：球体边缘要么全是
    "由暗到亮"、要么全是"由亮到暗"，符号统一；
    而霍夫圆在纹理、直线、角点上凑出来的假圆，梯度方向正负混杂，
    符号一致性会很低。这一项能把霍夫的乱检压下去一大截。
    """
    if (not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.size == 0
            or not _finite_values(cx, cy, radius, min_magnitude, min_alignment)):
        return 0.0, 0.0
    try:
        samples_i = int(samples)
    except (TypeError, ValueError, OverflowError):
        return 0.0, 0.0
    if radius <= 1.5 or samples_i < 1:
        return 0.0, 0.0
    samples = samples_i
    if (
        _native_core.available()
        and isinstance(gray, np.ndarray)
        and gray.ndim == 2
        and gray.dtype == np.uint8
    ):
        res = _native_core.circle_radial_gradient_stats(
            gray,
            cx,
            cy,
            radius,
            n_samples=samples,
            min_magnitude=min_magnitude,
            min_alignment=min_alignment,
        )
        if res is not None and all(math.isfinite(float(v)) for v in res):
            return res
    return _circle_radial_gradient_stats_py(
        gray,
        cx,
        cy,
        radius,
        samples=samples,
        min_magnitude=min_magnitude,
        min_alignment=min_alignment,
    )


def circle_gradient_support(
    gray: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    samples: int = 96,
    min_magnitude: float = 40.0,
    min_alignment: float = 0.65,
) -> float:
    """圆上梯度是否"沿半径方向"（0-1）。

    真实球体的边缘梯度一定指向圆心；而霍夫圆经常在纹理/直线上凑出一个圆，
    那里的梯度方向和半径方向不一致。这一项能显著减少霍夫的乱检。
    """
    support, _ = circle_radial_gradient_stats(
        gray, cx, cy, radius, samples, min_magnitude, min_alignment
    )
    return support


def circle_edge_support(edges: np.ndarray, cx: float, cy: float, radius: float, samples: int = 72) -> float:
    """圆上有多少比例的点真的落在边缘图上（0-1）。用于给霍夫圆打分。

    v6：优先走 Rust `sm_circle_edge_support`（同一个 3x3 `any()` 邻域判据、
    同样 1 px 内缩、同样 `np.rint` 采样位置，逐位等价）；纯 Python 版是
    72 次 NumPy 切片 + `.any()`，单个候选实测 ~185 us，候选一多就吃掉整帧。
    """
    if (edges is None or not isinstance(edges, np.ndarray) or edges.ndim != 2
            or edges.size == 0 or not _finite_values(cx, cy, radius)):
        return 0.0
    try:
        samples_i = int(samples)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if radius <= 1.0 or samples_i < 1:
        return 0.0
    samples = samples_i
    if (
        _native_core.available()
        and isinstance(edges, np.ndarray)
        and edges.ndim == 2
        and edges.dtype == np.uint8
    ):
        native = _native_core.circle_edge_support(edges, cx, cy, radius, samples)
        if native is not None and math.isfinite(float(native)):
            return float(native)
    h, w = edges.shape[:2]
    angles = np.linspace(0.0, 2.0 * math.pi, samples, endpoint=False)
    xs = np.rint(cx + radius * np.cos(angles)).astype(np.int32)
    ys = np.rint(cy + radius * np.sin(angles)).astype(np.int32)
    hit = 0
    for x, y in zip(xs, ys):
        if x < 1 or y < 1 or x >= w - 1 or y >= h - 1:
            continue
        if edges[y - 1 : y + 2, x - 1 : x + 2].any():
            hit += 1
    return hit / samples


def estimate_radius_px(
    gray: np.ndarray,
    cx: float,
    cy: float,
    r0: float,
    *,
    r_min_ratio: float = 0.5,
    r_max_ratio: float = 1.6,
    n_radii: int = 24,
    n_angles: int = 96,
) -> tuple[float, float]:
    """在 ``[r_min_ratio*r0, r_max_ratio*r0]`` 里找"最像球轮廓"的半径。

    返回 ``(best_r, score)``；``score`` 在 0-1，供调用方判断这次估计靠不靠得住
    （实测：真实帧 0.14~0.45，纯噪声 < 0.05）。

    ## 为什么不是"取全区间最大值"（0.78r 的坑，必须先说清）

    镜面球的**内部反射会比外轮廓更强**。`data/stereo/20261101-205709` 第 104 帧
    左路实测：沿射线最强的径向峰落在 0.75~0.80 r0 处（高光/反射面），真正的
    轮廓峰反而更弱。所以"取 score 最大的半径"会稳定地锁到内部反射上，估出的
    半径比真实轮廓小 20% 左右 —— 那是"把半径量到反射面上"，不是球的外缘。

    这里的做法：先在 ρ 序列上找**局部极大**，再丢掉比最大分低 10% 以上的峰，
    最后取其中**半径最大**的那个。也就是"只要和最可信的峰差不多可信，就选更靠
    外的那个"——球的外轮廓一定是这块区域最外面的一圈闭合边缘，内部反射不会。

    ## 打分口径

    对每个候选 ρ：96 条射线各在 ρ ± max(2, 0.05ρ) 里取 |径向梯度| 最大
    （不是死卡环上那一点：真机边缘被散焦摊成 5~8 px 的过渡带，峰值不在 ρ 上）。
    超过 3×ROI 中位的射线算"看到边"，并要求符号与多数派一致（真轮廓在一段弧里
    同向）。得到 ``support``。

    但**光有 support 在真实画面上会随半径单调上升**：球外面是书架/墙/手机，
    背景纹理对任何一个圆都能凑出几十条射线（实测同一帧 support 从 0.14 一路
    涨到 0.30，没有峰）。所以再乘一个"这圈是不是边界"的门槛：

        1 - 外圈平均 |径向梯度| / 本圈平均 |径向梯度|

    轮廓的特征是"里面毛糙、外面平滑"（球面有反射纹理，背景相对干净）；内部
    反射的两侧都毛糙，这一项接近 0。乘上去之后，同一帧的分数在 93~97 px 处
    出现唯一的峰，内部反射和背景都被压掉。

    ## 失败姿态

    找不到任何局部极大（全零分）时**原样返回 (r0, 0.0)**，不猜。调用方拿到
    ``score`` 很低就该保留用户/Hough 的原值，而不是悄悄换掉。
    """
    try:
        r0f = float(r0)
    except (TypeError, ValueError, OverflowError):
        return 0.0, 0.0
    if not math.isfinite(r0f) or r0f <= 2.0:
        return (r0f if math.isfinite(r0f) else 0.0), 0.0
    if gray is None:
        return r0f, 0.0
    img = np.asarray(gray)
    if img.size == 0 or img.ndim not in (2, 3):
        return r0f, 0.0
    try:
        if img.ndim == 3:
            if img.shape[2] == 1:
                img = img[:, :, 0]
            elif img.shape[2] in (3, 4):
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                return r0f, 0.0
        if img.ndim != 2 or img.shape[0] < 1 or img.shape[1] < 1:
            return r0f, 0.0
        h, w = img.shape[:2]
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
    except cv2.error:
        return r0f, 0.0
    try:
        cx, cy = float(cx), float(cy)
        r_min_ratio, r_max_ratio = float(r_min_ratio), float(r_max_ratio)
        n_radii, n_angles = int(n_radii), int(n_angles)
    except (TypeError, ValueError, OverflowError):
        return r0f, 0.0
    if (not _finite_values(cx, cy, r_min_ratio, r_max_ratio)
            or n_radii < 1 or n_angles < 1):
        return r0f, 0.0

    r_min = max(3.0, r_min_ratio * r0f)
    r_max = min(min(h, w) * 0.5 - 2.0, r_max_ratio * r0f)
    if not (math.isfinite(r_min) and math.isfinite(r_max)) or r_max <= r_min + 1.0:
        return r0f, 0.0

    # 底噪：点击点周围这块 ROI 的 Sobel 幅值中位数（与 joint_refine._ray_support
    # 同一口径）。不用全图：全图含大片暗背景，会把门槛压到纹理以下。
    half = int(round(r_max * 1.1)) + 1
    x0, x1 = max(0, int(cx) - half), min(w, int(cx) + half + 1)
    y0, y1 = max(0, int(cy) - half), min(h, int(cy) + half + 1)
    if x1 <= x0 or y1 <= y0:
        return r0f, 0.0
    floor = float(np.median(mag[y0:y1, x0:x1]))
    if not math.isfinite(floor):
        return r0f, 0.0
    thr = max(3.0 * floor, 8.0)

    ang = np.linspace(0.0, 2.0 * math.pi, n_angles, endpoint=False)
    cos_a = np.cos(ang)
    sin_a = np.sin(ang)
    rows = np.arange(n_angles)

    def _radial_mean(radius: float) -> float:
        xs = cx + radius * cos_a
        ys = cy + radius * sin_a
        gr = _bilinear(gx, xs, ys) * cos_a + _bilinear(gy, xs, ys) * sin_a
        return float(np.mean(np.abs(gr)))

    radii = np.linspace(r_min, r_max, n_radii)
    support = np.zeros(radii.size)
    boundary = np.zeros(radii.size)
    peak_pos = np.full(radii.size, np.nan)

    for i, rho in enumerate(radii):
        band = max(2.0, 0.05 * rho)
        offs = np.arange(-band, band + 1e-6, 0.5)
        rr = rho + offs
        xs = float(cx) + np.outer(rr, cos_a)
        ys = float(cy) + np.outer(rr, sin_a)
        gr = (_bilinear(gx, xs, ys) * cos_a[None, :]
              + _bilinear(gy, xs, ys) * sin_a[None, :])
        best_i = np.argmax(np.abs(gr), axis=0)
        best = gr[best_i, rows]
        strong = np.abs(best) >= thr
        if int(strong.sum()) >= 3:
            sign = 1.0 if float(np.median(best[strong])) >= 0.0 else -1.0
            ok = strong & (best * sign > 0.0)
            support[i] = float(ok.sum()) / len(ang)
            if ok.any():
                peak_pos[i] = float(np.median(rho + offs[best_i][ok]))

        # "这圈是不是边界"：外面要比里面平滑。内侧取本圈，外侧取 1.10~1.30ρ
        # 的平均值 —— 只跨一个梯度过渡带，不能跨到球外的第二层结构上。
        inside = _radial_mean(float(rho))
        outside = float(np.mean([_radial_mean(float(rho) * (1.0 + d))
                                 for d in np.linspace(0.10, 0.30, 8)]))
        if inside > 1e-6:
            boundary[i] = float(np.clip(1.0 - outside / inside, 0.0, 1.0))

    score = support * boundary

    # 局部极大（端点也算）：score 是离散序列，相邻点共用一个 ±5% 的采样带，
    # 真峰通常是一个 2~4 点的平台，所以用 >= 而不是 >，平台上的点都算候选。
    peaks = [
        i for i in range(len(radii))
        if score[i] > 0.0
        and score[i] >= (score[i - 1] if i > 0 else -1.0)
        and score[i] >= (score[i + 1] if i + 1 < len(radii) else -1.0)
    ]
    if not peaks:
        return r0f, 0.0

    best_score = max(float(score[i]) for i in peaks)
    # 10% 容差 + 取最大 ρ：这是对"内部反射更强"那件事的唯一对冲手段。
    outer = [i for i in peaks if score[i] >= 0.9 * best_score]
    i_best = max(outer, key=lambda j: radii[j])

    # 选中的是"候选点"，最终半径取**支持射线峰位置的中位数**：
    # 候选网格步长约 0.05r0（r0=92 时 4.6 px），直接用网格值会带上半格偏差；
    # 而 96 条射线落在同一条边上的位置中位数是连续的，且能抵消平台偏外的那半格。
    r_est = (float(peak_pos[i_best]) if np.isfinite(peak_pos[i_best])
             else float(radii[i_best]))
    r_est = float(np.clip(r_est, r_min, r_max))
    return r_est, float(score[i_best])


# --------------------------------------------------------------------------
# 极线几何（parallel / angled 两种模式共用）
# --------------------------------------------------------------------------
#
# 为什么这些公式放在这里而不是 `stereo/angled_geometry.py`：
# `calib/` 在依赖方向上**低于** `stereo/`（见 AGENTS.md §5），
# 所以 `calib/params.py` 不能反向 import `stereo.angled_geometry`。
# angled 模式的极线判据（F 矩阵 + 点到极线距离）既是 stereo 的配对依据，
# 也是 calib 复检 90° 装置时唯一有意义的指标，因此共享公式必须下沉到本模块，
# `stereo/angled_geometry.py` 从这里导入并 re-export，两边不会各写一份。


def skew_symmetric(v: np.ndarray) -> np.ndarray:
    """向量 `v` 的反对称矩阵 `[v]_x`（满足 `[v]_x @ x == cross(v, x)`）。"""
    x, y, z = (float(v[0]), float(v[1]), float(v[2]))
    return np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float64,
    )


def fundamental_matrix_from_pose(
    K1: np.ndarray,
    K2: np.ndarray,
    R: np.ndarray,
    T: np.ndarray,
) -> np.ndarray:
    """由位姿构造基础矩阵：`F = K2^-T @ [T]_x @ R @ K1^-1`。

    约定 `X_right = R @ X_left + T`（OpenCV 的 `stereoCalibrate` 输出）。
    输入像素必须是**去畸变后、仍在各自 K 像素系**的坐标
    （`cv2.undistortPoints(..., P=K)`）；畸变是非线性的，无法塞进 3x3 的 F。
    不做任何有效性判断（rank-2、T 是否为零）—— 由调用方决定如何处置。
    """
    K1_arr = np.asarray(K1, dtype=np.float64).reshape(3, 3)
    K2_arr = np.asarray(K2, dtype=np.float64).reshape(3, 3)
    R_arr = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T_arr = np.asarray(T, dtype=np.float64).reshape(3)
    F = np.linalg.inv(K2_arr).T @ skew_symmetric(T_arr) @ R_arr @ np.linalg.inv(K1_arr)
    return np.asarray(F, dtype=np.float64)


def epipolar_line(F: np.ndarray, pixel_left: np.ndarray) -> np.ndarray:
    """左图点对应的右图极线 `(a, b, c)`，法向量已归一化（`a²+b²==1`）。

    退化（法向量长度为 0，例如极线在无穷远）时返回未归一化的系数，
    由 :func:`point_line_distance` 决定是否可用。
    """
    F_arr = np.asarray(F, dtype=np.float64)
    if F_arr.shape != (3, 3):
        raise ValueError(f"F must have shape (3, 3), got {F_arr.shape}")
    p = np.asarray(pixel_left, dtype=np.float64).reshape(-1)
    if p.size != 2:
        raise ValueError(f"pixel_left must contain 2 values, got shape {p.shape}")
    if not np.all(np.isfinite(p)):
        raise ValueError("pixel_left values must be finite")

    line = F_arr @ np.array([p[0], p[1], 1.0], dtype=np.float64)
    normal_length = float(np.hypot(line[0], line[1]))
    if np.isfinite(normal_length) and normal_length > 0.0:
        normalized = line / normal_length
        if np.all(np.isfinite(normalized)):
            line = normalized
    return np.asarray(line, dtype=np.float64).reshape(3)


def point_line_distance(line: np.ndarray, point: np.ndarray) -> float:
    """点到直线 `(a, b, c)` 的垂直距离（像素）：`|a x + b y + c| / hypot(a, b)`。

    直线退化（`a == b == 0`）时抛 `ValueError`，不返回 0 ——
    0 会被误读成"完美对齐"，而实际上这条极线根本没有定义。
    """
    line_arr = np.asarray(line, dtype=np.float64).reshape(-1)
    if line_arr.size != 3:
        raise ValueError(f"line must contain 3 values, got shape {line_arr.shape}")
    p = np.asarray(point, dtype=np.float64).reshape(-1)
    if p.size != 2:
        raise ValueError(f"point must contain 2 values, got shape {p.shape}")
    if not (np.all(np.isfinite(line_arr)) and np.all(np.isfinite(p))):
        raise ValueError("line and point values must be finite")

    a, b, c = (float(line_arr[0]), float(line_arr[1]), float(line_arr[2]))
    normal_length = float(np.hypot(a, b))
    if normal_length <= 0.0:
        raise ValueError("cannot measure distance to a degenerate line (a=b=0)")
    return float(abs(a * p[0] + b * p[1] + c) / normal_length)


# --------------------------------------------------------------------------
# 相机模型
# --------------------------------------------------------------------------
class CameraModel:
    """针孔相机模型。

    标定与否都能用：
      - 有 fx/fy/cx/cy：直接使用；
      - 没有：用水平视场角 hfov 与图像宽度估算 fx = (w/2) / tan(hfov/2)。
        这个估算对"单目测深"的绝对尺度有影响，但轨迹形状不受影响。
    """

    def __init__(
        self,
        width: int,
        height: int,
        fx: float = 0.0,
        fy: float = 0.0,
        cx: float = -1.0,
        cy: float = -1.0,
        hfov_deg: float = 60.0,
        ball_diameter_m: float = -1.0,
        distortion: Sequence[float] | None = None,
    ) -> None:
        # 球径**没有默认值**，必须由调用方显式给出。原因：它曾有三份默认值
        # （这里 0.04、`AppConfig` 0.04、GUI 40 mm），而单目测深 `Z=f·D/(2r)`
        # 对它 1:1 敏感 —— 三个数不一致时，同一条视频换个入口跑就换一个答案。
        # 现在唯一口径是**有效直径**（名义 25 mm 的球 → 21.6 mm，检测器半径
        # 系统性偏小 13.6%），依据见交接文档 §35.2。传 -1 等于没传，当场报错，
        # 而不是悄悄用一个谁都记不住的旧默认值。
        try:
            diameter = float(ball_diameter_m)
        except (TypeError, ValueError, OverflowError):
            diameter = float("nan")
        if ball_diameter_m is None or not math.isfinite(diameter) or diameter <= 0:
            raise ValueError(
                "CameraModel 必须显式给出 ball_diameter_m（有效直径：名义 25 mm 的球"
                " 约 21.6 mm，见交接文档 §35.2）—— 这个参数没有安全的默认值")
        try:
            width_i, height_i = int(width), int(height)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("CameraModel：width / height 必须是正整数") from exc
        if width_i <= 0 or height_i <= 0:
            raise ValueError("CameraModel：width / height 必须是正整数")
        self.width = width_i
        self.height = height_i
        self.ball_diameter_m = diameter
        try:
            fx_f = float(fx) if fx is not None else 0.0
        except (TypeError, ValueError, OverflowError):
            fx_f = 0.0
        if not math.isfinite(fx_f) or fx_f <= 0.0:
            try:
                hfov = float(hfov_deg)
            except (TypeError, ValueError, OverflowError):
                hfov = float("nan")
            if not math.isfinite(hfov) or hfov <= 0.0 or hfov >= 180.0:
                raise ValueError("CameraModel：fx 无效且 hfov_deg 不在 (0, 180) 内")
            fx_v = (self.width / 2.0) / math.tan(math.radians(hfov) / 2.0)
            calibrated = False
        else:
            fx_v = fx_f
            calibrated = True
        if not math.isfinite(fx_v) or fx_v <= 0.0:
            raise ValueError("CameraModel：无法得到正的有限 fx")
        self.fx = float(fx_v)
        try:
            fy_f = float(fy) if fy is not None else 0.0
        except (TypeError, ValueError, OverflowError):
            fy_f = 0.0
        self.fy = fy_f if (math.isfinite(fy_f) and fy_f > 0.0) else self.fx
        try:
            cx_f = float(cx) if cx is not None else -1.0
        except (TypeError, ValueError, OverflowError):
            cx_f = -1.0
        try:
            cy_f = float(cy) if cy is not None else -1.0
        except (TypeError, ValueError, OverflowError):
            cy_f = -1.0
        self.cx = cx_f if (math.isfinite(cx_f) and cx_f >= 0.0) else self.width / 2.0
        self.cy = cy_f if (math.isfinite(cy_f) and cy_f >= 0.0) else self.height / 2.0
        # 畸变系数 (k1, k2, p1, p2, k3)，缺省为空 = 没有畸变模型。
        # **无畸变时下面所有去畸变路径都直接短路**，所以不标定的用户零开销。
        try:
            d = np.asarray([] if distortion is None else distortion, np.float64).ravel()
        except (TypeError, ValueError, OverflowError):
            d = np.asarray([], np.float64)
        if d.size and not np.all(np.isfinite(d)):
            # 半坏（含 NaN/Inf）的畸变系数整组丢弃，避免把 NaN 带进去畸变
            d = np.asarray([], np.float64)
        self.distortion: tuple[float, ...] = (
            tuple(float(x) for x in d[:5]) + (0.0,) * max(0, 5 - d[:5].size)
            if d.size else ())
        self.calibrated = bool(calibrated and math.isfinite(self.fx) and self.fx > 0.0)

    # -- 畸变 -----------------------------------------------------------------
    @property
    def has_distortion(self) -> bool:
        """有没有可用的畸变模型。全 0 等同于"没有"。"""
        return bool(self.distortion) and any(abs(x) > 1e-12 for x in self.distortion)

    @property
    def _K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]], dtype=np.float64)

    @property
    def _D(self) -> np.ndarray:
        return np.asarray(self.distortion or (0.0,) * 5, np.float64)

    def undistort_points(self, uv) -> np.ndarray:
        """畸变像素坐标 -> 无畸变像素坐标。**没有畸变模型时原样返回**。

        为什么必须做在这里而不是"每帧 undistort 整张图"：整帧去畸变在 1080p
        下每帧要 5–10 ms，而检测是在降分辨率上跑的（``--detect-width``），
        在错误的尺度上去畸变还会把两件事搅在一起。点级校正只在你真正要
        三维坐标的那几步付代价，且与检测分辨率无关。
        """
        try:
            pts = np.asarray(uv, np.float64).reshape(-1, 2)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("undistort_points 需要 Nx2 点集") from exc
        if not np.all(np.isfinite(pts)):
            raise ValueError("undistort_points 输入包含 NaN 或 Inf")
        if not self.has_distortion:
            return pts
        out = cv2.undistortPoints(pts.reshape(-1, 1, 2), self._K, self._D,
                                  P=self._K)
        out = out.reshape(-1, 2)
        if not np.all(np.isfinite(out)):
            raise ValueError("undistort_points 结果非有限")
        return out

    def distort_points(self, uv) -> np.ndarray:
        """无畸变像素坐标 -> 畸变像素坐标（画图用；没有畸变时原样返回）。"""
        try:
            pts = np.asarray(uv, np.float64).reshape(-1, 2)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("distort_points 需要 Nx2 点集") from exc
        if not np.all(np.isfinite(pts)):
            raise ValueError("distort_points 输入包含 NaN 或 Inf")
        if not self.has_distortion:
            return pts
        x = (pts[:, 0] - self.cx) / self.fx
        y = (pts[:, 1] - self.cy) / self.fy
        obj = np.stack([x, y, np.ones_like(x)], axis=1).reshape(-1, 1, 3)
        out, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), self._K, self._D)
        out = out.reshape(-1, 2)
        if not np.all(np.isfinite(out)):
            raise ValueError("distort_points 结果非有限")
        return out

    def undistort_radius(self, u: float, v: float, r_px: float) -> float:
        """畸变图上的像素半径 -> 无畸变半径（8 个方向取中位）。

        为什么取中位而不是直接量水平半径：球在画面边缘时畸变会把它压成椭圆，
        长轴与短轴差几个百分点，取任一方向都会引入方向性偏差。
        非有限输入/结果一律退回有限值（0.0 或原半径），不传播 NaN。
        """
        try:
            u_f, v_f, r_f = float(u), float(v), float(r_px)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        if not math.isfinite(r_f):
            return 0.0
        if (not self.has_distortion or r_f <= 0.0
                or not (math.isfinite(u_f) and math.isfinite(v_f))):
            return r_f
        ang = np.arange(8) * (math.pi / 4.0)
        ring = np.stack([u_f + r_f * np.cos(ang),
                         v_f + r_f * np.sin(ang)], axis=1)
        centre = self.undistort_points(np.array([[u_f, v_f]]))[0]
        pts = self.undistort_points(ring)
        val = float(np.median(np.linalg.norm(pts - centre, axis=1)))
        return val if math.isfinite(val) else r_f

    # -- 单目测深：球在图像里的像素半径与距离成反比 ------------------------
    def depth_from_radius(self, radius_px: float,
                          u: float | None = None,
                          v: float | None = None) -> float:
        """由像素半径反推球心到相机的距离（米）。半径 -> 0 时返回 inf。

        给了 ``u, v`` 且有畸变模型时，先把半径校正到无畸变尺度再算 ——
        否则同一个球在画面边缘会比在中心"看起来更大"，深度随之偏近。
        """
        try:
            r_px = float(radius_px)
        except (TypeError, ValueError, OverflowError):
            return float("inf")
        if not math.isfinite(r_px) or r_px <= 1e-6:
            return float("inf")
        r = r_px
        if u is not None and v is not None:
            try:
                u_f, v_f = float(u), float(v)
            except (TypeError, ValueError, OverflowError):
                u_f = v_f = float("nan")
            if math.isfinite(u_f) and math.isfinite(v_f):
                r = self.undistort_radius(u_f, v_f, r_px)
            # u/v 非有限时跳过去畸变校正，仍用原像素半径（不把 NaN 带进深度）
        if not math.isfinite(r) or r <= 1e-6:
            return float("inf")
        f = 0.5 * (self.fx + self.fy)
        depth = f * (self.ball_diameter_m / 2.0) / r
        return float(depth) if math.isfinite(depth) else float("inf")

    def backproject(self, u: float, v: float, z: float) -> np.ndarray:
        """像素 + 深度 -> 相机坐标系下的三维点 (X, Y, Z)，单位米，Z 向前。

        有畸变模型时**先把像素校正到无畸变坐标**——反投影公式只对无畸变的
        针孔成像成立，直接拿畸变坐标代入会在画面边缘偏出好几厘米。
        """
        try:
            u_f, v_f, z_f = float(u), float(v), float(z)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("backproject 输入必须是有限数值") from exc
        if not all(math.isfinite(val) for val in (u_f, v_f, z_f)):
            raise ValueError("backproject 输入必须是有限数值")
        if self.has_distortion:
            u_f, v_f = (float(val) for val in
                        self.undistort_points(np.array([[u_f, v_f]]))[0])
        x = (u_f - self.cx) * z_f / self.fx
        y = (v_f - self.cy) * z_f / self.fy
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("backproject 结果非有限")
        return np.array([x, y, z_f], dtype=np.float64)

    def project(self, point3d: np.ndarray) -> tuple[float, float]:
        """三维点 -> 像素坐标（有畸变模型时把结果投回畸变图，画图才对得上）。"""
        try:
            arr = np.asarray(point3d, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("project 需要三维点 (x, y, z)") from exc
        if arr.size < 3:
            raise ValueError("project 需要三维点 (x, y, z)")
        x, y, z = float(arr[0]), float(arr[1]), float(arr[2])
        if not all(math.isfinite(val) for val in (x, y, z)):
            raise ValueError("project 输入包含 NaN 或 Inf")
        if abs(z) < 1e-9:
            z = 1e-9
        u = self.cx + self.fx * x / z
        v = self.cy + self.fy * y / z
        if not (math.isfinite(u) and math.isfinite(v)):
            raise ValueError("project 结果非有限")
        if self.has_distortion:
            u, v = (float(a) for a in self.distort_points(np.array([[u, v]]))[0])
        if not (math.isfinite(u) and math.isfinite(v)):
            raise ValueError("project 结果非有限")
        return float(u), float(v)


def estimate_focal_from_known_ball(
    measured_radius_px: float, distance_m: float, ball_diameter_m: float
) -> float:
    """已知球的实际直径和它到相机的距离，用一次测量反算焦距。

    这是最省事的"半标定"：把球放在量好的距离上，量出像素半径即可。
    返回像素焦距 f。
    """
    if not _finite_values(measured_radius_px, distance_m, ball_diameter_m):
        raise ValueError("像素半径 / 距离 / 球径必须是有限数值")
    r_px = float(measured_radius_px)
    d_m = float(distance_m)
    diameter = float(ball_diameter_m)
    if r_px <= 1e-6:
        raise ValueError("像素半径必须大于 0")
    if d_m <= 0.0:
        raise ValueError("距离必须大于 0")
    if diameter <= 0.0:
        raise ValueError("球直径必须大于 0")
    val = r_px * d_m / (diameter / 2.0)
    if not math.isfinite(val):
        raise ValueError("估算焦距结果非有限")
    return float(val)
