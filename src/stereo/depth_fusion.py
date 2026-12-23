"""深度来源与融合：双目视差 / 单目球径 / 逆方差加权。

这不是"再算一遍深度"，而是把两个**独立**的深度观测按不确定度合成：

    Z_stereo = fx * B / d          （双目，长距离更可信）
    Z_mono   = fx * D / (2 r)      （球径先验，近处/小基线时可能更稳）
    Z_fused  = (Z_s/σ_s² + Z_m/σ_m²) / (1/σ_s² + 1/σ_m²)

双目和单目都来自同一台相机的 fx；两者不是完全独立（球径先验会错），
所以 `sigma` 必须由调用方给出，不能假装融合一定更好。
"""

from __future__ import annotations

import math


def _finite_positive(value) -> float | None:
    """转成有限正数；NaN/Inf/<=0/非数字/溢出统一返回 None（无效观测）。"""
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(v) or v <= 0.0:
        return None
    return v


def stereo_depth(disparity_px: float, fx_px: float, baseline_m: float) -> float:
    """视差 -> 深度（米）。视差用绝对值；0/非有限视差或非法内参返回 inf。"""
    try:
        d = abs(float(disparity_px))
    except (TypeError, ValueError, OverflowError):
        return math.inf
    fx = _finite_positive(fx_px)
    base = _finite_positive(baseline_m)
    if not math.isfinite(d) or d < 1e-9 or fx is None or base is None:
        return math.inf
    z = fx * base / d
    return float(z) if math.isfinite(z) else math.inf


def mono_depth(radius_px: float, fx_px: float, diameter_m: float) -> float:
    """球半径 -> 深度（米）：Z = fx * D / (2 r)。半径<=0/非有限输入返回 inf。"""
    r = _finite_positive(radius_px)
    fx = _finite_positive(fx_px)
    dia = _finite_positive(diameter_m)
    if r is None or fx is None or dia is None:
        return math.inf
    z = fx * dia / (2.0 * r)
    return float(z) if math.isfinite(z) else math.inf


def fuse_depth(
    z_stereo: float,
    sigma_stereo_m: float,
    z_mono: float,
    sigma_mono_m: float,
) -> tuple[float, float]:
    """逆方差加权融合，返回 (Z, σ)。

    任何一路无效（inf/nan/深度<=0/σ<=0/非数字）就退化为另一路；两路都无效
    返回 (inf, inf)。权重用较小方差归一化后再算，σ 极大/极小时不会上溢或
    下溢成 0 权重（旧写法可能 ZeroDivisionError 或 0/0 得 nan）。
    """
    p_s = (_finite_positive(z_stereo), _finite_positive(sigma_stereo_m))
    p_m = (_finite_positive(z_mono), _finite_positive(sigma_mono_m))
    s_ok = p_s[0] is not None and p_s[1] is not None
    m_ok = p_m[0] is not None and p_m[1] is not None
    if s_ok and m_ok:
        zs, ss = p_s
        zm, sm = p_m
        # ratio = 较小权重/较大权重 <= 1：先归一化，避免 ss**2 / sm**2 溢出或下溢。
        if ss <= sm:
            ratio = (ss / sm) ** 2
            w_small = 1.0 / (1.0 + ratio)
            z = zs * w_small + zm * (1.0 - w_small)
            sigma = ss / math.sqrt(1.0 + ratio)
        else:
            ratio = (sm / ss) ** 2
            w_small = 1.0 / (1.0 + ratio)
            z = zm * w_small + zs * (1.0 - w_small)
            sigma = sm / math.sqrt(1.0 + ratio)
        if not math.isfinite(z) or not math.isfinite(sigma):
            return math.inf, math.inf
        return float(z), float(sigma)
    if s_ok:
        return float(p_s[0]), float(p_s[1])
    if m_ok:
        return float(p_m[0]), float(p_m[1])
    return math.inf, math.inf
