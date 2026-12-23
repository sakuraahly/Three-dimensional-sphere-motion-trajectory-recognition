"""多光照环境自适应：光照画像估计 + 白平衡 / HSV 区间调整。

背景
----
固定 HSV 阈值在正常光照下很快也很准，但一旦场景变暗、过曝、强色偏或
严重背光不均，预设区间就会整体失配（球像素被排除，或背景大量灌进掩膜）。
本模块提供一条**极轻量**的旁路：

1. :class:`LightingAnalyzer` 每帧只对 ``frame[::8, ::8]`` 的 1/8 采样做
   统计（不复制整帧、**不调用** ``cv2.cvtColor(BGR2GRAY)``，避免撞上既有的
   「每帧只转一次灰度」判据），得到 :class:`LightingProfile`；
2. :func:`apply_wb_gain_bgr` 在检测到色偏（``color_cast``）时做一次
   256 项 LUT 灰世界白平衡（增益全在 1.0 附近时原样返回，不分配内存）；
3. :func:`adapt_hsv_ranges` 按光照类型微调 HSV 阈值。**``normal`` 时原样
   返回**（快路径零改动，保证既有行为与速度零回归）。

设计取舍
--------
- 连续统计量（亮度分位 / 标准差 / 暗部比例 / 过曝比例 / 空间不均度 /
  白平衡增益）用 EMA（α=0.25）平滑，防止单帧噪声导致区间抖动；
- ``delta_luma`` 刻意**不平滑**：它表示本帧相对上一帧原始均值的瞬时跳变，
  用于闪烁 / 自动曝光跳变检测；
- 标定闪光瞬态保护：偏离 EMA 基线 >=25 luma 的 1~2 帧只标 ``flash_spike``
  并保持基线（不污染 EMA / 分位 / 白平衡），连续 >=3 帧才认定真实光照切换；
- 所有入口对 None / 空帧 / 错误形状 / 非有限值做防御，坏输入返回中性
  ``normal`` 画像，绝不抛异常到主循环。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from . import _native_core

__all__ = [
    "LightingProfile",
    "LightingAnalyzer",
    "apply_wb_gain_bgr",
    "adapt_hsv_ranges",
]

#: 1/8 边长的空间采样步长（1080p -> 135x240，约 3.2 万像素）。
_SAMPLE_STRIDE = 8
#: 固定点 Rec.601 亮度权重（总和 256，右移 8 位），避免浮点转换开销。
_LUMA_R_W = 77
_LUMA_G_W = 150
_LUMA_B_W = 29
#: 直方图桶边界：暗部与过曝统计口径。
_DARK_LEVEL = 40
_CLIP_LEVEL = 242
#: 亮暗判定门限（见 :func:`_classify_regime`）。
_LOW_LUMA = 68.0
_LOW_DARK_RATIO = 0.35
_HIGH_P90 = 212.0
_HIGH_CLIP_RATIO = 0.10
_HIGH_MEAN = 215.0
_CAST_RATIO = 1.13
_HIGH_STD = 70.0
_HIGH_UNEVEN = 100.0
#: 白平衡增益允许范围（受限灰世界，防把纯色球本身当色偏修掉）。
_WB_GAIN_MIN = 0.75
_WB_GAIN_MAX = 1.35
#: EMA 平滑系数（帧 0 精确取值，之后 new = 0.75*old + 0.25*raw）。
_EMA_ALPHA = 0.25
#: 瞬态闪光尖峰门限：原始均值相对 EMA 基线偏离 >= 25 且不足 3 帧时，
#: 视为标定闪光/频闪瞬态，不更新 EMA 基线。
_SPIKE_DELTA = 25.0
#: 连续偏离达到该帧数才认定为真实光照切换（吸附新基线）。
_SPIKE_HOLD_FRAMES = 3

_IDX = np.arange(256, dtype=np.float64)
_IDX2 = _IDX * _IDX


def _clamp(value: float, lo: float, hi: float) -> float:
    if not math.isfinite(value):
        return lo if value < 0 else hi
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


@dataclass
class LightingProfile:
    """一帧（经 EMA 平滑后）的光照画像。"""

    mean_luma: float = 128.0
    p10_luma: float = 128.0
    p50_luma: float = 128.0
    p90_luma: float = 128.0
    std_luma: float = 48.0
    dark_ratio: float = 0.0
    clip_ratio: float = 0.0
    unevenness: float = 0.0
    wb_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    delta_luma: float = 0.0
    contrast_scale: float = 1.0
    gain_scale: float = 1.0
    regime: str = "normal"
    #: 本帧是否为被暂态保护拦下的闪光尖峰（EMA 基线保持上一稳定状态）。
    flash_spike: bool = False
    #: 亮度噪声标准差估计（像素 luma 的 3x3 Laplacian MAD / 3.016394；经 EMA 平滑）。
    noise_sigma: float = 0.0

    @classmethod
    def neutral(cls) -> "LightingProfile":
        """中性画像：``normal`` + 单位增益，用于坏帧兜底。"""
        return cls(
            mean_luma=128.0,
            p10_luma=128.0,
            p50_luma=128.0,
            p90_luma=128.0,
            std_luma=48.0,
            dark_ratio=0.0,
            clip_ratio=0.0,
            unevenness=0.0,
            wb_gains=(1.0, 1.0, 1.0),
            delta_luma=0.0,
            contrast_scale=1.0,
            gain_scale=1.0,
            regime="normal",
            noise_sigma=0.0,
        )


def _classify_regime(
    mean_luma: float,
    p90_luma: float,
    dark_ratio: float,
    clip_ratio: float,
    std_luma: float,
    unevenness: float,
    cast_ratio: float,
) -> str:
    """按以下优先级归类光照：

    low_light（太暗）→ overexposed（太亮/大面积削顶）→ color_cast（白平衡
    通道失衡）→ high_contrast（高方差/强空间不均）→ normal。
    """
    if mean_luma < _LOW_LUMA or dark_ratio > _LOW_DARK_RATIO:
        return "low_light"
    if (p90_luma > _HIGH_P90 or clip_ratio > _HIGH_CLIP_RATIO
            or mean_luma > _HIGH_MEAN):
        return "overexposed"
    if cast_ratio > _CAST_RATIO:
        return "color_cast"
    if std_luma > _HIGH_STD or unevenness > _HIGH_UNEVEN:
        return "high_contrast"
    return "normal"


def _sample_view(frame) -> np.ndarray | None:
    """校验输入帧并返回 1/8 采样视图；非法 / NaN 输入返回 ``None``。"""
    if frame is None or not isinstance(frame, np.ndarray):
        return None
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        return None
    if frame.dtype == np.uint8:
        return frame[::_SAMPLE_STRIDE, ::_SAMPLE_STRIDE]
    kind = frame.dtype.kind
    if kind not in "iuf":
        return None
    if kind == "f" and not bool(np.isfinite(frame).all()):
        return None
    try:
        sub = frame[::_SAMPLE_STRIDE, ::_SAMPLE_STRIDE]
        if kind == "f" and not bool(np.isfinite(sub).all()):
            return None
        sub = np.clip(sub, 0, 255).astype(np.uint8)
    except (TypeError, ValueError, OverflowError):
        return None
    return sub


def _luma_uint8(sub: np.ndarray) -> np.ndarray:
    """对采样 BGR 视图计算近似 Rec.601 亮度（纯整数运算，无 cvtColor）。"""
    b = sub[..., 0].astype(np.uint16)
    g = sub[..., 1].astype(np.uint16)
    r = sub[..., 2].astype(np.uint16)
    return (((r * _LUMA_R_W + g * _LUMA_G_W + b * _LUMA_B_W) >> 8)
            .astype(np.uint8))


def _rust_lighting_stats(frame) -> np.ndarray | None:
    """v11 原生统计（直接读 15 个 f64，省掉 dict 包装的每帧开销）。

    返回 ``[mean, p10, p50, p90, std, dark, clip, uneven, b, g, r, noise, ...]``；
    DLL/符号不可用或参数非法返回 ``None``（调用方回落纯 Python 路径）。
    """
    try:
        lib = _native_core._ensure_loaded()
        if lib is None or not hasattr(lib, "sm_lighting_stats_bgr_u8"):
            return None
        view = _native_core._as_bgr_view(frame)
        if view is None:
            return None
        buf, w, h, stride = view
        out = np.empty(15, dtype=np.float64)
        rc = lib.sm_lighting_stats_bgr_u8(
            buf.ctypes.data_as(_native_core._C_U8_PTR),
            int(w), int(h), int(stride), _SAMPLE_STRIDE,
            out.ctypes.data_as(_native_core._C_F64_PTR),
        )
        if rc != 0:
            return None
        return out
    except Exception:                                            # noqa: BLE001
        return None


def _noise_sigma_from_luma(luma: np.ndarray) -> float:
    """DLL 缺失时的噪声估计回退：3x3 Laplacian 绝对值中位数 / 3.016394。"""
    try:
        lap = cv2.Laplacian(luma, cv2.CV_32F, ksize=3)
        med = float(np.median(np.abs(lap)))
        if not math.isfinite(med) or med <= 0.0:
            return 0.0
        return min(64.0, med / 3.016394)
    except (TypeError, ValueError, OverflowError, cv2.error):
        return 0.0


class LightingAnalyzer:
    """1/8 采样的轻量光照估计器（带 EMA 平滑与重置）。"""

    def __init__(self, alpha: float = _EMA_ALPHA) -> None:
        try:
            a = float(alpha)
        except (TypeError, ValueError):
            a = _EMA_ALPHA
        if not math.isfinite(a) or not (0.0 < a <= 1.0):
            a = _EMA_ALPHA
        self.alpha = a
        self.last_profile: LightingProfile | None = None
        self.reset()

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """清空 EMA 与上一帧原始均值（下一次 analyze 当作帧 0 精确取值）。"""
        self._initialized = False
        self._prev_raw_mean: float | None = None
        self._s_mean = 0.0
        self._s_p10 = 0.0
        self._s_p50 = 0.0
        self._s_p90 = 0.0
        self._s_std = 0.0
        self._s_dark = 0.0
        self._s_clip = 0.0
        self._s_uneven = 0.0
        self._s_wb: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self._s_noise = 0.0
        self._spike_count = 0
        self.last_profile = None

    # ------------------------------------------------------------------
    def analyze(self, frame, *, luma_sample: np.ndarray | None = None) -> LightingProfile:
        """估计一帧的光照画像；非法输入返回中性 ``normal`` 画像。

        ``luma_sample`` 可传入调用方**已经算好的** 1/8 采样灰度图（例如
        pipeline 的相机自运动分支本来就要转一张 ``frame[::8, ::8]``），
        从而省掉重复的采样亮度计算；形状不匹配 / 非 uint8 时自动忽略并
        回退到本模块自算（数值口径一致，允许 ±1 舍入差）。
        """
        sub = _sample_view(frame)
        if sub is None:
            profile = LightingProfile.neutral()
            return profile
        try:
            # v11：优先走 Rust 单遍并行统计（1080p ~0.03 ms，含 luma 噪声估计）。
            # 即使调用方给了 luma_sample 也走这里：1/8 采样上的 Laplacian 反映的是
            # 场景梯度而不是传感器噪声，拿不到真实的 noise_sigma。
            raw_stats = None
            if (isinstance(frame, np.ndarray) and frame.ndim == 3
                    and frame.shape[2] == 3 and frame.dtype == np.uint8
                    and frame.size > 0):
                raw_stats = _rust_lighting_stats(frame)
            if raw_stats is not None:
                raw_mean = float(raw_stats[0])
                raw_p10 = float(raw_stats[1])
                raw_p50 = float(raw_stats[2])
                raw_p90 = float(raw_stats[3])
                raw_std = float(raw_stats[4])
                raw_dark = float(raw_stats[5])
                raw_clip = float(raw_stats[6])
                raw_uneven = float(raw_stats[7])
                raw_wb = (
                    _clamp(float(raw_stats[8]), _WB_GAIN_MIN, _WB_GAIN_MAX),
                    _clamp(float(raw_stats[9]), _WB_GAIN_MIN, _WB_GAIN_MAX),
                    _clamp(float(raw_stats[10]), _WB_GAIN_MIN, _WB_GAIN_MAX),
                )
                raw_noise = max(0.0, float(raw_stats[11]))
            else:
                luma = None
                if (luma_sample is not None
                        and isinstance(luma_sample, np.ndarray)
                        and frame.dtype == np.uint8
                        and luma_sample.ndim == 2
                        and luma_sample.dtype == np.uint8
                        and luma_sample.shape == sub.shape[:2]
                        and luma_sample.size > 0):
                    luma = luma_sample
                    if not luma.flags["C_CONTIGUOUS"]:
                        luma = np.ascontiguousarray(luma)
                if luma is None:
                    luma = _luma_uint8(sub)
                total = int(luma.size)
                if total <= 0:
                    return LightingProfile.neutral()
                # cv2.calcHist 在 32k 采样像素上约 9 us（比 np.bincount 快 3 倍）。
                hist = cv2.calcHist([luma], [0], None, [256], [0, 256])
                hist = hist.ravel().astype(np.int64)
                cdf = np.cumsum(hist)
                raw_p10 = float(np.searchsorted(cdf, 0.10 * total))
                raw_p50 = float(np.searchsorted(cdf, 0.50 * total))
                raw_p90 = float(np.searchsorted(cdf, 0.90 * total))
                raw_mean = float(hist @ _IDX) / float(total)
                var = float(hist @ _IDX2) / float(total) - raw_mean * raw_mean
                raw_std = math.sqrt(var) if var > 0.0 else 0.0
                raw_dark = float(hist[:_DARK_LEVEL].sum()) / float(total)
                raw_clip = float(hist[_CLIP_LEVEL:].sum()) / float(total)
                # 3x3 粗网格均值极差：衡量背光 / 单侧照明的不均匀程度。
                grid = cv2.resize(luma, (3, 3), interpolation=cv2.INTER_AREA)
                raw_uneven = float(int(grid.max()) - int(grid.min()))
                # 通道均值用更粗的采样（1/16 边长）求和：统计量足够稳，且省时间。
                sub2 = sub[::4, ::4]
                n2 = int(sub2[..., 0].size)
                if n2 <= 0:
                    sub2 = sub
                    n2 = total
                mb = float(np.add.reduce(sub2[..., 0], axis=None,
                                          dtype=np.uint32)) / float(n2)
                mg = float(np.add.reduce(sub2[..., 1], axis=None,
                                          dtype=np.uint32)) / float(n2)
                mr = float(np.add.reduce(sub2[..., 2], axis=None,
                                          dtype=np.uint32)) / float(n2)
                avg = (mb + mg + mr) / 3.0
                if avg <= 1e-6:
                    raw_wb = (1.0, 1.0, 1.0)
                else:
                    raw_wb = (
                        _clamp(avg / max(mb, 1.0), _WB_GAIN_MIN, _WB_GAIN_MAX),
                        _clamp(avg / max(mg, 1.0), _WB_GAIN_MIN, _WB_GAIN_MAX),
                        _clamp(avg / max(mr, 1.0), _WB_GAIN_MIN, _WB_GAIN_MAX),
                    )
                raw_noise = _noise_sigma_from_luma(luma)
            if not (math.isfinite(raw_mean) and math.isfinite(raw_noise)):
                return LightingProfile.neutral()
            raw_noise = max(0.0, raw_noise)
            p10, p50, p90 = raw_p10, raw_p50, raw_p90
        except (TypeError, ValueError, OverflowError, cv2.error):
            return LightingProfile.neutral()

        flash_spike = False
        if not self._initialized:
            s_mean, s_p10, s_p50, s_p90 = raw_mean, p10, p50, p90
            s_std, s_dark, s_clip = raw_std, raw_dark, raw_clip
            s_uneven = raw_uneven
            s_wb = raw_wb
            s_noise = raw_noise
            delta = 0.0
            self._spike_count = 0
            self._initialized = True
        else:
            prev = self._prev_raw_mean
            delta = (raw_mean - prev) if prev is not None else 0.0
            if abs(raw_mean - self._s_mean) >= _SPIKE_DELTA:
                # 瞬态标定闪光（1~2 帧）保护：偏离基线但仍不更新 EMA / 分位 /
                # 白平衡 / 噪声，返回保持基线的画像并标 flash_spike=True，只透传瞬时
                # delta。连续 >=3 帧偏离才认定为真实光照切换（开灯/关灯/持续自动
                # 曝光），此时 alpha=1.0 直接吸附新基线，避免 EMA 滞后。
                self._spike_count += 1
                if self._spike_count < _SPIKE_HOLD_FRAMES:
                    flash_spike = True
                    s_mean, s_p10, s_p50, s_p90 = (
                        self._s_mean, self._s_p10, self._s_p50, self._s_p90)
                    s_std, s_dark, s_clip = (
                        self._s_std, self._s_dark, self._s_clip)
                    s_uneven = self._s_uneven
                    s_wb = self._s_wb
                    s_noise = self._s_noise
                else:
                    self._spike_count = 0
                    s_mean, s_p10, s_p50, s_p90 = raw_mean, p10, p50, p90
                    s_std, s_dark, s_clip = raw_std, raw_dark, raw_clip
                    s_uneven = raw_uneven
                    s_wb = raw_wb
                    s_noise = raw_noise
            else:
                self._spike_count = 0
                a = self.alpha
                s_mean = self._s_mean + a * (raw_mean - self._s_mean)
                s_p10 = self._s_p10 + a * (p10 - self._s_p10)
                s_p50 = self._s_p50 + a * (p50 - self._s_p50)
                s_p90 = self._s_p90 + a * (p90 - self._s_p90)
                s_std = self._s_std + a * (raw_std - self._s_std)
                s_dark = self._s_dark + a * (raw_dark - self._s_dark)
                s_clip = self._s_clip + a * (raw_clip - self._s_clip)
                s_uneven = self._s_uneven + a * (raw_uneven - self._s_uneven)
                s_wb = (
                    self._s_wb[0] + a * (raw_wb[0] - self._s_wb[0]),
                    self._s_wb[1] + a * (raw_wb[1] - self._s_wb[1]),
                    self._s_wb[2] + a * (raw_wb[2] - self._s_wb[2]),
                )
                s_noise = self._s_noise + a * (raw_noise - self._s_noise)

        self._prev_raw_mean = raw_mean
        self._s_mean = s_mean
        self._s_p10 = s_p10
        self._s_p50 = s_p50
        self._s_p90 = s_p90
        self._s_std = s_std
        self._s_dark = s_dark
        self._s_clip = s_clip
        self._s_uneven = s_uneven
        self._s_wb = s_wb
        self._s_noise = s_noise

        wb = (
            _clamp(s_wb[0], _WB_GAIN_MIN, _WB_GAIN_MAX),
            _clamp(s_wb[1], _WB_GAIN_MIN, _WB_GAIN_MAX),
            _clamp(s_wb[2], _WB_GAIN_MIN, _WB_GAIN_MAX),
        )
        cast_ratio = max(wb) / max(min(wb), 1e-6)
        contrast_scale = _clamp(s_std / 48.0, 0.35, 2.0)
        gain_scale = _clamp(128.0 / max(s_mean, 16.0), 0.55, 2.8)
        regime = _classify_regime(
            s_mean, s_p90, s_dark, s_clip, s_std, s_uneven, cast_ratio)
        profile = LightingProfile(
            mean_luma=float(s_mean),
            p10_luma=float(s_p10),
            p50_luma=float(s_p50),
            p90_luma=float(s_p90),
            std_luma=float(s_std),
            dark_ratio=float(s_dark),
            clip_ratio=float(s_clip),
            unevenness=float(s_uneven),
            wb_gains=wb,
            delta_luma=float(delta),
            contrast_scale=float(contrast_scale),
            gain_scale=float(gain_scale),
            regime=regime,
            flash_spike=bool(flash_spike),
            noise_sigma=float(max(0.0, s_noise)),
        )
        self.last_profile = profile
        return profile


# ---------------------------------------------------------------------------
# 白平衡
# ---------------------------------------------------------------------------
@lru_cache(maxsize=32)
def _wb_lut(gb: float, gg: float, gr: float) -> np.ndarray:
    """生成 (1, 256, 3) BGR LUT（按 4 位小数量化，便于缓存命中）。"""
    vals = np.arange(256, dtype=np.float32)
    lut = np.empty((1, 256, 3), dtype=np.uint8)
    for idx, gain in enumerate((gb, gg, gr)):
        lut[0, :, idx] = np.clip(np.rint(vals * gain), 0, 255).astype(np.uint8)
    return lut


def apply_wb_gain_bgr(
    img: np.ndarray, wb_gains: tuple[float, float, float]
) -> np.ndarray:
    """对 BGR 图像逐通道应用灰世界白平衡增益（cv2.LUT 单次调用）。

    所有增益都在 ``1.0 ± 0.02`` 内时**原样返回** ``img``（同一对象、零分配）。
    非法输入 / 非法增益也安全返回原图。
    """
    if (not isinstance(img, np.ndarray) or img.ndim != 3
            or img.shape[2] != 3 or img.dtype != np.uint8 or img.size == 0):
        return img
    try:
        gains = [float(g) for g in wb_gains]
    except (TypeError, ValueError):
        return img
    if len(gains) < 3:
        return img
    gb, gg, gr = gains[0], gains[1], gains[2]
    if not all(math.isfinite(g) for g in (gb, gg, gr)):
        return img
    if min(gb, gg, gr) <= 0.0:
        return img
    if abs(gb - 1.0) <= 0.02 and abs(gg - 1.0) <= 0.02 and abs(gr - 1.0) <= 0.02:
        return img
    lut = _wb_lut(round(gb, 4), round(gg, 4), round(gr, 4))
    return cv2.LUT(img, lut)


# ---------------------------------------------------------------------------
# HSV 区间自适应
# ---------------------------------------------------------------------------
def _is_white_pair(lo: list[int], hi: list[int], preset: str | None) -> bool:
    if preset == "white_ball":
        return True
    if preset is None and lo[1] <= 5 and hi[1] <= 110:
        return True
    return False


def _safe_attr(obj, name: str, default: float) -> float:
    try:
        val = float(getattr(obj, name, default))
    except (TypeError, ValueError, OverflowError):
        return default
    return val if math.isfinite(val) else default


def adapt_hsv_ranges(
    ranges: list[tuple[np.ndarray, np.ndarray]],
    lighting: LightingProfile,
    preset: str | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """按当前光照画像调整 HSV 区间列表 ``[(lower, upper), ...]``。

    - ``normal``：原样返回（同一列表对象，快路径零改动）；
    - ``low_light``：按 ``gain_scale`` 成比例降低 V 下界（彩色预设同时略降
      S 下界），让变暗的球像素保留在前景；
    - ``overexposed``：白球抬高 V 下界贴近 ``p90`` 且不抬高 S 上界，避免被
      洗白的亮背景灌进掩膜；彩色球略降 S 下界并抬 V 上界到 255，保住高光
      去饱和区域；
    - ``high_contrast``：按空间不均 / 方差略降 V 下界，保住背光阴影侧；
    - ``color_cast``：白球略放宽 S 上界（上限 125），配合白平衡后的干净掩膜。

    空列表 / 非法区间安全返回原输入；输出始终是合法 uint8
    （H∈[0,179]、S/V∈[0,255]）。
    """
    if not ranges:
        return ranges if isinstance(ranges, list) else []
    if lighting is None:
        return ranges
    regime = str(getattr(lighting, "regime", "normal") or "normal")
    if regime == "normal":
        return ranges
    if regime not in ("low_light", "overexposed", "high_contrast", "color_cast"):
        return ranges

    parsed: list[tuple[list[int], list[int]]] = []
    try:
        for pair in ranges:
            lo_arr, hi_arr = pair
            lo_flat = np.asarray(lo_arr).reshape(-1)
            hi_flat = np.asarray(hi_arr).reshape(-1)
            if lo_flat.size < 3 or hi_flat.size < 3:
                return ranges
            parsed.append((
                [int(lo_flat[0]), int(lo_flat[1]), int(lo_flat[2])],
                [int(hi_flat[0]), int(hi_flat[1]), int(hi_flat[2])],
            ))
    except (TypeError, ValueError, IndexError):
        return ranges

    out: list[tuple[np.ndarray, np.ndarray]] = []
    for lo_raw, hi_raw in parsed:
        lo_h = int(_clamp(lo_raw[0], 0, 179))
        lo_s = int(_clamp(lo_raw[1], 0, 255))
        lo_v = int(_clamp(lo_raw[2], 0, 255))
        hi_h = int(_clamp(hi_raw[0], 0, 179))
        hi_s = int(_clamp(hi_raw[1], 0, 255))
        hi_v = int(_clamp(hi_raw[2], 0, 255))
        white = _is_white_pair([lo_h, lo_s, lo_v], [hi_h, hi_s, hi_v], preset)

        if regime == "low_light":
            gs = _safe_attr(lighting, "gain_scale", 1.0)
            if gs <= 1.0:
                # 兜底：只填了 mean_luma/regime 的手工画像也能按亮度降 V_min。
                mean = _safe_attr(lighting, "mean_luma", 128.0)
                if mean < 110.0:
                    gs = _clamp(128.0 / max(mean, 16.0), 1.0, 2.8)
                else:
                    gs = 1.0
            scale = _clamp(1.0 / max(gs, 1.0), 0.35, 1.0)
            noise = _safe_attr(lighting, "noise_sigma", 0.0)
            if white and noise >= 2.5:
                # 低光噪声下白球被压暗且被颜色噪声染色：V 下限再降一档（仍由
                # 下方噪声地板托底），S 上界适度放宽，避免只剩球顶月牙（圆心偏
                # ~10 px、fill 门过不了）。
                scale = max(0.18, scale * 0.65)
                hi_s = int(min(135, max(hi_s, int(round(
                    hi_s + 8.0 * min(noise, 4.0))))))
            lo_v = int(round(lo_v * scale))
            if not white and lo_s > 0:
                # 低光噪声下彩球像素的 S 被压/抖动：强噪声时多放宽一档，
                # 保住球面暗侧（否则只剩月牙、圆度/填充率过不了）。
                s_scale = 0.68 if noise >= 2.5 else 0.85
                lo_s = int(round(lo_s * s_scale))
            if noise >= 2.5 and not white and len(parsed) == 1:
                # 单段彩球（橙/绿/蓝/黄）：噪声让边缘像素色相外溢，按噪声量向
                # 两侧适度外扩 H（红球双段已跨 0°，白球 H 满环，均不动）。
                h_margin = int(round(2.0 * min(noise, 5.0)))
                lo_h = max(0, lo_h - h_margin)
                hi_h = min(179, hi_h + h_margin)
            if noise >= 3.0:
                # 有传感器噪声的暗场：不能把 V 下界降到纯噪声带里（背景实测
                # ~bg*0.30 + N(0,6)）；用噪声标准差托底，再由形态学清掉碎点。
                lo_v = max(lo_v, int(math.ceil(max(14.0, 2.2 * noise))))
            lo_v = int(_clamp(lo_v, 0, 255))
            lo_s = int(_clamp(lo_s, 0, 255))
        elif regime == "overexposed":
            hi_v = 255
            if white:
                p90 = _safe_attr(lighting, "p90_luma", 0.0)
                target = (p90 + 14.0) if p90 > 0.0 else (lo_v + 15.0)
                rise = _clamp(target - lo_v, 10.0, 75.0)
                lo_v = int(min(252, max(lo_v, int(round(lo_v + rise)))))
                # 保持低 S 上界，别把洗白后的背景也放宽进来。
                hi_s = min(hi_s, 125)
            else:
                if lo_s > 0:
                    lo_s = int(round(lo_s * 0.85))
                lo_s = int(_clamp(lo_s, 0, 255))
        elif regime == "high_contrast":
            uneven = _safe_attr(lighting, "unevenness", 0.0)
            std = _safe_attr(lighting, "std_luma", 0.0)
            cs = _safe_attr(lighting, "contrast_scale", 1.0)
            strength = (max(0.0, (uneven - 70.0) / 120.0)
                        + max(0.0, (std - 45.0) / 80.0)
                        + max(0.0, cs - 1.0))
            strength = min(1.0, strength)
            drop = int(round(10.0 + 22.0 * strength))
            lo_v = int(max(0, lo_v - drop))
        elif regime == "color_cast":
            if white:
                gains = getattr(lighting, "wb_gains", (1.0, 1.0, 1.0))
                try:
                    gvals = [float(g) for g in gains]
                except (TypeError, ValueError):
                    gvals = [1.0, 1.0, 1.0]
                if len(gvals) < 3 or not all(
                        math.isfinite(g) and g > 0.0 for g in gvals[:3]):
                    ratio = 1.0
                else:
                    ratio = max(gvals[:3]) / min(gvals[:3])
                boost = int(round(max(12.0, min(45.0, (ratio - 1.0) * 70.0))))
                hi_s = int(min(125, max(hi_s, hi_s + boost)))
            # 彩色球由白平衡归一化后的像素配合原区间处理。

        lo_h = max(0, min(lo_h, hi_h))
        lo_s = max(0, min(lo_s, hi_s))
        lo_v = max(0, min(lo_v, hi_v))
        out.append((
            np.array([lo_h, lo_s, lo_v], dtype=np.uint8),
            np.array([hi_h, hi_s, hi_v], dtype=np.uint8),
        ))
    return out
