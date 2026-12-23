"""霍夫圆检测器（梯度法，作为几何线索的补充）。"""

from __future__ import annotations

import math
import threading
from types import SimpleNamespace

import cv2
import numpy as np
from .base import BaseDetector
from .. import _native_core
from ..config import DetectorConfig
from ..geometry import (
    circle_edge_support,
    circle_radial_gradient_stats,
    refine_circle_subpixel_checked,
)
from ..types import Detection

#: 中值滤波从哪个 ksize 起交给 Rust。实测 1920x1080（2026-12-14）：
#: `cv2.medianBlur(k=7)` 49.8 ms / Rust `sm_median_blur_u8` 7.1 ms（7.0x，逐位相同）；
#: 而 `k<=5` OpenCV 走排序网络（k=3 0.57 ms、k=5 1.9 ms），比任何直方图法都快，
#: 所以**只在 k>=7 时才走 DLL**。这一项占 hough 整帧耗时的六成。
_NATIVE_MEDIAN_MIN_KSIZE = 7


def median_blur(gray: np.ndarray, ksize: int) -> np.ndarray:
    """中值滤波：`k>=7` 走 Rust，其余/失败回退 OpenCV（两者逐位相同）。"""
    if ksize >= _NATIVE_MEDIAN_MIN_KSIZE and _native_core.available():
        native = _native_core.median_blur(gray, ksize)
        if native is not None:
            return native
    return cv2.medianBlur(gray, ksize)


# ---- 光照自适应（Wave 14 / Wave 15）：降噪增强 + 阈值平滑缩放 ----------
#: Hough 候选硬上限（在径向梯度 / 亚像素验证之前截断）。大场景纹理帧原生核
#: 可能吐出 64 个粗圆，逐个复验+细化在极端杂波下会拖到 >15 ms；48 已足够覆盖
#: 真实球 + 少量干扰，同时把最坏延迟钉死。
_MAX_CANDIDATES = 48
_CLAHE_TLS = threading.local()


def _clahe_apply(gray: np.ndarray, clip_limit: float) -> np.ndarray:
    """线程安全的 CLAHE（DLL 缺失时的回退）：每线程缓存实例，ROI 4x4、整帧 8x8。"""
    try:
        h, w = int(gray.shape[0]), int(gray.shape[1])
        tiles = 4 if min(h, w) < 480 else 8
        cache = getattr(_CLAHE_TLS, "cache", None)
        if cache is None:
            cache = {}
            _CLAHE_TLS.cache = cache
        key = (round(float(clip_limit), 2), int(tiles))
        clahe = cache.get(key)
        if clahe is None:
            clahe = cv2.createCLAHE(clipLimit=float(clip_limit),
                                     tileGridSize=(tiles, tiles))
            cache[key] = clahe
        return clahe.apply(gray)
    except Exception:                                            # noqa: BLE001
        return gray


def _enhance_gray(gray: np.ndarray, noise_sigma: float = 0.0,
                  max_gain: float = 2.4) -> np.ndarray:
    """v11 降噪 + 噪声门控局部对比增强（Rust）；不支持时回退 CLAHE。"""
    try:
        native = _native_core.denoise_enhance_gray_u8(
            gray, float(noise_sigma), 48.0, float(max_gain))
    except Exception:                                            # noqa: BLE001
        native = None
    if native is not None:
        return native
    return _clahe_apply(gray, 2.2)


def _finite_light(value, default=None):
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return v if math.isfinite(v) else default


def _heuristic_lighting(gray: np.ndarray):
    """无 ``ctx.lighting`` 时的超快 1/8 抽样光照启发式（~0.02 ms）。

    故意保守：只有明显过曝/过暗/极端对比才返回非 normal 状态，保证现有正常场景
    （无 lighting 上下文的合成/实拍调用）逐字节走原快路径。
    """
    try:
        s = gray[::8, ::8]
        if s.size == 0:
            return None
        mean_arr, std_arr = cv2.meanStdDev(s)
        mean = float(mean_arr[0, 0])
        std = float(std_arr[0, 0])
        clip = float(np.count_nonzero(s >= 250)) / float(s.size)
        dark = float(np.count_nonzero(s <= 25)) / float(s.size)
        h, w = s.shape
        if h >= 2 and w >= 2:
            hh, ww = max(1, h // 2), max(1, w // 2)
            blocks = (float(s[:hh, :ww].mean()), float(s[:hh, ww:].mean()),
                      float(s[hh:, :ww].mean()), float(s[hh:, ww:].mean()))
            uneven = max(blocks) - min(blocks)
        else:
            uneven = 0.0
    except Exception:                                            # noqa: BLE001
        return None
    regime = "normal"
    if mean >= 225.0 or clip >= 0.33:
        regime = "overexposed"
    elif mean <= 36.0:
        regime = "low_light"
    elif std >= 75.0 or uneven >= 90.0:
        regime = "high_contrast"
    if regime == "normal":
        return None
    return SimpleNamespace(
        regime=regime, mean_luma=mean, std_luma=std, dark_ratio=dark,
        clip_ratio=clip, unevenness=uneven, delta_luma=0.0,
        contrast_scale=1.0, gain_scale=1.0)


def _lighting_state(ctx, cfg, gray: np.ndarray):
    """优先读 ``ctx.lighting``；缺失且 adaptive_lighting 打开时走抽样启发式。"""
    if not bool(getattr(cfg, "adaptive_lighting", True)):
        return None
    light = getattr(ctx, "lighting", None) if ctx is not None else None
    if light is not None:
        return light
    return _heuristic_lighting(gray)


def _needs_lighting_enhance(light) -> bool:
    """只有确认的 ``low_light`` / ``high_contrast`` 才做增强。

    ``normal`` 绝不自适应（平滑室内墙 std 很低，旧 ``std<28`` 误触发 CLAHE
    会把 5 ms 拖成 139 ms 且漏检）；``overexposed`` 绝不做对比增强/放宽参数
    （会把 6.7 ms / 5/6 变成 451 ms / 0/6）。
    """
    if light is None:
        return False
    regime = str(getattr(light, "regime", "normal") or "normal")
    return regime in ("low_light", "high_contrast")


def _gradient_threshold_scale(light) -> float:
    """阈值乘子（0.30~1.0）：暗场按亮度/对比度下调；高对比保持近原阈值。

    v11 的降噪增强核已抑制平墙噪声；噪声越大 Canny/param1 越不该被压得过低
    （按 ``noise_sigma / mean_luma`` 轻抬下限）。
    """
    regime = str(getattr(light, "regime", "normal") or "normal")
    mean = _finite_light(getattr(light, "mean_luma", None), 110.0) or 110.0
    noise = _finite_light(getattr(light, "noise_sigma", None), 0.0) or 0.0
    if regime == "low_light":
        ratio = max(0.0, min(1.0, mean / 110.0))
        scale = 0.45 + 0.50 * ratio
        if noise >= 2.5:
            noise_rel = noise / max(mean, 1.0)
            scale = max(scale, min(0.75, 0.45 + 0.35 * noise_rel))
        cs = _finite_light(getattr(light, "contrast_scale", None), None)
        if cs is not None and cs > 0.0:
            # LightingProfile.contrast_scale = clamp(std_luma / 48, 0.35, 2.0)：
            # 低对比(<1) 按比例下调阈值；高对比(>1) 最多上调 12%（避免噪声误检）。
            scale *= max(0.55, min(1.12, cs))
    elif regime == "high_contrast":
        scale = 0.97
        if noise >= 2.5:
            scale = min(1.0, scale + 0.02 * min(3.0, noise - 2.5))
    else:
        scale = 1.0
    return float(max(0.30, min(1.0, scale)))


def _frame_problem(frame) -> str:
    """Hough 输入合法性（坏帧返回原因，绝不把异常抛给主循环）。"""
    if frame is None:
        return "帧为空（None）"
    if not isinstance(frame, np.ndarray):
        return f"帧类型不支持：{type(frame).__name__}"
    if frame.ndim != 3 or frame.shape[2] != 3:
        return f"帧形状不支持：{tuple(frame.shape)}（需要 HxWx3 BGR）"
    if frame.dtype != np.uint8:
        return f"帧类型不支持：{frame.dtype}（需要 uint8）"
    if frame.size == 0:
        return "帧为空（0 像素）"
    return ""


class HoughDetector(BaseDetector):
    """霍夫圆变换：不依赖颜色，但对参数和光照敏感。

    加了"圆上边缘支持度"打分，能明显压制霍夫圆常见的乱检。
    """

    name = "hough"

    def requires_full_gray(self, need_mask: bool = False) -> bool:
        """Hough needs gray, but not a *full-frame* copy: a ROI crop converts locally.

        Returning ``False`` lets ``SpherePipeline`` skip the 1080p full-frame
        ``BGR2GRAY`` (0.5 ms) when adaptive ROI tracking is active; ``detect()``
        converts only the ROI crop it was handed. Without a ROI it converts the
        full frame itself (same single conversion as before).
        """
        return False

    def __init__(self, cfg: DetectorConfig) -> None:
        super().__init__(cfg)
        self._edges: np.ndarray | None = None
        self.last_error = ""

    # ------------------------------------------------------------------
    def _config_problem(self) -> str:
        """配置合法性审计：NaN / Inf / 非正阈值 / 半径倒挂返回原因（不抛异常）。"""
        cfg = self.cfg
        try:
            for name in ("min_radius", "max_radius", "hough_max_radius",
                         "hough_dp", "hough_min_dist", "hough_param1",
                         "hough_param2", "hough_blur_ksize",
                         "hough_min_support", "hough_min_sign_consistency"):
                raw = getattr(cfg, name)
                if isinstance(raw, bool):
                    return f"检测器配置无效：{name}={raw!r}（需要数值）"
                val = float(raw)
                if not math.isfinite(val):
                    return f"检测器配置无效：{name}={raw!r}（需要有限数）"
            mr = float(cfg.min_radius)
            xr = float(cfg.max_radius)
            if mr <= 0.0 or xr < mr:
                return (f"检测器配置无效：min_radius={cfg.min_radius!r}, "
                        f"max_radius={cfg.max_radius!r}")
            if float(cfg.hough_max_radius) <= 0.0:
                return f"检测器配置无效：hough_max_radius={cfg.hough_max_radius!r}"
            if float(cfg.hough_dp) <= 0.0:
                return f"检测器配置无效：hough_dp={cfg.hough_dp!r}"
            if float(cfg.hough_min_dist) < 0.0:
                return f"检测器配置无效：hough_min_dist={cfg.hough_min_dist!r}"
            if float(cfg.hough_param1) <= 0.0:
                return f"检测器配置无效：hough_param1={cfg.hough_param1!r}"
            if float(cfg.hough_param2) <= 0.0:
                return f"检测器配置无效：hough_param2={cfg.hough_param2!r}"
            ksf = float(cfg.hough_blur_ksize)
            if ksf <= 0.0 or float(int(ksf)) != ksf:
                return f"检测器配置无效：hough_blur_ksize={cfg.hough_blur_ksize!r}"
        except (TypeError, ValueError, OverflowError, AttributeError) as exc:
            return f"检测器配置无效：{exc}"
        return ""

    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray, ctx=None) -> list[Detection]:
        self.last_error = ""
        # Optional one-shot observer: FusionDetector starts this member first and
        # waits for it to enter its native path (the 1080p median, ~5 ms on the
        # 8-worker Rust pool; if another member holds the single-job pool at that
        # moment the kernel silently falls back to single-thread and costs 20+ ms).
        notify = getattr(self, "_notify_pool_enter", None)
        if callable(notify):
            try:
                notify()
            except Exception:                                   # noqa: BLE001
                pass
        problem = _frame_problem(frame)
        if problem:
            self.last_error = problem
            self._edges = None
            return []
        cfg_problem = self._config_problem()
        if cfg_problem:
            self.last_error = cfg_problem
            self._edges = None
            return []

        # ctx.gray 必须与帧同尺寸的 2-D uint8；畸形时忽略它、从合法帧重算。
        gray = getattr(ctx, "gray", None) if ctx is not None else None
        if not (isinstance(gray, np.ndarray) and gray.ndim == 2
                and gray.dtype == np.uint8 and gray.size > 0
                and gray.shape[:2] == frame.shape[:2]):
            gray = None
        if gray is None:
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            except cv2.error as exc:
                self.last_error = f"灰度转换失败：{exc}"
                self._edges = None
                return []

        cfg = self.cfg
        # ---- 光照自适应（只对 low_light / high_contrast 生效；normal 走原路径）----
        light = _lighting_state(ctx, cfg, gray)
        adapt = _needs_lighting_enhance(light)
        scale = 1.0
        work_gray = gray
        if adapt:
            regime = str(getattr(light, "regime", "normal") or "normal")
            noise_sigma = _finite_light(
                getattr(light, "noise_sigma", None), 0.0) or 0.0
            if noise_sigma >= 2.0 or regime != "low_light":
                # 有传感器噪声（或高对比背光）才做 v11 降噪+局部增强；暗场无噪
                # 原图本来就干净，再逐 tile 改均值只会在小高对比目标周围造光晕
                # 假边（ROI 340² hough 从 1.3 ms 涨到 3.8 ms）。
                # max_gain 取 1.2（暗场）/1.5（高对比）：2.4 光晕更重。
                max_gain = 1.2 if regime == "low_light" else 1.5
                work_gray = _enhance_gray(
                    gray, noise_sigma=noise_sigma, max_gain=max_gain)
            scale = _gradient_threshold_scale(light)
        # 亚像素细化用原始灰度（增强核逐 tile 改局部均值/对比度会把硬边圆的
        # 细化半径推偏 ~3 px）；边缘检测/梯度门仍用增强后的工作图。
        refine_gray = gray if adapt else work_gray
        k = int(cfg.hough_blur_ksize) | 1
        try:
            blur = median_blur(work_gray, k)
        except cv2.error as exc:
            self.last_error = f"中值滤波失败：{exc}"
            self._edges = None
            return []

        if adapt:
            # 暗/低对比场景：Canny 高低阈值（=Hough param1）与梯度门限平滑下调，
            # 否则 0.35x 暗场的边缘梯度会掉到固定阈值以下被整片丢掉。
            param1 = max(18.0, float(cfg.hough_param1) * scale)
            param2 = max(8.0, float(cfg.hough_param2) * max(0.55, scale))
            low = max(6, int(round(param1 * 0.4)))
            high = max(low + 5, int(round(param1)))
            min_support_eff = max(0.25, float(cfg.hough_min_support)
                                  * max(0.65, scale))
            min_mag = max(12.0, 40.0 * max(0.45, scale))
            refine_min_grad = max(6.0, 15.0 * max(0.45, scale))
            # 暗场球体背光侧会比背景更暗，梯度符号在球缘两侧可能翻转；按同一
            # 亮度比例放低符号一致性门，否则真球候选会被 0.70 的固定门砍掉。
            sign_min_eff = float(cfg.hough_min_sign_consistency) * max(
                0.55, min(1.0, scale))
        else:
            param1 = float(cfg.hough_param1)
            param2 = float(cfg.hough_param2)
            low = max(10, int(cfg.hough_param1 * 0.4))
            high = int(cfg.hough_param1)
            min_support_eff = float(cfg.hough_min_support)
            min_mag = 40.0
            refine_min_grad = 15.0
            sign_min_eff = float(cfg.hough_min_sign_consistency)
        min_r = int(cfg.min_radius)
        max_r = int(min(cfg.hough_max_radius, cfg.max_radius))
        min_dist = max(float(cfg.hough_min_dist), float(cfg.min_radius) * 2.0)

        circles_arr: np.ndarray | None = None
        edges: np.ndarray | None = None
        native_ok = False
        if _native_core.available() and hasattr(_native_core, "hough_circles_u8"):
            try:
                native = _native_core.hough_circles_u8(
                    blur,
                    dp=float(cfg.hough_dp),
                    min_dist=min_dist,
                    canny_low=float(low),
                    canny_high=float(high),
                    param2=float(param2),
                    min_radius=min_r,
                    max_radius=max_r,
                    want_edges=True,
                    max_circles=_MAX_CANDIDATES,
                    want_stats=True,
                )
            except Exception:  # noqa: BLE001 - any native failure falls back
                native = None
            if native is not None:
                circles_arr, edges = native
                self._edges = edges
                native_ok = True
                if circles_arr is None or len(circles_arr) == 0:
                    return []

        if not native_ok:
            try:
                # 兼容路径：OpenCV Canny + HoughCircles（与改造前逐项一致）。
                edges = cv2.Canny(blur, low, high)
                circles = cv2.HoughCircles(
                    blur,
                    cv2.HOUGH_GRADIENT,
                    dp=cfg.hough_dp,
                    minDist=min_dist,
                    param1=param1,
                    param2=param2,
                    minRadius=min_r,
                    # ⚠️ 用 hough **自己**的上限，不是物理约束 max_radius。
                    # HoughCircles 的代价随搜索半径区间线性上涨；实测 1080p 真实纹理下
                    # 用 200 要 4 秒一帧（见 config.py 的注释）。80 已经够用。
                    maxRadius=max_r,
                )
            except cv2.error as exc:
                self.last_error = f"霍夫圆检测失败：{exc}"
                self._edges = None
                return []
            self._edges = edges
            if circles is None:
                return []
            circles_arr = np.asarray(circles[0], dtype=float)

        out: list[Detection] = []
        coarse_candidates: list[tuple[float, float, float]] = []
        if native_ok:
            rows = np.asarray(circles_arr, dtype=float).reshape(-1, 6)
            if len(rows) > _MAX_CANDIDATES:
                rows = rows[:_MAX_CANDIDATES]
            for raw in rows:
                cx, cy, r = np.round(raw[:3]).astype(float)
                coarse_candidates.append((cx, cy, r))
                grad = float(raw[3])
                consistency = float(raw[4])
                if adapt and grad < min_support_eff:
                    # 原生核内部固定按 min_magnitude=40 统计；暗场下原值可能被截成 0，
                    # 这里用下调后的 min_magnitude 复算，让梯度门真的随场景放宽。
                    grad, consistency = circle_radial_gradient_stats(
                        blur, cx, cy, r, min_magnitude=min_mag)
                # 粗门不过直接跳过（快路径提前退出，省掉 _finish_candidate 调用）。
                if (grad < min_support_eff
                        or consistency < sign_min_eff):
                    continue
                det = self._finish_candidate(
                    refine_gray, blur, cx, cy, r,
                    grad=grad, consistency=consistency,
                    edge_sup=float(raw[5]),
                    min_support=min_support_eff,
                    min_magnitude=min_mag,
                    refine_min_gradient=refine_min_grad,
                    min_consistency=sign_min_eff)
                if det is not None:
                    out.append(det)
        else:
            arr = np.asarray(circles_arr, dtype=float).reshape(-1, 3)
            if len(arr) > _MAX_CANDIDATES:
                arr = arr[:_MAX_CANDIDATES]
            for cx, cy, r in np.round(arr).astype(float):
                coarse_candidates.append((float(cx), float(cy), float(r)))
                # 两道校验，缺一不可：
                #   1) 圆上的梯度方向必须沿半径（纹理上凑出来的圆过不了）；
                #   2) 梯度的正负号必须统一（真球体一边全是暗->亮，假圆正负混杂）。
                grad, consistency = circle_radial_gradient_stats(
                    blur, cx, cy, r, min_magnitude=min_mag)
                if (grad < min_support_eff
                        or consistency < sign_min_eff):
                    continue
                edge_sup = circle_edge_support(self._edges, cx, cy, r, samples=90)
                det = self._finish_candidate(
                    refine_gray, blur, cx, cy, r,
                    grad=grad, consistency=consistency, edge_sup=edge_sup,
                    min_support=min_support_eff,
                    min_magnitude=min_mag,
                    refine_min_gradient=refine_min_grad,
                    min_consistency=sign_min_eff)
                if det is not None:
                    out.append(det)
        if not out:
            # 所有粗圆都被两道梯度门拒了：可能是硬边/无抗锯齿球的 dp=1.2 量化
            # 偏移（粗圆偏 1~3 px → 粗圆心处梯度支持掉到 0.25，但真圆在附近）。
            # 只在**零检出**时才做受约束亚像素细化复验（最多前 5 个候选），
            # 命中检出时不增加任何开销（1080p 纹理帧有 40+ 候选，逐个细化会 +2 ms）。
            out = self._recover_rejected(
                refine_gray, blur, coarse_candidates,
                min_support=min_support_eff, min_magnitude=min_mag,
                refine_min_gradient=refine_min_grad,
                min_consistency=sign_min_eff)
        out.sort(key=lambda d: d.score, reverse=True)
        return out

    def _recover_rejected(
        self, gray, blur, candidates: list[tuple[float, float, float]],
        *, min_support: float | None = None,
        min_magnitude: float = 40.0, refine_min_gradient: float = 15.0,
        min_consistency: float | None = None,
    ) -> list[Detection]:
        """零检出时对粗圆做受约束亚像素细化 + 严格门复验（最多前 5 个）。"""
        cfg = self.cfg
        if not candidates or not (cfg.subpixel_refine and gray is not None):
            return []
        out: list[Detection] = []
        for cx, cy, r in candidates[:5]:
            refined = self._refine_candidate(
                gray, blur, cx, cy, r, min_support=min_support,
                min_magnitude=min_magnitude, min_gradient=refine_min_gradient,
                min_consistency=min_consistency)
            if refined is None:
                continue
            rx, ry, rr, grad, cons, edge_sup = refined
            score = self._score_candidate(
                rr, circularity=edge_sup, edge_support=grad * cons,
                weights=(0.4, 0.0, 0.0, 0.6),
            )
            if score <= 0:
                continue
            out.append(Detection(
                x=rx, y=ry, radius=rr, score=float(score), method=self.name,
                parts={"edge_support": edge_sup, "gradient_support": grad,
                       "sign_consistency": cons},
            ))
        return out

    def _refine_candidate(
        self, gray, blur, cx: float, cy: float, r: float,
        *, min_support: float | None = None,
        min_magnitude: float = 40.0, min_gradient: float = 15.0,
        min_consistency: float | None = None,
    ) -> tuple[float, float, float, float, float, float] | None:
        """亚像素细化 + 两道梯度门复验；任何一步不过返回 ``None``。

        返回 ``(x, y, r, grad, consistency, edge_support)``。
        """
        cfg = self.cfg
        support_min = (float(cfg.hough_min_support) if min_support is None
                       else float(min_support))
        cons_min = (float(cfg.hough_min_sign_consistency)
                    if min_consistency is None else float(min_consistency))
        try:
            rx, ry, rr, ok = refine_circle_subpixel_checked(
                gray, cx, cy, r,
                n_rays=int(cfg.subpixel_rays), search=4.0,
                min_gradient=float(min_gradient))
        except Exception:  # noqa: BLE001 - malformed config / refine failure
            return None
        if not (ok and math.isfinite(rx) and math.isfinite(ry)
                and math.isfinite(rr) and rr > 0.0):
            return None
        shift = max(4.0, 0.35 * r)
        if not (abs(rx - cx) <= shift and abs(ry - cy) <= shift
                and r * 0.5 <= rr <= r * 1.8):
            return None
        g2, c2 = circle_radial_gradient_stats(
            blur, float(rx), float(ry), float(rr),
            min_magnitude=float(min_magnitude))
        if g2 < support_min or c2 < cons_min:
            return None
        e2 = circle_edge_support(self._edges, float(rx), float(ry), float(rr), samples=90)
        return float(rx), float(ry), float(rr), float(g2), float(c2), float(e2)

    def _finish_candidate(
        self, gray, blur, cx: float, cy: float, r: float,
        *, grad: float, consistency: float, edge_sup: float,
        min_support: float | None = None,
        min_magnitude: float = 40.0, refine_min_gradient: float = 15.0,
        min_consistency: float | None = None,
    ) -> Detection | None:
        """校验粗圆 → 打分 →（可选）亚像素圆细化并重打分。"""
        cfg = self.cfg
        support_min = (float(cfg.hough_min_support) if min_support is None
                       else float(min_support))
        cons_min = (float(cfg.hough_min_sign_consistency)
                    if min_consistency is None else float(min_consistency))
        out_x, out_y, out_r = float(cx), float(cy), float(r)
        out_grad, out_cons, out_edge = float(grad), float(consistency), float(edge_sup)
        # 两道校验，缺一不可：
        #   1) 圆上的梯度方向必须沿半径（纹理上凑出来的圆过不了）；
        #   2) 梯度的正负号必须统一（真球体一边全是暗->亮，假圆正负混杂）。
        if (out_grad < support_min
                or out_cons < cons_min):
            return None
        # 40% 圆上边缘支持 + 60% 径向梯度一致性（`grad*consistency`）。
        # 用**关键字**写：旧版把这两个量当成位置参数传，读起来像"圆度=边缘支持"，
        # 已经让人误判过一次"这是 bug 吗"。数值行为不变。
        score = self._score_candidate(
            out_r, circularity=out_edge, edge_support=out_grad * out_cons,
            weights=(0.4, 0.0, 0.0, 0.6),
        )
        if score <= 0:
            return None
        out_score = float(score)
        if cfg.subpixel_refine and gray is not None:
            refined = self._refine_candidate(
                gray, blur, out_x, out_y, out_r, min_support=support_min,
                min_magnitude=min_magnitude, min_gradient=refine_min_gradient,
                min_consistency=cons_min)
            if refined is not None:
                rx, ry, rr, g2, c2, e2 = refined
                s2 = self._score_candidate(
                    rr, circularity=e2, edge_support=g2 * c2,
                    weights=(0.4, 0.0, 0.0, 0.6),
                )
                if s2 > 0:
                    out_x, out_y, out_r = rx, ry, rr
                    out_score = float(s2)
                    out_grad, out_cons, out_edge = g2, c2, e2
        return Detection(
            x=out_x, y=out_y, radius=out_r, score=out_score, method=self.name,
            parts={"edge_support": out_edge, "gradient_support": out_grad,
                   "sign_consistency": out_cons},
        )
