"""无人工种子的镜面球自动检测（金属球）。

## 为什么需要这个检测器

`specular` 的 `detect()` 第一句是 ``if self._seed is None: return []`` ——
**不点选球心就一帧都不出**。所以"金属球能不能自动检"这个问题，现有代码的
答案是"不能，必须先点一次"。本模块要回答的是"能不能不点"。

## 与 `specular` 的分工（不是替代）

| | `specular` | 本模块 `metal` |
| --- | --- | --- |
| 起始条件 | **必须**人工 seed | 不需要任何点击 |
| 跟踪方式 | CSRT 模板跟踪 | 逐帧独立检测 + 时序连续性 |
| 半径来源 | 种子半径 × 框缩放 | 轮廓/高光几何估计 |
| 丢失后 | 返回空（默认不回捕） | 逐帧重找 |
| 适用 | 已知球在哪、要跟住 | 第一帧不知道球在哪 |

两者可以共存：先用 `metal` 自动找到球，再用它的结果当 `specular` 的种子。

## 自适应策略（"纯色背景"与"有纹理背景"分开处理）

判据落在**背景均匀度**上，不是猜：

- ``uniformity`` = 画面边带里"距边带中位数 L2 距离 < 12"的像素占比。
- 高（默认 ≥ 0.55）= 背景几乎纯色（黑幕、白墙、纯色板）：
  球是画面里**唯一的非背景团块**，用"与背景色差 + 连通域形状"就能定位，
  不需要边缘完整闭合 —— 金属球的高光会把 Canny 轮廓打断，这正是
  `generic` 在镜面上失效的原因。
- 低 = 背景有纹理：单纯色差会把书架/衣服当球，于是要求
  **高光团 + 围绕它的圆形边界**同时成立，并要求梯度符号一致。

两条路都失败时返回空列表并写 ``last_error``（说清走了哪条路、卡在哪一项），
**绝不静默返回空**。

## 已知边界（必须写清，别高估）

- 合成场景验证 + 真机录像离线复跑；**未做真机实时验收**。
- 球与背景同亮同色的镜面球（例如银色球贴白墙）不在保证范围内：
  那时色差与高光都不成立，会返回空并说明原因。
- 多球同框时按分数输出多个候选并标注 ``metal_ambiguous``，不假装只有一个答案。
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..config import DetectorConfig
from ..geometry import (
    circle_edge_support,
    circle_radial_gradient_stats,
    contour_circularity,
    fit_circle_robust,
    radial_consistency,
    refine_circle_subpixel_checked,
)
from ..types import Detection
from .base import BaseDetector

# ---- 背景均匀度判据（自适应分支的开关）--------------------------------
#: 边带宽度占画面短边的比例。
BG_BORDER_RATIO = 0.08
#: 像素与边带中位数的 L2 距离小于它就算"背景色"。
BG_COLOR_TOL = 12.0
#: 边带里背景色像素占比 ≥ 它 -> 判为纯色背景。
BG_UNIFORM_MIN = 0.55
#: 采样步长（像素）：边带像素太多，隔点采样足够稳且快。
BG_SAMPLE_STEP = 3

# ---- 纯色背景分支：色差分割 -------------------------------------------
#: 与背景色的 L2 距离超过它才算"非背景"。
SOLID_DIFF_MIN = 28.0
#: 形态学核尺寸（占估计半径的比例，下限 3）。
SOLID_KERNEL_RATIO = 0.12
MIN_BLOB_AREA_RATIO = 0.0004      # 相对整幅画面
MAX_BLOB_AREA_RATIO = 0.25

# ---- 纹理背景分支：高光 + 环形边界 ------------------------------------
#: 高光阈值取灰度 99.5 百分位与绝对下限的较大值。
HIGHLIGHT_PCT = 99.5
HIGHLIGHT_FLOOR = 175.0
#: 高光团面积上限（占画面比例）；太亮的一大片是窗户/灯，不是球。
HIGHLIGHT_MAX_AREA_RATIO = 0.06
#: 高光团必须落在球内：离团中心的搜索半径 = 团等效半径 × 它。
HIGHLIGHT_SEARCH_RATIO = 6.0
HIGHLIGHT_SEARCH_MIN_PX = 12.0
HIGHLIGHT_SEARCH_MAX_PX = 160.0

# ---- 共用的形状门 ------------------------------------------------------
MIN_CIRCULARITY = 0.55
MIN_RADIAL = 0.88
MIN_GRADIENT_SUPPORT = 0.28
MIN_SIGN_CONSISTENCY = 0.55
MIN_EDGE_SUPPORT = 0.32
ELLIPSE_RATIO_LO = 0.85
ELLIPSE_RATIO_HI = 1.15
GRAD_MIN_MAGNITUDE = 20.0
GRAD_MIN_ALIGNMENT = 0.50
REFINE_MIN_RATIO = 0.72
REFINE_MAX_RATIO = 1.35
CANNY_LOW = 40.0
CANNY_HIGH = 120.0
BLUR_KSIZE = 5

# ---- 时序连续性 --------------------------------------------------------
#: 与上一帧最近结果的距离门（像素）。超过就当作"换了一颗"。
TRACK_GATE_PX = 120.0
#: 连续多少帧稳定命中同一个位置后，才把 ``stability`` 写进 parts。
STABLE_FRAMES = 3


def background_uniformity(frame: np.ndarray) -> float:
    """画面边带里"接近边带中位色"的像素占比（0-1）。

    为什么用边带而不是整幅：球可能在画面中间，整幅的中位数会被球本身
    与目标区域污染。边带在绝大多数拍摄里都是背景。
    """
    if frame is None or frame.size == 0:
        return 0.0
    img = frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    if h < 16 or w < 16:
        return 0.0
    band = max(4, int(round(min(h, w) * BG_BORDER_RATIO)))
    band = min(band, h // 3, w // 3)
    mask = np.zeros((h, w), dtype=bool)
    mask[:band, :] = True
    mask[-band:, :] = True
    mask[:, :band] = True
    mask[:, -band:] = True
    mask[::BG_SAMPLE_STEP, ::BG_SAMPLE_STEP] = (
        mask[::BG_SAMPLE_STEP, ::BG_SAMPLE_STEP])
    pixels = img[mask].reshape(-1, 3).astype(np.float32)
    if pixels.shape[0] < 64:
        return 0.0
    median = np.median(pixels, axis=0)
    dist = np.linalg.norm(pixels - median, axis=1)
    return float(np.count_nonzero(dist < BG_COLOR_TOL) / pixels.shape[0])


def _background_color(frame: np.ndarray) -> np.ndarray:
    """边带像素的中位色（BGR）。"""
    img = frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    band = max(4, int(round(min(h, w) * BG_BORDER_RATIO)))
    band = min(band, h // 3, w // 3)
    chunks = [
        img[:band, :].reshape(-1, 3),
        img[-band:, :].reshape(-1, 3),
        img[:, :band].reshape(-1, 3),
        img[:, -band:].reshape(-1, 3),
    ]
    pixels = np.concatenate(chunks, axis=0).astype(np.float32)
    return np.median(pixels, axis=0)


def _shape_gate(det: "MetalBallDetector", gray: np.ndarray, edges: np.ndarray,
                cnt: np.ndarray) -> tuple[float, float, float, float, float,
                                          np.ndarray] | None:
    """共用的形状门：返回 (cx, cy, r, circ, radial, pts) 或 None。"""
    if len(cnt) < 12:
        return None
    pts = cnt.reshape(-1, 2).astype(np.float64)
    circ = contour_circularity(cnt)
    if circ < MIN_CIRCULARITY:
        return None
    cx, cy, r = fit_circle_robust(pts)
    if not (det.cfg.min_radius <= r <= det.cfg.max_radius):
        return None
    radial = radial_consistency(pts, cx, cy, r)
    if radial < MIN_RADIAL:
        return None
    if len(cnt) >= 5:
        try:
            (_ecx, _ecy), (d1, d2), _ang = cv2.fitEllipse(cnt)
        except cv2.error:
            return None
        if min(d1, d2) <= 1e-6:
            return None
        ratio = min(d1, d2) / max(d1, d2)
        if not (ELLIPSE_RATIO_LO <= ratio <= ELLIPSE_RATIO_HI):
            return None
    support, consistency = circle_radial_gradient_stats(
        gray, cx, cy, r,
        min_magnitude=GRAD_MIN_MAGNITUDE, min_alignment=GRAD_MIN_ALIGNMENT)
    if support < MIN_GRADIENT_SUPPORT or consistency < MIN_SIGN_CONSISTENCY:
        return None
    edge_sup = circle_edge_support(edges, cx, cy, r)
    if edge_sup < MIN_EDGE_SUPPORT:
        return None
    return cx, cy, r, circ, radial, pts


class MetalBallDetector(BaseDetector):
    """金属球自动检测：无需人工点选，按背景均匀度自适应选策略。"""

    name = "metal"

    def __init__(self, cfg: DetectorConfig) -> None:
        super().__init__(cfg)
        self.last_error = ""
        self.last_mode = ""
        self.last_uniformity = 0.0
        self._prev: tuple[float, float] | None = None
        self._stable = 0

    def reset(self) -> None:
        self._prev = None
        self._stable = 0
        self.last_error = ""
        self.last_mode = ""

    # ------------------------------------------------------------------
    def _refine(self, gray: np.ndarray, cx: float, cy: float, r: float):
        fx, fy, fr, ok = refine_circle_subpixel_checked(
            gray, cx, cy, r, n_rays=self.cfg.subpixel_rays)
        if ok and REFINE_MIN_RATIO * r <= fr <= REFINE_MAX_RATIO * r:
            return fx, fy, fr
        return cx, cy, r

    def _from_solid_background(self, frame: np.ndarray, gray: np.ndarray,
                               edges: np.ndarray) -> list[Detection]:
        """纯色背景：与背景色的色差就是前景，再按形状筛。"""
        bg = _background_color(frame)
        img = frame.astype(np.float32)
        dist = np.linalg.norm(img - bg.reshape(1, 1, 3), axis=2)
        mask = (dist > SOLID_DIFF_MIN).astype(np.uint8) * 255
        radius_hint = max(3, int(round(min(gray.shape[:2]) * 0.02)))
        ksize = max(3, int(round(radius_hint * SOLID_KERNEL_RATIO)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        frame_area = float(gray.shape[0] * gray.shape[1])
        out: list[Detection] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < MIN_BLOB_AREA_RATIO * frame_area:
                continue
            if area > MAX_BLOB_AREA_RATIO * frame_area:
                continue
            gated = _shape_gate(self, gray, edges, cnt)
            if gated is None:
                continue
            cx, cy, r, circ, radial, pts = gated
            cx, cy, r = self._refine(gray, cx, cy, r)
            fill = area / (math.pi * r * r) if r > 0 else 0.0
            score = self._score_candidate(
                r, circularity=circ, fill_ratio=min(1.0, fill), radial=radial,
                weights=(0.30, 0.22, 0.48, 0.0))
            if score <= 0:
                continue
            out.append(Detection(
                x=float(cx), y=float(cy), radius=float(r), score=score,
                method=self.name, contour=pts, mask=mask,
                parts={"circularity": circ, "radial": radial, "fill": fill,
                       "mode": 1.0},
                extra={"metal_mode": "solid-background"}))
        return out

    def _from_textured_background(self, frame: np.ndarray, gray: np.ndarray,
                                 edges: np.ndarray) -> list[Detection]:
        """纹理背景：先找高光团，再在它周围找"围住高光的圆形边界"。"""
        pct = float(np.percentile(gray, HIGHLIGHT_PCT))
        thr = max(pct, HIGHLIGHT_FLOOR)
        hot = (gray >= thr).astype(np.uint8) * 255
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        hot = cv2.morphologyEx(hot, cv2.MORPH_OPEN, k3)
        spots, _ = cv2.findContours(hot, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(gray.shape[0] * gray.shape[1])
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        out: list[Detection] = []
        for spot in spots:
            area = float(cv2.contourArea(spot))
            if area <= 0 or area > HIGHLIGHT_MAX_AREA_RATIO * frame_area:
                continue
            (sx, sy), sr = cv2.minEnclosingCircle(spot)
            search = float(np.clip(sr * HIGHLIGHT_SEARCH_RATIO,
                                   HIGHLIGHT_SEARCH_MIN_PX,
                                   HIGHLIGHT_SEARCH_MAX_PX))
            best: Detection | None = None
            for cnt in contours:
                gated = _shape_gate(self, gray, edges, cnt)
                if gated is None:
                    continue
                cx, cy, r, circ, radial, pts = gated
                # 高光必须**落在球内**：这是"纹理背景"分支与纯几何的关键区别。
                if math.hypot(cx - sx, cy - sy) > search:
                    continue
                if math.hypot(sx - cx, sy - cy) > r:
                    continue
                cx, cy, r = self._refine(gray, cx, cy, r)
                score = self._score_candidate(
                    r, circularity=circ, radial=radial,
                    weights=(0.35, 0.0, 0.45, 0.20))
                if score <= 0:
                    continue
                if best is None or score > best.score:
                    best = Detection(
                        x=float(cx), y=float(cy), radius=float(r), score=score,
                        method=self.name, contour=pts, mask=hot,
                        parts={"circularity": circ, "radial": radial,
                               "highlight_radius": float(sr), "mode": 2.0},
                        extra={"metal_mode": "highlight+contour"})
            if best is not None:
                out.append(best)
        return out

    # ------------------------------------------------------------------
    def _order_by_continuity(self, out: list[Detection]) -> list[Detection]:
        """把与上一帧最近的那个候选排到第一，并累计稳定帧数。

        为什么不做成"只输出那一个"：某一帧真的找不到时，硬留旧的等于
        用旧位置冒充观测。这里只改**顺序**（下游取 detections[0]），
        并在 parts 里写清 stability，让"这个结论有多稳"可自证。
        """
        if not out:
            self._stable = 0
            return out
        out.sort(key=lambda d: d.score, reverse=True)
        if self._prev is not None:
            px, py = self._prev
            nearest = min(out, key=lambda d: math.hypot(d.x - px, d.y - py))
            dist = math.hypot(nearest.x - px, nearest.y - py)
            if dist <= TRACK_GATE_PX:
                out.remove(nearest)
                out.insert(0, nearest)
                self._stable += 1
            else:
                self._stable = 1
        else:
            self._stable = 1
        out[0].parts["stability"] = float(self._stable)
        out[0].extra["metal_stable_frames"] = self._stable
        self._prev = (out[0].x, out[0].y)
        if len(out) > 1:
            for d in out:
                d.extra["metal_ambiguous"] = True
                d.extra["metal_n_candidates"] = len(out)
        return out

    def detect(self, frame: np.ndarray, ctx=None) -> list[Detection]:
        self.last_error = ""
        gray = getattr(ctx, "gray", None) if ctx is not None else None
        if gray is None or gray.shape[:2] != frame.shape[:2]:
            gray = (frame if frame.ndim == 2
                    else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        blur = cv2.GaussianBlur(gray, (BLUR_KSIZE, BLUR_KSIZE), 0)
        edges = cv2.Canny(blur, CANNY_LOW, CANNY_HIGH)

        uniformity = background_uniformity(
            gray if frame.ndim == 2 else frame)
        self.last_uniformity = uniformity

        if uniformity >= BG_UNIFORM_MIN:
            self.last_mode = "solid-background"
            out = self._from_solid_background(frame, gray, edges)
            route = (f"纯色背景分支（均匀度 {uniformity:.2f} ≥ {BG_UNIFORM_MIN}）")
        else:
            self.last_mode = "textured-background"
            out = self._from_textured_background(frame, gray, edges)
            route = (f"纹理背景分支（均匀度 {uniformity:.2f} < {BG_UNIFORM_MIN}）："
                     f"要求高光团 + 围住它的圆形边界")

        out = self._order_by_continuity(out)
        if not out:
            self.last_error = (
                f"{route} 无候选。门槛：圆度≥{MIN_CIRCULARITY}、"
                f"径向一致性≥{MIN_RADIAL}、梯度符号≥{MIN_SIGN_CONSISTENCY}、"
                f"边缘支持≥{MIN_EDGE_SUPPORT}。"
                "金属球的高光会打断 Canny 闭合轮廓；若球与背景同亮同色，"
                "色差与高光两条线索都不成立，本检测器会如实返回空。")
        return out
