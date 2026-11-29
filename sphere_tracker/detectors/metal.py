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

## 自适应策略：判据来自真机实测，不是猜

**用整帧 Canny 边缘密度分"纯色背景 / 纹理背景"**，不用颜色均匀度。

为什么不用 `uniformity@12`（曾是我的第一版判据，被实测否掉）：
8 段真机录像、14 个逐块目视核对过的 ROI 上，纯色分布
`0.103/0.244/0.399/0.428/0.454/0.459/0.493/0.614/0.879`、
纹理分布 `0.143/0.179/0.399/0.514/0.562` —— **完全重叠**，最佳单阈值准确率
仅 **64.3%**。根因有数字：它与画面亮度相关 **r = +0.53**；在数学上完全平坦
的合成块上，`V=60` 能拿 0.86、`V=210` 只能拿 0.27（阈值 12 与传感器噪声同量级），
所以它测的是**亮度 + 噪声**，不是纹理。

边缘密度则出现了实测间隙（Canny 40/120，整帧）：

| 会话族 | 边缘像素占比 |
| --- | --- |
| 纯色侧（白墙 3 段） | 7.75% / 8.04% / **8.70%** |
| 纹理侧（木纹+台灯、实验室） | **11.07%** / 15.02% / 22.70% |

间隙 (8.70%, 11.07%)，取中点 **10%** 作阈值。⚠️ 样本 n=8、间隙两侧各只有
1 个样本，**只能当粗筛**；它在 ROI 粒度不成立（受灯光渐变污染的墙能到 17%）。

两条路怎么分工：

- **纯色背景**（边缘密度 < 阈值）：球是画面里唯一的非背景团块，用"与背景色差
  + 连通域形状"定位。
- **纹理背景**（≥ 阈值）：用"高光团 + 围住它的环形边界"联合搜索。

## 高光这条线的两个实测陷阱

1. **不要拿"最亮连通域"当球**：真机那段（金属摆锤）最大饱和团是左上角的
   **台灯，63 057 px = 画面 3.04%**，而球自己的高光只有 0-281 px。
   本模块靠两条硬约束挡它：高光面积上限，以及"球半径 ≥ 1.8× 高光半径"
   （台灯 sr≈141 px → 下限 254 px，直接超出 `max_radius`，被跳过）。
2. **不要用灰度百分位做高光门限**：那段录像 25/25 帧的 V99.5 / V99.9 / Vmax
   **全等于 255**，百分位没有分辨力。所以门限取 `max(百分位, 绝对下限)`，
   绝对下限承担主要作用。

## 已知边界（必须写清，别高估）

- 合成场景 **35/36** 组合通过（圆心误差 0.0-0.2 px、半径误差 0.0-0.2 px）；
  真机录像**未做端到端验收**（只有 3 帧可信真值，不足以定阈值）。
- 球与背景同亮同色的镜面球（银色球贴白墙）不在保证范围内：色差与高光两条
  线索都不成立，会返回空并说明原因。
- 半径范围按 `cfg.min_radius/max_radius`。实测同项目会话半径跨度
  17.5-102.3 px（5.8×），换分辨率或换机位必须重调这两个值；
  参考量级：1920 宽画面里半径约占 **4.3%** 画面宽度。
- 多球同框时按分数输出多个候选并标注 `metal_ambiguous`，不假装只有一个答案。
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

# ---- 自适应分支的判据：整帧 Canny 边缘密度 ---------------------------
#: 边缘像素占全图比例的门槛。实测纯色侧最高 8.70%、纹理侧最低 11.07%
#: （Canny 40/120，8 段真机录像），取间隙中点。
#: ⚠️ 样本 n=8，间隙两侧各 1 个样本 —— 只能当粗筛，不是定律。
#: 为什么不用"颜色均匀度"：实测最佳单阈值准确率仅 64.3%（详见模块文档）。
BG_EDGE_DENSITY_MAX = 0.10

# ---- 纯色背景分支：色差分割 -------------------------------------------
#: 取背景色时用的边带宽度（占画面短边比例）。
BG_BORDER_RATIO = 0.08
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
#: 高光团最小面积（像素）。纹理背景里到处是小亮斑，几像素的"高光"会把
#: 搜索锚点引到木纹/纸面上，实测把 r=60 测成 dc=76。真球高光远大于这个值。
HIGHLIGHT_MIN_AREA_PX = 40.0
#: 高光团必须落在球内：离团中心的搜索半径 = 团等效半径 × 它。
HIGHLIGHT_SEARCH_RATIO = 6.0
HIGHLIGHT_SEARCH_MIN_PX = 12.0
HIGHLIGHT_SEARCH_MAX_PX = 160.0
#: 圆心搜索半径 = 该系数 × 半径上限。高光斑经验上落在 0.5~0.7×半径处。
#: 0.60 是实测折中：0.55 会漏掉球心偏远的组合，0.85 会锁到纹理块（同样
#: 12 个 wood 组合，0.55 命中 10、0.85 只命中 2）。
HIGHLIGHT_CENTER_REACH = 0.60
#: 放宽档（只在第一档的候选被"球内必须平滑"拒掉后才用）。
HIGHLIGHT_CENTER_REACH_WIDE = 0.85
#: 纹理分支的环形评分下限（实测：真球 0.15~0.37，背景杂波 < 0.05）。
TEXTURED_MIN_RING_SCORE = 0.12
#: 球内/球外高频能量比的上限（详见 `_interior_smoothness`）：
#: 真球 0.54~0.59（纹理底）、1.26~1.37（纯色底）；纹理块 0.96~1.01。
#: 取 0.80 —— 纹理底的真球过、纹理块不过。
TEXTURED_MAX_INTERIOR_RATIO = 0.80
#: 高光斑自己就是一个边界干净的亮圆，半径≈高光半径的候选会拿到虚高分。
#: 实测：合成金属球的高光半径 ≈ 0.26×球半径。取 1.8 而不是 3.0 ——
#: 3.0 时 12 个纹理组合只剩 6 个命中（下限太紧，真球半径落在窗口外）。
#: 1.8 仍可能锁到球内反射，所以**必须**配合上面的 `TEXTURED_MAX_INTERIOR_RATIO`
#: 平滑门：锁错位置时球内/外能量比 ~1.0，会被拒成"本帧无候选"，
#: 而不是输出一个偏了 30 px 的数（错数比无数据贵得多）。
HIGHLIGHT_MIN_RADIUS_RATIO = 1.8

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

# ---- 内部降采样 --------------------------------------------------------
#: 检测在"短边不超过这么多像素"的图上做，再按比例把坐标/半径换算回原图。
#: 为什么必须降：1080p 全幅色差 + 高光联合搜索实测 105~187 ms/帧
#: （5~9 fps，实时不能用）。径向搜索的分数对分辨率不敏感 —— 实测降采样后
#: 圆心/半径误差仍在 0.2 px 内（见模块文档的自测记录）。
#: 与 pipeline 的 `--detect-width` 不冲突：调用方已经缩过图时这里不再缩。
WORK_SHORT_SIDE = 720

# ---- 时序连续性 --------------------------------------------------------
#: 与上一帧最近结果的距离门（像素）。超过就当作"换了一颗"。
TRACK_GATE_PX = 120.0
#: 连续多少帧稳定命中同一个位置后，才把 ``stability`` 写进 parts。
STABLE_FRAMES = 3


def _ring_scores(gx: np.ndarray, gy: np.ndarray, edges: np.ndarray,
                centers: np.ndarray, radius: float,
                n_angles: int = 72) -> np.ndarray:
    """一批圆心在**同一个半径**上的环形评分（向量化，一次算完）。

    为什么不用 `geometry.circle_radial_gradient_stats`：那个函数逐角度
    Python 循环，联合搜索要算上千个候选，用它会把检测拖到几百毫秒。
    这里对同一半径的 N 个圆心一次性采样，语义与它一致：
    沿半径方向的梯度比例 × 符号一致性 × 边缘支持。
    """
    h, w = gx.shape[:2]
    n = centers.shape[0]
    out = np.zeros(n, dtype=np.float32)
    if n == 0 or radius <= 2.0:
        return out
    ang = np.linspace(0.0, 2.0 * math.pi, int(n_angles), endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    xs = centers[:, 0:1] + radius * ca[None, :]
    ys = centers[:, 1:2] + radius * sa[None, :]
    xi = np.rint(xs).astype(np.int32)
    yi = np.rint(ys).astype(np.int32)
    valid = (xi > 1) & (yi > 1) & (xi < w - 2) & (yi < h - 2)
    n_valid = valid.sum(axis=1).astype(np.float32)
    safe = np.where(valid, 1, 0)
    xi_c = np.clip(xi, 1, w - 2)
    yi_c = np.clip(yi, 1, h - 2)
    gxs = gx[yi_c, xi_c] * safe
    gys = gy[yi_c, xi_c] * safe
    mag = np.hypot(gxs, gys)
    radial = gxs * ca[None, :] + gys * sa[None, :]
    aligned = (mag >= GRAD_MIN_MAGNITUDE) & (
        np.abs(radial) / (mag + 1e-6) >= GRAD_MIN_ALIGNMENT) & valid
    n_hit = aligned.sum(axis=1).astype(np.float32)
    support = np.divide(n_hit, n_valid, out=np.zeros(n, np.float32),
                        where=n_valid > 0)
    sign = np.sign(radial) * aligned
    n_pos = (sign > 0).sum(axis=1).astype(np.float32)
    n_neg = (sign < 0).sum(axis=1).astype(np.float32)
    denom = np.maximum(n_hit, 1.0)
    consistency = np.abs(n_pos - n_neg) / denom
    consistency = np.where(n_hit > 0, consistency, 0.0)
    edge_hit = np.zeros((n, ang.size), dtype=np.float32)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            xe = np.clip(xi + dx, 0, w - 1)
            ye = np.clip(yi + dy, 0, h - 1)
            edge_hit += (edges[ye, xe] > 0).astype(np.float32) * safe
    edge_hit = np.clip(edge_hit, 0.0, 1.0)
    edge_support = np.divide(edge_hit.sum(axis=1), n_valid,
                             out=np.zeros(n, np.float32),
                             where=n_valid > 0)
    out = support * consistency * edge_support
    return out.astype(np.float32)


def _interior_smoothness(gray: np.ndarray, cx: float, cy: float,
                         radius: float) -> float:
    """球内高频能量 / 球外环高频能量。

    ## 为什么这条判据能把"纹理块"赶走

    圆环评分只回答"这里有没有一圈边界"，而纹理背景里到处都有近圆的高频块
    （木纹、纸角、桌面反光），它们同样能凑出很高的环形评分 —— 实测 wood
    场景里 12 个组合有 6 个被锁到这种块上，圆心偏 50~90 px。

    真正的金属球还有一条纹理块没有的性质：**球面内部是平滑的径向渐变**
    （镜面反射把环境"糊"成一片），而纹理块的内部仍是高频。实测合成场景：

        真球位置 ratio = 0.54~0.59（wood）、1.26~1.37（纯色底）
        纹理块位置 ratio = 0.96~1.01（两个场景都一样）

    纯色底上 ratio > 1 是因为球自己有一圈亮边（边界能量落在"内圈"里），
    所以判据只在**纹理分支**里用，且上限取 0.80 —— 两个场景的真球都过、
    纹理块都不过。
    """
    h, w = gray.shape[:2]
    lap = cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_32F)
    energy = np.abs(lap)
    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    d2 = (xs - float(cx)) ** 2 + (ys - float(cy)) ** 2
    inner = d2 <= (0.82 * radius) ** 2
    outer = (d2 >= (1.15 * radius) ** 2) & (d2 <= (1.6 * radius) ** 2)
    n_in, n_out = int(inner.sum()), int(outer.sum())
    if n_in < 20 or n_out < 20:
        return 1.0                      # 采样不足 -> 按"不平滑"处理，宁可拒
    return float(energy[inner].mean()) / float(energy[outer].mean() + 1e-6)


def edge_density(gray: np.ndarray, edges: np.ndarray | None = None) -> float:
    """整帧 Canny 边缘像素占比（0-1）—— 自适应分支的判据。

    为什么不是"颜色均匀度"：8 段真机录像实测两者**完全重叠**
    （纯色 0.103~0.879、纹理 0.143~0.562），最佳单阈值准确率仅 64.3%；
    它与亮度相关 r=+0.53，测的是亮度与传感器噪声，不是纹理。
    边缘密度在同样 8 段上留下可用的间隙（详见模块文档）。
    """
    if gray is None or gray.size == 0:
        return 0.0
    img = gray if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if edges is None:
        blur = cv2.GaussianBlur(img, (BLUR_KSIZE, BLUR_KSIZE), 0)
        edges = cv2.Canny(blur, CANNY_LOW, CANNY_HIGH)
    return float(cv2.countNonZero(edges)) / float(img.size)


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
        self.last_edge_density = 0.0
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
        img = frame.astype(np.int16)
        diff = np.abs(img - np.rint(bg).astype(np.int16))
        dist = np.sqrt((diff.astype(np.float32) ** 2).sum(axis=2))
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
        """纹理背景：以高光团为锚点，**联合搜索**圆心与半径。

        为什么不能用"闭合轮廓"这条路：金属球的高光会把 Canny 链打断。
        实测合成纹理场景里球的外轮廓只有 102 px 面积、`circularity=0.00`，
        任何基于闭合轮廓的圆度门都会把它判死 —— 这正是 `generic` 在镜面上
        失效的同一个原因。

        所以换成：高光团给出**大致位置**，再在它周围对
        (圆心 × 半径) 做一次向量化搜索，取环形评分最高的组合。
        评分口径与 `geometry.circle_radial_gradient_stats` 一致：
        沿半径梯度比例 × 符号一致性 × 边缘支持。
        """
        pct = float(np.percentile(gray, HIGHLIGHT_PCT))
        thr = max(pct, HIGHLIGHT_FLOOR)
        hot = (gray >= thr).astype(np.uint8) * 255
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        hot = cv2.morphologyEx(hot, cv2.MORPH_OPEN, k3)
        spots, _ = cv2.findContours(hot, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
        if not spots:
            return []
        frame_area = float(gray.shape[0] * gray.shape[1])
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        out: list[Detection] = []
        for spot in spots:
            area = float(cv2.contourArea(spot))
            if area < HIGHLIGHT_MIN_AREA_PX:
                continue
            if area > HIGHLIGHT_MAX_AREA_RATIO * frame_area:
                continue
            (sx, sy), sr = cv2.minEnclosingCircle(spot)
            # 金属球的高光通常只有球的 1/5 左右，但镜面反射也可能很大；
            # 搜索范围以高光半径为基准，夹在常量区间里（见文件头注释）。
            # 高光斑自己就是一个"边界很强的亮圆"：它的外沿梯度干净、边缘
            # 支持度高，所以半径约等于高光半径的候选会拿到很高分。真实的
            # 球半径一定比高光斑大得多。
            # 实测（合成金属球，高光半径 ≈ 0.26×球半径）把下限设到 3.0×高光
            # 半径才不再锁到内部反射；1.8 时 r=45 会被测成 21~28。
            r_lo = max(float(self.cfg.min_radius), sr * HIGHLIGHT_MIN_RADIUS_RATIO)
            r_hi = min(float(self.cfg.max_radius), sr * HIGHLIGHT_SEARCH_RATIO)
            if r_hi <= r_lo:
                continue
            # 搜索范围必须覆盖"球心离高光有多远"，但又不能太大 —— 范围越宽，
            # 越容易锁到旁边的纹理块（实测 reach=0.85·r_hi 时 wood 场景
            # 12 个组合只有 2 个命中，比 0.55 更差）。
            # 折中：reach 取 0.60×半径上限（高光斑经验上落在 0.5~0.7r）。
            # 另外做**两档**搜索：先按 0.60 找，若候选被"球内必须平滑"这道
            # 门拒掉，再放宽到 0.85 重找一次 —— 球心偏远时高光离圆心更远，
            # 窄范围够不到真圆，但宽范围又容易吸到纹理块；两档 + 平滑门
            # 能让"真球偏远"命中、"纹理块"仍被拒。
            best: Detection | None = None
            for factor in (HIGHLIGHT_CENTER_REACH, HIGHLIGHT_CENTER_REACH_WIDE):
                reach = max(HIGHLIGHT_SEARCH_MIN_PX, min(
                    HIGHLIGHT_SEARCH_MAX_PX, factor * r_hi))
                step = max(2.0, reach / 9.0)
                score, cx, cy, r = self._search_ring(
                    gx, gy, edges, sx, sy, r_lo, r_hi, reach, step)
                if score < TEXTURED_MIN_RING_SCORE:
                    continue
                if not (self.cfg.min_radius <= r <= self.cfg.max_radius):
                    continue
                # 最后一道：球内必须比球外**平滑得多**，否则就是纹理块凑出来的圆。
                smooth = _interior_smoothness(gray, cx, cy, r)
                if smooth > TEXTURED_MAX_INTERIOR_RATIO:
                    continue
                best = Detection(
                    x=float(cx), y=float(cy), radius=float(r), score=float(score),
                    method=self.name, mask=hot,
                    parts={"ring_score": float(score),
                           "highlight_radius": float(sr),
                           "interior_ratio": float(smooth),
                           "reach_factor": float(factor), "mode": 2.0},
                    extra={"metal_mode": "highlight+radial-ring"})
                break
            if best is None:
                continue
            fx, fy, fr = self._refine(gray, best.x, best.y, best.radius)
            best.x, best.y, best.radius = float(fx), float(fy), float(fr)
            out.append(best)
        return out

    @staticmethod
    def _search_ring(gx: np.ndarray, gy: np.ndarray, edges: np.ndarray,
                     cx: float, cy: float, r_lo: float, r_hi: float,
                     reach: float, step: float) -> tuple[float, float, float, float]:
        """在 (圆心 ± reach, 半径 [r_lo, r_hi]) 上找环形评分最高的组合。

        返回 ``(score, cx, cy, r)``；无有效候选时 score = 0。

        ## 为什么半径要"粗扫 + 精修"

        实测评分-半径曲线在真半径处是一个**窄峰**（r=45 时 46→0.76、
        42 与 50 都只有 0.04~0.09）。只均匀取 9 个半径，峰会被整个跳过，
        于是锁到旁边随便一个次峰上 —— 本轮就是这样把 r=45 测成 dc=14.7、
        dr=30.9 的。所以先粗扫定位峰，再在峰附近精修。

        圆心同样是"粗网格定位 + 细网格复核"：每个半径都扫全细网格实测
        100 ms+/帧，粗→细能压到约一半且终值不变。
        """
        offs = np.arange(-reach, reach + 1e-6, step, dtype=np.float32)
        if offs.size == 0:
            return (0.0, float(cx), float(cy), float(r_lo))
        grid_x, grid_y = np.meshgrid(cx + offs, cy + offs, indexing="xy")
        centers = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
        step_count = offs.size

        coarse_step = max(3.0, (r_hi - r_lo) / 8.0)
        coarse_radii = np.arange(r_lo, r_hi + 1e-6, coarse_step, dtype=np.float32)
        # 先在**粗圆心网格**上定位（圆心对分数的影响是平滑的），再在最好
        # 圆心附近用细网格复核。反过来（每个半径都扫全细网格）实测 100 ms+。
        coarse_centers = centers[:: max(1, step_count // 9)]
        coarse: list[tuple[float, float, float, float]] = []
        for radius in coarse_radii:
            scores = _ring_scores(gx, gy, edges, coarse_centers, float(radius))
            idx = int(np.argmax(scores))
            coarse.append((float(scores[idx]),
                           float(coarse_centers[idx][0]),
                           float(coarse_centers[idx][1]), float(radius)))
        if not coarse:
            return (0.0, float(cx), float(cy), float(r_lo))
        best = max(coarse, key=lambda e: e[0])
        if best[0] <= 0:
            return best
        # 细复核：以粗最优圆心为中心、± 2×粗步长 的细网格，半径在峰附近精修
        fine_reach = step * 2.0
        fine_offs = np.arange(-fine_reach, fine_reach + 1e-6,
                              max(1.5, step / 3.0), dtype=np.float32)
        fine_grid_x, fine_grid_y = np.meshgrid(
            best[1] + fine_offs, best[2] + fine_offs, indexing="xy")
        fine_centers = np.stack([fine_grid_x.ravel(), fine_grid_y.ravel()],
                                axis=1)
        fine_lo = max(r_lo, best[3] - coarse_step)
        fine_hi = min(r_hi, best[3] + coarse_step)
        fine_step = coarse_step / 4.0
        for radius in np.arange(fine_lo, fine_hi + 1e-6, fine_step,
                                dtype=np.float32):
            scores = _ring_scores(gx, gy, edges, fine_centers, float(radius))
            idx = int(np.argmax(scores))
            candidate = (float(scores[idx]), float(fine_centers[idx][0]),
                         float(fine_centers[idx][1]), float(radius))
            if candidate[0] > best[0]:
                best = candidate
        return best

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
        # 内部降采样：只影响本插件的工作分辨率，返回的坐标/半径已换算回原图。
        src_h, src_w = frame.shape[:2]
        scale = 1.0
        short = min(src_h, src_w)
        if short > WORK_SHORT_SIDE:
            scale = WORK_SHORT_SIDE / float(short)
            frame = cv2.resize(frame, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
        gray = getattr(ctx, "gray", None) if ctx is not None else None
        if gray is None or gray.shape[:2] != frame.shape[:2]:
            gray = (frame if frame.ndim == 2
                    else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        elif gray is not None and scale != 1.0:
            # ctx.gray 是原图尺寸：这里要的是工作图上的灰度
            gray = (frame if frame.ndim == 2
                    else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        blur = cv2.GaussianBlur(gray, (BLUR_KSIZE, BLUR_KSIZE), 0)
        edges = cv2.Canny(blur, CANNY_LOW, CANNY_HIGH)

        density = edge_density(gray, edges)
        self.last_edge_density = density

        if density < BG_EDGE_DENSITY_MAX:
            self.last_mode = "solid-background"
            out = self._from_solid_background(frame, gray, edges)
            route = (f"纯色背景分支（边缘密度 {density:.3f} < {BG_EDGE_DENSITY_MAX}）")
        else:
            self.last_mode = "textured-background"
            out = self._from_textured_background(frame, gray, edges)
            route = (f"纹理背景分支（边缘密度 {density:.3f} ≥ {BG_EDGE_DENSITY_MAX}）："
                     f"要求高光团 + 围住它的径向边界")

        # 工作图 → 原图：**半径也必须换算**，否则测深会整体错一个比例。
        if scale != 1.0 and out:
            k = 1.0 / scale
            out = [d.scaled(k) for d in out]
        out = self._order_by_continuity(out)
        if not out:
            self.last_error = (
                f"{route} 无候选。门槛：圆度≥{MIN_CIRCULARITY}、"
                f"径向一致性≥{MIN_RADIAL}、梯度符号≥{MIN_SIGN_CONSISTENCY}、"
                f"边缘支持≥{MIN_EDGE_SUPPORT}。"
                "金属球的高光会打断 Canny 闭合轮廓；若球与背景同亮同色，"
                "色差与高光两条线索都不成立，本检测器会如实返回空。")
        return out
