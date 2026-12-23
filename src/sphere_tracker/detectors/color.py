"""颜色分割检测器（HSV 阈值 + 形态学 + 轮廓打分）。

## 三条入口（2026-11-06 补齐）

| 入口 | 怎么触发 | 色相从哪来 | 保证什么 |
| ---- | -------- | ---------- | -------- |
| 预设 | `--preset red_ball` / 默认白球 | `COLOR_PRESETS` 硬编码 | 球色已知且背景可分时最快 |
| 自动 | `--preset auto` | 画面主色（不需要点选） | 不知道球色也能起步 |
| 点选 | `seed(x, y, r)` | 点击点周围的一圈像素 | **种子帧一定有 Detection** |

## 为什么点选后必须"一定识别到"

种子不是"给个大概位置"，而是用户的声明：**这个位置、这个半径就是球**。
所以：

1. 种子帧先从点击点周围取色（`_seed_ranges`），把球的真实 HSV 区间测出来 ——
   这解决了"预设不匹配 → 静默 0 检出"（B-175 的另一半）；
2. 半径带锚在种子半径上，只接受 `[0.6, 1.7]×seed_r` 的候选；
3. 种子帧如果颜色分割一个候选都没给出，**直接用种子本身作为 Detection**
   （`extra["seed_anchor"]`）—— 用户点过的地方不允许报"没看见"；
4. 之后每一帧若颜色分割失败，就沿"上一帧位置 + 速度"用亚像素射线找球缘
   （`extra["edge_follow"]`）。任何球都有边缘，这一路不依赖颜色可分。
5. 取色结果先过质量护栏（`_seed_ranges_verdict`）：判"落在背景/区间过宽"时
   **不采用**，原因写进 `last_error` 与 `_diag`，并回落到预设/auto。点选语义是
   "这里有一颗球"，不是"照抄这里的颜色"—— 球心喂到球不在的帧上时，照抄只会
   把背景色当球色，然后返回点选锚点冒充检出（2026-11-15 修）。

## 多候选时选谁（B-176）

同色干扰物的四项形状得分可以**逐位相同**，`detections[0]` 由扫描顺序决定。
所以候选先按分数筛出"并列第一档"（≥ 最高分 × 0.92），再取离
"上一帧位置 + 速度"最近的那个。分差明显时仍以分数为准，避免为了连续性
把明显更好的候选换掉。
"""

from __future__ import annotations

import cv2
import math
import numpy as np

from .base import BaseDetector
from .. import _native_core
from ..config import AUTO_PRESET, ColorConfig, DetectorConfig
from ..geometry import (
    contour_circularity,
    fit_circle_robust,
    radial_consistency,
    refine_circle_subpixel,
    refine_circle_subpixel_checked,
)
from ..lighting import LightingAnalyzer, adapt_hsv_ranges, apply_wb_gain_bgr
from ..types import Detection

#: 自动取色的分析宽度。只用于**选区间**，真正的检测仍在原分辨率上做。
_AUTO_WIDTH = 480
#: 判"掩膜把背景也吃进来了"的覆盖率。40% 是经验值：一个球占画面 40% 以上时
#: 它已经不是"小目标"，而那正是颜色阈值失效的典型形态（纯色墙/桌布）。
_MASK_COVER_WARN = 0.40
#: 自动取色时"背景被吃进来"的扣分。不是硬拒绝 —— 球贴得很近时覆盖率也可能高，
#: 但同分情况下应优先选更"紧"的区间。
_COVER_PENALTY = 0.55

#: 原生多区间核的附加形状证据是否参与判定（v6）。
#: 原生核能给出 bbox 长宽比与 bbox 填充率，这两项是 OpenCV 轮廓路线的
#: `contour_circularity` / `minEnclosingCircle` 填充率的廉价替代；阈值刻意宽，
#: 只挡明显不像球的粘连团块，真正的形状门仍是 `min_circularity` + 打分。
_NATIVE_SHAPE_GATE = True

#: 种子取色的质量护栏（2026-11-15）。`_init_seed_ranges` 以前只判"取到像素没有"，
#: 于是把球心喂给**球不在画面**的帧时，会静默把背景当球色。实测同一会话
#: （`data/stereo/parallel/20261111-153857`，`seed_frame=40`，球心 954.9,1034.6，
#: 半径 24.6）：
#:
#:   · 帧 40（球在）：两段红 `[H146~179 S≥41 V≥67; H0~8 S≥41 V≥67]`，
#:     球外邻环同色占比 **0.0001**、整帧 **0.012**，真检出 score 0.889；
#:   · 帧 0/151/301（球不在）：单段 `[H20~110 S≥2 V≥117]` / `[H14~110 S≥4 V≥117]` /
#:     `[H16~108 S≥3 V≥142]`，S 下界 2/4/3，球外邻环占比 **0.83/0.96/0.94**、
#:     整帧 **0.647/0.749/0.693**，返回 n=1、score=1.000 的**种子锚点**冒充检出。
#:
#: 两条判据都必须是**组合条件**：单看"色相跨度宽"会误伤白球（白光无色相先验），
#: 单看"S 下界低"会误伤白球/浅色球，单看"整帧覆盖高"会因画面里别的同色物体误伤。
_SEED_ANNULUS_LO = 1.35          # 邻环内径 ×种子半径（球缘在 1.0r，这个环已在球外）
_SEED_ANNULUS_HI = 2.50          # 邻环外径 ×种子半径
_SEED_ANNULUS_COVER_MAX = 0.35   # 邻环同色 >35% → 背景（实测 0.0001 vs 0.83~0.96）
_SEED_ANNULUS_MIN_PIXELS = 64    # 邻环太小（球极小/贴边）就不判，宁可放过不可误伤
_SEED_FLAT_HUE_SPAN = 70         # 单段色相跨度 ≥70（≈1/3 色环）＝ 没有色相先验
_SEED_FLAT_S_MAX = 8             # 且 S 下界 ≤8（几乎无彩）—— 背景 2/3/4，红球 41
_SEED_FRAME_COVER_MAX = 0.20     # 且无彩宽区间吃掉整帧 >20%（实测 0.647~0.749 vs 0.012）


# --------------------------------------------------------------------------- #
# 纯函数：HSV 区间估计（可在无检测器的情况下单独测）
# --------------------------------------------------------------------------- #
def _ranges_from_config(c: ColorConfig) -> list[tuple[np.ndarray, np.ndarray]]:
    """把 `ColorConfig` 的两个区间整理成统一的 ``[(lower, upper), ...]``。"""
    out = [(np.array(c.hsv_lower, dtype=np.uint8),
            np.array(c.hsv_upper, dtype=np.uint8))]
    if c.use_second_range:
        out.append((np.array(c.hsv_lower2, dtype=np.uint8),
                    np.array(c.hsv_upper2, dtype=np.uint8)))
    return out


def _infer_preset_name(c: ColorConfig) -> str | None:
    """从 ColorConfig 的 HSV 区间反推预设名（供自适应调整区分白球 / 彩球）。

    不是预设（手工标定区间）时若呈"低饱和 + 高亮度"特征仍按白球处理，
    否则返回 ``None``（按彩色球规则）。
    """
    try:
        for name in ColorConfig.preset_names():
            ref = ColorConfig.preset(name)
            if (list(c.hsv_lower) == list(ref.hsv_lower)
                    and list(c.hsv_upper) == list(ref.hsv_upper)
                    and bool(c.use_second_range) == bool(ref.use_second_range)):
                if (not c.use_second_range
                        or (list(c.hsv_lower2) == list(ref.hsv_lower2)
                            and list(c.hsv_upper2) == list(ref.hsv_upper2))):
                    return name
        if len(c.hsv_upper) >= 2 and len(c.hsv_lower) >= 2:
            if int(c.hsv_upper[1]) <= 110 and int(c.hsv_lower[1]) <= 5:
                return "white_ball"
    except (TypeError, ValueError, AttributeError):
        pass
    return None


def _safe_morph_ksize(k) -> int:
    """把配置里的开/闭核大小规整成非负整数；<3 / NaN / 非法值一律按 0（跳过）。"""
    if isinstance(k, bool):
        return 0
    try:
        f = float(k)
    except (TypeError, ValueError, OverflowError):
        return 0
    if not math.isfinite(f) or f < 3.0:
        return 0
    try:
        ki = int(f)
    except (ValueError, OverflowError):
        return 0
    if float(ki) != f:
        return 0
    return ki


def _morph_cleanup(mask: np.ndarray, *, open_ksize, close_ksize) -> np.ndarray:
    """ELLIPSE 开/闭运算（v8：优先 Rust 逐位等价融合核，不支持时回退 OpenCV）。"""
    ok = _safe_morph_ksize(open_ksize)
    ck = _safe_morph_ksize(close_ksize)
    if ok < 3 and ck < 3:
        return mask
    if (isinstance(mask, np.ndarray) and mask.ndim == 2
            and mask.dtype == np.uint8 and mask.size > 0):
        native = _native_core.binary_morph_open_close(
            mask, _native_core.MORPH_SHAPE_ELLIPSE, ok, ck)
        if native is not None:
            return native
    if ok >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    if ck >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def _frame_problem(frame) -> str:
    """检测输入合法性（坏帧返回原因，绝不把异常抛给主循环）。"""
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


def _ranges_problem(ranges) -> str:
    """校验 HSV 区间列表（空列表 = 合法但无匹配；坏区间返回原因）。"""
    if not ranges:
        return ""
    try:
        if len(ranges) > 64:
            return "HSV 区间过多"
        for idx, pair in enumerate(ranges):
            lower, upper = pair
            lo = np.asarray(lower).reshape(-1)
            hi = np.asarray(upper).reshape(-1)
            if lo.size < 3 or hi.size < 3:
                return f"HSV 区间[{idx}] 长度不足 3"
            # 整数/布尔数组天然有限，避免每帧为预设区间分配 float64 副本。
            for arr in (lo[:3], hi[:3]):
                kind = arr.dtype.kind
                if kind in "biu":
                    continue
                if kind == "f":
                    if not bool(np.all(np.isfinite(arr))):
                        return f"HSV 区间[{idx}] 含 NaN/Inf"
                    continue
                vals = arr.astype(np.float64)
                if not bool(np.all(np.isfinite(vals))):
                    return f"HSV 区间[{idx}] 含 NaN/Inf"
    except Exception as exc:  # noqa: BLE001
        return f"HSV 区间格式非法：{exc}"
    return ""


def _gray_crop_for_refine(frame: np.ndarray, cx: float, cy: float,
                          radius: float, search: float = 2.5):
    """只对圆周围的 ROI 转灰度（替代全帧 BGR2GRAY，像素值逐位一致）。

    `refine_circle_subpixel*` 只读取半径 `radius + search + 4` 以内的像素；
    多留 2 px 余量后裁出的灰度片与原全帧灰度图在该圆邻域内逐位相同。
    """
    h, w = frame.shape[:2]
    pad = float(radius) + float(search) + 4.0 + 2.0
    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(pad)):
        return None
    x0 = max(0, int(math.floor(cx - pad)))
    y0 = max(0, int(math.floor(cy - pad)))
    x1 = min(w, int(math.ceil(cx + pad)) + 1)
    y1 = min(h, int(math.ceil(cy + pad)) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return gray, x0, y0


def _mask_from_ranges(hsv: np.ndarray, ranges, *, open_ksize: int,
                      close_ksize: int) -> np.ndarray:
    """按若干段 HSV 区间建掩膜，再做开/闭运算。"""
    ranges = list(ranges)
    if not ranges:
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    else:
        first_lo, first_hi = ranges[0]
        mask = cv2.inRange(hsv, first_lo, first_hi)
        for lower, upper in ranges[1:]:
            mask |= cv2.inRange(hsv, lower, upper)
    return _morph_cleanup(mask, open_ksize=open_ksize, close_ksize=close_ksize)


def _native_hsv_ranges(ranges) -> list[tuple[int, int, int, int, int, int]] | None:
    """``[(lower, upper), ...]`` → 原生核的 6 元组；格式不支持时返回 ``None``。

    原生核只认 3 元 ``(h, s, v)`` 三元组（与 ``cv2.inRange`` 的参数一一对应），
    最多 8 段；超出就是"不支持"，由调用方回退 OpenCV，绝不截断丢段。
    """
    if not ranges or len(ranges) > 8:
        return None
    out: list[tuple[int, int, int, int, int, int]] = []
    for lower, upper in ranges:
        lo = np.asarray(lower).reshape(-1)
        hi = np.asarray(upper).reshape(-1)
        if lo.size < 3 or hi.size < 3:
            return None
        out.append((
            int(lo[0]), int(hi[0]),
            int(lo[1]), int(hi[1]),
            int(lo[2]), int(hi[2]),
        ))
    return out


def _base_mask_from_frame(frame: np.ndarray, ranges) -> np.ndarray:
    """BGR 帧 → HSV 阈值掩膜（**不含**开/闭运算）。

    v7：优先走原生融合核 ``sm_color_hsv_mask_multi``（逐位等于
    ``cvtColor`` + ``inRange`` + OR，但不在 Python 侧分配 6 MB 的 HSV 中转
    缓冲，且按行并行）。DLL 缺失 / 区间格式不支持 / 非 3 通道输入时透明回退
    到原来的 OpenCV 路径。
    """
    spec = _native_hsv_ranges(ranges)
    if spec is not None:
        native = _native_core.color_hsv_mask_multi(frame, spec)
        if native is not None:
            return native
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    ranges_list = list(ranges)
    if not ranges_list:
        return np.zeros(hsv.shape[:2], dtype=np.uint8)
    first_lo, first_hi = ranges_list[0]
    mask = cv2.inRange(hsv, first_lo, first_hi)
    for lower, upper in ranges_list[1:]:
        mask |= cv2.inRange(hsv, lower, upper)
    return mask


def _mask_from_frame(frame: np.ndarray, ranges, *, open_ksize: int,
                     close_ksize: int) -> np.ndarray:
    """:func:`_mask_from_ranges` 的"从 BGR 帧直接建"版本（省掉调用方的 cvtColor）。"""
    if not ranges:
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    else:
        mask = _base_mask_from_frame(frame, ranges)
        if isinstance(mask, np.ndarray) and mask.size > 0 and cv2.countNonZero(mask) == 0:
            return mask          # 空掩膜做开/闭运算恒为空：省掉整帧形态学
    return _morph_cleanup(mask, open_ksize=open_ksize, close_ksize=close_ksize)


def _wb_ranges_u8(ranges) -> np.ndarray | None:
    """``[(lower, upper), ...]`` → ``n*6`` uint8 布局 [h_lo,s_lo,v_lo,h_hi,s_hi,v_hi]。"""
    if not ranges or len(ranges) > 8:
        return None
    vals: list[int] = []
    for lower, upper in ranges:
        lo = np.asarray(lower).reshape(-1)
        hi = np.asarray(upper).reshape(-1)
        if lo.size < 3 or hi.size < 3:
            return None
        vals.extend((
            int(lo[0]) & 0xFF, int(lo[1]) & 0xFF, int(lo[2]) & 0xFF,
            int(hi[0]) & 0xFF, int(hi[1]) & 0xFF, int(hi[2]) & 0xFF,
        ))
    try:
        return np.ascontiguousarray(np.array(vals, dtype=np.uint8))
    except (TypeError, ValueError, OverflowError):
        return None


def _mask_from_frame_wb(frame: np.ndarray, ranges, wb_gains,
                        *, open_ksize: int, close_ksize: int) -> np.ndarray:
    """WB 增益 + HSV N 段掩膜（v11 融合核：零全帧 WB BGR 拷贝）。

    白平衡增益与形态学均与旧路径逐位一致：优先走原生融合核
    ``sm_adaptive_wb_hsv_mask_u8``（无 WB 时增益取 1.0/1.0/1.0，仍比
    ``color_hsv_mask_multi`` 快约 0.5 ms/720p，且掩膜逐位相同）；
    DLL 缺失 / 不支持时回退到 ``apply_wb_gain_bgr`` + ``_mask_from_frame``。
    """
    if ranges:
        spec = _wb_ranges_u8(ranges)
        if spec is not None:
            if wb_gains is not None:
                gb, gg, gr = (float(wb_gains[0]), float(wb_gains[1]),
                              float(wb_gains[2]))
            else:
                gb, gg, gr = 1.0, 1.0, 1.0
            try:
                native = _native_core.adaptive_wb_hsv_mask_u8(
                    frame, gb, gg, gr, spec)
            except Exception:                                   # noqa: BLE001
                native = None
            if native is not None:
                return _morph_cleanup(native, open_ksize=open_ksize,
                                      close_ksize=close_ksize)
    if wb_gains is not None:
        frame = apply_wb_gain_bgr(frame, wb_gains)
    return _mask_from_frame(frame, ranges, open_ksize=open_ksize,
                            close_ksize=close_ksize)


#: 局部遮挡球恢复的填充率区间上界：允许 0.46~1.0 全范围。
#: 不能只放到 0.72：真球帧会出现 fill≥0.72 但径向一致性略低于 0.90、正常
#: `_score_candidate` 直接给 0 分的情况；此前它们反而进不了这里，而遮挡更重、
#: fill<0.72 的帧却能经 `_partial_candidate` 过门（非单调悬崖）。
#: helper 仍靠反方块/反长条硬守卫（aspect/rect_extent/radial）挡死矩形；
#: 调用方仍先用 `self.cfg.min_fill_ratio` 判定"正常形状门没放行"，再交给这里复核。
_PARTIAL_OCCLUSION_MAX_FILL = 1.0


def _is_partial_occlusion_sphere(
    pts, area, circ, fill, cx, cy, r_fit, radial, *,
    rmin, rmax, min_circ, prev_center=None, prev_radius=None, gap=1,
) -> bool:
    """判断低填充率候选是不是「局部被遮挡的球弧」。

    真实视频里球下缘会被轨道侧壁挡住或陷进阴影，外接圆填充率掉到
    ``0.46`` 以上；此外真球也会出现填充率已 ``>=0.72`` 但径向一致性略低于
    ``min_radial_consistency`` 而被正常打分判 0 的非单调情况。因此填充率区间
    放宽到 ``0.46~1.0``，但方块虽然填充率也只有 ``~0.61``，它的旋转外接矩形
    占比 ``rect_extent`` 接近 1.0。这里仍用**反方块/反长条硬守卫**把矩形挡死，
    再按"有上一帧位置可续"与"冷启动/丢帧重捕"两档恢复真实球。

    纯函数：只读输入，不改检测器状态；任何非法/非有限输入一律返回 ``False``。
    """
    try:
        p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    except (TypeError, ValueError, OverflowError):
        return False
    if p.shape[0] < 5:
        return False
    try:
        finite_scalars = all(
            math.isfinite(float(v)) for v in
            (area, circ, fill, cx, cy, r_fit, radial, rmin, rmax, min_circ)
        )
    except (TypeError, ValueError, OverflowError):
        return False
    if not finite_scalars:
        return False
    if not (0.46 <= float(fill) <= _PARTIAL_OCCLUSION_MAX_FILL):
        return False
    if float(circ) < max(0.50, float(min_circ) - 0.05):
        return False
    try:
        (_, _), r_enc = cv2.minEnclosingCircle(p)
        rw, rh = (float(v) for v in cv2.minAreaRect(p)[1])
    except cv2.error:
        return False
    if not (math.isfinite(r_enc) and r_enc > 0.0
            and float(rmin) <= r_enc <= float(rmax)):
        return False
    if not (math.isfinite(rw) and math.isfinite(rh) and rw > 0.0 and rh > 0.0):
        return False
    if max(rw, rh) / min(rw, rh) > 1.75:
        return False
    rect_extent = float(area) / float(rw * rh)
    if not math.isfinite(rect_extent) or rect_extent > 0.86:
        return False
    if not (float(rmin) <= float(r_fit) <= float(rmax)):
        return False
    if not (math.isfinite(float(radial)) and float(radial) >= 0.80):
        return False

    if (prev_center is not None and prev_radius is not None
            and int(gap) <= 5):
        try:
            pr = float(prev_radius)
            px, py = float(prev_center[0]), float(prev_center[1])
        except (TypeError, ValueError, IndexError, OverflowError):
            return False
        if not (math.isfinite(pr) and pr > 0.0
                and math.isfinite(px) and math.isfinite(py)):
            return False
        if not (0.60 * pr <= float(r_fit) <= 1.50 * pr):
            return False
        if math.hypot(float(cx) - px, float(cy) - py) > max(5.0 * pr, 120.0):
            return False
        return bool(float(fill) >= 0.46 and float(radial) >= 0.80)

    # 冷启动 / 丢帧超过 5 帧后的重捕：条件更严，且仍要过上面的反方块硬守卫。
    return bool(float(fill) >= 0.52 and float(circ) >= 0.60
                and float(radial) >= 0.84)


def circular_hue_interval(hues: np.ndarray, margin: int = 0) -> list[tuple[int, int]]:
    """把一堆色相压成**最少段**的闭区间，自动处理红色跨 0°。

    做法：排序后复制一份 +180 的序列，找"覆盖 95% 样本的最短弧"。返回的区间
    已含 ``margin`` 外扩；跨越 0° 时拆成两段（OpenCV 的 H 是 0..179 的环）。
    """
    vals = np.sort(np.asarray(hues, dtype=np.int64).ravel() % 180)
    n = int(vals.size)
    if n == 0:
        return []
    k = max(1, int(round(0.95 * n)))
    ext = np.concatenate([vals, vals + 180])
    best_w = 10 ** 9
    best_start = 0
    for i in range(n):
        w = int(ext[i + k - 1] - ext[i])
        if w < best_w:
            best_w, best_start = w, int(ext[i])
    if best_w >= 170:                       # 几乎整圈 → 不要假装有色相先验
        return [(0, 179)]
    width = best_w + 2 * int(margin)
    start = best_start - int(margin)
    lo, hi = start, start + width
    if lo < 0 and hi < 180:
        return [(0, hi), (lo + 180, 179)]
    if hi >= 180 and lo >= 0:
        return [(lo, 179), (0, hi - 180)]
    if lo < 0 and hi >= 180:
        return [(0, 179)]
    return [(lo, hi)]


def hsv_ranges_from_pixels(pixels: np.ndarray, *,
                           margin_h: int = 6,
                           margin_sv: int = 22) -> list[tuple[np.ndarray, np.ndarray]]:
    """一组 HSV 像素 → 若干段可直接喂给 ``cv2.inRange`` 的区间。

    H 用 :func:`circular_hue_interval`（95% 分位，抗高光/阴影的少量离群）；
    S/V 只取**下界**（低分位减余量），上界一律 255 —— 球面明暗差本来就大，
    压上界只会把亮侧切掉。
    """
    px = np.asarray(pixels, dtype=np.uint8).reshape(-1, 3)
    if px.shape[0] < 8:
        return []
    hues = px[:, 0]
    s_lo = max(0, int(np.percentile(px[:, 1], 5)) - int(margin_sv))
    v_lo = max(0, int(np.percentile(px[:, 2], 5)) - int(margin_sv))
    out = []
    for h_lo, h_hi in circular_hue_interval(hues, margin_h):
        out.append((np.array([h_lo, s_lo, v_lo], dtype=np.uint8),
                    np.array([h_hi, 255, 255], dtype=np.uint8)))
    return out


def dominant_hsv_ranges(frame: np.ndarray, *,
                        margin_h: int = 6,
                        margin_sv: int = 22) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """从整幅画面估"主色"的 HSV 区间；没有足够彩色像素时返回 ``None``。

    只看**有饱和度**的像素（S≥60）：白墙/灰地/黑背景的 S 很低，天然被排除。
    色相直方图按 S 加权后找峰，再向两侧扩到峰值的 1/4 —— 这样同一种颜色的
    明暗变化会落在同一段里，而"另一个颜色的物体"不会。

    这是 ``--preset auto`` 的核心：不需要点选，也不需要事先知道球色。
    """
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    scale = min(1.0, _AUTO_WIDTH / float(max(w, 1)))
    small = frame if scale >= 1.0 else cv2.resize(
        frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    sel = (sat >= 60) & (val >= 40)
    total = float(sel.size)
    if float(np.count_nonzero(sel)) < max(64.0, 0.002 * total):
        return None

    hues = hsv[:, :, 0][sel].astype(np.int64)
    weights = sat[sel].astype(np.float64) / 255.0
    hist = np.bincount(hues, weights=weights, minlength=180).astype(np.float64)
    # 环形平滑：一个色相单独一根柱可能是噪声，要看邻域
    kernel = np.ones(5, dtype=np.float64) / 5.0
    smooth = np.convolve(np.concatenate([hist[-2:], hist, hist[:2]]),
                         kernel, mode="same")[2:182]
    peak = int(np.argmax(smooth))
    if smooth[peak] <= 1e-9:
        return None
    lo, hi = peak, peak
    for _ in range(90):
        left = smooth[(lo - 1) % 180]
        right = smooth[(hi + 1) % 180]
        if left < 0.25 * smooth[peak] and right < 0.25 * smooth[peak]:
            break
        if left >= right and left >= 0.25 * smooth[peak]:
            lo = (lo - 1) % 180
        elif right >= 0.25 * smooth[peak]:
            hi = (hi + 1) % 180
        else:
            break
        if (hi - lo) % 180 > 70:            # 扩太宽 = 没有明确的"主色"
            return None
    in_hue = np.zeros(180, dtype=bool)
    idx = lo
    while True:
        in_hue[idx] = True
        if idx == hi:
            break
        idx = (idx + 1) % 180
    picks = in_hue[hues] & (sat[sel] >= 40) & (val[sel] >= 30)
    px = hsv[sel][picks]
    return hsv_ranges_from_pixels(px, margin_h=margin_h, margin_sv=margin_sv)


# --------------------------------------------------------------------------- #
class ColorBlobDetector(BaseDetector):
    """HSV 阈值分割 + 形态学 + 轮廓圆度筛选。

    这是"传统方法"里性价比最高的方案：只要球的颜色和背景能分开，
    它的速度和精度都远超 Canny / 霍夫圆，而且天然给出球的边缘轮廓。
    """

    def requires_full_gray(self, need_mask: bool = False) -> bool:
        """The color path can refine inside its ROI without a full-frame gray copy."""
        return (need_mask or self.cfg.color.mode == "auto" or
                (self._seed is not None and self._seed_ranges is None))

    name = "color"

    def __init__(self, cfg: DetectorConfig) -> None:
        super().__init__(cfg)
        self._last_mask: np.ndarray | None = None
        self.last_error = ""
        self.last_warning = ""
        self._diag: dict = {}
        # ---- 人工种子 ----
        self._seed: tuple[float, float, float] | None = None
        self._seed_frame = 0
        self._seed_ranges: list[tuple[np.ndarray, np.ndarray]] | None = None
        # 取色判"不可信"后**只试一次**：否则每帧都会拿球已经离开的种子位置重新
        # 取色，永远在背景上取，日志刷屏、还可能某个巧合帧把背景色当球色收下。
        self._seed_rejected = False
        self._seed_reject_note = ""
        self._frame_idx = -1
        self._anchor_done = False
        # ---- 帧间一致性 ----
        self._prev_center: tuple[float, float] | None = None
        self._prev_radius: float | None = None
        self._prev_frame_idx: int | None = None
        self._vel = (0.0, 0.0)
        # ---- 自动取色 ----
        self._auto_ranges: list[tuple[np.ndarray, np.ndarray]] | None = None
        self._auto_name = ""
        self._auto_at = -(10 ** 9)
        self._auto_misses = 0
        # v9：最近一次 _detect_from_ranges 的掩膜非零像素数（原生 blob 核
        # 单遍返回，省掉 _diagnose / _select_auto 里的二次 countNonZero）。
        self._last_nz: int | None = None
        # 稳态热路径缓存：配置校验结果 / 固定预设区间 / ROI 亚像素修正量
        # （跟踪期 8 帧刷新一次，避免每帧重复校验与小片 cvtColor+refine）。
        self._config_cache = None
        self._ranges_cache = None
        self._validated_ranges = None
        self._refine_corr: tuple[float, float, float] | None = None
        self._refine_skip = 0
        # 无 ctx（直接调用 detect(frame)）时的本机光照估计器；pipeline 路径
        # 总是通过 ctx.lighting 提供，这里不会被使用。
        self._local_lighting = LightingAnalyzer()

    # ------------------------------------------------------------------
    def seed(self, x: float, y: float, radius: float, frame_index: int = 0) -> None:
        """人工种子。**第 frame_index 帧**从点击点周围取色，之后按半径带跟踪。

        与 `SpecularBallDetector.seed` 同签名，所以两个 app 的种子传递逻辑
        不用分支（`hasattr(detector, "seed")` 即可）。
        """
        self._seed = (float(x), float(y), float(radius))
        self._seed_frame = max(0, int(frame_index))
        self._frame_idx = -1
        self._seed_ranges = None
        self._seed_rejected = False
        self._seed_reject_note = ""
        self._anchor_done = False
        self._prev_center = None
        self._prev_radius = None
        self._prev_frame_idx = None
        self._vel = (0.0, 0.0)
        self._refine_corr = None
        self._refine_skip = 0
        self.last_error = ""

    def reset(self) -> None:
        """换源时重置状态，但**保留**人工种子（与 specular 的约定一致）。"""
        self._frame_idx = -1
        self._seed_ranges = None
        # 换了源就该允许重试取色：上一段视频里"球不在那一帧"不代表这一段也是。
        self._seed_rejected = False
        self._seed_reject_note = ""
        self._anchor_done = False
        self._prev_center = None
        self._prev_radius = None
        self._prev_frame_idx = None
        self._vel = (0.0, 0.0)
        self._auto_ranges = None
        self._auto_name = ""
        self._auto_at = -(10 ** 9)
        self._auto_misses = 0
        self._refine_corr = None
        self._refine_skip = 0
        self._local_lighting.reset()

    # ------------------------------------------------------------------
    def _adaptive_lighting_enabled(self) -> bool:
        adaptive = True
        if hasattr(self.cfg, "adaptive_lighting"):
            adaptive = bool(self.cfg.adaptive_lighting)
        return adaptive

    def _resolve_lighting(self, frame: np.ndarray, ctx):
        """取当前帧光照画像：优先 ctx.lighting；仅 ctx=None 时本机采样。

        FusionDetector 会把 ``gray`` 挂到派生的共享 ctx 上；对原本就是
        ``ctx=None`` 的独立调用，它带 ``_preserve_local_lighting=True``，
        这里继续走本机 EMA 分析器，行为与直接 ``detect(frame)`` 逐项一致。
        """
        if not self._adaptive_lighting_enabled():
            return None
        if ctx is not None and not getattr(
                ctx, "_preserve_local_lighting", False):
            return getattr(ctx, "lighting", None)
        return self._local_lighting.analyze(frame)

    def _wb_gains_for(self, lighting):
        """color_cast 且增益偏离 1.0 超过 0.02 时返回 (gb, gg, gr)，否则 None。"""
        if lighting is None:
            return None
        if str(getattr(lighting, "regime", "normal") or "normal") != "color_cast":
            return None
        try:
            gains = [float(g) for g in lighting.wb_gains]
        except (TypeError, ValueError, OverflowError, AttributeError):
            return None
        if len(gains) < 3:
            return None
        if not all(math.isfinite(g) and g > 0.0 for g in gains[:3]):
            return None
        gb, gg, gr = gains[0], gains[1], gains[2]
        if abs(gb - 1.0) <= 0.02 and abs(gg - 1.0) <= 0.02 and abs(gr - 1.0) <= 0.02:
            return None
        return (gb, gg, gr)

    def _wb_frame_for(self, frame: np.ndarray, lighting):
        """兼容辅助：color_cast 时返回白平衡后的帧（主路径已改用融合掩膜核）。"""
        gains = self._wb_gains_for(lighting)
        if gains is None:
            return frame
        return apply_wb_gain_bgr(frame, gains)

    def _adapt_ranges_for(self, ranges, lighting):
        """非 normal 光照下自适应 HSV 区间；normal / 无画像时原样返回。"""
        if lighting is None or not ranges:
            return ranges
        if getattr(lighting, "regime", "normal") == "normal":
            return ranges
        preset = _infer_preset_name(self.cfg.color)
        return adapt_hsv_ranges(ranges, lighting, preset=preset)

    # ------------------------------------------------------------------
    def _config_key(self):
        """配置指纹（不可哈希/非法时返回 None，走原审计路径）。"""
        cfg = self.cfg
        c = cfg.color
        return (
            cfg.min_radius, cfg.max_radius, cfg.min_circularity,
            cfg.min_fill_ratio, cfg.min_score, cfg.subpixel_refine,
            cfg.subpixel_rays,
            c.seed_radius_lo, c.seed_radius_hi, c.seed_gate_ratio,
            c.seed_gate_min_px, c.seed_sample_lo, c.seed_sample_hi,
            c.mode, tuple(c.hsv_lower), tuple(c.hsv_upper),
            bool(c.use_second_range), tuple(c.hsv_lower2),
            tuple(c.hsv_upper2),
        )

    def _config_problem(self) -> str:
        """配置合法性审计：NaN/Inf/倒挂阈值/非法种子参数返回原因（不抛异常）。"""
        cfg = self.cfg
        try:
            ck = self._config_key()
        except (TypeError, ValueError, AttributeError):
            ck = None
        if ck is not None and self._config_cache is not None:
            try:
                if self._config_cache == ck:
                    return ""
            except (TypeError, ValueError):
                pass
        try:
            mr = float(cfg.min_radius)
            xr = float(cfg.max_radius)
            if not (math.isfinite(mr) and math.isfinite(xr)) or mr <= 0.0 or xr < mr:
                return (f"检测器配置无效：min_radius={cfg.min_radius!r}, "
                        f"max_radius={cfg.max_radius!r}")
            for name in ("min_circularity", "min_fill_ratio", "min_score"):
                val = float(getattr(cfg, name))
                if not math.isfinite(val):
                    return f"检测器配置无效：{name}={val!r}（需要有限数）"
            if cfg.subpixel_refine:
                rays = cfg.subpixel_rays
                if isinstance(rays, bool):
                    return "检测器配置无效：subpixel_rays"
                rays_f = float(rays)
                rays_i = int(rays_f)
                if not math.isfinite(rays_f) or rays_i < 3 or float(rays_i) != rays_f:
                    return f"检测器配置无效：subpixel_rays={rays!r}"
            c = cfg.color
            for name in ("seed_radius_lo", "seed_radius_hi", "seed_gate_ratio",
                         "seed_gate_min_px", "seed_sample_lo", "seed_sample_hi"):
                val = float(getattr(c, name))
                if not math.isfinite(val):
                    return f"颜色配置无效：{name}={val!r}（需要有限数）"
            if float(c.seed_radius_lo) <= 0.0 or float(c.seed_radius_hi) <= 0.0:
                return "颜色配置无效：seed_radius_lo/hi 必须为正数"
            if c.mode != "auto":
                for name in ("hsv_lower", "hsv_upper"):
                    arr = np.asarray(getattr(c, name), dtype=np.float64).reshape(-1)
                    if arr.size < 3 or not bool(np.all(np.isfinite(arr))):
                        return f"颜色配置无效：{name} 需要 3 个有限数"
        except (TypeError, ValueError, OverflowError, AttributeError) as exc:
            return f"检测器配置无效：{exc}"
        if ck is not None:
            self._config_cache = ck
        return ""

    # ------------------------------------------------------------------
    # 取色区间
    # ------------------------------------------------------------------
    def _effective_ranges(self):
        if self._seed_ranges is not None:
            return self._seed_ranges
        if self.cfg.color.mode == "auto":
            return self._auto_ranges
        c = self.cfg.color
        try:
            key = (tuple(c.hsv_lower), tuple(c.hsv_upper),
                   bool(c.use_second_range), tuple(c.hsv_lower2),
                   tuple(c.hsv_upper2))
        except (TypeError, ValueError, AttributeError):
            return _ranges_from_config(c)
        cached = self._ranges_cache
        if cached is not None:
            try:
                if cached[0] == key:
                    return cached[1]
            except (TypeError, ValueError):
                pass
        ranges = _ranges_from_config(c)
        self._ranges_cache = (key, ranges)
        return ranges

    def _seed_ranges_verdict(self, frame: np.ndarray, ranges):
        """判「这次取色像不像一颗球」：``None`` = 通过，否则 ``(code, note, stats)``。

        只看**颜色分布**，不做形状判断（形状是 `_detect_from_ranges` 的事）。
        两条判据都是组合条件 —— 单独任何一条都会误伤白球/浅色球：

        A. **球外邻环被同色占满**（`[1.35r, 2.5r]` 里同色像素 > 35%）。球不会把
           自己周围也染成同色；帧 40 实测 0.0001，背景帧 0.83~0.96。球与背景本来
           同色时也会落在这一条上 —— 那种场景颜色分割本来就分不开，文案里说清楚。
        B. **单段 + 色相跨度 ≥70 + S 下界 ≤8 + 整帧 >20%**。无彩色背景的典型形态：
           色相没有先验、饱和度几乎没有、还占住大半画面。帧 40 是两段且 S 下界 41
           （不满足前两项）；合成白球是 V 下界 213 把背景挡在区间外（不满足第二、
           四项，实测邻环 0.0000、整帧 0.0000），所以都不会被这条误伤。

        `stats` 里的数字全部进 `_diag`，供日志排查（阈值怎么定的见模块顶部常量）。
        """
        c = self.cfg.color
        assert self._seed is not None
        sx, sy, sr = self._seed
        h, w = frame.shape[:2]
        mask = _mask_from_frame(frame, ranges, open_ksize=c.open_ksize,
                                close_ksize=c.close_ksize)
        frame_cover = float(cv2.countNonZero(mask)) / float(max(1, mask.size))

        # 邻环只算球心周围 2.5r 的小窗：整幅 hypot 在 1080p 上是无谓开销
        r_out = _SEED_ANNULUS_HI * sr
        bx0 = max(0, int(math.floor(sx - r_out)))
        bx1 = min(w, int(math.ceil(sx + r_out)) + 1)
        by0 = max(0, int(math.floor(sy - r_out)))
        by1 = min(h, int(math.ceil(sy + r_out)) + 1)
        ann_cover = 0.0
        n_ann = 0
        if bx1 - bx0 >= 3 and by1 - by0 >= 3:
            yy, xx = np.ogrid[by0:by1, bx0:bx1]
            rr = np.hypot(xx - sx, yy - sy)
            ann = (rr >= _SEED_ANNULUS_LO * sr) & (rr <= r_out)
            n_ann = int(np.count_nonzero(ann))
            if n_ann > 0:
                ann_cover = (float(np.count_nonzero(mask[by0:by1, bx0:bx1][ann]))
                             / float(n_ann))

        spans = [int(b[0]) - int(a[0]) for a, b in ranges]
        h_span = max(spans) if spans else 0
        s_min = min(int(a[1]) for a, _b in ranges)
        stats = {
            "seed_annulus_cover": round(float(ann_cover), 4),
            "seed_frame_cover": round(float(frame_cover), 4),
            "seed_h_span": int(h_span),
            "seed_s_min": int(s_min),
        }
        if n_ann >= _SEED_ANNULUS_MIN_PIXELS and ann_cover >= _SEED_ANNULUS_COVER_MAX:
            return ("background", (
                f"种子取色落在背景上（或球与背景同色）：球外邻环 "
                f"{_SEED_ANNULUS_LO:.2f}~{_SEED_ANNULUS_HI:.2f}r 里同色像素占 "
                f"{ann_cover:.0%} —— 球不会把自己周围也染成同色。请重新点选球心，"
                f"并确认种子帧号就是球在画面里的那一帧；若球与背景本来就是同一色，"
                f"颜色分割分不开，改用 --preset auto / 几何方法，或换背景"), stats)
        if (len(ranges) == 1 and h_span >= _SEED_FLAT_HUE_SPAN
                and s_min <= _SEED_FLAT_S_MAX and frame_cover > _SEED_FRAME_COVER_MAX):
            return ("overwide", (
                f"种子取色区间过宽：单段色相跨度 {h_span}（整环只有 180）、S 下界只有 "
                f"{s_min}、占整帧 {frame_cover:.0%} —— 这是无彩色背景的形态，不是球色。"
                f"请重新点选球心，或改用 --preset / --preset auto"), stats)
        return None

    def _init_seed_ranges(self, frame: np.ndarray, wb_gains=None) -> None:
        """从点击点周围的**圆环**取色（避开中心高光与外圈混色）。

        取到的区间先过 `_seed_ranges_verdict`：判"不可信"时**不设** `_seed_ranges`
        （于是 `_effective_ranges()` 回落到预设/auto），把原因写进 `_diag` 与
        `last_error`。不静默接受、也不抛异常 —— 质量差不中止程序，但必须说出来。
        """
        if self._seed is None:
            return
        c = self.cfg.color
        sx, sy, sr = self._seed
        h, w = frame.shape[:2]
        x0 = max(0, int(math.floor(sx - sr)))
        x1 = min(w, int(math.ceil(sx + sr)) + 1)
        y0 = max(0, int(math.floor(sy - sr)))
        y1 = min(h, int(math.ceil(sy + sr)) + 1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            return
        patch = frame[y0:y1, x0:x1]
        if wb_gains is not None:
            patch = apply_wb_gain_bgr(patch, wb_gains)
        crop = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        yy, xx = np.ogrid[:crop.shape[0], :crop.shape[1]]
        rr = np.hypot(xx - (sx - x0), yy - (sy - y0))
        ring = (rr >= c.seed_sample_lo * sr) & (rr <= c.seed_sample_hi * sr)
        pixels = crop[ring]
        ranges = hsv_ranges_from_pixels(
            pixels, margin_h=c.seed_hsv_margin_h, margin_sv=c.seed_hsv_margin_sv)
        if not ranges:
            return
        verdict = self._seed_ranges_verdict(frame, ranges)
        if verdict is None:
            self._seed_ranges = ranges
            self._diag["seed_ranges"] = len(ranges)
            self._diag.update({"seed_ranges_rejected": 0})
            return
        code, note, stats = verdict
        self._seed_rejected = True
        self._seed_reject_note = note
        self.last_error = note
        self._diag.update({
            "seed_ranges": 0,
            "seed_ranges_rejected": 1,
            "seed_ranges_reject_code": code,
            "seed_ranges_reject_reason": note,
            **stats,
        })

    def _ensure_auto(self, frame: np.ndarray, wb_gains=None) -> None:
        """自动取色：锁定一个区间，避免每帧都跑七种候选。"""
        c = self.cfg.color
        if c.mode != "auto":
            return
        fresh = (self._auto_ranges is not None
                 and self._frame_idx - self._auto_at < c.auto_lock_frames
                 and self._auto_misses < c.auto_unlock_after)
        if fresh:
            return
        picked = self._select_auto(frame, wb_gains=wb_gains)
        if picked is not None:
            self._auto_name, self._auto_ranges = picked
            self._auto_at = self._frame_idx
            self._auto_misses = 0
        else:
            # 本轮一个都没选出来：**也要记时间**，否则 `fresh` 永远为假，
            # 之后每一帧都会重跑七种候选（拖慢整段，且日志刷屏）。
            self._auto_at = self._frame_idx
            if self._auto_ranges is None:
                # 从来没锁上过：**不假装成功**（2026-11-13 修 ②）。
                # 以前这里退回 `ColorConfig()` 的默认白球区间（S<=80），对
                # 高饱和红球（S≈117）恒 0 检出，掩膜还会吃掉约 42% 的背景，
                # `_auto_name="fallback:config"` 看着却像已锁定；用户照着
                # "掩膜占画面 40%" 去换背景，方向完全错。
                # 现在保持"无有效区间"：空列表 -> `_effective_ranges()` 返回它
                # -> `_mask_from_ranges` 得到空掩膜；`_auto_name`/`last_error`
                # 明说"未锁定"（见 `_diagnose`）。绝不改环形色相算法。
                self._auto_ranges = []
                self._auto_name = "auto:unlocked"

    def _select_auto(self, frame: np.ndarray, wb_gains=None):
        """在缩小的图上把六个预设 + 画面主色各试一遍，取形状得分最高的。"""
        h, w = frame.shape[:2]
        scale = min(1.0, _AUTO_WIDTH / float(max(w, 1)))
        small = frame if scale >= 1.0 else cv2.resize(
            frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if wb_gains is not None:
            small = apply_wb_gain_bgr(small, wb_gains)
        candidates: list[tuple[str, list]] = []
        for name in ColorConfig.preset_names():
            candidates.append((name, _ranges_from_config(ColorConfig.preset(name))))
        # `small` 已是同一个按 _AUTO_WIDTH 缩放后的图：直接喂给它，省掉
        # dominant_hsv_ranges 内部对整幅 1080p 帧的第二次 resize（结果逐位相同）。
        dom = dominant_hsv_ranges(
            small, margin_h=self.cfg.color.seed_hsv_margin_h,
            margin_sv=self.cfg.color.seed_hsv_margin_sv)
        if dom:
            candidates.append(("auto:dominant", dom))

        best: tuple[float, str, list] | None = None
        for name, ranges in candidates:
            dets, mask = self._detect_from_ranges(small, ranges, do_subpixel=False,
                                                  radius_scale=scale)
            if not dets:
                continue
            nz = self._last_nz
            if nz is None:
                nz = cv2.countNonZero(mask)
            cover = float(nz) / float(max(1, mask.size))
            quality = dets[0].score - (_COVER_PENALTY if cover > _MASK_COVER_WARN else 0.0)
            if best is None or quality > best[0]:
                best = (quality, name, ranges)
        if best is None:
            return None
        return best[1], best[2]

    # ------------------------------------------------------------------
    def build_mask(self, frame: np.ndarray) -> np.ndarray:
        """按当前策略建掩膜（公开接口：`calibrate_color.py` 也用它）。"""
        problem = _frame_problem(frame)
        if problem:
            self.last_error = problem
            mask = np.zeros((0, 0), dtype=np.uint8)
            self._last_mask = mask
            return mask
        cfg_problem = self._config_problem()
        if cfg_problem:
            self.last_error = cfg_problem
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            self._last_mask = mask
            return mask
        lighting = None
        if self._adaptive_lighting_enabled():
            lighting = self._local_lighting.analyze(frame)
        wb_gains = self._wb_gains_for(lighting)
        if self.cfg.color.mode == "auto" and self._seed_ranges is None:
            self._ensure_auto(frame, wb_gains=wb_gains)
        ranges = self._effective_ranges()
        if ranges is None:                   # auto 首次调用且没锁上时
            ranges = _ranges_from_config(self.cfg.color)
        ranges = self._adapt_ranges_for(ranges, lighting)
        rproblem = _ranges_problem(ranges)
        if rproblem:
            self.last_error = rproblem
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            self._last_mask = mask
            return mask
        c = self.cfg.color
        mask = _mask_from_frame_wb(
            frame, ranges, wb_gains, open_ksize=c.open_ksize,
            close_ksize=c.close_ksize)
        self._last_mask = mask
        return mask

    # ------------------------------------------------------------------
    def _detect_from_ranges(self, frame: np.ndarray, ranges, *,
                            do_subpixel: bool,
                            radius_scale: float = 1.0,
                            gray: np.ndarray | None = None,
                            wb_gains=None, noisy_mask: bool = False,
                            prev_center: tuple[float, float] | None = None,
                            prev_radius: float | None = None,
                            prev_gap: int = 1):
        """在给定区间上跑一次完整流程。返回 ``(dets, mask)``。

        `radius_scale` 用于"在缩小的图上选区间"：此时像素半径按比例变小，
        尺寸门限必须跟着缩，否则小球会被当成噪点。
        `gray` 由调用方传入时省一次 ``cvtColor``（pipeline 每帧已算过一次）。
        `wb_gains` 非空时走 v11 融合 WB+HSV 掩膜核（零整帧 BGR 拷贝）。
        `prev_center` / `prev_radius` / `prev_gap` 只用于低填充率局部遮挡球弧的
        跟踪续帧判据；`_ensure_auto` / `_init_seed_ranges` 等冷路径不传，保持默认 None。
        """
        problem = _frame_problem(frame)
        if problem:
            self.last_error = problem
            return [], np.zeros((0, 0), dtype=np.uint8)
        rproblem = _ranges_problem(ranges)
        if rproblem:
            self.last_error = rproblem
            return [], np.zeros(frame.shape[:2], dtype=np.uint8)
        c = self.cfg.color
        mask = _mask_from_frame_wb(
            frame, ranges, wb_gains, open_ksize=c.open_ksize,
            close_ksize=c.close_ksize)
        rmin = float(self.cfg.min_radius) * radius_scale
        rmax = float(self.cfg.max_radius) * radius_scale
        min_area = math.pi * rmin * rmin * 0.5
        # v9：优先走 Rust 单遍 RLE + Moore 外轮廓提取（省掉 OpenCV
        # findContours + Python 逐轮廓循环）；DLL 缺失 / 参数不支持时透明
        # 回退原来的 OpenCV 路径（行为与改造前逐项一致）。
        # 先不带轮廓点取统计（大掩膜少一次 32k 轮廓点缓冲重试）；确有候选
        # 过门时再补一次带轮廓的调用，拒绝型大掩膜省 ~2 ms。
        native_blobs = None
        dense_mask = False
        if isinstance(mask, np.ndarray) and mask.size > 0:
            try:
                dense_mask = int(cv2.countNonZero(mask)) * 10 > mask.size * 3
            except cv2.error:
                dense_mask = False
        if (not dense_mask and _native_core.available()
                and hasattr(_native_core, "binary_circle_blobs_u8")):
            res = _native_core.binary_circle_blobs_u8(
                mask, min_area=min_area, want_contours=False)
            if res is not None:
                native_blobs, native_nz = res
                self._last_nz = int(native_nz)
            # 强噪声低光：球斑边缘被噪声啃成锯齿（fill 够、圆度 0.3~0.55）
            # 时，补一次闭运算把外轮廓磨圆再提取一次（只在"没有任何能过
            # 形状门的候选 + 确实存在锯齿圆斑"时触发，白球/正常场景零开销）。
            if (noisy_mask and native_blobs):
                ccfg = self.cfg
                plausible = False
                jagged = False
                for b in native_blobs:
                    area = float(b["area"])
                    r_enc = float(b["radius"])
                    if area < min_area or r_enc < rmin or r_enc > rmax:
                        continue
                    circ = float(b["circularity"])
                    fill = float(b["fill_ratio"])
                    if (circ >= ccfg.min_circularity
                            and fill >= ccfg.min_fill_ratio):
                        plausible = True
                        break
                    if (fill >= 0.72 and 0.32 <= circ < ccfg.min_circularity
                            and rmin * 0.7 <= r_enc <= rmax * 1.08):
                        jagged = True
                if jagged and not plausible:
                    closed = _native_core.binary_morph_u8(
                        mask, _native_core.MORPH_OP_CLOSE,
                        _native_core.MORPH_SHAPE_ELLIPSE, 9)
                    if closed is not None:
                        res2 = _native_core.binary_circle_blobs_u8(
                            closed, min_area=min_area, want_contours=False)
                        if res2 is not None:
                            mask = closed
                            native_blobs, native_nz = res2
                            self._last_nz = int(native_nz)
        out: list[Detection] = []
        contour_slots: list[tuple[Detection, int]] = []
        # 2026-11-08：把"被哪道门砍掉"记下来。原来只有一句"0 个候选过形状门"，
        # 梨子（r=205px）被尺寸门砍掉时那句提示说的是"球可能太小"——方向相反，
        # 用户照着它排查只会更远。这里记：面积合格的最大半径、以及最大那个
        # 候选是死在哪道门上（尺寸 / 圆度 / 填充率 / 径向 / 分数）。
        r_seen = 0.0
        r_pass = 0.0
        r_blocked = 0.0
        biggest: dict | None = None
        gate_counts = {"radius": 0, "circ": 0, "fill": 0, "radial": 0, "score": 0}
        borderline_native: list[tuple[int, dict, str]] = []
        borderline_cv: list[tuple[np.ndarray, float, float, float]] = []

        def _partial_candidate(pts, area, circ, fill, cx, cy, r_fit,
                               radial) -> Detection | None:
            """用局部遮挡 helper 复核候选；通过则计算等效填充率并打分。

            注意 `parts["fill"]` 始终保留原始实测值；把等效填充率只用于
            `_score_candidate` 的形状权重（helper 已按更宽松的局部遮挡口径
            放行，`_score_candidate` 内部那两道硬门限用门限下界兜住即可）。
            """
            pts_arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
            if not _is_partial_occlusion_sphere(
                    pts_arr, area, circ, fill, cx, cy, r_fit, radial,
                    rmin=rmin, rmax=rmax, min_circ=self.cfg.min_circularity,
                    prev_center=prev_center, prev_radius=prev_radius,
                    gap=prev_gap):
                return None
            eff_fill = max(float(fill), min(0.78, float(radial) * 0.85))
            score_fill = max(eff_fill, float(self.cfg.min_fill_ratio))
            score_radial = max(float(radial),
                               float(self.cfg.min_radial_consistency))
            score = self._score_candidate(
                float(r_fit) / radius_scale, float(circ), score_fill,
                score_radial)
            if score <= 0.0:
                return None
            contour = (pts_arr / radius_scale
                       if radius_scale != 1.0 else pts_arr)
            return Detection(
                x=float(cx / radius_scale), y=float(cy / radius_scale),
                radius=float(r_fit / radius_scale), score=score,
                method=self.name, contour=contour, mask=mask,
                parts={"circularity": float(circ), "fill": float(fill),
                       "radial": float(radial)},
                extra={"partial_occlusion": True},
            )

        if native_blobs is not None:
            for b_idx, b in enumerate(native_blobs):
                area = float(b["area"])
                if area < min_area:
                    continue
                # 用"最小外接圆"算填充率：方块只能填满约 61%，球体能填满 90%+
                r_enc = float(b["radius"])
                r_seen = max(r_seen, r_enc)
                first_gate = None
                circ = float(b["circularity"])
                fill = float(b["fill_ratio"])
                if r_enc < rmin or r_enc > rmax:
                    gate_counts["radius"] += 1
                    r_blocked = max(r_blocked, r_enc)
                    first_gate = "radius"
                    radial = float("nan")
                else:
                    r_pass = max(r_pass, r_enc)
                    radial = float("nan")
                    if circ < self.cfg.min_circularity or fill < self.cfg.min_fill_ratio:
                        key = "circ" if circ < self.cfg.min_circularity else "fill"
                        gate_counts[key] += 1
                        first_gate = key
                        if (0.46 <= fill < self.cfg.min_fill_ratio
                                and circ >= max(0.50,
                                                self.cfg.min_circularity - 0.05)):
                            borderline_native.append((b_idx, b, key))
                if (first_gate is not None
                        and (biggest is None or area > biggest["area"])):
                    biggest = {"area": area, "r": r_enc, "circ": circ,
                               "fill": fill, "gate": first_gate}
                if first_gate is not None:
                    continue
                if int(b["contour_npts"]) >= 5:
                    cx, cy, r = (float(b["fit_cx"]), float(b["fit_cy"]),
                                 float(b["fit_radius"]))
                else:
                    cx, cy, r = (float(b["mec_cx"]), float(b["mec_cy"]), r_enc)
                if r < rmin or r > rmax:
                    gate_counts["radius"] += 1
                    r_blocked = max(r_blocked, r)
                    if biggest is None or area > biggest["area"]:
                        biggest = {"area": area, "r": r, "circ": circ,
                                   "fill": fill, "gate": "radius"}
                    continue
                radial = float(b["radial_consistency"])
                score = self._score_candidate(r / radius_scale, circ, fill, radial)
                if score <= 0:
                    gate_counts["score"] += 1
                    # 非单调悬崖修复：fill≥min_fill_ratio 但 radial 略低于
                    # min_radial_consistency 时 score 直接为 0；这类真球帧也必须
                    # 进 borderline 复核（只在 not out 时触发，正常帧零开销）。
                    if (fill >= 0.46
                            and circ >= max(0.50,
                                            self.cfg.min_circularity - 0.05)
                            and radial >= 0.80):
                        borderline_native.append((b_idx, b, "score"))
                    if biggest is None or area > biggest["area"]:
                        biggest = {"area": area, "r": r, "circ": circ,
                                   "fill": fill, "gate": "score"}
                    continue
                det = Detection(
                    x=float(cx / radius_scale), y=float(cy / radius_scale),
                    radius=float(r / radius_scale), score=score,
                    method=self.name, contour=None, mask=mask,
                    parts={"circularity": circ, "fill": fill, "radial": radial},
                )
                out.append(det)
                contour_slots.append((det, b_idx))
        else:
            self._last_nz = None
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area:
                    continue
                # 细长条（背景墙缝/窗框等）不可能过圆度/填充率门；先按包围盒
                # 长短边比跳过，省掉大掩膜上几十个长轮廓的逐点圆度/拟合开销。
                _bx, _by, bw, bh = cv2.boundingRect(cnt)
                if min(bw, bh) > 0 and max(bw, bh) > 2.5 * min(bw, bh):
                    continue
                # 用"最小外接圆"算填充率：方块只能填满约 61%，球体能填满 90%+
                (_, _), r_enc = cv2.minEnclosingCircle(cnt)
                r_seen = max(r_seen, float(r_enc))
                first_gate = None
                if r_enc < rmin or r_enc > rmax:
                    gate_counts["radius"] += 1
                    r_blocked = max(r_blocked, float(r_enc))
                    first_gate = "radius"
                    circ = contour_circularity(cnt)
                    fill = float(area / (math.pi * r_enc * r_enc)) if r_enc > 0 else 0.0
                    radial = float("nan")
                else:
                    r_pass = max(r_pass, float(r_enc))
                    circ = contour_circularity(cnt)
                    fill = float(area / (math.pi * r_enc * r_enc)) if r_enc > 0 else 0.0
                    radial = float("nan")
                    if circ < self.cfg.min_circularity or fill < self.cfg.min_fill_ratio:
                        _key = "circ" if circ < self.cfg.min_circularity else "fill"
                        gate_counts[_key] += 1
                        first_gate = _key
                        if (0.46 <= fill < self.cfg.min_fill_ratio
                                and circ >= max(0.50,
                                                self.cfg.min_circularity - 0.05)):
                            borderline_cv.append((
                                np.asarray(cnt, dtype=np.float64).reshape(-1, 2),
                                float(area), float(circ), float(fill)))
                if (first_gate is not None
                        and (biggest is None or area > biggest["area"])):
                    biggest = {"area": area, "r": float(r_enc), "circ": circ,
                               "fill": fill, "gate": first_gate}
                if first_gate is not None:
                    continue
                pts = cnt.reshape(-1, 2)
                if pts.shape[0] >= 5:
                    cx, cy, r = fit_circle_robust(pts)
                else:
                    (cx, cy), r = cv2.minEnclosingCircle(cnt)
                    cx, cy, r = float(cx), float(cy), float(r)
                if r < rmin or r > rmax:
                    gate_counts["radius"] += 1
                    r_blocked = max(r_blocked, float(r))
                    if biggest is None or area > biggest["area"]:
                        biggest = {"area": area, "r": float(r), "circ": circ,
                                   "fill": fill, "gate": "radius"}
                    continue
                radial = radial_consistency(pts, cx, cy, r)
                score = self._score_candidate(r / radius_scale, circ, fill, radial)
                if score <= 0:
                    gate_counts["score"] += 1
                    # 与 Rust 原生路径同口径：fill≥min_fill_ratio 但 radial 略低于
                    # min_radial_consistency 导致 score=0 的真球帧收入复核队列。
                    if (fill >= 0.46
                            and circ >= max(0.50,
                                            self.cfg.min_circularity - 0.05)
                            and radial >= 0.80):
                        borderline_cv.append((
                            np.asarray(pts, dtype=np.float64).reshape(-1, 2),
                            float(area), float(circ), float(fill)))
                    if biggest is None or area > biggest["area"]:
                        biggest = {"area": area, "r": float(r), "circ": circ,
                                   "fill": fill, "gate": "score"}
                    continue
                out.append(
                    Detection(
                        x=float(cx / radius_scale), y=float(cy / radius_scale),
                        radius=float(r / radius_scale), score=score,
                        method=self.name, contour=pts / radius_scale, mask=mask,
                        parts={"circularity": circ, "fill": fill, "radial": radial},
                    )
                )
        # 正常形状门一个都没放行时，才对低填充率的「局部遮挡球弧」做二次复核。
        # 正常清晰帧 out 非空，这里零额外开销（尤其不重跑带轮廓的原生核）。
        if not out and borderline_native:
            full = _native_core.binary_circle_blobs_u8(
                mask, min_area=min_area, want_contours=True)
            if full is not None and len(full[0]) == len(native_blobs):
                full_blobs = full[0]
                for b_idx, b, key in borderline_native:
                    pts = full_blobs[b_idx].get("contour")
                    if pts is None:
                        continue
                    det = _partial_candidate(
                        pts, float(b["area"]), float(b["circularity"]),
                        float(b["fill_ratio"]), float(b["fit_cx"]),
                        float(b["fit_cy"]), float(b["fit_radius"]),
                        float(b["radial_consistency"]))
                    if det is not None:
                        out.append(det)
                        gate_counts[key] = max(0, gate_counts[key] - 1)
        if not out and borderline_cv:
            for pts, area, circ, fill in borderline_cv:
                if pts.shape[0] < 5:
                    continue
                try:
                    cx, cy, r_fit = fit_circle_robust(pts)
                except (ValueError, TypeError):
                    continue
                radial = radial_consistency(pts, cx, cy, r_fit)
                det = _partial_candidate(
                    pts, area, circ, fill, cx, cy, r_fit, radial)
                if det is not None:
                    out.append(det)
                    key = ("circ" if circ < self.cfg.min_circularity
                           else "fill")
                    gate_counts[key] = max(0, gate_counts[key] - 1)
        if contour_slots:
            # 确有候选过门 → 补一次带轮廓的调用（同一掩膜 / 同一参数，顺序确定）。
            full = _native_core.binary_circle_blobs_u8(
                mask, min_area=min_area, want_contours=True)
            if full is not None and len(full[0]) == len(native_blobs):
                full_blobs = full[0]
                for det, idx in contour_slots:
                    pts = full_blobs[idx].get("contour")
                    if pts is not None:
                        det.contour = (pts / radius_scale
                                       if radius_scale != 1.0 else pts)
        self._diag.update({
            "r_seen": round(r_seen, 1),
            "r_pass": round(r_pass, 1),
            "r_blocked": round(r_blocked, 1),
            "image_h": int(frame.shape[0]),
            "r_gate": [round(rmin, 1), round(rmax, 1)],
            "gates": dict(gate_counts),
            "biggest": biggest,
        })
        out.sort(key=lambda d: d.score, reverse=True)
        if do_subpixel and self.cfg.subpixel_refine:
            for det in out[:3]:      # 只细化最有希望的几个，避免拖慢帧率
                if gray is not None:
                    rx, ry, rr = refine_circle_subpixel(
                        gray, det.x, det.y, det.radius,
                        n_rays=self.cfg.subpixel_rays)
                else:
                    # v8：不再为整帧做 BGR2GRAY；只转检测圆周围的小片，
                    # refine 只读半径 + search + 4 以内的像素，结果逐位一致。
                    gc = _gray_crop_for_refine(frame, det.x, det.y, det.radius)
                    if gc is None:
                        continue
                    g_crop, gx0, gy0 = gc
                    rx, ry, rr = refine_circle_subpixel(
                        g_crop, det.x - gx0, det.y - gy0, det.radius,
                        n_rays=self.cfg.subpixel_rays)
                    rx, ry = rx + gx0, ry + gy0
                if self.cfg.min_radius <= rr <= self.cfg.max_radius:
                    det.x, det.y, det.radius = float(rx), float(ry), float(rr)
                    det.parts["subpixel"] = 1.0
        return out, mask

    # ------------------------------------------------------------------
    # 原生单遍快速路径（v6）：sm_color_mask_centroid_multi
    # ------------------------------------------------------------------
    def _native_fast_eligible(self, hsv_ranges, need_mask: bool) -> bool:
        """能否安全走原生单遍路径（缺一不可）。

        原生算子只支持 ``S >= s_min, V >= v_min``，**没有上界**；因此
        ``white_ball``（上界 ``S <= 80``）绝不能放进来 —— 否则会把整片低饱和
        背景当成球。调用方已先把 ``upper[1]/upper[2] == 255`` 的区间筛掉；
        v6 的多区间核还允许逐段不同的 ``s_min / v_min``（旧 v2 核只有一组）。
        auto 帧在本机锁定区间之前不该抄近路。
        """
        if need_mask:
            return False
        if self.cfg.color.mode == "auto":
            return False
        if not _native_core.available():
            return False
        if not hsv_ranges or len(hsv_ranges) > 8:
            return False
        for lower, upper in hsv_ranges:
            if int(upper[1]) != 255 or int(upper[2]) != 255:
                return False
        return True

    def _native_extra_gates(
        self, circ: float, aspect: float, extent: float, stats: dict,
    ) -> bool:
        """原生核给出的形状证据够不够"像球"。

        原生核比 v2 多了 bbox 长宽比（aspect）与 bbox 填充率（extent）。
        球的这两项分别接近 1.0 与 π/4≈0.785；细长粘连（aspect 偏离 1）与
        破损/合并的团块（extent 很低）都不可信。阈值刻意宽（只挡明显不像的），
        防止把真球挡掉 —— 真正的形状门仍是 `min_circularity` 与 `_score_candidate`。
        """
        if not _NATIVE_SHAPE_GATE:
            return True
        if not (0.55 <= aspect <= 1.80):
            return False
        if extent < 0.40:
            return False
        if circ <= 0.0:
            return False
        # 平均饱和度太低 = 几乎无彩（掩膜多半吃到了灰白背景）
        return stats["mean_sat"] >= 1.0

    def _detect_native_fast(
        self, frame: np.ndarray, hsv_ranges, gray: np.ndarray | None,
        rich: bool = True, seed_anchor: tuple[float, float, float] | None = None,
    ) -> Detection | None:
        """单遍原生检测；任何一道门不过都返回 ``None``，由调用方无缝回退。

        ``rich=True`` 让内核额外统计 bbox / 平均饱和度 / 色相圆统计，并按
        aspect / extent 做一道宽形状门；跟踪期（ROI）只认圆心+半径，传 ``False``
        省掉这些逐像素累加，开销与旧的 v2 精简核持平。

        ``seed_anchor`` 是**整帧坐标**下的 ``(x, y, gate)``，只在"整帧 + 种子帧"
        这一种组合下传：那一刻画面里可能有多颗同色圆，靠"离点选位置最近"把用户
        指的那一颗挑出来。ROI 裁片内的坐标与种子不同源，那里不传（旧版在 ROI 上
        拿整帧种子坐标比距离，本身就是错位的）。
        """
        gate = 0.0
        seed_xy = None
        if seed_anchor is not None:
            seed_xy = (float(seed_anchor[0]), float(seed_anchor[1]))
            gate = float(seed_anchor[2])
        ranges = [(int(lo[0]), int(hi[0]), int(lo[1]), int(lo[2]))
                  for lo, hi in hsv_ranges]
        res = _native_core.color_mask_centroid_multi(
            frame,
            ranges,
            float(self.cfg.min_radius), float(self.cfg.max_radius),
            seed=seed_xy, seed_gate=gate, want_stats=rich,
        )
        if res is None:
            return None
        cx, cy, r, _area, circ, stats = res
        if not (self.cfg.min_radius <= r <= self.cfg.max_radius):
            return None
        if circ < self.cfg.min_circularity:
            return None
        if rich and not self._native_extra_gates(
                circ, stats["aspect"], stats["extent"], stats):
            return None
        # 原生半径是由面积反推的等效半径，`area/(pi*r²) ≡ 1`；这里的 fill
        # 仅用于让 `_score_candidate` 的口径与 OpenCV 路径可比，真正区分
        # 形状的是原生 Cauchy-Crofton 圆度。
        score = self._score_candidate(r, circ, 1.0, 0.0)
        if score <= 0.0 or score < self.cfg.min_score:
            return None
        c = self.cfg.color
        if self._seed is not None:
            sr = self._seed[2]
            if not (sr * c.seed_radius_lo <= r <= sr * c.seed_radius_hi):
                return None
            if seed_anchor is not None:
                if math.hypot(cx - seed_anchor[0], cy - seed_anchor[1]) > seed_anchor[2]:
                    return None

        parts = {"circularity": circ, "fill": 1.0, "radial": 0.0}
        if rich:
            parts.update({k: float(v) for k, v in stats.items()})
        refined = False
        if self.cfg.subpixel_refine:
            raw_cx, raw_cy, raw_r = cx, cy, r
            used_cache = False
            if not rich and self._refine_corr is not None:
                self._refine_skip += 1
                if self._refine_skip < 4:
                    dcx, dcy, dr = self._refine_corr
                    cand_r = r + dr
                    if self.cfg.min_radius <= cand_r <= self.cfg.max_radius:
                        cx, cy, r = float(cx + dcx), float(cy + dcy), float(cand_r)
                        rx, ry, rr = cx, cy, r
                        used_cache = True
                else:
                    self._refine_skip = 0
            if not used_cache:
                if gray is None:
                    gc = _gray_crop_for_refine(frame, raw_cx, raw_cy, raw_r)
                    if gc is None:
                        return None
                    g_crop, gx0, gy0 = gc
                    rx, ry, rr = refine_circle_subpixel(
                        g_crop, raw_cx - gx0, raw_cy - gy0, raw_r,
                        n_rays=self.cfg.subpixel_rays)
                    rx, ry = rx + gx0, ry + gy0
                else:
                    rx, ry, rr = refine_circle_subpixel(
                        gray, raw_cx, raw_cy, raw_r,
                        n_rays=self.cfg.subpixel_rays)
                if not (self.cfg.min_radius <= rr <= self.cfg.max_radius):
                    return None
                cx, cy, r = float(rx), float(ry), float(rr)
                if rich:
                    self._refine_corr = None
                    self._refine_skip = 0
                else:
                    self._refine_corr = (
                        float(rx - raw_cx), float(ry - raw_cy),
                        float(rr - raw_r))
            refined = True
        parts["subpixel"] = 1.0 if refined else 0.0
        return Detection(
            x=float(cx), y=float(cy), radius=float(r), score=score,
            method=self.name, parts=parts,
            extra={"native_fast": True, "native_kernel": "multi"},
        )

    # ------------------------------------------------------------------
    def _anchor_detection(self, note: str = "") -> Detection:
        """种子帧的兜底：用户点过的地方直接作为检测输出。

        构造本身在 `BaseDetector.anchor_detection`（2026-11-07 收敛，见那里的
        注释）。这里只做本类独有的两件事：置 `_anchor_done`、把原因说清楚。
        """
        assert self._seed is not None
        x, y, r = self._seed
        self._anchor_done = True
        return self.anchor_detection(x, y, r, note=note)

    def _anchor_reason(
        self, *, n_raw: int, n_after_radius: int, n_after_score: int,
        lo: float, hi: float, gate: float,
        mask: np.ndarray | None = None,
    ) -> str:
        """种子帧退回点选锚点时，说清**卡在哪一层**（B-186）。

        三种层级的失败原因不能混成一句"没有真实测量"：

        - 形状/尺寸门之后 0 个候选 → 再看颜色掩膜是不是空的（空掩膜 = 球色
          与当前区间不匹配；掩膜非空 = 轮廓被尺寸/形状/分数门砍掉，交给
          `_zero_candidate_note()` 给具体那道门）；
        - 过形状门但被种子半径带全砍掉；
        - 过半径带但分数门 `min_score` 全砍掉；
        - 都过了、只是离点选位置超出空间门（带最近距离）。
        """
        if n_raw == 0:
            nz = None
            cover = 0.0
            if isinstance(mask, np.ndarray) and mask.size > 0:
                nz = int(cv2.countNonZero(mask))
                cover = float(nz) / float(mask.size)
            if nz == 0:
                return "颜色掩膜为空（0 像素：当前 HSV 区间里没有球色像素）"
            if nz is None:
                return "未生成颜色掩膜且 0 个候选"
            return ("颜色掩膜非空但 0 个候选过形状/尺寸门："
                    + self._zero_candidate_note(cover))
        if n_after_radius == 0:
            return (f"半径带 {lo:.1f}~{hi:.1f} 之外：{n_raw} 个候选均不在"
                    f"种子半径带内")
        if n_after_score == 0:
            return (f"分数门 {self.cfg.min_score:.2f} 之后剩 0 个候选"
                    f"（{n_after_radius} 个过半径带的候选分数不足）")
        return (f"半径带与分数门后有 {n_after_score} 个候选，都离点选位置"
                f"超过 {gate:.0f}px")

    def _rank(self, dets: list[Detection], frame_idx: int,
              mask: np.ndarray | None = None) -> list[Detection]:
        """种子门 + 分数门 + 帧间一致性重排。"""
        c = self.cfg.color
        n_raw = len(dets)
        if self._seed is not None:
            sr = self._seed[2]
            lo, hi = sr * c.seed_radius_lo, sr * c.seed_radius_hi
            dets = [d for d in dets if lo <= d.radius <= hi]
        n_after_radius = len(dets)
        # `min_score` 以前只被 fusion 读，调它不改 color 的行为（B-178）。
        # 现在 color 也走同一道分数门；形状门（圆度/填充率/径向一致性）仍在
        # `_score_candidate` 里，两者是"及格线"与"形状像不像球"两层。
        dets = [d for d in dets if d.score >= self.cfg.min_score]
        n_after_score = len(dets)

        if self._seed is not None and frame_idx == self._seed_frame:
            sx, sy, sr = self._seed
            gate = max(c.seed_gate_min_px, c.seed_gate_ratio * sr)
            near = [d for d in dets
                    if math.hypot(d.x - sx, d.y - sy) <= gate]
            dets = near
            if not dets:
                # 说清"筛掉了几层"：空掩膜 / 形状尺寸门 / 半径带 / 分数门 /
                # 空间门，否则用户照着排查会往错的方向走。
                why = self._anchor_reason(
                    n_raw=n_raw, n_after_radius=n_after_radius,
                    n_after_score=n_after_score, lo=lo, hi=hi, gate=gate,
                    mask=mask)
                return [self._anchor_detection(
                    note=(f"种子帧：{why}；按 seed 语义返回点选位置，"
                          f"不拿门外候选顶替"))]

        if self._prev_center is not None and len(dets) > 1:
            px, py = self._prev_center
            gap = 1 if self._prev_frame_idx is None else max(
                1, frame_idx - self._prev_frame_idx)
            # 同 `_edge_follow`：最多按 3 帧的速度外推，不拿几十帧前的速度猜位置
            gap = min(gap, 3)
            pred = (px + self._vel[0] * gap, py + self._vel[1] * gap)
            best = dets[0].score
            # 只重排"分数并列"的那一档；分差明显时仍以分数为准
            eligible = [d for d in dets if d.score >= 0.92 * best]
            if len(eligible) > 1:
                eligible.sort(key=lambda d: (
                    math.hypot(d.x - pred[0], d.y - pred[1]) / max(d.radius, 1.0)))
                chosen = eligible[0]
                dets = [chosen] + [d for d in dets if d is not chosen]
        return dets

    def _edge_follow(self, gray: np.ndarray, pred, radius: float) -> Detection | None:
        """颜色失败时沿预测位置找球缘（不依赖颜色，任何球都有边缘）。"""
        c = self.cfg.color
        if not c.seed_edge_follow or self._seed is None:
            return None
        search = max(2.5, 0.30 * radius)
        nx, ny, nr, ok = refine_circle_subpixel_checked(
            gray, pred[0], pred[1], radius,
            n_rays=self.cfg.subpixel_rays, search=search)
        if not ok:
            return None
        if math.hypot(nx - pred[0], ny - pred[1]) > max(3.0, 0.35 * radius):
            return None
        if not (radius * c.seed_radius_lo <= nr <= radius * c.seed_radius_hi):
            return None
        return Detection(x=float(nx), y=float(ny), radius=float(nr), score=0.5,
                         method=f"{self.name}:edge",
                         parts={"edge_follow": 1.0},
                         extra={"edge_follow": True})

    def _zero_candidate_note(self, cover: float = 0.0) -> str:
        """0 候选时说清**是哪道门**，不再一律"球可能太小"（2026-11-08）。

        起因：梨子 r≈205px 被尺寸门（`max_radius=200`）砍掉，提示却说"球可能太小"，
        方向反了 —— 用户按那句话排查只会越走越远。现在按记录下来的
        `biggest.gate`（radius / circ / fill / score）分别给话，并带上实测数值。

        **先排掉"掩膜落在背景上"**：那种情况最大候选往往是墙/柜子（本例 r=367px），
        按"尺寸门"去建议"把相机拿远"是错的 —— 拿远只会让墙更完整。
        """
        big = self._diag.get("biggest") or {}
        gate = big.get("gate")
        lo, hi = self._diag.get("r_gate") or (self.cfg.min_radius, self.cfg.max_radius)
        r_seen = float(self._diag.get("r_seen") or 0.0)
        image_h = float(self._diag.get("image_h") or 0.0)
        big_r = float(big.get("r", 0) or 0)
        if (cover > 0.12 and image_h > 0 and big_r > 0.25 * image_h):
            return (f"掩膜落在背景上了：掩膜占画面 {cover:.0%}，最大连通域半径 "
                    f"{big_r:.0f}px（≈ {big_r / image_h:.2f}×画面高）—— 这不是尺寸门"
                    "的问题，拿远相机只会让背景更完整。先换 --preset / 缩取色区间，"
                    "或改用点选球心（seed）")
        if gate == "radius" and big_r > hi:
            return (f"尺寸门：最大候选半径 {big['r']:.0f}px 超过上限 {hi:.0f}px —— "
                    f"球离得太近或个头太大。把相机拿远，或用 --radius-auto 让尺寸门"
                    f"自动跳档，或手动 --max-radius {big['r'] * 1.2:.0f}")
        if gate == "radius" and float(big.get("r", 0)) < lo:
            return (f"尺寸门：候选半径 {big['r']:.0f}px 小于下限 {lo:.0f}px —— "
                    "球太小/太远，或那是一块噪点")
        if gate in ("circ", "fill"):
            return (f"形状门：最大候选 r={big['r']:.0f}px、圆度 {big['circ']:.2f}、"
                    f"填充率 {big['fill']:.2f} —— 不满足 圆度≥{self.cfg.min_circularity:.2f}"
                    f" / 填充率≥{self.cfg.min_fill_ratio:.2f}。这一颗不是球"
                    "（梨、椭球、被手挡掉一块都会这样）")
        if gate == "score":
            return (f"分数门：候选 r={big['r']:.0f}px 过不了 min_score="
                    f"{self.cfg.min_score:.2f} —— 形状勉强像球但不够好")
        if r_seen <= 0:
            return ("掩膜非空，但没有任何轮廓大过最小面积门 —— 球太小/太远，"
                    "或掩膜只是一些碎点（预设没选对）")
        return ("掩膜非空但 0 个候选过形状门（面积/圆度/填充率/径向一致性）："
                "球可能太小、出画超过 25%、或被同色表面粘住")

    def _diagnose(self, mask: np.ndarray | None, dets: list[Detection]) -> None:
        """把"静默 0 检出"变成一句能照着排查的话（B-177）。

        `last_error` 只在**没有候选**时写（调用方可以据此打印"这一帧为什么没球"）；
        `last_warning` 记"有候选但结果可疑"（掩膜把背景吃进来）。两者分开，
        避免把"有结果的警告"当成"失败"去处理。原生快速路径不产出掩膜，
        此时 `mask is None`，覆盖率按 0 记（该路径已有面积/圆度形状门）。
        """
        if mask is not None:
            nz = self._last_nz
            if nz is None:
                nz = cv2.countNonZero(mask)
            cover = float(nz) / float(max(1, mask.size))
        else:
            cover = 0.0
        self.last_warning = ""
        if not dets:
            if (cover <= 0.0 and self.cfg.color.mode == "auto"
                    and self._seed_ranges is None and not self._auto_ranges):
                # 锁不上就是锁不上：别把"没有有效区间"说成"球色与预设不匹配"。
                note = ("auto 未锁定：六个预设 + 画面主色都没给出可信候选，"
                        "当前没有有效 HSV 区间（掩膜为空）—— 点选球心(seed) "
                        "或显式 --preset <颜色>；不要退回默认白球区间假装成功")
            elif cover <= 0.0:
                note = ("颜色掩膜是空的：当前预设/取色区间里没有任何像素 —— "
                        "球色与预设不匹配（换个 --preset，或用 --preset auto / 点选球心）")
            elif cover > _MASK_COVER_WARN:
                note = (f"颜色掩膜占画面超过 {_MASK_COVER_WARN:.0%}：阈值很可能"
                        "把背景也吃进来了 —— 换背景/换预设，或缩小 max_radius")
            else:
                note = self._zero_candidate_note(cover)
            if self._seed_reject_note:
                # 取色被拒是**会话级**事实：不能因为这一帧恰好也没候选就被顶掉
                note = f"{self._seed_reject_note}；本帧仍无候选"
            # 具体数值只进 `_diag`，不进错误文案：文案要稳定，否则日志按字符串
            # 去重会失效（每帧的覆盖率都不一样）。
            self.last_error = note
        else:
            # 锚点是「人给的位置」，它的原因不能说没就没 —— `pipeline` 只在
            # `last_error` 非空时才会把「这一帧返回的其实是点选位置」说出口。
            # 2026-11-07 之前这里无条件清空，于是 color（塑料球 + 点选的生产
            # 路径）这一路的锚点静默了两轮才被 Critic 75c 抓出来。
            has_anchor = any((d.extra or {}).get("seed_anchor") for d in dets)
            if not has_anchor:
                self.last_error = ""
                if cover > _MASK_COVER_WARN:
                    self.last_warning = (
                        f"颜色掩膜占画面超过 {_MASK_COVER_WARN:.0%}，"
                        "结果可能锁到了大面积同色背景")
                if self._seed_reject_note:
                    # 取色被拒、靠预设/auto 检到了：也得让人知道球色**不是**从点选
                    # 位置取的，否则他会以为"点选取色成功"（质量差可以出结果，不许瞒）
                    self.last_warning = (f"{self._seed_reject_note}（已回落到预设/auto 区间）"
                                         + (f"；{self.last_warning}" if self.last_warning else ""))
            else:
                # 锚点不是真实测量：掩膜占画面 >40% / 取色被拒的旧 warning 与
                # 锚点提示混在一起只会误导（B-186）。为什么退回锚点已经完整
                # 写在 last_error（`_anchor_reason`）里，由 pipeline 打成
                # `[检测器][锚点]`，这里不再另报一条 "可能锁到背景"。
                self.last_warning = ""
        self._diag.update({
            "mask_cover": round(float(cover), 4),
            "n_candidates": len(dets),
            "mode": self.cfg.color.mode,
            "auto_range": self._auto_name,
            "has_seed": self._seed is not None,
            "seed_anchor": self._anchor_done,
            "seed_ranges": self._diag.get("seed_ranges", 0),
        })

    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray, ctx=None) -> list[Detection]:
        problem = _frame_problem(frame)
        if problem:
            self.last_error = problem
            self._diag.update({"invalid_frame": problem})
            return []
        cfg_problem = self._config_problem()
        if cfg_problem:
            self.last_error = cfg_problem
            self._diag.update({"invalid_config": cfg_problem})
            return []
        if self._seed is not None:
            sx, sy, sr = self._seed
            if not (math.isfinite(sx) and math.isfinite(sy)
                    and math.isfinite(sr) and sr > 0.0):
                self.last_error = f"人工种子无效：({sx!r}, {sy!r}, r={sr!r})"
                self._diag.update({"invalid_seed": self.last_error})
                return []
        self._frame_idx += 1
        lighting = self._resolve_lighting(frame, ctx)
        wb_gains = self._wb_gains_for(lighting)
        if (self._seed is not None and self._seed_ranges is None
                and not self._seed_rejected
                and self._frame_idx >= self._seed_frame):
            self._init_seed_ranges(frame, wb_gains=wb_gains)

        if self.cfg.color.mode == "auto" and self._seed_ranges is None:
            self._ensure_auto(frame, wb_gains=wb_gains)
        ranges = self._effective_ranges()
        if ranges is None:
            ranges = _ranges_from_config(self.cfg.color)
        ranges = self._adapt_ranges_for(ranges, lighting)
        if ranges is self._validated_ranges:
            rproblem = ""
        else:
            rproblem = _ranges_problem(ranges)
            if not rproblem:
                self._validated_ranges = ranges
        if rproblem:
            self.last_error = rproblem
            self._diag.update({"invalid_ranges": rproblem})
            return []
        # 亚像素细化要用灰度图；ctx 里有就不重算（pipeline 每帧只算一次）
        gray = getattr(ctx, "gray", None) if ctx is not None else None
        if gray is not None and gray.shape[:2] != frame.shape[:2]:
            gray = None

        # 单目标跟踪中且不需要掩膜时，先试原生单遍路径；它不产出掩膜，
        # 任何一道门不过就无缝落回下面的 OpenCV 轮廓流水线。
        need_mask = bool(getattr(ctx, "want_mask", False))
        # v11：强噪声（noise_sigma >= 2）或 WB 生效时跳过原生单遍核 —— 它不做
        # 形态学清理，噪声把圆度打到 ~0.09 会白跑两次再落回轮廓路径；WB 则直接
        # 走融合 WB+HSV 掩膜核（零整帧 BGR 拷贝）。
        noisy = False
        if lighting is not None:
            try:
                noisy = float(getattr(lighting, "noise_sigma", 0.0) or 0.0) >= 2.0
            except (TypeError, ValueError, OverflowError):
                noisy = False
        fast_ok = (not noisy and wb_gains is None
                   and self._native_fast_eligible(ranges, need_mask))
        dets: list[Detection]
        mask: np.ndarray | None
        native_det = None
        roi_hit = False
        gap = (self._frame_idx - self._prev_frame_idx
               if self._prev_frame_idx is not None else 999)
        if (not need_mask and self._prev_center is not None
                and self._prev_radius is not None and 1 <= gap <= 3
                and self.cfg.color.mode != "auto"):
            px = self._prev_center[0] + self._vel[0] * gap
            py = self._prev_center[1] + self._vel[1] * gap
            half = max(int(math.ceil(self._prev_radius * 1.7)) + 8,
                       int(math.hypot(*self._vel) * gap * 1.8) + 10, 38)
            if abs(self._vel[0]) + abs(self._vel[1]) < 1e-6:
                # 首帧刚建立跟踪、速度还没有观测：给足够宽的预测窗，避免球
                # 走一步（实测 ~110 px）就整帧回退（白/红低光第 2 帧白付一次）。
                half = max(half, int(math.ceil(self._prev_radius * 4.0)) + 48)
            h, w = frame.shape[:2]
            x0, y0 = max(0, int(px) - half), max(0, int(py) - half)
            x1, y1 = min(w, int(px) + half + 1), min(h, int(py) + half + 1)
            if x1 > x0 and y1 > y0:
                roi = frame[y0:y1, x0:x1]
                roi_gray = gray[y0:y1, x0:x1] if gray is not None else None
                if fast_ok:
                    native_det = self._detect_native_fast(
                        roi, ranges, roi_gray, rich=False)
                    roi_hit = native_det is not None
                    if roi_hit:
                        native_det.x += x0
                        native_det.y += y0
                else:
                    local, _ = self._detect_from_ranges(
                        roi, ranges, do_subpixel=True, gray=roi_gray,
                        wb_gains=wb_gains, noisy_mask=noisy,
                        prev_center=(px - x0, py - y0),
                        prev_radius=self._prev_radius, prev_gap=gap)
                    if local:
                        for det in local:
                            det.x += x0
                            det.y += y0
                            if det.contour is not None:
                                det.contour += (x0, y0)
                        roi_hit = True
                        dets, mask = local, None
        if (not roi_hit and fast_ok
                and self._prev_center is not None
                and self._prev_radius is not None
                and self.cfg.min_radius <= self._prev_radius <= self.cfg.max_radius):
            seed_anchor = None
            if self._seed is not None and self._frame_idx == self._seed_frame:
                seed_anchor = (self._seed[0], self._seed[1],
                               max(self.cfg.color.seed_gate_min_px,
                                   self.cfg.color.seed_gate_ratio * self._seed[2]))
            native_det = self._detect_native_fast(
                frame, ranges, gray, seed_anchor=seed_anchor)
        # ⚠️ 冷启动帧（`_prev_center is None`）**故意不走**原生核：原生圆度是
        # Cauchy-Crofton 估计（光栅化实心圆盘 ≈0.99），而 OpenCV 轮廓路线的圆度是
        # `4πA/P²`（同一张图只有 ≈0.88），两套口径差 0.1，直接决定
        # `min_score` 这道门放在哪里。`selftest_plugins` §6 用
        # `min_score=0.99 → 0 候选` 钉住了这个语义；冷启动换口径就会让
        # "把 min_score 调高"失效。跟踪期本来就一直走原生核（v4 起如此），
        # 所以这里保持原样：**冷启动仍走轮廓流水线**。
        if native_det is not None:
            dets, mask = [native_det], None
        elif not roi_hit:
            dets, mask = self._detect_from_ranges(
                frame, ranges, do_subpixel=True, gray=gray,
                wb_gains=wb_gains, noisy_mask=noisy,
                prev_center=self._prev_center,
                prev_radius=self._prev_radius, prev_gap=gap)

        dets = self._rank(dets, self._frame_idx, mask=mask)

        if (not dets and self._seed is not None
                and self._frame_idx > self._seed_frame
                and self._prev_center is not None and self._prev_radius):
            # 最多外推 3 帧：丢了几十帧还按老速度往前推，只会把搜索窗带到画面外，
            # 然后"越推越远、永远找不回"。
            gap = min(3, max(1, self._frame_idx - (self._prev_frame_idx
                                                    if self._prev_frame_idx is not None
                                                    else self._frame_idx)))
            pred = (self._prev_center[0] + self._vel[0] * gap,
                    self._prev_center[1] + self._vel[1] * gap)
            fallback = None
            if gray is None and self.cfg.color.seed_edge_follow:
                # v8：只转预测圆周围的小片灰度（与全帧 BGR2GRAY 逐位一致）。
                search = max(2.5, 0.30 * self._prev_radius)
                gc = _gray_crop_for_refine(
                    frame, pred[0], pred[1], self._prev_radius, search=search)
                if gc is not None:
                    g_crop, gx0, gy0 = gc
                    fb = self._edge_follow(
                        g_crop, (pred[0] - gx0, pred[1] - gy0),
                        self._prev_radius)
                    if fb is not None:
                        fb.x += gx0
                        fb.y += gy0
                        fallback = fb
            else:
                fallback = self._edge_follow(gray, pred, self._prev_radius)
            if fallback is not None:
                dets = [fallback]

        if dets:
            d = dets[0]
            if self._prev_center is not None and self._prev_frame_idx is not None:
                gap = max(1, self._frame_idx - self._prev_frame_idx)
                vx = (d.x - self._prev_center[0]) / gap
                vy = (d.y - self._prev_center[1]) / gap
                if gap <= 3:
                    self._vel = (0.35 * self._vel[0] + 0.65 * vx,
                                 0.35 * self._vel[1] + 0.65 * vy)
                else:
                    self._vel = (vx, vy)
            self._prev_center = (d.x, d.y)
            self._prev_radius = d.radius
            self._prev_frame_idx = self._frame_idx
            if self._seed is not None and self._frame_idx >= self._seed_frame:
                self._anchor_done = True
            if self.cfg.color.mode == "auto":
                self._auto_misses = 0
        elif self.cfg.color.mode == "auto":
            self._auto_misses += 1

        self._diagnose(mask, dets)
        return dets

    # ------------------------------------------------------------------
    def debug_snapshot(self) -> dict:
        return dict(self._diag, error=self.last_error, has_seed=self._seed is not None)
