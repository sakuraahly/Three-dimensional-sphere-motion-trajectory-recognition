"""跨视图联合细化：用极线约束把左右圆心**一起**解出来（B-166）。

## 为什么不能各解各的

镜面球的可见轮廓弧只有整圈的 25%~35%（`B-130`）。拿这么短的一段弧去做圆拟合，
圆心在「弧的切线方向」上几乎是自由的 —— 弧往哪儿偏一点，拟合圆心就跟着滑。
实测（`B-165`，79 对双检出）：同一帧左右两路独立细化出的圆心，映射到校正坐标系后
**y 差中位 −28.1 px**；而同一对点由人手点选时只差 0.08 px。几何和标定都没问题，
是**圆心估计各偏一边**。

## 做法：共享 v，各解 u

极线校正之后，真正的同名点必须落在**同一行**（同一个 v）。所以不要问"左圆心在哪、
右圆心在哪"，而要问"哪个 v 让左右两边同时最像球心"。这就把一个二维病态问题
变成一维搜索：

    v 固定 -> 左右各自在自己的打分表上对 u 取 argmax -> 两侧分数相加
    -> 取总分最大的 v -> 两边共用这个 v

单看一侧，v 可能被一段弧"拖"得很远；两侧**共用一个 v** 之后，一段弧没有的信息
由另一段弧补上，交点才是球心。本项目实测的 28 px 差，根因就在这里。

## u 为什么要单独加个弱先验

极线约束只约束 v，**u（视差方向）没有任何跨视图约束**。而弧的切线方向若是沿 u
的，那一侧的 u 同样病态：打分表在 ±搜索半径内几乎是平的，argmax 就变成了"取噪声
最大处"。实测（1080p、r=70、12 点钟方向的弧）这种漂移能到 **+17 px** —— 而 u 偏
1 px 就是视差偏 1 px，深度直接偏掉几个百分点。所以 u 只允许在"有证据"的地方动：
以输入 u 为中心的弱二次先验，有信息时它可忽略，没信息时把人留在原处。
v 不需要这个先验 —— 它的信息来自**另一路**，那才是这个方法的意义。

## 打分表怎么来

对 ROI 求 Sobel 幅值图，再与**环核**（半径 r 的圆环，归一化成均值）做一次
`matchTemplate(TM_CCORR)`，得到"以任意点为圆心、半径 r 的环上平均梯度"的打分表。
一次卷积拿到所有候选中心的分，比 72 条射线逐点采样快两个数量级。
用 `matchTemplate` 而非 `filter2D`：两者取值逐位相同（实测 max diff 0.0），
但前者只输出合法中心的那个 50x50 网格且快约 1.7 倍（1080p 一对 ~2.5 ms）。

## 代码里的两条硬约定

- **不整帧 remap**：只对球周围一个小窗口校正。窗口的**行范围两侧完全相同**
  （见 `refine_pair` 里的 `row0/row1`），所以两边的打分表逐行对齐，v 就是同一个 v；
  这是本模块防止"两边 v 口径错位"的唯一机制，改窗口定义前先看那段。
- **半径一律用输入值**，绝不从边缘重估（`B-130` 已定：镜面球半径量不准）。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import cv2
import numpy as np

from calib.params import StereoRig
from sphere_tracker.types import Detection
from stereo.triangulate import rectify_point_left, rectify_point_right

_LOGGER = logging.getLogger(__name__)

#: 默认搜索半径 = clip(0.35*radius, 6, 60) px。
#:
#: 0.35 的来处：`B-165` 的搜索窗扫描里，20/40/60 px 三档的中位 dy 依次是
#: −23.1/−12.8/−13.0 px，但窗口给到 60 时开始把背景吸进来（contour 占比掉到 72%）。
#: 真正要解决的是"两侧各偏一边"，不是"窗口不够大"，所以这里只给到能覆盖
#: 检测框中心偏移的量级，剩下的交给 v 的联合搜索。
DEFAULT_SEARCH_FACTOR: float = 0.35
SEARCH_MIN_PX: float = 6.0
SEARCH_MAX_PX: float = 60.0

#: 轮廓支撑（覆盖率 0..1）下限。
#:
#: 0.12 是"真球最差也该有一成多射线有轮廓"的宽松界，但独立验证（`joint-eval`）
#: 在坏几何会话上抓到它**放过了假点**：球被框在木门框/手机上时支撑 0.17 / 0.18
#: 照样通过，三角化出来的 Z≈0.22 m 看起来完全正常。而真球在人手确认处的支撑是
#: 左 0.271 / 右 0.333（健康会话中位）。所以门限必须落在两簇之间：
#: 假点 ≤0.18、真球 ≥0.27 → 取 0.22。
#: 代价写在前面：健康会话里支撑偏低的那部分帧会被一起拒掉（宁可少配，不造假点）。
#: 这个界只有两段录像的样本，**仍需要更多会话校准**，不要当成已定论的物理常数。
DEFAULT_MIN_SUPPORT: float = 0.22

#: 共享 v 之后**保留**的轮廓支撑比例下限（两侧都要满足）。
#:
#: 这条是防"自证"的：共享 v 的定义就是把极线残差压到 0，拿"dv 变小了"当采纳依据
#: 等于把结论当前提 —— 左路是球、右路是灯管的一对，也会被拉到某个 v 上然后过门。
#: 只有跟约束无关的量才作数：每侧**自己**的最优 (u,v) 处有多少轮廓支撑，
#: 共享 v 之后还剩多少。真是同一颗球的同一条轮廓，共享不会丢多少；
#: 丢得多就说明有一侧根本不在球上。
DEFAULT_MIN_SUPPORT_KEEP: float = 0.85

#: v 差至少要改善这么多才值得动坐标。0.5 px 是"比检测噪声小、没有采纳价值"的界；
#: 小于它时采纳只会把两个数改得更不确定，不如原样返回。
DEFAULT_MIN_GAIN_PX: float = 1.0

#: 半径下限：再小的话环核只有几个像素，打分表基本是噪声。
MIN_RADIUS_PX: float = 5.0
#: 半径上限：按实际帧尺寸再收紧（`min(MAX_RADIUS_PX, max(h, w))`）。
#: 防止异常/恶意半径（例如 1e9）在 `_ring_kernel` 里展开 mgrid 时直接 OOM。
MAX_RADIUS_PX: float = 1024.0

# ---- 环核 ---------------------------------------------------------------
#: 环带宽下限 2 px：r 小时环上仍要有足够像素取平均，否则分数被量化噪声主导。
_RING_BAND_MIN = 2.0
#: 带宽随半径走（8%）：r=70 时 5.6 px。
#:
#: 不能更窄：镜面球的半径量不准（`B-130` 只有 25%~35% 的轮廓，半径的相对误差
#: 在 10% 量级），环太窄就等于假设"半径是对的"，分数会随着半径抖动整体塌掉。
_RING_BAND_FRAC = 0.08

# ---- 支撑判据 -----------------------------------------------------------
#: 射线上取到的径向梯度最大值，要比"这块 ROI 的底噪"强多少倍才算"这条射线有轮廓"。
#: 底噪用 Sobel 幅值的**中位数**（ROI 内取样）—— 真实画面里镜面球内部满是反射纹理，
#: 绝对阈值分不出球心，只能跟这块区域自己的底噪比。
_SUPPORT_GRAD_K = 3.0
#: 绝对下限：全黑/全白画面里底噪≈0，没有它的话一点 JPEG 噪声都能"过门"。
_SUPPORT_GRAD_MIN = 8.0
#: 环上射线数。96 的角分辨率 3.75°，对 r>=5 px 的球仍是亚像素级间距。
_SUPPORT_ANGLES = 96
#: 支撑的径向采样带宽：max(3 px, 15% 半径)。
#:
#: 为什么必须是一个**带**而不是"正好在 r 那一圈"：镜面球的半径只有 25%~35% 的
#: 轮廓可量，相对误差 10%~20%（`B-130`），再加上圆心本身 1~2 px 残差、真机相机
#: 把球边缘散焦摊成 5~8 px 过渡带 —— 死卡 r 会把真边缘整圈漏掉。
#: 实测（真实种子帧 20261101-205709 L104）：死卡 r 得 0.03~0.05（全拒），
#: 改成 r ± max(3, 0.15r) 取径向最大值后得 0.30 / 0.91（真球），纯噪声仍是 0.00。
_SUPPORT_BAND_FRAC = 0.15
_SUPPORT_BAND_MIN = 3.0
#: 径向采样步长（px）。0.5 是为了不错过被散焦摊开的软边，1.0 会漏峰。
_SUPPORT_STEP_PX = 0.5

# ---- u 方向的弱先验 -----------------------------------------------------
#: 先验宽度：0.25*搜索半径（至少 2 px）。
#: 物理含义是"检测器给的 u 可信到这个量级"（CSRT 框中心 / 轮廓质心都在 2~5 px 内）。
_U_PRIOR_SIGMA_FRAC = 0.25
#: 偏离 1 个先验宽度时扣掉峰值的比例。10% 足以压住"平顶上的噪声漂移"，
#: 又远小于有信息一侧 1 px 内的分数落差（实测几十个百分点），不会拖偏好解。
_U_PRIOR_REL = 0.10

#: 校正映射缓存条数。一帧一对只算一次，缓存是为了跨帧复用；
#: 上限 8 条足够覆盖"左右 x 一两个分辨率"的常见用法。
_MAP_CACHE_MAX = 8
#: 键包含 `(side, w, h, K/D/R/P 内容字节)` —— 按内容而不是 `id(rig)` 缓存，
#: 跨 rig 绝不会别名，rig 的矩阵被就地修改也不会命中旧映射。
_MAP_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
#: 环核缓存（半径基本不变，但每帧重算一个 153x153 的核要 0.4 ms）。
_KERNEL_CACHE: dict[float, tuple[np.ndarray, int]] = {}
_KERNEL_CACHE_MAX = 16
#: 核半径硬上限（防御性兜底；refine_pair 会先用 MAX_RADIUS_PX 明确拒绝）。
_KERNEL_RADIUS_HARD_MAX = 4096.0
#: 射线方向表（角分辨率固定）：预先算好，_ray_support 每次调用省掉
#: linspace + cos/sin。数值与逐次重算逐位相同（同一组角度同一个库函数）。
_SUPPORT_ANG = np.linspace(0.0, 2.0 * math.pi, _SUPPORT_ANGLES, endpoint=False)
_SUPPORT_COS = np.cos(_SUPPORT_ANG)
_SUPPORT_SIN = np.sin(_SUPPORT_ANG)
_SUPPORT_RAY_IDX = np.arange(_SUPPORT_ANGLES)
#: 每个半径的 (rr·cos, rr·sin) 采样网格缓存（键为精确半径，避免近似错配）。
_SUPPORT_GRID_CACHE: dict[float, tuple[np.ndarray, np.ndarray] | None] = {}
_SUPPORT_GRID_MAX = 16
#: 支撑网格半径的防御上限（防止异常半径展开巨大采样网格）。
_SUPPORT_GRID_RADIUS_MAX = 4096.0
#: ROI 在候选范围外额外的像素余量（与原实现的 +2 保持一致）。
_ROI_MARGIN_PX = 2


@dataclass
class JointRefineResult:
    """一次跨视图联合细化的结果。

    `left` / `right` 是**原始像素坐标**：未采纳时**原样**返回输入（不做任何微调），
    所以调用方可以放心把它当"检测结果的可能改进版"直接替换。
    `dv_before` / `dv_after` 都是"校正坐标系下两路 y 之差的绝对值"，
    **同一把尺**，可以直接相减看改善。`radius` 不在返回值里 —— 半径不参与细化。
    """

    left: tuple[float, float]
    right: tuple[float, float]
    dv_before: float
    dv_after: float
    applied: bool
    reason: str
    support_left: float = 0.0
    support_right: float = 0.0
    #: 该侧**独立最优**时的支撑（各自取自己的 argmax，不受共享 v 约束）。
    #: 唯一用途是算 `support / own` 这个**保留率** —— 共享 v 一定让某侧离开它
    #: 最舒服的位置，掉了多少支撑是这方法付的代价，也是唯一与约束无关的独立量。
    support_left_own: float = 0.0
    support_right_own: float = 0.0


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def _as_gray(img: np.ndarray | None) -> np.ndarray | None:
    """把任意常见格式转成单通道灰度；转不了返回 None。

    调用方按约定应直接给灰度图；这里兜一层是因为"三通道传进来"只会让
    Sobel 变成三通道、后续打分静默算成 (H,W,3)，而 argmax 还能跑通 ——
    错得无声无息。
    """
    if img is None:
        return None
    try:
        arr = np.asarray(img)
    except (TypeError, ValueError):
        return None
    if arr.ndim == 0 or arr.size == 0:
        return None
    if arr.ndim == 2:
        return arr if arr.shape[0] > 0 and arr.shape[1] > 0 else None
    if arr.ndim == 3:
        if arr.shape[0] <= 0 or arr.shape[1] <= 0 or arr.shape[2] <= 0:
            return None
        if arr.shape[2] == 1:
            return arr[:, :, 0]
        if arr.shape[2] in (3, 4):
            code = (cv2.COLOR_BGR2GRAY if arr.shape[2] == 3
                    else cv2.COLOR_BGRA2GRAY)
            try:
                return cv2.cvtColor(arr, code)
            except (cv2.error, TypeError, ValueError):
                try:
                    return cv2.cvtColor(np.ascontiguousarray(arr), code)
                except (cv2.error, TypeError, ValueError):
                    return None
    return None


def _rig_params_ok(rig) -> bool:
    """标定矩阵必须有限、非奇异且基线非零；校正模式下 R1/P1/R2/P2 不能缺。

    这些检查只读几个 3x3/3x4 小矩阵（微秒级），把原本会在
    ``initUndistortRectifyMap`` / ``undistortPoints`` 里发生的 cv2 崩溃或
    NaN 传播变成一条可读的“未做联合细化”原因。
    """
    try:
        rect = str(getattr(rig, "rectification", "") or "").strip().lower()
        for name in ("K1", "K2"):
            arr = np.asarray(getattr(rig, name), dtype=np.float64)
            if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
                return False
            if abs(float(arr[2, 2])) <= 1e-12:
                return False
            det = float(np.linalg.det(arr))
            if not math.isfinite(det) or abs(det) <= 1e-12:
                return False
        for name in ("D1", "D2"):
            arr = np.asarray(getattr(rig, name), dtype=np.float64)
            if arr.size == 0 or not np.all(np.isfinite(arr)):
                return False
        arr = np.asarray(getattr(rig, "R"), dtype=np.float64)
        if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
            return False
        det = float(np.linalg.det(arr))
        if not math.isfinite(det) or abs(det) <= 1e-12:
            return False
        T = np.asarray(getattr(rig, "T"), dtype=np.float64).ravel()
        if T.size < 3 or not np.all(np.isfinite(T[:3])):
            return False
        if float(np.linalg.norm(T[:3])) <= 1e-12:
            return False
        if rect not in ("none_raw", "not_applicable"):
            for name in ("R1", "R2"):
                val = getattr(rig, name, None)
                if val is None:
                    return False
                arr = np.asarray(val, dtype=np.float64)
                if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
                    return False
                det = float(np.linalg.det(arr))
                if not math.isfinite(det) or abs(det) <= 1e-12:
                    return False
            for name in ("P1", "P2"):
                val = getattr(rig, name, None)
                if val is None:
                    return False
                arr = np.asarray(val, dtype=np.float64)
                if (arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 3
                        or arr.shape[1] > 4 or not np.all(np.isfinite(arr))):
                    return False
                det = float(np.linalg.det(arr[:3, :3]))
                if not math.isfinite(det) or abs(det) <= 1e-12:
                    return False
        return True
    except (AttributeError, TypeError, ValueError, OverflowError,
            np.linalg.LinAlgError):
        return False


def _bilinear(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """在 img 上按浮点坐标双线性取值（越界钳到边界）。

    不用 `cv2.remap`：这里每次只取几十个点，走 remap 要先造 map 数组，
    开销比取值本身还大。
    """
    h, w = img.shape[:2]
    x = np.clip(np.asarray(xs, np.float64), 0.0, w - 1.0)
    y = np.clip(np.asarray(ys, np.float64), 0.0, h - 1.0)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return np.full(x.shape if x.shape else (), np.nan, dtype=np.float64)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = x - x0
    fy = y - y0
    return (img[y0, x0].astype(np.float64) * (1.0 - fx) * (1.0 - fy)
            + img[y0, x1].astype(np.float64) * fx * (1.0 - fy)
            + img[y1, x0].astype(np.float64) * (1.0 - fx) * fy
            + img[y1, x1].astype(np.float64) * fx * fy)


def _rectify_maps(rig: StereoRig, side: str, size: tuple[int, int]):
    """(side, 图像尺寸) 对应的校正映射，按目标矩阵**内容**缓存。

    ## 为什么不用 `rig.rectify_maps()`

    那个入口只按 `rig.image_size` 生成映射。若送进来的帧尺寸与标定记录不一致，
    映射会按旧尺寸建、`remap` 却按新尺寸索引 —— 结果是"静默地整体错位"，
    比报错难查得多。这里按**实际帧尺寸**建映射。

    ## 为什么用 `rig._side_target / _undistort_target`

    `P` 的 3x3 块在 `none_raw` 下是 `K2·R` 而不是新内参（见
    `calib/params.py::_undistort_target`）。自己去拼 `R1/P1` 就等于把口径
    写死成 parallel，右图会被多转一次 R。口径**只允许有一个来源**，
    所以哪怕那是私有方法也照用 —— 复制一份公式才是真的错。

    ## 缓存键为什么是字节而不是 `id(rig)`

    `id(rig)` 在对象回收后会被复用，且同一个 rig 的 K/D/R/P 若被就地修改，
    旧映射会静默命中。内容键让"不同标定"和"同一对象改了标定"都不会串缓存；
    键只有几个小矩阵的字节（< 1 KB）。
    """
    if side not in ("left", "right"):
        raise ValueError(f"未知的 side：{side!r}（只支持 'left' / 'right'）")
    try:
        w, h = int(size[0]), int(size[1])
    except (TypeError, ValueError, OverflowError, IndexError) as exc:
        raise ValueError(f"图像尺寸非法：{size!r}") from exc
    if w <= 0 or h <= 0:
        raise ValueError(f"图像尺寸非法：{(w, h)}")

    K, D, R, P = rig._side_target(side)                      # noqa: SLF001
    R, P = rig._undistort_target(R, P, K)                    # noqa: SLF001
    try:
        K_a = np.ascontiguousarray(K, dtype=np.float64)
        D_a = np.ascontiguousarray(D, dtype=np.float64)
        R_a = np.ascontiguousarray(R, dtype=np.float64)
        P_a = np.ascontiguousarray(P, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"标定矩阵无法转成数值数组：{exc}") from exc
    if not all(np.all(np.isfinite(a)) for a in (K_a, D_a, R_a, P_a)):
        raise ValueError("标定矩阵含非有限值（NaN/Inf），无法生成校正映射")
    key = (side, w, h, K_a.tobytes(), D_a.tobytes(),
           R_a.tobytes(), P_a.tobytes())
    hit = _MAP_CACHE.get(key)
    if hit is not None:
        return hit

    try:
        map1, map2 = cv2.initUndistortRectifyMap(
            K_a, D_a, R_a, P_a, (w, h), cv2.CV_32FC1)
    except cv2.error as exc:
        raise ValueError(f"校正映射生成失败：{exc}") from exc
    if (map1 is None or map2 is None or map1.size == 0 or map2.size == 0
            or map1.shape[:2] != (h, w) or map2.shape[:2] != (h, w)):
        raise ValueError("校正映射生成失败（尺寸不符）")
    if not (np.all(np.isfinite(map1)) and np.all(np.isfinite(map2))):
        raise ValueError("校正映射含非有限值（K/R/P 可能退化）")
    map1.flags.writeable = False
    map2.flags.writeable = False
    if len(_MAP_CACHE) >= _MAP_CACHE_MAX:
        _MAP_CACHE.pop(next(iter(_MAP_CACHE)), None)
    _MAP_CACHE[key] = (map1, map2)
    return map1, map2


def _ring_band(radius: float) -> float:
    """环核带宽：至少 2 px（r 小时环上也得有足够像素取平均），大球按 8% 走。"""
    try:
        r = float(radius)
    except (TypeError, ValueError, OverflowError):
        return _RING_BAND_MIN
    if not math.isfinite(r) or r <= 0.0:
        return _RING_BAND_MIN
    return max(_RING_BAND_MIN, _RING_BAND_FRAC * r)


def _ring_kernel(radius: float) -> tuple[np.ndarray, int]:
    """半径 `radius` 的环核 + 半边长。返回 (kernel, half)，`kernel` 边长 2*half+1。

    核的**边长必须盖住半径**（`2*ceil(r+band)+1`）：只按带宽开方窗是常见错，
    那时核里一个 1 都没有，归一化的分母为 0，卷积会退化成"原图照抄"，
    打分表看着有值、其实只是中心点自己的梯度 —— 静默失效。

    非法/超大半径返回安全的 1x1 占位核（不抛异常、不分配巨数组）；正常半径
    按精确浮点值缓存，核数组设为只读，缓存内容不会被误改。
    """
    try:
        r = float(radius)
    except (TypeError, ValueError, OverflowError):
        r = float("nan")
    if (not math.isfinite(r) or r <= 0.0
            or r > _KERNEL_RADIUS_HARD_MAX):
        return np.ones((1, 1), np.float32), 0
    hit = _KERNEL_CACHE.get(r)
    if hit is not None:
        return hit
    band = _ring_band(r)
    half = int(math.ceil(r + band))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    dist = np.hypot(xx, yy)
    mask = (dist >= r - band) & (dist <= r + band)
    total = float(mask.sum())
    kern = (mask.astype(np.float32) / total if total > 0.0
            else np.ones((1, 1), np.float32))
    kern.flags.writeable = False
    if len(_KERNEL_CACHE) >= _KERNEL_CACHE_MAX:
        _KERNEL_CACHE.pop(next(iter(_KERNEL_CACHE)), None)
    _KERNEL_CACHE[r] = (kern, half)
    return kern, half


def _grad_tables(roi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ROI 的 (gx, gy, 幅值)。幅值用 float32，环核卷积直接用。"""
    gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    return gx, gy, cv2.magnitude(gx, gy)


def _support_band(radius: float) -> float:
    """支撑的径向采样带宽：max(3 px, 15% 半径)。"""
    try:
        r = float(radius)
    except (TypeError, ValueError, OverflowError):
        return _SUPPORT_BAND_MIN
    if not math.isfinite(r) or r <= 0.0:
        return _SUPPORT_BAND_MIN
    return max(_SUPPORT_BAND_MIN, _SUPPORT_BAND_FRAC * r)


def _median_value(values) -> float:
    """`np.median` 的等价快路径（少掉多层包装/类型调度，奇偶口径一致）。"""
    try:
        arr = np.asarray(values).ravel()
    except (TypeError, ValueError):
        return float("nan")
    n = int(arr.size)
    if n == 0:
        return float("nan")
    k = n // 2
    try:
        if n % 2:
            part = np.partition(arr, k)
            return float(part[k])
        part = np.partition(arr, (k - 1, k))
        return float(part[k - 1] + part[k]) / 2.0
    except (TypeError, ValueError):
        return float("nan")


def _ray_support(gx: np.ndarray, gy: np.ndarray, floor: float,
                 cx: float, cy: float, radius: float) -> tuple[float, float]:
    """射线上有多少比例的"看到轮廓"，以及这些射线的平均强度。返回 (支撑, 平均幅值)。

    ## 为什么是**沿射线取径向最大值**，不是"正好在 r 那一圈"

    第一版按半径 r 精确采样，真实画面上直接归零（实测种子帧 0.03~0.05，全拒）。
    原因是两个叠加：① 镜面球半径只有 25%~35% 的轮廓可量，相对误差 10%~20%
    （`B-130`）；② 真机相机的球边缘被散焦摊成 5~8 px 的过渡带，峰值根本不在
    r 上。改成 `r ± max(3, 0.15r)` 里取最大值之后，同一帧得 0.30 / 0.91（真球），
    纯噪声仍是 0.00 —— 分离度反而更好，因为它量的是"这条射线附近有没有边"，
    而不是"半径估计准不准"。

    ## 判据是三重

    ① **径向分量要强**：只认沿半径方向的梯度（切向梯度对"圆"没有意义）。
    ② **要比底噪强 K 倍**：底噪取 ROI 的 Sobel 幅值中位数（对真实画面很关键：
       镜面球内部满是反射纹理，绝对阈值分不出球心，只能跟这块区域自己的底噪比）。
    ③ **符号要一致**：真球轮廓在一段弧里要么全"由暗到亮"、要么全"由亮到暗"。

    平均幅值只作打分表的次排序（`support` 相同的那一片里挑幅值大的），
    不参与采纳判据。
    """
    if not isinstance(gx, np.ndarray) or not isinstance(gy, np.ndarray):
        return 0.0, 0.0
    if gx.ndim != 2 or gy.shape != gx.shape or gx.size == 0:
        return 0.0, 0.0
    try:
        radius_f = float(radius)
        cx_f = float(cx)
        cy_f = float(cy)
        floor_f = float(floor)
    except (TypeError, ValueError, OverflowError):
        return 0.0, 0.0
    if not (math.isfinite(radius_f) and math.isfinite(cx_f)
            and math.isfinite(cy_f) and math.isfinite(floor_f)
            and radius_f > 1.0):
        return 0.0, 0.0
    grid = _support_grid(radius_f)
    if grid is None:
        return 0.0, 0.0
    dx, dy = grid
    h, w = gx.shape
    xs = np.clip(cx_f + dx, 0.0, w - 1.0).astype(np.float32)
    ys = np.clip(cy_f + dy, 0.0, h - 1.0).astype(np.float32)
    # 一次 remap 拿到 (径向采样, 射线) 整片，比逐条射线逐点取值快两个量级
    try:
        gxs = cv2.remap(gx, xs, ys, cv2.INTER_LINEAR)
        gys = cv2.remap(gy, xs, ys, cv2.INTER_LINEAR)
    except cv2.error:
        return 0.0, 0.0
    gr = gxs * _SUPPORT_COS[None, :] + gys * _SUPPORT_SIN[None, :]
    pick = np.argmax(np.abs(gr), axis=0)
    best = gr[pick, _SUPPORT_RAY_IDX]                  # 每条射线上最强的那一点（带符号）
    thr = max(_SUPPORT_GRAD_K * floor_f, _SUPPORT_GRAD_MIN)
    strong = np.abs(best) >= thr
    if int(strong.sum()) < 3:
        return 0.0, 0.0
    med = _median_value(best[strong])
    if not math.isfinite(med):
        return 0.0, 0.0
    sign = 1.0 if med >= 0.0 else -1.0
    ok = strong & (best * sign > 0.0)
    n_ok = int(ok.sum())
    if n_ok == 0:
        return 0.0, 0.0
    mean_amp = float(np.abs(best[ok]).mean())
    if not math.isfinite(mean_amp):
        return 0.0, 0.0
    return float(n_ok / _SUPPORT_ANGLES), mean_amp


def _support_grid(radius: float) -> tuple[np.ndarray, np.ndarray] | None:
    """``radius`` 对应的径向采样偏移网格 ``(dx, dy)``；采样点不足 2 时返回 None。"""
    try:
        r = float(radius)
    except (TypeError, ValueError, OverflowError):
        return None
    if (not math.isfinite(r) or r <= 0.0
            or r > _SUPPORT_GRID_RADIUS_MAX):
        return None
    hit = _SUPPORT_GRID_CACHE.get(r)
    if hit is not None or r in _SUPPORT_GRID_CACHE:
        return hit
    band = _support_band(r)
    rr = np.arange(r - band, r + band + 1e-6, _SUPPORT_STEP_PX)
    if rr.size < 2:
        grid = None
    else:
        dx = np.outer(rr, _SUPPORT_COS)
        dy = np.outer(rr, _SUPPORT_SIN)
        dx.flags.writeable = False
        dy.flags.writeable = False
        grid = (dx, dy)
    if len(_SUPPORT_GRID_CACHE) >= _SUPPORT_GRID_MAX:
        _SUPPORT_GRID_CACHE.pop(next(iter(_SUPPORT_GRID_CACHE)), None)
    _SUPPORT_GRID_CACHE[r] = grid
    return grid


def _best_u(strip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每行在 u 方向的 argmax 列号与亚像素偏移。`strip` 形状 (nv, nu)。

    贴边时偏移取 0：抛物线在窗口外没有定义，硬插值只会更差。
    """
    arr = np.asarray(strip, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        nv = int(arr.shape[0]) if arr.ndim >= 1 else 0
        return (np.zeros(nv, dtype=np.int64),
                np.zeros(nv, dtype=np.float64))
    nv, nu = arr.shape
    idx = np.argmax(arr, axis=1)
    rows = np.arange(nv)
    peak = np.asarray(arr[rows, idx], dtype=np.float64)
    lo = np.asarray(arr[rows, np.maximum(idx - 1, 0)], dtype=np.float64)
    hi = np.asarray(arr[rows, np.minimum(idx + 1, nu - 1)], dtype=np.float64)
    denom = lo - 2.0 * peak + hi
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.where(np.abs(denom) > 1e-9, 0.5 * (lo - hi) / denom, 0.0)
    delta = np.where(np.isfinite(delta), delta, 0.0)
    delta = np.clip(delta, -0.5, 0.5)
    delta[(idx <= 0) | (idx >= nu - 1)] = 0.0
    return idx, delta


# --------------------------------------------------------------------------
# 主入口
# --------------------------------------------------------------------------
def refine_pair(
    gray_left: np.ndarray,
    gray_right: np.ndarray,
    det_left: Detection,
    det_right: Detection,
    rig: StereoRig,
    *,
    search_px: float | None = None,
    min_support: float = DEFAULT_MIN_SUPPORT,
    min_gain_px: float = DEFAULT_MIN_GAIN_PX,
    min_support_keep: float = DEFAULT_MIN_SUPPORT_KEEP,
) -> JointRefineResult:
    """用极线约束联合细化左右圆心（**共享 v，各解 u**）。

    参数
    ----
    gray_left / gray_right
        **单通道灰度**（调用方保证）。传三通道也能跑（内部 `cvtColor`），
        但那意味着调用方多做了一次无用的转换，1080p 上不值。两幅图尺寸必须一致。
    det_left / det_right
        检测结果，用到 `.x .y .radius`。**半径只当尺度用，不会被改**。
    rig
        `calib.params.StereoRig`。要求已做极线校正（`rectification` 不是
        `none_raw`）—— 未校正时"同一 v"这句话本身不成立，直接降级。
    search_px
        搜索半径（px）。默认 `clip(0.35*radius, 6, 60)`，`radius` 取两路均值。
    min_support
        两侧轮廓支撑下限，低于它不采纳。
    min_support_keep
        共享 v 之后支撑**保留率**的下限（两侧都要满足）。这是唯一的防自证判据：
        `dv_after` 是按定义压出来的，不能当成绩；能作数的是"共享 v 让每侧离开自己
        最舒服的位置之后，还剩下多少轮廓支撑"。掉太多 = 这两处根本不是同一条轮廓。
    min_gain_px
        v 差至少要改善这么多才采纳。

    返回
    ----
    :class:`JointRefineResult`。**未采纳且输入为有限值时，`left/right` 是输入的**
    **逐位拷贝**（不是"算完发现不行就返回算出来的数"）；非有限输入会被拒绝并
    把对应分量替换成有限的 0.0（不向结果传播 NaN/Inf）。`reason` 永远非空、
    中文、可读。
    """
    def _finite_or_zero(value, default: float = 0.0) -> float:
        try:
            v = float(value)
        except (TypeError, ValueError, OverflowError):
            return float(default)
        return v if math.isfinite(v) else float(default)

    def _extract(det):
        try:
            x = float(det.x)
            y = float(det.y)
            r = float(det.radius)
        except (AttributeError, TypeError, ValueError, OverflowError):
            return None, None
        safe = (x if math.isfinite(x) else 0.0,
                y if math.isfinite(y) else 0.0)
        return safe, (x, y, r)

    left_safe, left_vals = _extract(det_left)
    right_safe, right_vals = _extract(det_right)
    left_in = left_safe if left_safe is not None else (0.0, 0.0)
    right_in = right_safe if right_safe is not None else (0.0, 0.0)

    def _keep(reason: str, dv_before: float = 0.0,
              sl: float = 0.0, sr: float = 0.0,
              ol: float = 0.0, orr: float = 0.0) -> JointRefineResult:
        dv = _finite_or_zero(dv_before)
        return JointRefineResult(left=left_in, right=right_in,
                                 dv_before=dv, dv_after=dv,
                                 applied=False, reason=reason,
                                 support_left=_finite_or_zero(sl),
                                 support_right=_finite_or_zero(sr),
                                 support_left_own=_finite_or_zero(ol),
                                 support_right_own=_finite_or_zero(orr))

    try:
        if left_vals is None or right_vals is None:
            return _keep("检测结果缺失或字段非法（需要有限的 x/y/radius），"
                         "未做联合细化")
        if rig is None:
            return _keep("没有标定参数，无法建立极线约束")
        if str(getattr(rig, "rectification", "") or "").strip().lower() in (
                "none_raw", "not_applicable"):
            return _keep("该标定未做极线校正（none_raw），没有\"同一 v\"可言，"
                         "不做跨视图细化")
        if not _rig_params_ok(rig):
            return _keep("标定参数含非有限值或基线为零（K/D/R/T/校正矩阵退化），"
                         "无法建立极线约束，未做联合细化")
        x_l, y_l, rl = left_vals
        x_r, y_r, rr = right_vals
        if not (math.isfinite(x_l) and math.isfinite(y_l)
                and math.isfinite(x_r) and math.isfinite(y_r)):
            return _keep("检测圆心坐标非有限（NaN/Inf），未做联合细化")

        gl = _as_gray(gray_left)
        gr = _as_gray(gray_right)
        if gl is None or gr is None:
            return _keep("灰度图为空或通道数不支持，未做联合细化")
        if gl.shape[:2] != gr.shape[:2]:
            return _keep(f"左右图尺寸不一致（{gl.shape[:2]} vs {gr.shape[:2]}），"
                         "无法按同一行对齐")
        for arr in (gl, gr):
            if arr.dtype.kind not in "uif":
                return _keep(f"灰度图数据类型不支持（{arr.dtype}），未做联合细化")
            if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
                return _keep("灰度图含非有限值（NaN/Inf），未做联合细化")

        h, w = gl.shape[:2]
        if (x_l < 0.0 or y_l < 0.0 or x_l > w - 1.0 or y_l > h - 1.0
                or x_r < 0.0 or y_r < 0.0 or x_r > w - 1.0 or y_r > h - 1.0):
            return _keep("检测圆心超出图像范围，未做联合细化")

        if not (math.isfinite(rl) and math.isfinite(rr)):
            return _keep("检测半径非有限（NaN/Inf），未做联合细化")
        if min(rl, rr) < MIN_RADIUS_PX:
            return _keep(f"半径太小（左 {rl:.1f} / 右 {rr:.1f} px，下限 "
                         f"{MIN_RADIUS_PX:.0f}），环核不足以为圆心打分")
        radius_limit = min(MAX_RADIUS_PX, float(max(h, w)))
        if max(rl, rr) > radius_limit:
            return _keep(f"半径过大（左 {rl:.1f} / 右 {rr:.1f} px，上限 "
                         f"{radius_limit:.0f}），环核窗口超出图像，未做联合细化")

        try:
            min_support_f = float(min_support)
            min_gain_f = float(min_gain_px)
            min_keep_f = float(min_support_keep)
        except (TypeError, ValueError, OverflowError):
            return _keep("阈值参数非法（需要有限数），未做联合细化")
        if not (math.isfinite(min_support_f) and math.isfinite(min_gain_f)
                and math.isfinite(min_keep_f)):
            return _keep("阈值参数非法（需要有限数），未做联合细化")

        try:
            vl0 = rectify_point_left(rig, x_l, y_l)
            vr0 = rectify_point_right(rig, x_r, y_r)
        except (cv2.error, ValueError, TypeError, OverflowError,
                FloatingPointError, np.linalg.LinAlgError) as exc:
            return _keep(
                f"标定参数不可用（校正点映射失败：{type(exc).__name__}），"
                "未做联合细化")
        if not all(math.isfinite(v) for v in (*vl0, *vr0)):
            return _keep("校正后坐标非有限（标定矩阵退化），未做联合细化")
        dv_before = abs(vl0[1] - vr0[1])
        if not math.isfinite(dv_before):
            return _keep("校正后 v 差非有限（标定矩阵退化），未做联合细化")

        if search_px is None:
            radius_mean = 0.5 * (rl + rr)
            search_px = float(np.clip(DEFAULT_SEARCH_FACTOR * radius_mean,
                                      SEARCH_MIN_PX, SEARCH_MAX_PX))
        try:
            search_px = float(search_px)
        except (TypeError, ValueError, OverflowError):
            return _keep("搜索半径非法，未做联合细化", dv_before)
        if not math.isfinite(search_px) or search_px <= 0.0:
            return _keep(f"搜索半径非法（{search_px}），未做联合细化", dv_before)

        band_l = _ring_band(rl)
        band_r = _ring_band(rr)
        half_l = int(math.ceil(rl + band_l))
        half_r = int(math.ceil(rr + band_r))
        if (2 * half_l + 1 > h or 2 * half_l + 1 > w
                or 2 * half_r + 1 > h or 2 * half_r + 1 > w):
            return _keep("半径过大（环核超出图像尺寸），未做联合细化", dv_before)

        # 候选打分中心范围（整幅校正图坐标）—— 先算出来，ROI 只按实际需要的
        # 候选范围 + 环核半宽 + 余量裁，不再围着两路中点开一个总是 ±search 的方窗。
        # 候选范围本身仍严格取两侧交集：
        # [max(v_l,v_r)-s, min(v_l,v_r)+s] —— 差得越远窗口越窄，超过 2×s 为空。
        max_half = max(half_l, half_r)
        v_min = max(max_half,
                    int(math.ceil(max(vl0[1], vr0[1]) - search_px)))
        v_max = min(h - 1 - max_half,
                    int(math.floor(min(vl0[1], vr0[1]) + search_px)))
        ul_min = max(half_l, int(math.ceil(vl0[0] - search_px)))
        ul_max = min(w - 1 - half_l, int(math.floor(vl0[0] + search_px)))
        ur_min = max(half_r, int(math.ceil(vr0[0] - search_px)))
        ur_max = min(w - 1 - half_r, int(math.floor(vr0[0] + search_px)))
        if v_max - v_min < 2 or ul_max - ul_min < 1 or ur_max - ur_min < 1:
            if dv_before > 2.0 * search_px:
                # 这条比"贴边"常见得多，也更容易被误读成"算法在修"：
                # 右路跟丢时 v 差能到 200+ px，任何"平均一下"都会给出一个看起来
                # 合理的坐标。这里必须拒绝，并把量级说给用户看。
                return _keep(
                    f"两路校正后 v 差 {dv_before:.0f}px 已超过 2×搜索半径"
                    f"（{2.0 * search_px:.0f}px），不可能是同一颗球，未做联合细化",
                    dv_before)
            return _keep("球太靠近图像边缘，搜索范围不足，未做联合细化", dv_before)

        row_margin = max_half + _ROI_MARGIN_PX
        row0 = max(0, v_min - row_margin)
        row1 = min(h, v_max + row_margin + 1)
        col0_l = max(0, ul_min - half_l - _ROI_MARGIN_PX)
        col1_l = min(w, ul_max + half_l + _ROI_MARGIN_PX + 1)
        col0_r = max(0, ur_min - half_r - _ROI_MARGIN_PX)
        col1_r = min(w, ur_max + half_r + _ROI_MARGIN_PX + 1)
        if (row1 - row0 < 4 or col1_l - col0_l < 4 or col1_r - col0_r < 4):
            return _keep("球太靠近图像边缘，校正窗口不够大，未做联合细化", dv_before)

        scores: dict[str, np.ndarray] = {}
        maps: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        grads: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for side, gray_full, c0, c1, radius in (("left", gl, col0_l, col1_l, rl),
                                                ("right", gr, col0_r, col1_r, rr)):
            try:
                map1, map2 = _rectify_maps(rig, side, (w, h))
            except (ValueError, TypeError, AttributeError, cv2.error) as exc:
                return _keep(f"标定参数不可用（校正映射生成失败：{exc}），"
                             "未做联合细化", dv_before)
            # ⚠ remap 的 src 必须是**整幅**原图：map 里存的是整幅图的坐标。
            # 传裁好的小块 = 索引错位，画面看起来"还在球附近"，只是整体平移了。
            try:
                roi = cv2.remap(gray_full, map1[row0:row1, c0:c1],
                                map2[row0:row1, c0:c1], cv2.INTER_LINEAR)
            except cv2.error as exc:
                return _keep(f"校正映射生成失败（{type(exc).__name__}），"
                             "未做联合细化", dv_before)
            if roi.size == 0:
                return _keep("校正映射生成失败，未做联合细化", dv_before)
            try:
                gx, gy, mag = _grad_tables(roi)
                kern, half = _ring_kernel(radius)
                if roi.shape[0] < kern.shape[0] or roi.shape[1] < kern.shape[1]:
                    return _keep("球太靠近图像边缘，校正窗口装不下环核，"
                                 "未做联合细化", dv_before)
                # TM_CCORR 与 filter2D 逐值相同，但只输出合法中心那片网格
                score = cv2.matchTemplate(mag, kern, cv2.TM_CCORR)
            except cv2.error as exc:
                return _keep(f"打分表生成失败（{type(exc).__name__}），"
                             "未做联合细化", dv_before)
            if score.size == 0:
                return _keep("球太靠近图像边缘，校正窗口装不下环核，"
                             "未做联合细化", dv_before)
            scores[side] = score
            grads[side] = (gx, gy, mag)
            maps[side] = (map1, map2)

        # 打分表 [i, j] 对应整幅校正图坐标
        # (row0+half_side+i, col0_side+half_side+j)。两路 half 可以不同，
        # 但按全局坐标取同一批 v 后逐行对齐的语义不变。
        sigma_u = max(_U_PRIOR_SIGMA_FRAC * search_px, 2.0)
        strips: dict[str, np.ndarray] = {}
        for side, u_lo, u_hi, u0, c0, half in (
                ("left", ul_min, ul_max, vl0[0], col0_l, half_l),
                ("right", ur_min, ur_max, vr0[0], col0_r, half_r)):
            r0 = v_min - row0 - half
            r1 = v_max - row0 - half + 1
            c_lo = u_lo - c0 - half
            c_hi = u_hi - c0 - half + 1
            score = scores[side]
            if (r0 < 0 or c_lo < 0 or r1 > score.shape[0]
                    or c_hi > score.shape[1] or r1 <= r0 or c_hi <= c_lo):
                return _keep("球太靠近图像边缘，搜索范围不足，未做联合细化",
                             dv_before)
            strip = np.asarray(score[r0:r1, c_lo:c_hi], dtype=np.float64)
            s_max = float(strip.max()) if strip.size else 0.0
            if s_max > 0.0 and math.isfinite(s_max):
                # u 方向弱先验：极线约束管不到 u，平顶上不能把噪声当证据（见模块头）
                us = np.arange(u_lo, u_hi + 1, dtype=np.float64)
                strip = strip - _U_PRIOR_REL * s_max * ((us - u0) / sigma_u) ** 2
            strips[side] = strip

        idx_l, d_l = _best_u(strips["left"])
        idx_r, d_r = _best_u(strips["right"])
        if len(idx_l) == 0 or len(idx_l) != len(idx_r):
            return _keep("搜索范围不足（打分表为空），未做联合细化", dv_before)
        rows = np.arange(len(idx_l))
        total = strips["left"][rows, idx_l] + strips["right"][rows, idx_r]
        if not np.all(np.isfinite(total)) or float(total.max()) <= 0.0:
            return _keep("打分表全为 0（画面没有任何可用的轮廓梯度），未做联合细化",
                         dv_before)

        k = int(np.argmax(total))
        dv_sub = 0.0
        if 0 < k < len(total) - 1:
            lo, mid, hi = total[k - 1], total[k], total[k + 1]
            denom = lo - 2.0 * mid + hi
            if abs(denom) > 1e-9:
                dv_sub = float(np.clip(0.5 * (lo - hi) / denom, -0.5, 0.5))
        v_sel = v_min + k + dv_sub                  # 整幅校正图坐标下的同一个 v
        u_l = ul_min + idx_l[k] + float(d_l[k])     # 整幅校正图坐标
        u_r = ur_min + idx_r[k] + float(d_r[k])

        map1_l, map2_l = maps["left"]
        map1_r, map2_r = maps["right"]
        # 反查原图：map 就是"校正图坐标 -> 原图坐标"的映射表，双线性取样即精确反查。
        # 不用 undistortPoints 反解：那是同一套数学的另一次实现，
        # 两条路各算一遍就有了两个"真值"。
        xl = float(_bilinear(map1_l, u_l, v_sel))
        yl = float(_bilinear(map2_l, u_l, v_sel))
        xr = float(_bilinear(map1_r, u_r, v_sel))
        yr = float(_bilinear(map2_r, u_r, v_sel))
        if not all(math.isfinite(v) for v in (xl, yl, xr, yr)):
            return _keep("反查原图坐标失败（映射表给出非有限值），未做联合细化",
                         dv_before)

        # 口径一致地重算一次 v 差：把结果坐标再走一遍 rectify_point_*，
        # 与 dv_before 用的是同一个入口，不自己另立一把尺。
        try:
            dv_after = abs(rectify_point_left(rig, xl, yl)[1]
                           - rectify_point_right(rig, xr, yr)[1])
        except (cv2.error, ValueError, TypeError, OverflowError,
                FloatingPointError, np.linalg.LinAlgError):
            return _keep("重算校正后 v 差失败（标定映射退化），未做联合细化",
                         dv_before)
        if not math.isfinite(dv_after):
            return _keep("重算校正后 v 差失败（标定映射退化），未做联合细化",
                         dv_before)

        gx_l, gy_l, mag_l = grads["left"]
        gx_r, gy_r, mag_r = grads["right"]
        floor_l = _median_value(mag_l[::2, ::2])
        floor_r = _median_value(mag_r[::2, ::2])
        if not (math.isfinite(floor_l) and math.isfinite(floor_r)):
            return _keep("梯度底噪非有限（画面异常），未做联合细化", dv_before)
        # 共享 v 处的支撑（两侧各自算，位置不同）
        sup_l, amp_l = _ray_support(gx_l, gy_l, floor_l, u_l - col0_l, v_sel - row0, rl)
        sup_r, amp_r = _ray_support(gx_r, gy_r, floor_r, u_r - col0_r, v_sel - row0, rr)

        # 各自独立最优：该侧不受共享 v 约束时最舒服的那个位置。
        # 只用来算保留率 —— 拿"独立最优比共享更优"去否决，等于要求共享 v 不付任何
        # 代价，那不可能；要问的是"代价大不大"，见 DEFAULT_MIN_SUPPORT_KEEP。
        def _own_uv(side: str, u_min: int) -> tuple[float, float]:
            strip = strips[side]
            row = int(np.argmax(strip.max(axis=1)))
            col = int(np.argmax(strip[row]))
            return float(u_min + col), float(v_min + row)

        u_ol, v_ol = _own_uv("left", ul_min)
        u_or, v_or = _own_uv("right", ur_min)
        own_l, _ = _ray_support(gx_l, gy_l, floor_l, u_ol - col0_l, v_ol - row0, rl)
        own_r, _ = _ray_support(gx_r, gy_r, floor_r, u_or - col0_r, v_or - row0, rr)
        sup_l = _finite_or_zero(sup_l)
        sup_r = _finite_or_zero(sup_r)
        own_l = _finite_or_zero(own_l)
        own_r = _finite_or_zero(own_r)

        gain = dv_before - dv_after
        if not math.isfinite(gain):
            return _keep("v 差改善量非有限（标定映射退化），未做联合细化",
                         dv_before, sup_l, sup_r, own_l, own_r)
        if min(sup_l, sup_r) < min_support_f:
            return _keep(
                f"轮廓支撑不足（左 {sup_l:.2f} / 右 {sup_r:.2f}，下限 "
                f"{min_support_f:.2f}）：分不清球和背景，圆心原样返回",
                dv_before, sup_l, sup_r, own_l, own_r)
        keep_l = sup_l / own_l if own_l > 1e-6 else 0.0
        keep_r = sup_r / own_r if own_r > 1e-6 else 0.0
        if not (math.isfinite(keep_l) and math.isfinite(keep_r)):
            return _keep("支撑保留率非有限，圆心原样返回",
                         dv_before, sup_l, sup_r, own_l, own_r)
        if min(keep_l, keep_r) < min_keep_f:
            return _keep(
                f"强制共享 v 会丢掉 {100.0 * (1.0 - min(keep_l, keep_r)):.0f}% 的轮廓支撑"
                f"（左 {own_l:.2f}->{sup_l:.2f} / 右 {own_r:.2f}->{sup_r:.2f}，"
                f"保留下限 {min_keep_f:.2f}），判为不是同一个球，圆心原样返回",
                dv_before, sup_l, sup_r, own_l, own_r)
        if gain < min_gain_f:
            return _keep(
                f"改善不足（|v 差| {dv_before:.2f} -> {dv_after:.2f} px，"
                f"仅 {gain:.2f} px < {min_gain_f:.2f} px），不值得动坐标，"
                f"圆心原样返回", dv_before, sup_l, sup_r, own_l, own_r)

        return JointRefineResult(
            left=(xl, yl), right=(xr, yr),
            dv_before=dv_before, dv_after=dv_after, applied=True,
            reason=(f"共享极线 v：|v 差| {dv_before:.2f} -> {dv_after:.2f} px；"
                    f"圆心分别移动 {_moved(left_in, (xl, yl)):.1f} / "
                    f"{_moved(right_in, (xr, yr)):.1f} px，"
                    f"轮廓支撑 {sup_l:.2f} / {sup_r:.2f}"
                    f"（各侧独立最优 {own_l:.2f} / {own_r:.2f}，保留 "
                    f"{100.0 * keep_l:.0f}% / {100.0 * keep_r:.0f}%）"),
            support_left=sup_l, support_right=sup_r,
            support_left_own=own_l, support_right_own=own_r)
    except (NameError, AttributeError, ImportError, TypeError,
            IndexError, KeyError):
        # 这几类**不是数据问题，是代码写错了**（引用了不存在的名字、签名对不上）。
        # 以前它们被统一 catch 成"计算异常…圆心原样返回"，看起来和"这段画面不行"
        # 一模一样，于是线上的真 bug 会一直藏着。这里显式抛出，让测试/走查当场看见。
        raise
    except Exception as exc:                                  # noqa: BLE001
        # 其余（cv2/numpy 的数值异常）退回原始坐标：联合细化是锦上添花，
        # 绝不能因为它把一帧的检测结果弄丢；但要用 warning 留痕，不能只进 debug。
        _LOGGER.warning("跨视图联合细化失败（%s: %s），本帧原样返回",
                        type(exc).__name__, exc, exc_info=True)
        dvb = locals().get("dv_before", 0.0)
        return _keep(f"计算异常（{type(exc).__name__}: {exc}），圆心原样返回", dvb)


def _moved(a: tuple[float, float], b: tuple[float, float]) -> float:
    """两点距离。把「改了多少」直接说成像素数，读的人不用再做减法。"""
    try:
        return float(math.hypot(float(b[0]) - float(a[0]),
                                float(b[1]) - float(a[1])))
    except (TypeError, ValueError, IndexError, OverflowError):
        return 0.0


def describe_result(res: JointRefineResult) -> str:
    """一行中文摘要，直接可进日志/界面。不因 None/残缺/非有限字段抛异常。"""
    if res is None:
        return "[未采纳] 无联合细化结果"
    try:
        applied = bool(getattr(res, "applied", False))
        reason_raw = getattr(res, "reason", "")
        reason = str(reason_raw) if reason_raw is not None else ""
        head = "[已采纳]" if applied else "[未采纳]"

        def _fmt_point(point) -> str:
            try:
                x = float(point[0])
                y = float(point[1])
            except (TypeError, ValueError, IndexError, KeyError, OverflowError):
                return "(?, ?)"
            sx = f"{x:.1f}" if math.isfinite(x) else "非有限"
            sy = f"{y:.1f}" if math.isfinite(y) else "非有限"
            return f"({sx}, {sy})"

        tail = (f"左 {_fmt_point(getattr(res, 'left', None))}  "
                f"右 {_fmt_point(getattr(res, 'right', None))}")
        if not applied:
            tail += "（原样返回）"
        return f"{head}{reason}；{tail}"
    except Exception:                                         # noqa: BLE001
        return "[未采纳] 联合细化结果不可读"
