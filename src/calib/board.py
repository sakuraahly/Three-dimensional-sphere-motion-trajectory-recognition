"""标定板定义与检测。

设计目标：为"自动标定"提供**可量化的质量指标**，让程序能自己判断
"这一帧该不该收"。只回答"检测到/没检测到"是不够的 ——
模糊的、贴边的、太小的、过曝的帧都会把标定结果拖坏。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class BoardSpec:
    """标定板规格。

    cols/rows 是**内角点**数量（不是方格数）。例如常见的 9x6 棋盘
    （10 列 9 行方格）内角点是 9x8。

    注意 findChessboardCorners 的参数顺序是 (列, 行)，
    即 pattern_size = (cols, rows)。

    构造时校验范围：3≤cols≤30、3≤rows≤30、5≤square_mm≤500，
    越界抛 ValueError —— 范围的唯一来源在这里，GUI/CLI 不再各抄一份。
    """

    cols: int = 8                 # 内角点列数
    rows: int = 5                 # 内角点行数
    square_mm: float = 25.0       # 方格实际边长（毫米）

    # 范围校验的**唯一来源**（2026-10-27 计划书 §3.1 ①）：此前 GUI 把同一套
    # 范围抄了 3 份、CLI 四处零校验，`--cols 31` 能直接构造出"检测永远
    # 返回 0 张"的板，且没有任何解释。钉在这里之后，所有构造点同时被守住。
    #
    # 2026-12-02：上限 30 → 60。用户用的是 **37×30 内角点**（15 mm 方格），
    # 直接被 `[3, 30]` 拒掉，而 30 这个数**没有技术依据** —— 它只是当初
    # "常见板都不超过 30"的猜测。真正的物理约束是
    # ①`findChessboardCorners*` 要求两个方向都 ≥3（不然连不成格）；
    # ②角点总数受限于检测器性能，那是**耗时**问题，应该量出来并提示，
    #   而不是悄悄拒绝一个用户手上真实存在的板。
    # 所以上面放到 60，同时在 `BoardSpec.check_cost()` 里给出可预警的代价 ——
    # 让用户自己判断"这块板能不能拍"，而不是由我们替他决定。
    _RANGES = (("cols", 3, 60), ("rows", 3, 60), ("square_mm", 5.0, 500.0))

    def __post_init__(self) -> None:
        for name, lo, hi in self._RANGES:
            value = getattr(self, name)
            if not (lo <= value <= hi):
                raise ValueError(
                    f"BoardSpec.{name}={value} 超出允许范围 [{lo}, {hi}]"
                    f"（cols/rows 是内角点数，至少 3 才成格；square_mm 单位毫米）")

    @property
    def n_points(self) -> int:
        return self.cols * self.rows

    def cost_note(self) -> str:
        """角点很多时给一句**可预期的**提示（空串 = 不必提示）。

        ## 为什么是提示而不是上限（2026-12-02）

        用户用 37×30 内角点（1110 个角点）。以前上限 30 直接把板拒掉，
        而那个 30 是猜的、没有技术依据 —— 用户手上真实存在的板被判非法。

        但"能构造"不等于"拍起来不卡"：`findChessboardCornersSB` 的开销随角点
        数**超线性**增长，1110 点比 40 点（8×5）慢一个量级。原来这个代价是
        **隐藏的** —— 用户只看到画面卡，不知道原因，也不知道能怎么办。

        所以把代价说出来，并给两条可执行的路：降 `--gate-width` 只影响判定、
        或者接受慢一点（存图始终是全分辨率，不受影响）。

        阈值 400 是 8×5（40）与 37×30（1110）之间的一个保守分界；
        实测数据见 `tests/selftest_board_limits.py` 的计时用例。
        """
        if self.n_points <= 400:
            return ""
        return (f"这块板有 {self.n_points} 个内角点，检测会比常见板明显慢"
                f"（画面会卡）；判定用的是降采样图，"
                f"`--gate-width` 调小可缓解，存下来的图仍是全分辨率")

    @property
    def pattern_size(self) -> tuple[int, int]:
        return (self.cols, self.rows)

    def object_points(self) -> np.ndarray:
        """棋盘格角点在"板坐标系"下的三维坐标（Z=0），单位与 square_mm 一致。

        用米做单位，方便标定结果直接和物理量对应。
        """
        s = self.square_mm / 1000.0
        objp = np.zeros((self.n_points, 3), np.float32)
        objp[:, :2] = np.mgrid[0 : self.cols, 0 : self.rows].T.reshape(-1, 2) * s
        return objp

    def unit_square_points(self) -> np.ndarray:
        """板平面上的归一化采样点（0..1），用来做位姿多样性度量。"""
        g = np.linspace(0.0, 1.0, 4)
        xs, ys = np.meshgrid(g, g)
        return np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)

    def describe(self) -> str:
        return f"棋盘格 {self.cols}x{self.rows} 内角点，方格 {self.square_mm:g} mm"


@dataclass
class BoardObservation:
    """一帧里对标定板的观测，附带质量指标。"""

    found: bool = False
    corners: np.ndarray | None = None       # (N,1,2) float32
    homography: np.ndarray | None = None    # 板平面(0..1)->图像 的 3x3 单应
    # 棋盘区域的 Laplacian 方差。**仅用于显示/日志**，不要拿它当门限：
    # 同样的模糊程度下，板在画面里越大，这个值越小（实测 240px 宽 ~4373、
    # 960px 宽 ~1017），阈值会随板大小漂移。判"糊不糊"请用 `focus`。
    sharpness: float = 0.0
    # 一个格子占多少像素（相邻内角点间距的中位数：横向取相邻列、纵向取相邻行，
    # 再取两者的中位）。不用"整体宽/列数"是因为斜视时梯形会被平均掉、偏大。
    square_px: float = 0.0
    # **尺度无关的清晰度** = sharpness × square_px。Laplacian 方差随格子像素数
    # 近似反比下降，乘回去就把"板大板小"消掉了 —— 同一模糊程度下几乎恒定
    # （实测 σ=0/0.8/1.6/2.5/4.0 -> ~71k/8.5k/1.5k/480/150）。
    # 所以门限（`CaptureConfig.min_sharpness`）只在 focus 上定义，不随板大小漂移。
    focus: float = 0.0
    area_ratio: float = 0.0                 # 棋盘凸包面积 / 图像面积
    margin_px: float = 0.0                  # 角点到图像边界的最小距离
    brightness: float = 0.0
    precise: bool = True                    # 角点是否来自全分辨率精确检测
    detector: str = ""                      # 角点来自谁：""（没找到）/ "sb" / "classic"
    note: str = ""                          # 未通过时的原因

    def quad(self) -> np.ndarray | None:
        """把板平面四角映射到图像，得到棋盘的四边形轮廓。"""
        if self.homography is None:
            return None
        unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(unit, self.homography).reshape(-1, 2)

    def pose_points(self) -> np.ndarray | None:
        """把归一化采样点映射到图像 —— 位姿多样性/覆盖率的统一表示。"""
        if self.homography is None:
            return None
        unit = BoardSpec().unit_square_points().reshape(-1, 1, 2)
        return cv2.perspectiveTransform(unit, self.homography).reshape(-1, 2)


def _sharpness(gray: np.ndarray, corners: np.ndarray | None) -> float:
    """棋盘区域的清晰度：Laplacian 方差。越小越模糊（运动模糊/失焦）。

    ⚠️ **这个值不是尺度无关的**：棋盘在画面里占的像素越少（板远/分辨率低），
    方格边缘越密，同一模糊程度下方差反而更大（实测同一模糊 σ=0.8：板宽 240px
    时 504、960px 时 125）。所以它只能当"显示用"的参考量，
    **判据必须用 `BoardObservation.focus`（本值 × 格子像素数）**。
    """
    if corners is None or len(corners) == 0:
        return 0.0
    x, y, w, h = cv2.boundingRect(corners.reshape(-1, 1, 2).astype(np.int32))
    pad = 4
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(gray.shape[1], x + w + pad), min(gray.shape[0], y + h + pad)
    roi = gray[y0:y1, x0:x1]
    if roi.size < 100:
        return 0.0
    if roi.dtype == np.uint8:
        # ksize=1 的整数卷积结果精确落在 int16（|v| <= 4*255+4*255? 实际
        # 4*255-0=1020，远小于 32767），与 CV_64F 逐元素相同；随后用 C++
        # meanStdDev 求方差（1080p 棋盘 ROI 实测 2.57 ms → 0.5 ms）。
        lap = cv2.Laplacian(roi, cv2.CV_16S)
        _mean, std = cv2.meanStdDev(lap)
        return float(std.reshape(-1)[0]) ** 2
    return float(cv2.Laplacian(roi, cv2.CV_64F).var())


def _square_px(corners: np.ndarray, spec: BoardSpec) -> float:
    """一个方格占多少像素。用**相邻内角点间距的中位数**，不用整体宽/列数。

    为什么不用"整体宽/列数"：板一斜，近端格子大、远端格子小，整体宽除以列数
    拿到的是被梯形平均过的一个数，和棋盘区域里实际占主导的格子尺寸对不上；
    Laplacian 方差的尺度因子正是"格子的像素尺寸"，所以要用**局部**间距。
    """
    if corners is None:
        return 0.0
    pts = np.asarray(corners, np.float32).reshape(-1, 2)
    if pts.shape[0] != spec.n_points or spec.cols < 2 or spec.rows < 2:
        return 0.0
    grid = pts.reshape(spec.rows, spec.cols, 2)      # SB/经典都是行优先
    hgaps = np.linalg.norm(grid[:, 1:, :] - grid[:, :-1, :], axis=2).ravel()
    vgaps = np.linalg.norm(grid[1:, :, :] - grid[:-1, :, :], axis=2).ravel()
    hmed = float(np.median(hgaps)) if hgaps.size else 0.0
    vmed = float(np.median(vgaps)) if vgaps.size else 0.0
    if hmed <= 0.0 or vmed <= 0.0:
        return float(max(hmed, vmed))
    return float(np.median([hmed, vmed]))


def _finish(obs: BoardObservation, corners: np.ndarray, gray: np.ndarray,
            spec: BoardSpec, precise: bool, detector: str) -> BoardObservation:
    """由角点补齐单应、面积、边距、清晰度（sharpness/focus）、亮度等指标。

    `detector` 必须由调用方显式给出（`"sb"` / `"classic"`）——
    角点的**出身**不能丢，原因见 `detect_board()` 的文档串。
    """
    obs.found = True
    obs.precise = precise
    obs.detector = detector
    obs.corners = np.asarray(corners, np.float32).reshape(-1, 1, 2)
    h, w = gray.shape[:2]

    obj_xy = spec.object_points()[:, :2].astype(np.float32)
    # 归一化到**真正的单位正方形**：减最小值、除以跨度。
    #
    # 原来写的是 `obj_xy / np.array([cols - 1, rows - 1])`，那是错的：
    # `object_points()` 返回的已经是米制坐标（本机标定板 0..0.175 × 0..0.1），
    # 除以 (7, 4) 之后只剩 0..0.025；而目标点是像素坐标（600..900）。
    # 源点与目标点差 4~5 个数量级，DLT 严重病态 —— 角点 0.07 px 的检测噪声
    # 被放大成 14~86 px 的单应跳变。
    #
    # 后果有两个，都在真机上踩到了：
    #   1. `pose_distance()` 量到的其实是数值噪声：板明明静止，
    #      "停稳"门限（默认 3 px）却永远过不去 —— 实测 419 次误拒。
    #   2. `quad()` 用同一个单应画棋盘轮廓，会飞出画面几千像素
    #      （预览窗口里那条横贯画面的橙线）。
    #
    # 修好后 pose_distance 与角点位移几乎相等（实测 0.02~0.44 px），与门限量级一致。
    obj_min = obj_xy.min(axis=0)
    obj_span = obj_xy.max(axis=0) - obj_min
    obj_xy = (obj_xy - obj_min) / obj_span
    H, _ = cv2.findHomography(obj_xy, obs.corners.reshape(-1, 2), 0)
    obs.homography = H

    pts = obs.corners.reshape(-1, 2)
    hull = cv2.convexHull(pts.astype(np.float32))
    obs.area_ratio = float(cv2.contourArea(hull) / float(w * h))
    obs.margin_px = float(min(pts[:, 0].min(), pts[:, 1].min(),
                              w - 1 - pts[:, 0].max(), h - 1 - pts[:, 1].max()))
    obs.sharpness = _sharpness(gray, obs.corners)
    obs.square_px = _square_px(obs.corners, spec)
    # 尺度无关清晰度：两者都算得出来才有意义（缺失时保持 0，交给调用方按"不知道"处理）
    obs.focus = obs.sharpness * obs.square_px if (obs.sharpness and obs.square_px) else 0.0
    xs = np.clip(pts[:, 0].astype(np.int32), 0, w - 1)
    ys = np.clip(pts[:, 1].astype(np.int32), 0, h - 1)
    obs.brightness = float(gray[ys, xs].mean())
    return obs


# ---- SB 检测的确定性与几何守卫（2026-12-15）----
# ① 确定性：OpenCV 5 的 `findChessboardCornersSB` 在 EXHAUSTIVE 模式下会消耗
#    **线程本地 RNG**（`cv::theRNG()`）。同一张无白边棋盘反复调用会随机得到
#    "检出 / 拒检 / 跳列格网"三种结果（实测 big_02 在 12 次调用里 5 次给出
#    H_err 中位 10.24 px 的跳列格网、5 次正常、2 次干净子格网）。每次调用前
#    把当前线程的 RNG 重置成固定种子，同一张图的检测结果即可逐次复现；
#    RNG 是线程本地的，所以线程池里的并行检测互不干扰。
# ② 几何守卫：SB 在铺满画幅/无白边的棋盘上可能锁到画面或裁剪块的人工边界，
#    返回一个"跳列 / 跳行"的 8x5 角点阵（真实鞍点，但格号相邻关系错了），
#    或者把大棋盘里的一个 8x5 子块当成整块板。下面三个检查只看物理事实：
#    - 格网拓扑：相邻步长不得突变（跳列会让一格步长涨到邻格 1.5~2 倍）、
#      方向不得折返、单元格叉积方向一致、宽松的单应一致性；
#    - 每个角点在原图上必须是真正的 X 型鞍点（四象限明暗交替）；
#    - 四个外侧再延伸一格必须**不是**棋盘角点，否则说明检出的只是更大
#      棋盘里的一个子块（满屏无白边棋盘正是这种形态，SB 应当拒检，
#      由 `mono_calib` 的局部鞍点格网降级处理）。
_SB_RNG_SEED = 20261215
_GRID_MAX_STEP_JUMP = 1.35      # 相邻步长 / 邻步均值（或端点邻步）的允许上限
_GRID_HOMOG_REL_MED = 0.35      # 单应残差中位数 / 中位格距（宽松，含镜头畸变）
_GRID_HOMOG_REL_MAX = 0.50      # 单应残差最大值 / 中位格距（宽松，含镜头畸变）
_SADDLE_SEP_MIN = 10.0          # X 型鞍点两对角明暗差的最小灰度值（0..255）
_SADDLE_BAL_MAX = 0.35          # 同色对角不平衡 / 明暗差的上限
_SADDLE_CONT_FRAC = 0.30        # 检测鞍点时沿格步方向偏移的比例


def _seed_cv_rng(seed: int = _SB_RNG_SEED) -> None:
    """固定当前线程的 OpenCV RNG；SB 的 EXHAUSTIVE 搜索依赖它才可复现。"""
    setter = getattr(cv2, "setRNGSeed", None)
    if setter is not None:
        try:
            setter(int(seed))
        except Exception:       # pragma: no cover - 老版本/桩对象缺该接口
            pass


def _find_chessboard_sb(gray: np.ndarray, pattern: tuple[int, int],
                        flags: int) -> np.ndarray | None:
    """确定性调用 `findChessboardCornersSB`；未检出返回 None。"""
    _seed_cv_rng()
    ok, c = cv2.findChessboardCornersSB(gray, pattern, flags=flags)
    if not ok or c is None:
        return None
    return np.asarray(c, np.float32)


def _bilinear_sample(gray: np.ndarray, xs: np.ndarray,
                     ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """在灰度图上双线性采样；返回 (值 float64, 是否落在图内的掩码)。"""
    h, w = gray.shape[:2]
    xs = np.asarray(xs, np.float64)
    ys = np.asarray(ys, np.float64)
    valid = (xs >= 0.0) & (xs <= float(w - 1)) & (ys >= 0.0) & (ys <= float(h - 1))
    x = np.clip(xs, 0.0, float(w - 1))
    y = np.clip(ys, 0.0, float(h - 1))
    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = x - x0
    fy = y - y0
    v00 = gray[y0, x0].astype(np.float64)
    v10 = gray[y0, x1].astype(np.float64)
    v01 = gray[y1, x0].astype(np.float64)
    v11 = gray[y1, x1].astype(np.float64)
    val = (v00 * (1.0 - fx) * (1.0 - fy) + v10 * fx * (1.0 - fy)
           + v01 * (1.0 - fx) * fy + v11 * fx * fy)
    return val, valid


def _grid_step_vectors(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """格网每个角点处的局部列步向量 u / 行步向量 v（各 (R,C,2)）。"""
    rows, cols = grid.shape[:2]
    u = np.empty_like(grid)
    v = np.empty_like(grid)
    if cols >= 3:
        u[:, 1:-1] = 0.5 * (grid[:, 2:] - grid[:, :-2])
    u[:, 0] = grid[:, 1] - grid[:, 0]
    u[:, -1] = grid[:, -1] - grid[:, -2]
    if rows >= 3:
        v[1:-1, :] = 0.5 * (grid[2:, :] - grid[:-2, :])
    v[0, :] = grid[1, :] - grid[0, :]
    v[-1, :] = grid[-1, :] - grid[-2, :]
    return u, v


def _saddle_pattern(gray: np.ndarray, centers: np.ndarray, u: np.ndarray,
                    v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """判断 centers 处是否呈 X 型棋盘鞍点（四象限明暗交替）。

    沿局部格步向量 u / v 的 ±``_SADDLE_CONT_FRAC`` 取四个象限：
    真鞍点满足两对对角同色、两对对角之间差异大；外框边界（棋盘一侧
    两格异色、背景一侧同色）永远满足不了 `bal <= 0.35 * sep`
    （三角不等式保证 max|B-S1|,|B-S2| >= |S1-S2|/2）。
    """
    c = np.asarray(centers, np.float64).reshape(-1, 2)
    uu = np.asarray(u, np.float64).reshape(-1, 2)
    vv = np.asarray(v, np.float64).reshape(-1, 2)
    samples: list[tuple[np.ndarray, np.ndarray]] = []
    for su, sv in ((1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)):
        p = c + su * _SADDLE_CONT_FRAC * uu + sv * _SADDLE_CONT_FRAC * vv
        samples.append(_bilinear_sample(gray, p[:, 0], p[:, 1]))
    (a, va), (b, vb), (d, vd), (e, ve) = samples   # 顺序: ++, +-, --, -+
    valid = va & vb & vd & ve
    sep = np.abs(0.5 * (a + d) - 0.5 * (b + e))
    bal = np.maximum(np.abs(a - d), np.abs(b - e))
    ok = valid & (sep > _SADDLE_SEP_MIN) & (bal <= _SADDLE_BAL_MAX * sep)
    return ok, valid


def _grid_topology_ok(corners: np.ndarray, spec: BoardSpec) -> bool:
    """格网拓扑/连续性检查（尺度无关，容纳强透视与明显径向畸变）。

    捕捉的是"跳列 / 跳行 / 折返 / 乱序"这类**索引关系错**：
    - 相邻步长突变（跳列会让一格步长涨到邻格 1.5~2 倍；强透视/畸变下
      相邻步长只会平滑变化，实测 k1=-0.5 满画幅 17×13 板最大 1.04）；
    - 沿行/列方向相邻步向量折返（点积 <= 0）；
    - 单元格叉积方向不一致（镜像/折叠）；
    - 宽松单应一致性（只拦严重畸变拓扑，不拿紧门限误伤 k1=-0.4 大板：
      实测 17×13、k1=-0.5 时 max 残差约为 0.21 倍中位格距）。
    """
    pts = np.asarray(corners, np.float32).reshape(-1, 2)
    if len(pts) != spec.n_points or not bool(np.all(np.isfinite(pts))):
        return False
    grid = pts.astype(np.float64).reshape(spec.rows, spec.cols, 2)
    dh = grid[:, 1:] - grid[:, :-1]
    dv = grid[1:, :] - grid[:-1, :]
    hl = np.linalg.norm(dh, axis=2)
    vl = np.linalg.norm(dv, axis=2)
    if hl.size == 0 or vl.size == 0:
        return False
    if bool(np.any(hl <= 1e-6)) or bool(np.any(vl <= 1e-6)):
        return False
    # 相邻格步方向不折返
    if dh.shape[1] >= 2 and bool(np.any(
            np.sum(dh[:, 1:] * dh[:, :-1], axis=2) <= 0.0)):
        return False
    if dv.shape[1] >= 2 and bool(np.any(
            np.sum(dv[1:] * dv[:-1], axis=2) <= 0.0)):
        return False
    # 单元格叉积方向一致
    cr = dh[:-1, :, 0] * dv[:, :-1, 1] - dh[:-1, :, 1] * dv[:, :-1, 0]
    if not (bool(np.all(cr > 0.0)) or bool(np.all(cr < 0.0))):
        return False
    # 沿行 / 列方向步长平滑：内部步长对两侧邻步均值、端点对邻步
    hi = 1.0 / _GRID_MAX_STEP_JUMP
    for lens in (hl, vl):
        m = lens.shape[1]
        if m >= 3:
            ref = 0.5 * (lens[:, :-2] + lens[:, 2:])
            ratio = lens[:, 1:-1] / ref
            if bool(np.any(ratio > _GRID_MAX_STEP_JUMP)
                    or np.any(ratio < hi)):
                return False
        if m >= 2:
            r0 = lens[:, 0] / lens[:, 1]
            r1 = lens[:, -1] / lens[:, -2]
            if bool(np.any(r0 > _GRID_MAX_STEP_JUMP)
                    or np.any(r0 < hi)
                    or np.any(r1 > _GRID_MAX_STEP_JUMP)
                    or np.any(r1 < hi)):
                return False
    # 宽松单应一致性
    obj = np.array([[c, r] for r in range(spec.rows)
                    for c in range(spec.cols)], dtype=np.float64)
    pts64 = pts.astype(np.float64)
    try:
        H, _ = cv2.findHomography(obj, pts64, 0)
    except cv2.error:
        return False
    if H is None or not bool(np.all(np.isfinite(H))):
        return False
    ph = np.concatenate([obj, np.ones((len(obj), 1), np.float64)],
                        axis=1) @ np.asarray(H, np.float64).T
    den = ph[:, 2]
    if bool(np.any(np.abs(den) < 1e-12)):
        return False
    proj = ph[:, :2] / den[:, None]
    err = np.linalg.norm(proj - pts64, axis=1)
    med_step = float(np.median(np.concatenate([hl.ravel(), vl.ravel()])))
    if med_step <= 0.0:
        return False
    if float(np.median(err)) > _GRID_HOMOG_REL_MED * med_step:
        return False
    if float(err.max()) > _GRID_HOMOG_REL_MAX * med_step:
        return False
    return True


def _grid_saddles_ok(grid: np.ndarray, gray: np.ndarray) -> bool:
    """检测出的每个内角点在原图里都应是真正的 X 型鞍点。

    主要拦"裁剪边界伪造角点"（裁剪边缘不是棋盘交叉点，四象限不会交替）。
    贴到画面外的采样点不计入分母；完全采不到时不否决（交给上层边距指标）。
    """
    pts = grid.reshape(-1, 2)
    u, v = _grid_step_vectors(grid)
    steps = np.concatenate([np.linalg.norm(u.reshape(-1, 2), axis=1),
                            np.linalg.norm(v.reshape(-1, 2), axis=1)])
    if float(np.median(steps)) < 4.0:
        # 格距只有几个像素时，±0.3 格的采样点会落在同一像素/邻近像素上，
        # 鞍点判据不可靠 —— 不拿它否决（大图快路径还有全分辨率复核）。
        return True
    ok, valid = _saddle_pattern(gray, pts, u.reshape(-1, 2), v.reshape(-1, 2))
    n_valid = int(valid.sum())
    if n_valid <= 0:
        return True
    good = int((ok & valid).sum())
    return good >= 0.70 * n_valid


def _grid_continues_beyond(grid: np.ndarray, gray: np.ndarray) -> bool:
    """外侧再延伸一格是否仍是棋盘角点（= 检测到的是更大棋盘里的子块）。

    对每一条外边取外排角点 + 外推一格（局部步长）作为探针，看该处是否
    呈 X 型鞍点。独立标定板外侧是背景/板边，会呈"棋盘两格异色 + 背景
    同色"，按 `_saddle_pattern` 的平衡条件必然不通过；满屏无白边棋盘
    则会继续出现鞍点。只要有一个有效探针确认继续，就判定是子块。
    """
    rows, cols = grid.shape[:2]
    u_all, v_all = _grid_step_vectors(grid)
    steps = np.concatenate([np.linalg.norm(u_all.reshape(-1, 2), axis=1),
                            np.linalg.norm(v_all.reshape(-1, 2), axis=1)])
    if float(np.median(steps)) < 4.0:
        return False        # 格距太小，外推探针不可靠；交给全分辨率复核
    probes_c: list[np.ndarray] = []
    probes_u: list[np.ndarray] = []
    probes_v: list[np.ndarray] = []

    def _avg_row_step(r: int, col: int) -> np.ndarray:
        # 一个行步向量；边界只有一侧邻步时直接用它（不能除以 2）。
        if r <= 0:
            return grid[1, col] - grid[0, col]
        if r >= rows - 1:
            return grid[rows - 1, col] - grid[rows - 2, col]
        return 0.5 * (grid[r + 1, col] - grid[r - 1, col])

    def _avg_col_step(r: int, c: int) -> np.ndarray:
        if c <= 0:
            return grid[r, 1] - grid[r, 0]
        if c >= cols - 1:
            return grid[r, cols - 1] - grid[r, cols - 2]
        return 0.5 * (grid[r, c + 1] - grid[r, c - 1])

    for r in range(rows):
        ur = grid[r, cols - 1] - grid[r, cols - 2]
        vr = _avg_row_step(r, cols - 1)
        probes_c.append(grid[r, cols - 1] + ur)
        probes_u.append(ur)
        probes_v.append(vr)
        ul = grid[r, 0] - grid[r, 1]
        vl = _avg_row_step(r, 0)
        probes_c.append(grid[r, 0] + ul)
        probes_u.append(ul)
        probes_v.append(vl)
    for c in range(cols):
        vd = grid[rows - 1, c] - grid[rows - 2, c]
        ud = _avg_col_step(rows - 1, c)
        probes_c.append(grid[rows - 1, c] + vd)
        probes_u.append(ud)
        probes_v.append(vd)
        vu = grid[0, c] - grid[1, c]
        uu = _avg_col_step(0, c)
        probes_c.append(grid[0, c] + vu)
        probes_u.append(uu)
        probes_v.append(vu)
    cen = np.asarray(probes_c, np.float64)
    pu = np.asarray(probes_u, np.float64)
    pv = np.asarray(probes_v, np.float64)
    ok, valid = _saddle_pattern(gray, cen, pu, pv)
    return int((ok & valid).sum()) > 0


def _validate_detected_grid(corners: np.ndarray, spec: BoardSpec,
                            gray: np.ndarray) -> bool:
    """SB/经典检测结果的统一物理守卫：拓扑 + 真鞍点 + 非更大棋盘子块。"""
    if not _grid_topology_ok(corners, spec):
        return False
    pts = np.asarray(corners, np.float32).reshape(-1, 2).astype(np.float64)
    grid = pts.reshape(spec.rows, spec.cols, 2)
    if not _grid_saddles_ok(grid, gray):
        return False
    if _grid_continues_beyond(grid, gray):
        return False
    return True


# ---- 亮度 / 对比度自适应回退（2026-12-16）----
# 原图直检成功时完全不走这里（零额外开销）。只有既有检测全部失败后才按
# "温和 -> 强" 顺序尝试：百分位对比度拉伸 -> 自适应 Gamma -> CLAHE ->
# 拉伸+CLAHE。增强只改变灰度映射，不改变几何坐标；检出后仍必须通过
# `_validate_detected_grid`（拓扑/鞍点/子块守卫），并尽量在动态范围足够的
# 原图上做亚像素精修；原图太暗/过曝时保留增强图上 `SB(ACCURACY)` 的亚像素角点。
_ENHANCE_PCT_LO = 0.5
_ENHANCE_PCT_HI = 99.5
_ENHANCE_CLAHE_CLIP = 2.5
_ENHANCE_CLAHE_TILE = 8


def _percentile_stretch_u8(gray: np.ndarray, lo: float = _ENHANCE_PCT_LO,
                           hi: float = _ENHANCE_PCT_HI) -> np.ndarray | None:
    """百分位对比度拉伸：把 [p_lo, p_hi] 线性映射到 [0, 255]（LUT，O(1)）。"""
    if not isinstance(gray, np.ndarray) or gray.dtype != np.uint8 or gray.ndim != 2:
        return None
    if gray.size == 0:
        return None
    try:
        a, b = np.percentile(gray, [lo, hi])
    except (ValueError, TypeError):
        return None
    if not (np.isfinite(a) and np.isfinite(b)) or float(b) - float(a) < 1.0:
        return None
    span = max(float(b) - float(a), 1e-6)
    lut = np.clip((np.arange(256, dtype=np.float32) - float(a)) * (255.0 / span),
                  0.0, 255.0).astype(np.uint8)
    return cv2.LUT(gray, lut)


def _adaptive_gamma_u8(gray: np.ndarray) -> tuple[np.ndarray, float] | None:
    """按全局均值选 Gamma：暗图提亮（gamma<1）、亮图压暗（gamma>1）。"""
    if not isinstance(gray, np.ndarray) or gray.dtype != np.uint8 or gray.ndim != 2:
        return None
    if gray.size == 0:
        return None
    mean_n = float(gray.mean()) / 255.0
    if mean_n <= 1e-4 or mean_n >= 0.9999:
        return None
    # 目标让均值靠近中灰 (0.5)；暗图/亮图分别限幅在温和区间，避免压死局部细节。
    gamma = math.log(0.5) / math.log(mean_n)
    if mean_n < 0.5:
        gamma = min(0.85, max(0.35, gamma))
    else:
        gamma = min(2.2, max(1.15, gamma))
    if abs(gamma - 1.0) < 0.05:
        return None
    lut = np.clip(
        np.power(np.arange(256, dtype=np.float32) / 255.0, gamma) * 255.0,
        0.0, 255.0).astype(np.uint8)
    return cv2.LUT(gray, lut), float(gamma)


def _clahe_u8(gray: np.ndarray, clip: float = _ENHANCE_CLAHE_CLIP,
              tile: int = _ENHANCE_CLAHE_TILE) -> np.ndarray | None:
    """局部对比度均衡（CLAHE）；用于局部低对比/阴影遮挡的标定板。"""
    if not isinstance(gray, np.ndarray) or gray.dtype != np.uint8 or gray.ndim != 2:
        return None
    if gray.size == 0:
        return None
    try:
        return cv2.createCLAHE(clipLimit=float(clip),
                               tileGridSize=(int(tile), int(tile))).apply(gray)
    except cv2.error:
        return None


def _shadow_highlight_u8(gray: np.ndarray, target: float = 132.0) -> np.ndarray | None:
    """阴影/高光抑制（局部平场归一化）：除以大尺度背景，压平逆光/局部阴影。

    棋盘本身是高频黑白格；用大尺度高斯估计局部照明 ``bg``，把像素按
    ``pixel / bg * target`` 归一化。强逆光（背景很亮、板局部暗）与局部
    反光热点都会被拉回中灰附近，同时保留棋盘边缘的高频对比。
    """
    if not isinstance(gray, np.ndarray) or gray.dtype != np.uint8 or gray.ndim != 2:
        return None
    if gray.size == 0:
        return None
    h, w = gray.shape[:2]
    if min(h, w) < 16:
        return None
    sigma = max(8.0, min(float(h), float(w)) / 10.0)
    try:
        bg = cv2.GaussianBlur(gray, (0, 0), sigma)
        if bg is None or bg.shape != gray.shape:
            return None
        ratio = (gray.astype(np.float32) + 1.0) / (bg.astype(np.float32) + 1.0)
        out = np.clip(ratio * float(target), 0.0, 255.0).astype(np.uint8)
    except (cv2.error, ValueError, TypeError):
        return None
    return out


def _iter_enhancements(gray: np.ndarray):
    """按低开销到强增强的顺序惰性产出 ``(名称, 增强灰度图)``。

    仅当原图检测失败时调用；空白/均匀帧直接返回（增强不可能造出棋盘）。
    顺序：百分位拉伸（O(1) LUT）→ 自适应 Gamma（LUT）→ CLAHE（局部均衡）→
    拉伸+CLAHE → 阴影/高光平场抑制。极暗帧（std < 0.25 但仍有灰度范围）
    也会尝试——不能因为亮度低就提前放弃可拉伸的真实棋盘。
    """
    if (not isinstance(gray, np.ndarray) or gray.dtype != np.uint8
            or gray.ndim != 2 or gray.size == 0):
        return
    try:
        _lo, _hi, _, _ = cv2.minMaxLoc(gray)
        rng = float(_hi) - float(_lo)
    except cv2.error:
        rng = 0.0
    if _gray_std(gray) < 0.25 or rng < 2.0:
        return
    seen: list[np.ndarray] = [gray]

    def _fresh(img: np.ndarray | None) -> bool:
        if img is None or not isinstance(img, np.ndarray):
            return False
        if img.shape != gray.shape or img.dtype != np.uint8:
            return False
        return not any(np.array_equal(img, prev) for prev in seen)

    pct = _percentile_stretch_u8(gray)
    if _fresh(pct):
        seen.append(pct)
        yield "pct", pct
    gamma = _adaptive_gamma_u8(gray)
    if gamma is not None and _fresh(gamma[0]):
        seen.append(gamma[0])
        yield f"gamma{gamma[1]:.2f}", gamma[0]
    clahe = _clahe_u8(gray)
    if _fresh(clahe):
        seen.append(clahe)
        yield "clahe", clahe
    if pct is not None:
        pct_clahe = _clahe_u8(pct)
        if _fresh(pct_clahe):
            seen.append(pct_clahe)
            yield "pct+clahe", pct_clahe
    shadow = _shadow_highlight_u8(gray)
    if _fresh(shadow):
        seen.append(shadow)
        yield "shadow", shadow


def _maybe_refine_enhanced_corners(
    original_gray: np.ndarray,
    enhanced_gray: np.ndarray,
    corners: np.ndarray,
    spec: BoardSpec,
    detector: str,
) -> tuple[np.ndarray, str]:
    """在可能时把增强图上的检出角点回到原图做亚像素精修。

    SB 的 ``CALIB_CB_ACCURACY`` 本身已在增强图上做了亚像素定位；原图过暗/
    过曝时再对它做 ``cornerSubPix`` 只会被低对比噪声拖偏，因此只在原图
    棋盘区域动态范围足够（非低对比/非大面积过曝）或经典检测器返回的
    整数角点上做精修，并用拓扑守卫 + 位移上限（<= 0.35 格）兜底。
    """
    pts = np.asarray(corners, np.float32).reshape(-1, 1, 2)
    if pts.size == 0:
        return pts, ""
    src = None
    label = ""
    if (isinstance(original_gray, np.ndarray) and original_gray.dtype == np.uint8
            and original_gray.ndim == 2):
        try:
            x, y, w, h = cv2.boundingRect(pts.reshape(-1, 2).astype(np.int32))
            x0, y0 = max(0, x), max(0, y)
            x1 = min(original_gray.shape[1], x + w)
            y1 = min(original_gray.shape[0], y + h)
            roi = original_gray[y0:y1, x0:x1]
            if roi.size >= 100:
                lo, hi = np.percentile(roi, [1.0, 99.0])
                clipped = float(np.mean((roi <= 2) | (roi >= 253)))
                if float(hi) - float(lo) >= 32.0 and clipped < 0.5:
                    src, label = original_gray, "原图"
        except (cv2.error, ValueError, TypeError):
            src = None
    if src is None and detector == "classic":
        # 经典检测器给出的角点不是亚像素级，必须在增强图上补一次精修。
        if isinstance(enhanced_gray, np.ndarray) and enhanced_gray.dtype == np.uint8:
            src, label = enhanced_gray, "增强图"
    if src is None:
        return pts, ""
    try:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
        refined = cv2.cornerSubPix(src, pts.copy(), (5, 5), (-1, -1), criteria)
    except cv2.error:
        return pts, ""
    if refined is None or refined.shape != pts.shape or not bool(np.all(np.isfinite(refined))):
        return pts, ""
    if not _grid_topology_ok(refined, spec):
        return pts, ""
    if not _validate_detected_grid(refined, spec, src):
        return pts, ""
    step = _square_px(refined, spec)
    move = float(np.max(np.linalg.norm(
        refined.reshape(-1, 2).astype(np.float64)
        - pts.reshape(-1, 2).astype(np.float64), axis=1)))
    if step <= 0.0 or move > 0.35 * step:
        return pts, ""
    return refined.astype(np.float32).reshape(-1, 1, 2), label


def _detect_board_single_raw(
    gray: np.ndarray,
    spec: BoardSpec,
    *,
    use_sb: bool,
    normalize: bool,
    exhaustive: bool,
    allow_classic_fallback: bool,
) -> tuple[np.ndarray | None, str, str]:
    """单尺度既有检测流程（原图 / 单张增强图共用），**不含**增强回退。"""
    corners = None
    detector = ""
    note = ""
    if use_sb and hasattr(cv2, "findChessboardCornersSB"):
        flags = cv2.CALIB_CB_NORMALIZE_IMAGE if normalize else 0
        if exhaustive:
            flags |= cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        cand = _find_chessboard_sb(gray, spec.pattern_size, flags)
        if cand is not None and _validate_detected_grid(cand, spec, gray):
            corners = cand
            detector = "sb"
        elif exhaustive and normalize:
            # 2026-11-11 真机实测（见 detect_board 文档串）：部分白底图在
            # NORMALIZE 下 SB 全 0 检出；关掉它仍是同一检测器同一角点顺序。
            flags2 = flags & ~cv2.CALIB_CB_NORMALIZE_IMAGE
            cand2 = _find_chessboard_sb(gray, spec.pattern_size, flags2)
            if cand2 is not None and _validate_detected_grid(cand2, spec, gray):
                corners = cand2
                detector = "sb"
                note = "normalize=True 未检出，normalize=False 重试成功"

    if corners is None and exhaustive and allow_classic_fallback:
        flags2 = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK
        if normalize:
            flags2 |= cv2.CALIB_CB_NORMALIZE_IMAGE
        _seed_cv_rng()
        ok, c = cv2.findChessboardCorners(gray, spec.pattern_size, flags=flags2)
        if ok and c is not None:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
            corners = cv2.cornerSubPix(gray, c, (5, 5), (-1, -1), criteria)
            if _validate_detected_grid(corners, spec, gray):
                detector = "classic"
            else:
                corners = None
    return corners, detector, note


def _detect_board_with_enhancement_single(
    gray: np.ndarray,
    spec: BoardSpec,
    *,
    use_sb: bool,
    normalize: bool,
    exhaustive: bool,
    allow_classic_fallback: bool,
) -> tuple[np.ndarray | None, str, str]:
    """原图单尺度失败后的亮度/对比度自适应回退（返回角点仍在 gray 坐标系）。"""
    for name, enh in _iter_enhancements(gray):
        corners, detector, _note = _detect_board_single_raw(
            enh, spec, use_sb=use_sb, normalize=False,
            exhaustive=exhaustive,
            allow_classic_fallback=allow_classic_fallback)
        if corners is None:
            continue
        refined, refined_label = _maybe_refine_enhanced_corners(
            gray, enh, corners, spec, detector)
        how = (f"{refined_label}精修" if refined_label
               else ("SB 亚像素" if detector == "sb" else "经典检测"))
        return refined, detector, f"原图未检出，{name} 增强后检出（{how}）"
    return None, "", ""


def _detect_board_enhanced_large(
    full: np.ndarray,
    spec: BoardSpec,
    *,
    normalize: bool,
    exhaustive: bool,
    allow_classic_fallback: bool,
) -> BoardObservation | None:
    """大图快路径失败后的增强回退：每张增强图复用粗到细快路径。"""
    for name, enh in _iter_enhancements(full):
        obs = _detect_board_fast(
            enh, spec, normalize=False, exhaustive=exhaustive,
            allow_classic_fallback=allow_classic_fallback)
        if obs is None or not obs.found or obs.corners is None:
            # 快路径返回 None 表示粗检命中但 ROI 复核失败；在增强图上退到
            # 单尺度原始流程（仅失败路径，可接受这一次全分辨率开销）。
            if obs is not None and not obs.found:
                continue
            corners, detector, _ = _detect_board_single_raw(
                enh, spec, use_sb=True, normalize=False,
                exhaustive=exhaustive,
                allow_classic_fallback=allow_classic_fallback)
            if corners is None:
                continue
            obs = _finish(BoardObservation(), corners, enh, spec,
                          precise=True, detector=detector)
        refined, refined_label = _maybe_refine_enhanced_corners(
            full, enh, obs.corners, spec, obs.detector)
        out = _finish(BoardObservation(), refined, full, spec,
                      precise=bool(obs.precise), detector=obs.detector)
        how = (f"{refined_label}精修" if refined_label
               else ("SB 亚像素" if obs.detector == "sb" else "经典检测"))
        out.note = f"原图未检出，{name} 增强后检出（{how}）"
        return out
    return None


# ---- 粗到细快路径（2026-12-15；2026-12-16 二轮降耗时）----
# 1080p 上全分辨率 SB + EXHAUSTIVE 命中要 300 ms 左右、空白/无板帧要 500~750 ms
# （normalize=True 失败后还会关掉 normalize 再跑一遍）。凡是"每帧跑一次"的入口
# 都会被这一步卡住，所以对大图默认走一条**精度等价**的粗到细路径：
#   ① 空白/均匀帧（std < 2）直接判无板（0.5 ms 级）；
#   ② 非穷举快筛：exhaustive=True 时最长边缩到 640 px（~10 ms，覆盖
#      1080p 下 216 px 小板；exhaustive=False 保持 960 px 语义）；
#   ③ 命中 → 映射回全分辨率，在全分辨率**原图**上裁棋盘附近小块做
#      SB + ACCURACY 复核；大旋转棋盘（格距 >= 80 px 且裁剪块 >= 50 万像素）
#      走"原裁剪 flags=0 + 透视摆正小矩形 ACCURACY"双估计平均（~60 ms，
#      对拍误差 < 0.05 px）；小棋盘仍走 0.5×bbox 留白的原路径；
#   ④ 快筛没命中且 exhaustive=True → 960 宽 EXHAUSTIVE 再找一轮（~20~60 ms），
#      还找不到才对小到 960 宽下不足一格的板回落全分辨率探测（先过灰度
#      动态范围门，低对比噪声帧不空跑 ~365 ms 的 EXHAUSTIVE）。
# 归一化（CALIB_CB_NORMALIZE_IMAGE）在**全图**做一次再裁剪（见
# `_refine_board_at_full_res`）：在裁剪块上重新归一化会让亚像素角点与全图
# SB 差 0.2~0.5 px；先全图 equalizeHist 再裁，差 < 0.05 px。
_FAST_MIN_MAX_DIM = 1200       # 只有大图才走粗到细（1080p / 1440p 级）
_FAST_COARSE_MAX_DIM = 960     # 粗检最长边（1920x1080 -> 960x540）
# 常规非穷举快筛的最长边：1080p 上 640 宽仍能检出 216px 小板（格距 8px），
# SB 非穷举只要 ~9-12 ms（960 宽 ~16-22 ms）。失败后的 EXHAUSTIVE 仍在
# 960 宽进行，保召回不变。
_FAST_QUICK_MAX_DIM = 640
_BLANK_STD_MIN = 2.0           # 均匀/空白帧门限
# 全分辨率 ROI 精修的最小留白与格距比例：
# 旧值 1.5×最大格距 把大量空白/旋转外角也包进裁剪块，而 SB(ACCURACY)
# 内部会把整块放大 2 倍再跑（面积 ×4），裁剪每多 10% 都要多花 ~8 ms。
# 实测 8×5 板 1080p 上 0.55×格距 + 下限 50 px 仍与外圈完整裁剪的角点
# 差 <= 0.03 px（小棋盘走 0.5×bbox 分支，保持原有亚像素精度）。
_ROI_PAD_FACTOR = 0.55
_ROI_PAD_MIN_PX = 50.0
# 大棋盘（格距 >= 80 px）且旋转后外接框很大时，直接全分辨率 ROI 的
# SB ACCURACY 仍要 ~75 ms。此时用两条**互补的快速估计**（原裁剪块
# 非 ACC 检测 + 把棋盘透视摆正后的小矩形 ACC 检测）取平均：
# 面积减半 + 免掉大外接框里的空白三角区；两者重采样/尺度误差方向不同，
# 平均后与直接全分辨率 SB 的角点差仍 <= 0.05 px（见 tests/
# selftest_board_limits.py 的 1080p 对拍）。
_BLEND_MIN_GAP = 80.0
_BLEND_MIN_CROP_AREA = 500_000
_RECT_PAD_PX = 40.0
# 全分辨率"极小棋盘"回落的最小灰度动态范围：棋盘（黑白格）必有高对比；
# 低动态范围噪声帧（例如 80..140）不可能藏着一块 SB 还能检出的棋盘。
_FULL_FALLBACK_MIN_RANGE = 64.0


def _gray_std(gray: np.ndarray) -> float:
    """全局标准差（uint8 走 C++ 的 meanStdDev，1080p < 0.5 ms）。"""
    if gray.dtype == np.uint8:
        _mean, std = cv2.meanStdDev(gray)
        return float(std.reshape(-1)[0])
    return float(np.std(gray))


def _match_grid_orientation(reference: np.ndarray, candidate: np.ndarray,
                            spec: BoardSpec) -> np.ndarray | None:
    """把 candidate 的 8x5 角点阵重排到 reference 的朝向（只接受网格自同构）。"""
    try:
        ref = np.asarray(reference, np.float32).reshape(spec.rows, spec.cols, 2)
        cand = np.asarray(candidate, np.float32).reshape(spec.rows, spec.cols, 2)
    except (ValueError, TypeError):
        return None
    variants = [
        cand,
        cand[:, ::-1],
        cand[::-1, :],
        cand[::-1, ::-1],
    ]
    if spec.rows == spec.cols:
        tr = cand.transpose(1, 0, 2)
        variants += [tr, tr[:, ::-1], tr[::-1, :], tr[::-1, ::-1]]
    best = None
    best_err = float("inf")
    for variant in variants:
        err = float(np.mean(np.linalg.norm(variant - ref, axis=2)))
        if err < best_err:
            best_err = err
            best = variant
    if best is None or not np.isfinite(best_err):
        return None
    steps = np.concatenate([
        np.linalg.norm(ref[:, 1:] - ref[:, :-1], axis=2).ravel(),
        np.linalg.norm(ref[1:] - ref[:-1], axis=2).ravel(),
    ])
    med_step = float(np.median(steps)) if steps.size else 0.0
    if med_step > 0.0 and best_err > med_step:
        return None
    return np.ascontiguousarray(best).reshape(-1, 1, 2).astype(np.float32)


def _rectified_blend_corners(full: np.ndarray, spec: BoardSpec,
                             hint: np.ndarray, norm_full: np.ndarray,
                             max_gap: float, pad: int
                             ) -> np.ndarray | None:
    """大旋转板：原裁剪块 flags=0 + 透视摆正小矩形 ACCURACY 的平均角点。"""
    fh, fw = full.shape[:2]
    bx, by, hw, hh = cv2.boundingRect(hint.astype(np.int32))
    gx0 = max(0, bx - pad)
    gy0 = max(0, by - pad)
    gx1 = min(fw, bx + hw + pad)
    gy1 = min(fh, by + hh + pad)
    crop = norm_full[gy0:gy1, gx0:gx1]
    if crop.size < 4000:
        return None
    p0_c = _find_chessboard_sb(crop, spec.pattern_size, 0)
    if p0_c is None:
        return None
    obj = np.array([[c, r] for r in range(spec.rows)
                    for c in range(spec.cols)], np.float32)
    try:
        Hgrid, _ = cv2.findHomography(obj, hint.reshape(-1, 2).astype(np.float32), 0)
    except cv2.error:
        return None
    if Hgrid is None or not bool(np.all(np.isfinite(Hgrid))):
        return None
    sq = float(max_gap)
    if sq <= 8.0:
        return None
    G = np.array([[sq, 0.0, _RECT_PAD_PX],
                  [0.0, sq, _RECT_PAD_PX],
                  [0.0, 0.0, 1.0]], np.float64)
    try:
        Wfull = Hgrid.astype(np.float64) @ np.linalg.inv(G)
        inv = np.linalg.inv(Wfull)
    except np.linalg.LinAlgError:
        return None
    rw = int(round((spec.cols - 1) * sq + 2.0 * _RECT_PAD_PX))
    rh = int(round((spec.rows - 1) * sq + 2.0 * _RECT_PAD_PX))
    if rw < 32 or rh < 32:
        return None
    rect = cv2.warpPerspective(
        norm_full, inv, (rw, rh), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    p1_c = _find_chessboard_sb(
        rect, spec.pattern_size, cv2.CALIB_CB_ACCURACY)
    if p1_c is None:
        return None
    p0 = p0_c.reshape(-1, 2).astype(np.float64) + np.array([gx0, gy0])
    p1_full = cv2.perspectiveTransform(
        p1_c.reshape(-1, 1, 2).astype(np.float32),
        Wfull.astype(np.float32)).reshape(-1, 2)
    matched = _match_grid_orientation(p0, p1_full, spec)
    if matched is None:
        return None
    blended = 0.5 * (p0 + matched.reshape(-1, 2).astype(np.float64))
    return blended.astype(np.float32).reshape(-1, 1, 2)


def _full_fallback_worthwhile(gray: np.ndarray) -> bool:
    """全分辨率极小棋盘回落是否值得跑：先看整图灰度动态范围。

    棋盘格是黑白交替，真实图像里必然有明显动态范围（测试合成板 25~235，
    真实板通常 >150）。均匀/低对比噪声帧（如 80..140，range≈60）既没有
    棋盘对比，也让 SB 的 EXHAUSTIVE 空跑 360 ms 以上。非 uint8 输入保持
    原行为（不拦）。
    """
    if isinstance(gray, np.ndarray) and gray.dtype == np.uint8:
        try:
            lo, hi, _, _ = cv2.minMaxLoc(gray)
            return (float(hi) - float(lo)) >= _FULL_FALLBACK_MIN_RANGE
        except cv2.error:
            return True
    return True


def _map_corners_to_full(corners: np.ndarray, coarse_shape: tuple[int, int],
                         full_shape: tuple[int, int]) -> np.ndarray:
    """把粗检角点按缩放比映射回全分辨率图像坐标。"""
    ch, cw = coarse_shape[:2]
    fh, fw = full_shape[:2]
    pts = np.asarray(corners, np.float32).reshape(-1, 2).copy()
    pts[:, 0] *= float(fw) / float(max(1, cw))
    pts[:, 1] *= float(fh) / float(max(1, ch))
    return pts.reshape(-1, 1, 2)


def _refine_board_at_full_res(
    full: np.ndarray,
    spec: BoardSpec,
    corners: np.ndarray,
    coarse_shape: tuple[int, int],
    *,
    normalize: bool,
) -> BoardObservation | None:
    """在全分辨率原图上对粗检棋盘做紧裁剪 + SB(ACCURACY) 精确复核。"""
    hint = _map_corners_to_full(corners, coarse_shape, full.shape)
    # 裁剪按**实际格距**留白：斜视/透视时近侧格子比平均大，固定比例会把外圈
    # 裁掉一角。实测大板留 0.55×最大格距（下限 50 px）角点与完整外圈裁剪
    # 差 <= 0.03 px，而旧值 1.5×格距 让 SB(ACCURACY) 的 2× 超采样裁剪块
    # 白算近一半空白像素。
    # 小棋盘（最大格距 < 40 px）例外：留白保持 0.5 倍 bbox，SB 的亚像素
    # 精修才和全图一致（< 0.05 px）；小板裁剪本来就便宜。
    g = hint.reshape(spec.rows, spec.cols, 2)
    gaps = np.concatenate([
        np.linalg.norm(g[:, 1:] - g[:, :-1], axis=2).ravel(),
        np.linalg.norm(g[1:] - g[:-1], axis=2).ravel(),
    ])
    max_gap = float(gaps.max()) if gaps.size else 0.0
    bx, by, hw, hh = cv2.boundingRect(hint.astype(np.int32))
    if max_gap < 40.0:
        pad0 = max(28.0, 0.5 * max(hw, hh))
    else:
        pad0 = max(_ROI_PAD_MIN_PX, _ROI_PAD_FACTOR * max_gap)
    pads = (int(pad0), int(max(pad0 * 1.5, 0.5 * max(hw, hh))),
            int(max(hw, hh)))
    # 归一化在全图做一次（CALIB_CB_NORMALIZE_IMAGE 本身就是整图 equalizeHist，
    # 已实测全图 equalizeHist + 不归一化检测 与 全图 NORMALIZE 逐位相同）。
    norm_full = None
    if normalize and full.dtype == np.uint8:
        norm_full = cv2.equalizeHist(full)
    tries: list[tuple[np.ndarray, bool, np.ndarray | None]] = []
    if norm_full is not None:
        tries.append((norm_full, False, full))
    tries.append((full, bool(normalize), None))
    fh, fw = full.shape[:2]
    # 大旋转棋盘快通道：原裁剪块非 ACC 检测 + 透视摆正小矩形 ACC 检测取平均。
    if norm_full is not None and max_gap >= _BLEND_MIN_GAP:
        bx0 = max(0, bx - pads[0])
        by0 = max(0, by - pads[0])
        bx1 = min(fw, bx + hw + pads[0])
        by1 = min(fh, by + hh + pads[0])
        if (bx1 - bx0) * (by1 - by0) >= _BLEND_MIN_CROP_AREA:
            blended = _rectified_blend_corners(
                full, spec, hint, norm_full, max_gap, pads[0])
            if blended is not None and _validate_detected_grid(
                    blended, spec, full):
                pts = blended.reshape(-1, 2).astype(np.float64)
                sq = _square_px(blended, spec)
                min_edge = 0.5 * max(sq, 1.0)
                if not (
                    (bx0 > 0 and float(pts[:, 0].min()) - bx0 < min_edge)
                    or (by0 > 0 and float(pts[:, 1].min()) - by0 < min_edge)
                    or (bx1 < fw and bx1 - float(pts[:, 0].max()) < min_edge)
                    or (by1 < fh and by1 - float(pts[:, 1].max()) < min_edge)
                ):
                    return _finish(BoardObservation(), blended, full, spec,
                                   precise=True, detector="sb")
    for pad in pads:
        # 与 `detect_board_in_roi` 相同的裁剪矩形（用于核对角点不是贴着
        # 裁剪块的人工边界锁上去的）。只对**落在原图内部的**裁剪边检查。
        gx0 = max(0, bx - pad)
        gy0 = max(0, by - pad)
        gx1 = min(fw, bx + hw + pad)
        gy1 = min(fh, by + hh + pad)
        for src_img, norm_flag, metric in tries:
            if max_gap >= 40.0:
                # 大板快通道：直接对紧裁剪块跑 SB 的 ACCURACY 模式。
                # EXHAUSTIVE 只扩大搜索上限，干净裁剪块上首轮就命中；
                # 直接取结果可省掉 detect_board 在裁剪块上的整圈包装与
                # 一次多余的 _finish。任何不满足都落回原 detect_board_in_roi
                # 路径，兜底/出身语义不变。
                crop = src_img[gy0:gy1, gx0:gx1]
                if crop.size >= 4000:
                    fast_flags = cv2.CALIB_CB_ACCURACY
                    if norm_flag:
                        fast_flags |= cv2.CALIB_CB_NORMALIZE_IMAGE
                    cand = _find_chessboard_sb(crop, spec.pattern_size,
                                               fast_flags)
                    if cand is not None and _validate_detected_grid(
                            cand, spec, crop):
                        corners_full = (
                            cand.reshape(-1, 2)
                            + np.array([gx0, gy0], np.float32)
                        ).reshape(-1, 1, 2)
                        if _validate_detected_grid(corners_full, spec, full):
                            pts = corners_full.reshape(-1, 2).astype(np.float64)
                            sq = _square_px(corners_full, spec)
                            min_edge = 0.5 * max(sq, 1.0)
                            if not (
                                (gx0 > 0
                                 and float(pts[:, 0].min()) - gx0 < min_edge)
                                or (gy0 > 0
                                    and float(pts[:, 1].min()) - gy0 < min_edge)
                                or (gx1 < fw
                                    and gx1 - float(pts[:, 0].max()) < min_edge)
                                or (gy1 < fh
                                    and gy1 - float(pts[:, 1].max()) < min_edge)
                            ):
                                return _finish(
                                    BoardObservation(), corners_full, full,
                                    spec, precise=True, detector="sb")
            obs = detect_board_in_roi(
                src_img, spec, hint, margin_ratio=0.0, margin_px=pad,
                normalize=norm_flag, metric_gray=metric)
            if obs is None or not obs.found or obs.corners is None:
                continue
            # 裁剪块里检出的只是**候选**：必须拿回**全分辨率原图**验一遍。
            # 裁剪/equalizeHist 制造的边界在裁剪块里像棋盘外框，但在原图上
            # 角点不在真鞍点上，或外侧仍是延续的棋盘（无白边满屏板）——
            # 两种都拒，继续试下一个 pad / 参数组合。
            if not _validate_detected_grid(obs.corners, spec, full):
                continue
            pts = obs.corners.reshape(-1, 2).astype(np.float64)
            sq = float(obs.square_px) if obs.square_px > 0 else float(max(hw, hh))
            min_edge = 0.5 * max(sq, 1.0)
            if ((gx0 > 0 and float(pts[:, 0].min()) - gx0 < min_edge)
                    or (gy0 > 0 and float(pts[:, 1].min()) - gy0 < min_edge)
                    or (gx1 < fw and gx1 - float(pts[:, 0].max()) < min_edge)
                    or (gy1 < fh and gy1 - float(pts[:, 1].max()) < min_edge)):
                continue
            return obs
    return None


def _detect_board_fast(
    full: np.ndarray,
    spec: BoardSpec,
    *,
    normalize: bool,
    exhaustive: bool,
    allow_classic_fallback: bool,
) -> BoardObservation | None:
    """粗到细 SB 快路径。

    返回 ``BoardObservation`` 表示已有结论（命中 / 确认无板 / 经典回退）；
    返回 ``None`` 表示粗检命中但 ROI 复核失败 —— 交回旧的**全分辨率**路径
    保险执行（宁可慢一次，不能漏板或给错角点）。
    """
    h, w = full.shape[:2]
    # ① 空白/均匀帧：棋盘必有黑白对比，std < 2 不可能含可检出的板。
    if _gray_std(full) < _BLANK_STD_MIN:
        obs = BoardObservation()
        obs.note = "未检测到棋盘"
        return obs

    quick_max = _FAST_QUICK_MAX_DIM if exhaustive else _FAST_COARSE_MAX_DIM
    scale = float(quick_max) / float(max(w, h))
    cw = max(1, int(round(w * scale)))
    ch = max(1, int(round(h * scale)))
    coarse = cv2.resize(full, (cw, ch), interpolation=cv2.INTER_AREA)
    pattern = spec.pattern_size
    base_flags = cv2.CALIB_CB_NORMALIZE_IMAGE if normalize else 0

    def _sb(img: np.ndarray, flags: int) -> np.ndarray | None:
        return _find_chessboard_sb(img, pattern, flags)

    def _sb_valid(img: np.ndarray, flags: int) -> np.ndarray | None:
        c = _sb(img, flags)
        if c is None or not _validate_detected_grid(c, spec, img):
            return None
        return c

    def _not_found() -> BoardObservation:
        obs = BoardObservation()
        obs.note = "未检测到棋盘"
        return obs

    def _finish_found(corners: np.ndarray, shape: tuple[int, int],
                      note: str = "") -> BoardObservation | None:
        refined = _refine_board_at_full_res(
            full, spec, corners, shape, normalize=normalize)
        if refined is not None and note and not refined.note:
            refined.note = note
        return refined

    # ② 快速非穷举粗检：先不带 NORMALIZE（实测更快，且对强畸变/斜板
    # 反而更容易命中；归一化只作为非穷举模式的第二档兜底）。
    corners = _sb_valid(coarse, 0)
    if corners is None and normalize and not exhaustive:
        corners = _sb_valid(coarse, base_flags)
    if corners is not None:
        return _finish_found(corners, (ch, cw))
    if not exhaustive:
        return _not_found()

    # ③ 粗尺度 EXHAUSTIVE：不做 ACCURACY（只用来找候选，精确角点在 ROI 做）。
    # 小/斜板在 960 宽下仍可被找到，且空白纹理图只要 30~55 ms（全分辨率 370+ ms）。
    # 快筛用的 640 窄于这里：若快筛落空，EXHAUSTIVE 回到 960 宽保持原有召回。
    coarse_scale = float(_FAST_COARSE_MAX_DIM) / float(max(w, h))
    cw = max(1, int(round(w * coarse_scale)))
    ch = max(1, int(round(h * coarse_scale)))
    coarse = cv2.resize(full, (cw, ch), interpolation=cv2.INTER_AREA)
    search_flags = base_flags | cv2.CALIB_CB_EXHAUSTIVE
    note = ""
    corners = _sb_valid(coarse, search_flags)
    if corners is None and normalize:
        # 与旧全分辨率路径同一套兜底：normalize=True 检不出（或检出的格网
        # 未通过拓扑/边界守卫）时关掉它再试。
        corners = _sb_valid(coarse, search_flags & ~cv2.CALIB_CB_NORMALIZE_IMAGE)
        if corners is not None:
            note = "normalize=True 未检出，normalize=False 重试成功"
    if corners is not None:
        return _finish_found(corners, (ch, cw), note)

    # ④ 只有小到在 960 宽下每格不足几像素的板才需要回落全分辨率探测。
    # 这里必须带 ACCURACY：实测每格 5 px 的极小棋盘只有旧路径的
    # NORMALIZE|EXHAUSTIVE|ACCURACY 组合能检出（去掉 ACCURACY 就漏）。
    # normalize=False 那一轮已在粗尺度试过；不再对全分辨率重复第二个
    # 标志组合 —— 真实白底大板在粗尺度就能被 normalize=False 找到。
    #
    # 低动态范围帧先挡掉：全分辨率 EXHAUSTIVE|ACCURACY 在 1080p 无板
    # 纹理帧上要 ~365 ms，而黑白棋盘必有显著灰度动态范围；80..140 的
    # 噪声帧（range≈60）不可能藏着一块极小的高对比棋盘。
    if _full_fallback_worthwhile(full):
        corners = _sb_valid(full, search_flags | cv2.CALIB_CB_ACCURACY)
        if corners is not None:
            return _finish_found(corners, (h, w), "")

    if allow_classic_fallback:
        flags2 = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK
        if normalize:
            flags2 |= cv2.CALIB_CB_NORMALIZE_IMAGE
        _seed_cv_rng()
        ok, c = cv2.findChessboardCorners(full, pattern, flags=flags2)
        if not ok:
            return _not_found()
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
        corners = cv2.cornerSubPix(full, c, (5, 5), (-1, -1), criteria)
        if not _validate_detected_grid(corners, spec, full):
            return _not_found()
        return _finish(BoardObservation(), corners, full, spec,
                       precise=True, detector="classic")

    return _not_found()


def detect_board(
    gray: np.ndarray,
    spec: BoardSpec,
    use_sb: bool = True,
    normalize: bool = True,
    work_width: int | None = None,
    exhaustive: bool = True,
    allow_classic_fallback: bool = False,
    allow_enhance: bool = True,
) -> BoardObservation:
    """检测标定板并给出质量指标。

    ``allow_enhance``（默认 True）：原图检测失败后是否运行亮度/对比度
    自适应增强回退（pct → gamma → CLAHE → pct+CLAHE）。离线标定、定格帧
    复检保留 True；实时预览/粗筛路径必须传 False —— 无棋盘帧走完整增强链
    会平白多跑 4 次 SB，且叠加到每帧循环上会把预览拖成 PPT。

    性能提示（实测 1920x1080）：
        SB + EXHAUSTIVE + ACCURACY   约 300 ms   <- 旧全分辨率路径
        640 宽快筛 + 全分辨率 ROI 精修  约 55~85 ms（见下方快路径）
        SB 不开 EXHAUSTIVE           约 93 ms
        缩到 640 宽再检测             约 9~12 ms  <- 适合每帧跑的粗筛
    EXHAUSTIVE 在**找不到板**时会穷举搜索，所以绝不能每帧开。
    要每帧跑就用 work_width 降分辨率 + exhaustive=False，拿到粗位姿做判断，
    真正收帧时再用 detect_board_in_roi() 在棋盘附近做精确检测
    （裁剪不损失分辨率，只是缩小搜索范围）。

    大图快路径（2026-12-15；2026-12-16 加速）：``use_sb=True``、
    ``work_width is None`` 且最长边 ≥ 1200 时自动走 `_detect_board_fast()` ——
    空白帧 std < 2 直接返回；否则先在 640 宽非穷举粗筛（失败再 960 宽
    EXHAUSTIVE），命中后用 `detect_board_in_roi()` / 紧裁剪快通道在全分辨率上
    精修，角点与直接全分辨率 SB 对拍误差 < 0.05 px
    （`tests/selftest_board_corner_order.py` 第 7 节钉住）。传了显式
    ``work_width``（含 0）或小图时仍是旧的单尺度路径。

    ⚠️ 关于 `allow_classic_fallback`（默认 **False**，别随手打开）
    ------------------------------------------------------------
    经典检测器 `findChessboardCorners` 与 SB **返回的角点顺序恰好整体反序**
    （实测：直接对应 RMS 323.112 px，整份反序后 0.020 px；分类正好落在 8x5 点阵的
    `rot180` 自同构上）。后果：

    - **单目标定对它免疫**（顺序反序仍是一组自洽对应，RMS -0.0066 vs 0.0704 px），
      所以"每路各自看起来都正常"；
    - **双目标定不免疫**：左右两路若一路 SB、一路经典，同名下标不是同一个物理角点
      → 错配点对 → R/T 垃圾。合成复现：整体 RMS 21~42 px、极线误差上万像素、
      基线被吹到真值的 8~15 倍。

    这个 bug 在真机上极难查，因为**没有报错、单目指标也好看**。所以：

    1. 默认**不许回退**（`False`）—— "从不回退"是可预测且安全的；
    2. 真要开，也只能在**单路诊断**里开，**绝不能**让它出现在标定收帧路径上；
    3. 一旦开了，`obs.detector` 会如实记成 `"classic"`，调用方**必须**核对
       （`AutoPairCollector.offer()` 会拒绝一对之内混用检测器）。

    这组判据钉在 `tests/selftest_board_corner_order.py` 里。
    """
    obs = BoardObservation()
    # 空图/坏维度：cv2.findChessboardCornersSB 对 0 像素会抛 cv2.error
    # （"!image.empty()"），而调用方拿到的是视频帧 —— 解码失败时完全可能出现
    # 0×0。这里按"没找到板"返回并写明原因，与"检测不到棋盘"同一条路。
    if gray is None or not isinstance(gray, np.ndarray) or gray.size == 0:
        obs.note = "图像为空（0 像素），未检测"
        return obs
    if gray.ndim == 3:
        # 大图的均匀帧在 cvtColor 之前先判：逐通道 std 都 <2 一定是空白帧，
        # 连灰度转换都省掉（1080p BGR 也 ~0.3 ms 返回）。
        if (use_sb and hasattr(cv2, "findChessboardCornersSB")
                and work_width is None and gray.dtype == np.uint8
                and max(gray.shape[:2]) >= _FAST_MIN_MAX_DIM):
            _mean, ch_std = cv2.meanStdDev(gray)
            if float(np.max(ch_std)) < _BLANK_STD_MIN:
                obs.note = "未检测到棋盘"
                return obs
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    elif gray.ndim != 2:
        obs.note = f"图像维度是 {gray.ndim}（需要二维灰度或三维 BGR），未检测"
        return obs
    full = gray
    # 大图粗到细快路径：只在不指定 work_width 时启用（显式 work_width 的调用方
    # 已经在做自己的降采样/粗筛，不能替它改语义）。ROI 复核失败时返回 None，
    # 回落到下面旧的全分辨率单尺度路径，保证不漏板。
    if (use_sb and hasattr(cv2, "findChessboardCornersSB")
            and work_width is None
            and max(full.shape[:2]) >= _FAST_MIN_MAX_DIM):
        fast_obs = _detect_board_fast(
            full, spec, normalize=bool(normalize), exhaustive=bool(exhaustive),
            allow_classic_fallback=bool(allow_classic_fallback))
        if fast_obs is not None and fast_obs.found:
            return fast_obs
        # 原图快路径失败后才走增强回退（成功时零额外开销；预览快速模式可关）。
        if allow_enhance:
            enh_obs = _detect_board_enhanced_large(
                full, spec, normalize=bool(normalize), exhaustive=bool(exhaustive),
                allow_classic_fallback=bool(allow_classic_fallback))
            if enh_obs is not None and enh_obs.found:
                return enh_obs
        if fast_obs is not None:
            return fast_obs
    scale = 1.0
    # 只用**正**的 work_width：负值/0 以前会被当成"要缩到 -5 宽"交给 cv2.resize，
    # 抛一个与"你没给有效宽度"毫无关系的 cv2 断言。
    if work_width and 0 < int(work_width) < gray.shape[1]:
        scale = work_width / float(gray.shape[1])
        gray = cv2.resize(gray, (work_width, max(1, int(round(gray.shape[0] * scale)))),
                          interpolation=cv2.INTER_AREA)

    corners, detector, note = _detect_board_single_raw(
        gray, spec, use_sb=bool(use_sb), normalize=bool(normalize),
        exhaustive=bool(exhaustive),
        allow_classic_fallback=bool(allow_classic_fallback))
    if corners is None and allow_enhance:
        # 原图全部既有尝试都失败 → 亮度/对比度自适应增强回退（原图成功时不到这里）。
        corners, detector, note = _detect_board_with_enhancement_single(
            gray, spec, use_sb=bool(use_sb), normalize=bool(normalize),
            exhaustive=bool(exhaustive),
            allow_classic_fallback=bool(allow_classic_fallback))

    if corners is None:
        obs.note = "未检测到棋盘"
        return obs
    if note:
        obs.note = note        # 排障用：说明这一帧是靠什么路径检出的
    if scale != 1.0:
        corners = corners / scale          # 换算回全分辨率坐标
    # 指标要在全分辨率图上算（清晰度、亮度才可比）
    return _finish(obs, corners, full, spec, precise=(scale == 1.0 and exhaustive),
                   detector=detector)


def detect_board_in_roi(
    gray: np.ndarray,
    spec: BoardSpec,
    hint: np.ndarray,
    margin_ratio: float = 0.5,
    margin_px: int = 28,
    allow_classic_fallback: bool = False,
    *,
    normalize: bool = True,
    metric_gray: np.ndarray | None = None,
    allow_enhance: bool = True,
) -> BoardObservation | None:
    """在"粗检到的棋盘"附近裁剪出一小块，做全分辨率精确检测。

    为什么要这一步：每帧都做全图精确检测要 300 ms，撑不住实时；
    但直接拿降分辨率粗检的角点去标定，精度又差 3 倍（640 宽下 0.5 px
    ≈ 全分辨率 1.5 px）。裁剪既不损失分辨率，又把搜索范围缩小到棋盘附近，
    实测一次约 40 ms —— 只在"真要收这一帧"时做，完全感觉不到。

    `allow_classic_fallback` 默认 **False**，理由同 `detect_board()`。
    返回的 `BoardObservation.detector` 会如实标出用的是哪一个。

    ``normalize`` / ``metric_gray`` 是给粗到细快路径用的（默认不变）：
    快路径已经把**整图** equalizeHist 过一遍再裁（与全图 NORMALIZE 逐位一致），
    所以传 ``normalize=False`` + 归一化后的图做检测，同时用 ``metric_gray``
    指回原始全分辨率图算清晰度/亮度等指标。内部调 detect_board 时固定传
    ``work_width=0``，禁止再次触发粗到细路径（否则裁剪块够大时会递归）。
    """
    if gray is None or not isinstance(gray, np.ndarray) or gray.size == 0:
        return None
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    metric = gray if metric_gray is None else metric_gray
    if metric is not None and isinstance(metric, np.ndarray) and metric.ndim == 3:
        metric = cv2.cvtColor(metric, cv2.COLOR_BGR2GRAY)
    try:
        pts = np.asarray(hint, np.float32).reshape(-1, 2)
    except (TypeError, ValueError):
        return None
    if len(pts) < 4 or not bool(np.all(np.isfinite(pts))):
        # 非有限提示点会让 boundingRect/astype(int32) 得到 INT_MIN 级别的
        # 坐标并抛 cv2 断言；那属于"这一帧没有可信粗位姿"，不是崩溃。
        return None
    x0, y0, w, h = cv2.boundingRect(pts.astype(np.int32))
    pad_x = int(max(margin_px, w * margin_ratio))
    pad_y = int(max(margin_px, h * margin_ratio))
    gx0 = max(0, x0 - pad_x); gy0 = max(0, y0 - pad_y)
    gx1 = min(gray.shape[1], x0 + w + pad_x); gy1 = min(gray.shape[0], y0 + h + pad_y)
    crop = gray[gy0:gy1, gx0:gx1]
    if crop.size < 4000:
        return None
    obs = detect_board(crop, spec, exhaustive=True, work_width=0,
                       normalize=normalize,
                       allow_classic_fallback=allow_classic_fallback,
                       allow_enhance=allow_enhance)
    if not obs.found or obs.corners is None:
        return None
    obs.corners = (obs.corners.reshape(-1, 2) + np.array([gx0, gy0], np.float32)).reshape(-1, 1, 2)
    # 指标换成在全分辨率整图上算（detector 出身照原样带过来）
    out = _finish(BoardObservation(), obs.corners, metric, spec, precise=True,
                  detector=obs.detector)
    if obs.note:
        out.note = obs.note
    return out


def detect_two_boards(gray: np.ndarray, spec: BoardSpec,
                      *, allow_enhance: bool = True):
    """一张图里检出**两块**同名标定板（L 形 / 垂直双板靶标）。

    做法：先检第一块，把它占的凸包**填白**（棋盘的黑格被抹掉，检测器就不会
    在同一位置再报一次），再检第二块。返回 ``(obs_a, obs_b)`` 或 ``None``。

    这里**不做 A/B 语义分配** —— 哪一块是"左相机看到的 A"，要看它相对哪一路
    相机、落在谁的内参姿态簇附近，由调用方判定（`apps/calibrate_stereo.py`
    的 `_assign_ab`）。

    为什么放在库层（2026-11-04）：双板标定和"拍完先自检"必须用**同一份**
    检测逻辑。以前它只存在于 `calibrate_stereo.py` 里，自检工具想查"这张
    同框图到底能不能同时检出两块板"就得抄一遍——而抄出来的那份迟早会漂。

    已知边界：两块板在图上靠得太近（外扩 12% 的填白区互相重叠）时，第二块
    的角点会被抹掉，返回 ``None``。这不是 bug，是"这个拍摄位置不合格"——
    调用方应当报"没有同时检出两块板"，让用户重拍，而不是放宽检测。
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    first = detect_board(gray, spec, exhaustive=True,
                         allow_enhance=allow_enhance)
    if not first.found or first.corners is None:
        return None
    masked = gray.copy()
    pts = first.corners.reshape(-1, 2).astype(np.float32)
    center = pts.mean(axis=0)
    grown = ((pts - center) * 1.12 + center).astype(np.int32)
    cv2.fillConvexPoly(masked, cv2.convexHull(grown), 255)
    second = detect_board(masked, spec, exhaustive=True,
                          allow_enhance=allow_enhance)
    if not second.found or second.corners is None:
        return None
    if float(np.linalg.norm(first.corners.reshape(-1, 2)
                            - second.corners.reshape(-1, 2))) < 1.0:
        return None                                    # 同一块被检了两次
    return first, second


def pose_distance(h1: np.ndarray | None, h2: np.ndarray | None, image_diag: float) -> float:
    """两个位姿的差异（归一化到图像对角线）。

    做法：把板平面上的一组采样点分别用两个单应映射到图像，
    取对应点的均方根距离。它同时包含了平移、缩放、旋转、倾斜，
    比单独比某一个量更能代表"这两个视角差得够不够远"。
    """
    if h1 is None or h2 is None:
        return 0.0
    unit = BoardSpec().unit_square_points().reshape(-1, 1, 2)
    p1 = cv2.perspectiveTransform(unit, h1).reshape(-1, 2)
    p2 = cv2.perspectiveTransform(unit, h2).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum((p1 - p2) ** 2, axis=1))) / max(image_diag, 1.0))
