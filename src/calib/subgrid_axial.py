"""满屏无白边棋盘的亚像素格网检测 + ΔZ 轴向双图内参求解 + ROI 内参精确裁剪。

## 为什么需要这个模块

``calib/board.py`` 的 :func:`~calib.board.detect_board` 走
``cv2.findChessboardCornersSB``，而 SB 检测器靠"**外圈必须全是背景留白**"来
定位角点序列。工业相机贴到板前、让棋盘铺满整个画幅时，SB 会**必然拒检** ——
可铺满画幅恰恰是内参标定最想要的状态：畸变在整个画幅上都被约束，而不是只在
中间一小块被约束（后者会让 ``k1`` 与主点互相顶牛，RMS 好看而内参错）。

本模块给三件工具：

1. :func:`detect_saddle_lattice` —— 只认"黑格与白格交汇的 X 型鞍点"，不依赖
   外框，因此满屏无白边也能检出成百上千个角点，并自动长成 2D 整数格网；
2. :func:`solve_axial_pairs` —— **轴向推进**双图内参求解：板正对相机、只沿
   光轴前后移动**已知** ΔZ。正对时 ``f`` 与 ``Z`` 存在尺度歧义（板放大两倍 =
   相机靠近一半），ΔZ 这条**物理约束**把歧义打破，``f`` 因此可辨；
3. :func:`crop_intrinsics_roi` —— 把内参精确搬到 ROI 裁剪后的坐标系。

## 已验证的精度

真机 8 张 720×540 BMP（Hikrobot MV-CS004-10UC，37×30 / 15 mm 板）：

- 单图重投影 RMS **0.097–0.100 px**；
- 独立 ``solvePnP`` 复算的 ΔZ 与 100.00 mm 真值差 **0.15 mm**。

## 本模块**不做**的事

- 不标切向畸变 ``p1 / p2``、也不标 ``k3``：正对 + 纯 Z 推进对它们几乎没有约束，
  硬解只会给出好看的假数（``dist`` 里这三项恒为 0，不要当成"已标定"）；
- 不猜焦距、不猜推进量：``square_mm <= 0``、``delta_z_mm <= 0``、远近图尺度
  关系反了、图像尺寸不一致，一律 ``ValueError``，绝不静默给一个数；
- 不依赖 ``apps/``（库层，反向依赖禁止）。
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import threading

import cv2
import numpy as np

from sphere_tracker import _native_core

# `_native_core._ensure_loaded()` 不是线程安全的（先置 `_INIT_DONE=True` 再加载 DLL）：
# 两个线程同时第一次调用原生函数时，后到者会看到 `_LIB is None` 而透明回退到
# f64/OpenCV 路径 —— 同一次求解里近/远图走不同路径，角点差 0.08 px、fx 末位变，
# 且只在"进程第一次的并行检测"出现。用进程内锁把首次加载串行化。
_NATIVE_LOAD_LOCK = threading.Lock()
_native_ready = False


def _ensure_native_ready() -> None:
    """串行完成 `_native_core` 的惰性 DLL 加载（首次并行调用不再分叉到回退路径）。"""
    global _native_ready
    if _native_ready:
        return
    with _NATIVE_LOAD_LOCK:
        if not _native_ready:
            _native_core.available()
            _native_ready = True

# 说明：scipy（约 1 s 导入）只在真正用到光束法平差 / 兜底 BFS 时惰性导入 ——
# 本模块在 `device90_calib` 顶层被引用，不该让只做整板检测的调用方背这份启动成本。

__all__ = [
    "AxialSubgridResult",
    "crop_intrinsics_roi",
    "detect_saddle_lattice",
    "solve_axial_pairs",
]

#: 少于这么多角点就判"没检出板"：3x3 个内角点才有 2x2 格，少于 5x5 既标不
#: 出畸变也长不成有意义的格网。
_MIN_LATTICE_POINTS = 25

#: 单图初拟的外缘离群点门限（像素）：超过它的角点不参与联合求解。
#: 0.5 px 对应"角点定位本身就已经不可信"的量级（真机实测 RMS 才 0.10 px）。
_INIT_TRIM_PX = 0.5

#: 初拟时"剔除后至少还要剩这么多点"才真的动刀：点太少时一次误剔就会把
#: 格网打散，收益为负。100 是已实测数据（每图约 1100 点）下的保守值。
_TRIM_MIN_KEEP = 100

#: 每组 pair 在光束法平差里的参数个数：近图 ``r(3)+t(3)``、远图 ``r(3)+tx+ty``
#: （``tz_far`` 由 ``tz_near + ΔZ`` 硬约束给出，不占自由度）。
_PARAMS_PER_PAIR = 11


def _as_int_px(value: object, name: str) -> int:
    """把像素尺寸/偏移转成 ``int``；**非整数值一律报错**（不静默截断）。"""
    try:
        as_float = float(value)                       # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"{name} 必须是整数像素，收到 {value!r}") from None
    if not as_float.is_integer():
        raise ValueError(
            f"{name} 必须是整数像素，收到 {value!r} —— 半像素偏移会让主点错位")
    return int(as_float)


def _size2(value: object, name: str) -> tuple[int, int]:
    """把 ``(宽, 高)`` 解析成两个整数像素。"""
    try:
        a, b = value                                  # type: ignore[misc]
    except (TypeError, ValueError):
        raise ValueError(f"{name} 必须是 (宽, 高) 二元组，收到 {value!r}") from None
    return _as_int_px(a, f"{name}[0]"), _as_int_px(b, f"{name}[1]")


def crop_intrinsics_roi(
    K: np.ndarray, D: np.ndarray,
    src_size: tuple[int, int], dst_size: tuple[int, int],
    *, offset_x: int | None = None, offset_y: int | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """把内参从 ``src_size`` 的坐标系精确搬到 ROI 裁剪后的坐标系。

    裁剪**只改变主点**：把像素平移 ``(ox, oy)`` 后 ``fx / fy`` 与 ``D`` 原样
    保留，``cx' = cx - ox``、``cy' = cy - oy``。

    为什么 ``D`` 不变：OpenCV 的畸变定义在**归一化**坐标上
    （``x_d = x_u·(1 + k1·r² + …)``），而像素 = ``K·[x_d, y_d, 1]``。裁剪只是
    整体减去 ``(ox, oy)``，归一化坐标一个都没变，所以畸变系数必须原样保留。
    反过来说，**直接沿用原** ``cx / cy`` 会让所有射线整体偏 ``(ox, oy)`` 像素，
    而画面看起来"只是少了一块"，看不出错 —— 三角测量会稳定地偏一个固定量。

    Parameters
    ----------
    K : ``(3, 3)`` 内参矩阵（全画幅坐标系）。
    D : 畸变系数（任意长度；返回的是副本，入参不会被改）。
    src_size : 全画幅 ``(宽, 高)``。
    dst_size : ROI ``(宽, 高)``。
    offset_x, offset_y : ROI 左上角在全画幅里的像素坐标；``None`` 表示居中裁剪
        （``(src_w - dst_w) // 2``、``(src_h - dst_h) // 2``）。

    Returns
    -------
    ``(K_new, D_new_copy, (ox, oy))``

    Raises
    ------
    ValueError
        ``K`` 不是 3x3、ROI 尺寸非正、偏移为负、ROI 越出全画幅、或任何尺寸/偏移
        不是整数像素。报错信息里带具体数字，**绝不静默截断到边界内**。
    """
    K_arr = np.asarray(K, dtype=np.float64)
    if K_arr.shape != (3, 3):
        raise ValueError(f"K 必须是 3x3 内参矩阵，收到 shape={K_arr.shape}")

    src_w, src_h = _size2(src_size, "src_size")
    dst_w, dst_h = _size2(dst_size, "dst_size")
    if dst_w <= 0 or dst_h <= 0:
        raise ValueError(
            f"ROI 尺寸必须为正，收到 dst_size=({dst_w}, {dst_h})")
    if src_w <= 0 or src_h <= 0:
        raise ValueError(
            f"全画幅尺寸必须为正，收到 src_size=({src_w}, {src_h})")

    ox = (src_w - dst_w) // 2 if offset_x is None else _as_int_px(offset_x, "offset_x")
    oy = (src_h - dst_h) // 2 if offset_y is None else _as_int_px(offset_y, "offset_y")

    if ox < 0 or oy < 0:
        raise ValueError(
            f"ROI 偏移必须非负，收到 offset=({ox}, {oy})"
            f"（ROI {dst_w}x{dst_h} 比全画幅 {src_w}x{src_h} 大时无法裁出）")
    if ox + dst_w > src_w or oy + dst_h > src_h:
        raise ValueError(
            f"ROI 越界：offset=({ox}, {oy}) + 尺寸 {dst_w}x{dst_h} "
            f"= 右下角 ({ox + dst_w}, {oy + dst_h})，超出全画幅 {src_w}x{src_h}")

    K_new = K_arr.copy()
    K_new[0, 2] -= ox
    K_new[1, 2] -= oy
    D_new = np.array(D, dtype=np.float64, copy=True)
    return K_new, D_new, (ox, oy)


def _estimate_pitch_1d(sig: np.ndarray) -> float:
    """从一维边缘响应估棋盘节距（像素）。

    加 Hanning 窗抑制端点泄漏，在 ``[min_k, max_k)`` 频带里取**最低频率的
    合格局部极大**（≥ 0.45·峰值），而不是直接取全带最大 —— 谐波（2 倍频）
    常常比基频还高，取最大会得到**一半**的节距，格网立刻漏格。找不到合格
    局部极大就退回带内 argmax；最后用三点抛物线细化频率序号。
    """
    s = np.asarray(sig, dtype=np.float64)
    s = (s - s.mean()) * np.hanning(len(s))
    mag = np.abs(np.fft.rfft(s))
    min_k = 3
    max_k = max(min_k + 1, len(s) // 4)
    band = mag[min_k:max_k]
    peak = float(band.max())
    if peak <= 0:
        raise ValueError("一维频谱全零：无法估计棋盘节距")

    k = None
    for kk in range(min_k, min(max_k, len(mag))):
        if mag[kk] < 0.45 * peak:
            continue
        if mag[kk] >= mag[kk - 1] and (kk + 1 >= len(mag) or mag[kk] >= mag[kk + 1]):
            k = kk
            break
    if k is None:
        k = min_k + int(np.argmax(band))

    denom = mag[k - 1] - 2.0 * mag[k] + mag[k + 1]
    if abs(denom) > 1e-12:
        delta = 0.5 * (mag[k - 1] - mag[k + 1]) / denom
        delta = float(np.clip(delta, -0.5, 0.5))
    else:
        delta = 0.0
    k_refined = k + delta
    return float(len(s)) / float(k_refined)


def _grow_lattice_python(
    pts_sub: np.ndarray, seed_idx: int,
    vx: np.ndarray, vy: np.ndarray, est_p: float,
) -> tuple[np.ndarray, np.ndarray]:
    """阶段 5 的原纯 Python/NumPy BFS（无 DLL 时的透明兜底，逐字保留）。"""
    from scipy.spatial import cKDTree

    tree = cKDTree(pts_sub)
    tol = est_p * 0.25
    grid: dict[tuple[int, int], np.ndarray] = {(0, 0): pts_sub[seed_idx]}
    visited: set[int] = {seed_idx}
    queue: deque[tuple[int, int]] = deque([(0, 0)])
    while queue:
        ci, cj = queue.popleft()
        p0 = grid[(ci, cj)]
        for di, dj, base_v in ((1, 0, vx), (-1, 0, -vx), (0, 1, vy), (0, -1, -vy)):
            ni, nj = ci + di, cj + dj
            if (ni, nj) in grid:
                continue
            # 反向邻居在就在用它的实际位移当步长 —— 畸变下的节距变化因此被
            # 逐格跟上，而不是拿中心节距硬套到画幅边缘。
            if (ci - di, cj - dj) in grid:
                step = p0 - grid[(ci - di, cj - dj)]
            else:
                step = base_v
            dist, idx = tree.query(p0 + step)
            idx_i = int(idx)
            if dist < tol and idx_i not in visited:
                grid[(ni, nj)] = pts_sub[idx_i]
                visited.add(idx_i)
                queue.append((ni, nj))

    ij = np.array(list(grid.keys()), dtype=np.int32)
    uv = np.array(list(grid.values()), dtype=np.float64)
    return ij, uv


def detect_saddle_lattice(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """检出**铺满整个画面**的棋盘角点，并长成完整的 2D 整数格网。

    ``cv2.findChessboardCornersSB`` 要求棋盘四周有留白（靠外圈背景定位角点
    序列），板铺满画幅时**必然拒检**。这里换一条路：棋盘的内角点本质上是
    "黑格与白格交汇的 X 型鞍点"，于是

    1. 用中央区域的 1D Sobel 平均 + FFT 估出棋盘节距 ``est_p``（像素）：
       沿行/列方向的边缘等间隔出现，FFT 峰值序号 ``k`` 给出 ``宽度 / k``；
    2. 算 Hessian 鞍点响应 ``Ixy² - Ixx·Iyy``（在 X 型交汇处取正的局部极大），
       配半径 ``≈0.42·est_p`` 的局部极大抑制（NMS）；
    3. ``cv2.cornerSubPix`` 把候选点精修到亚像素；
    4. 从最靠近画面中心的那一点出发做 BFS，用**局部步长**（前一个邻居的实际
       位移，而不是固定基向量）把散点长成 ``(i, j)`` 整数格网 —— 局部步长让
       缓变的畸变不会在格网边缘累积成"漏一格 / 串行"。

    Parameters
    ----------
    gray : 单通道灰度图。``uint8`` 直接用；其它 dtype 先归一化到 8 位。

    Returns
    -------
    ``(ij, uv)``
        ``ij`` 是 ``(N, 2) int32`` 的整数格网坐标 —— 只保证**相对**正确
        （原点取决于从哪里开始生长，等价于板的一个未知平移，会被位姿吸收）；
        ``uv`` 是对应的 ``(N, 2) float64`` 亚像素像素坐标。

    Raises
    ------
    ValueError
        输入不是单通道、图像太小、节距估不出来、一个邻格都找不到、
        或最终检出角点少于 25 个。
    """
    _ensure_native_ready()
    if gray is None or not isinstance(gray, np.ndarray):
        raise ValueError(
            f"detect_saddle_lattice 需要单通道灰度图，收到 "
            f"{type(gray).__name__ if gray is not None else 'None'}")
    arr = np.asarray(gray)
    if arr.ndim != 2:
        raise ValueError(
            f"detect_saddle_lattice 需要单通道灰度图，收到 shape={arr.shape}")
    if arr.size == 0:
        raise ValueError(f"detect_saddle_lattice: 图像为空（0 像素），shape={arr.shape}")
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise ValueError("detect_saddle_lattice: 图像含 NaN/Inf，无法估计棋盘节距")
    if np.iscomplexobj(arr):
        raise ValueError(f"detect_saddle_lattice: 不支持复数图像 dtype={arr.dtype}")
    if arr.dtype != np.uint8:
        if arr.size and np.all(arr == arr.flat[0]):
            # 纯平图归一化后仍是常量；先明确报"全是同一灰度"，避免 FFT 全零的笼统错。
            raise ValueError(
                f"Hessian 鞍点响应全非正：这张图是纯色（灰度恒为 {arr.flat[0]}），没有棋盘")
        arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    gray = arr
    h, w = gray.shape
    if min(h, w) < 32:
        raise ValueError(f"图像太小（{w}x{h}）：至少 32x32 才能估出棋盘节距")

    # ---- 1. 节距估计 -------------------------------------------------------
    crop = gray[h // 6: 5 * h // 6, w // 6: 5 * w // 6].astype(np.float64)
    gx = np.abs(cv2.Sobel(crop, cv2.CV_64F, 1, 0, ksize=3)).mean(axis=0)
    gy = np.abs(cv2.Sobel(crop, cv2.CV_64F, 0, 1, ksize=3)).mean(axis=1)
    px = _estimate_pitch_1d(gx)
    py = _estimate_pitch_1d(gy)
    est_p = 0.5 * (px + py)
    if not (2.0 <= est_p <= min(h, w) / 2.0):
        raise ValueError(
            f"节距估计失败（est_p={est_p:.2f} px，图像 {w}x{h}）："
            f"画面里可能不是棋盘，或棋盘相对画幅太大/太小")

    # ---- 2. Hessian 鞍点响应 + NMS ----------------------------------------
    sigma = max(1.2, est_p * 0.12)
    margin = max(8, int(est_p * 0.55))
    nms_r = max(3, int(est_p * 0.42))

    # Stage 12：智能分流，全分辨率段 100% 正收益、零回退劣化。
    #   · v6 首选：`sm_saddle_hessian_peaks_f32`（全 f32 融合 + 多线程）对**所有**画幅
    #     都可用，1280x720 实测 Hessian 段 53.3 → 14.7 ms、720x540 17.7 → 6.2 ms。
    #     它的候选集是 f64 路径的**位置超集**：逐个候选到 f64 候选的最近距离
    #     ≤1.41 px（三种画幅实测，无一超过 1.5 px），而后面 `cornerSubPix` 会把
    #     每个候选重新拉到真实角点，所以不会漏角点、不会引入新角点位置；
    #   · 回退 1（小图/小核）：v4 全融合 f64 `sm_saddle_hessian_peaks`；
    #   · 回退 2（大画幅）：OpenCV AVX2 算 GaussianBlur + 3×Sobel + saddle，
    #     Rust 只做 O(N) 的 `sm_saddle_nms_peaks`；
    #   · 回退 3：逐字保留的纯 OpenCV 路径（无 DLL 机器）。
    # 任一条原生路径不可用 / 数值异常（全无正响应或点数不足）都透明回退到下面
    # 逐字保留的 OpenCV 路径 —— 错误语义与无 DLL 机器 100% 不变。
    pts: np.ndarray | None = None
    use_fused = (w * h <= 500_000 and sigma <= 3.5)
    native = _native_core.saddle_hessian_peaks_f32(gray, sigma, margin, nms_r)
    if native is not None and len(native) >= _MIN_LATTICE_POINTS:
        pts = native.astype(np.float32)
    if pts is None and use_fused:
        native = _native_core.saddle_hessian_peaks(gray, sigma, margin, nms_r)
        if native is not None and len(native) >= _MIN_LATTICE_POINTS:
            pts = native.astype(np.float32)

    if pts is None:
        g_f = gray.astype(np.float64)
        g_f = (g_f - g_f.mean()) / (g_f.std() + 1e-6)
        sm = cv2.GaussianBlur(g_f, (0, 0), sigma)
        ixx = cv2.Sobel(sm, cv2.CV_64F, 2, 0, ksize=3)
        iyy = cv2.Sobel(sm, cv2.CV_64F, 0, 2, ksize=3)
        ixy = cv2.Sobel(sm, cv2.CV_64F, 1, 1, ksize=3)
        saddle = ixy * ixy - ixx * iyy

        # 大画幅优先：Rust O(N) NMS 直接吃未清边的 saddle（内圈以外不参与比较）。
        # 它把 OpenCV 的 dilate + positive 拷贝 + np.percentile 全排序合并成一遍。
        if not use_fused:
            hybrid = _native_core.saddle_nms_peaks(saddle, margin, nms_r)
            if hybrid is not None and len(hybrid) >= _MIN_LATTICE_POINTS:
                pts = hybrid.astype(np.float32)

        if pts is None:
            saddle[:margin, :] = 0
            saddle[-margin:, :] = 0
            saddle[:, :margin] = 0
            saddle[:, -margin:] = 0

            dil = cv2.dilate(
                saddle, np.ones((2 * nms_r + 1, 2 * nms_r + 1), np.uint8))
            positive = saddle[saddle > 0]
            if positive.size == 0:
                raise ValueError(
                    "Hessian 鞍点响应全非正：这张图里没有棋盘"
                    "（纯色/纯噪声画面会出现这个）")
            thresh = float(np.percentile(positive, 85)) * 0.25
            mask = (saddle == dil) & (saddle > thresh)
            ys, xs = np.where(mask)
            if xs.size < _MIN_LATTICE_POINTS:
                raise ValueError(
                    f"鞍点候选只有 {xs.size} 个（少于 {_MIN_LATTICE_POINTS}）："
                    f"est_p={est_p:.2f} px，检查对比度与是否真的铺满棋盘")
            pts = np.stack([xs, ys], axis=1).astype(np.float32)

    # ---- 2b. 用检出的鞍点本身重估节距 --------------------------------------
    # 上面的 FFT 节距取的是画面中央固定窗口；局部裁切（棋盘只占画面一角、
    # 四周是灰底）时这个窗口大半落在灰底上，节距会被低估约 10%（实测 44.3
    # vs 真值 48.9 px），BFS 的容差与基向量随之跑偏，格网逐格漂移、重投影
    # 误差从 0.2 px 涨到 3 px。鞍点候选之间的最近邻距离就是节距，且不依赖
    # 棋盘在画面里的位置 —— 这一步让局部裁切与满屏棋盘用同一套准确节距。
    from scipy.spatial import cKDTree

    nn_tree = cKDTree(pts)
    nn_d, _ = nn_tree.query(pts, k=2)
    est_p = float(np.median(nn_d[:, 1]))

    # ---- 3. 亚像素精修 -----------------------------------------------------
    win = max(3, min(7, int(est_p * 0.28)))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    pts_sub = cv2.cornerSubPix(
        gray, pts.reshape(-1, 1, 2).copy(), (win, win), (-1, -1), crit
    ).reshape(-1, 2).astype(np.float64)

    # ---- 4. 中心种子 + 局部基向量 -----------------------------------------
    # 种子必须取**检出点的质心**附近，不是画面中心：局部裁切（无白边）时棋盘
    # 可能只占画面一角，画面中心落在灰底上，最近候选在裁切边缘、只有一个方向
    # 有邻居 —— 基向量 vx/vy 估歪，BFS 只长出几个点就断（2026-12-06 实测）。
    # 满屏棋盘时检出点质心≈画面中心，行为与原来逐位一致。
    cx0 = float(pts_sub[:, 0].mean())
    cy0 = float(pts_sub[:, 1].mean())
    seed_idx = int(np.argmin(np.hypot(pts_sub[:, 0] - cx0, pts_sub[:, 1] - cy0)))
    diffs = pts_sub - pts_sub[seed_idx]
    dists = np.linalg.norm(diffs, axis=1)
    cand = (dists > est_p * 0.65) & (dists < est_p * 1.40)
    if not cand.any():
        raise ValueError(
            f"种子点周围一个邻格都没有（est_p={est_p:.2f} px，候选 {len(pts_sub)} 个）："
            f"节距估计与真实棋盘不符")
    cand_diffs = diffs[cand]
    cand_norm = np.linalg.norm(cand_diffs, axis=1) + 1e-9
    vx = cand_diffs[int(np.argmax(cand_diffs[:, 0] / cand_norm))]
    vy = cand_diffs[int(np.argmax(cand_diffs[:, 1] / cand_norm))]

    # ---- 5. BFS 长出整数格网 ----------------------------------------------
    # 优先走 Rust 原生加速（零 Python→Cython 逐点调用）；DLL 缺失/符号缺失/
    # 数值不一致时透明回退到逐字保留的纯 Python 实现，无编译器机器 100% 兼容。
    tol = est_p * 0.25
    native = _native_core.lattice_bfs_grow(
        pts_sub[:, 0], pts_sub[:, 1], seed_idx, vx, vy, est_p, tol)
    if native is not None:
        gi, gj, gpt = native
        if len(gpt) >= _MIN_LATTICE_POINTS:
            ij = np.stack([gi, gj], axis=1).astype(np.int32)
            uv = pts_sub[gpt.astype(np.intp)]
            return ij, uv
    ij, uv = _grow_lattice_python(pts_sub, seed_idx, vx, vy, est_p)

    if len(ij) < _MIN_LATTICE_POINTS:
        raise ValueError(
            f"格网只长出 {len(ij)} 个角点（少于 {_MIN_LATTICE_POINTS}）："
            f"est_p={est_p:.2f} px，检查棋盘是否连续、有没有大块反光/遮挡")
    return ij, uv


@dataclass(frozen=True)
class _ViewFit:
    """单图初拟结果（内部用，不对外暴露）。"""

    ij: np.ndarray
    uv: np.ndarray
    H: np.ndarray
    k1_norm: float
    k2_norm: float
    rms_px: float


def _deterministic_robust_homography(
    obj: np.ndarray, pts: np.ndarray, thresh_px: float = 3.0,
) -> np.ndarray | None:
    """确定性的鲁棒单应估计（替代 ``cv2.findHomography(..., RANSAC)``）。

    为什么不用 OpenCV RANSAC：它消耗线程本地 ``cv::theRNG()``，而
    ``solve_axial_pairs`` 会在线程池里并行跑多张图 —— 哪张图落到哪个线程
    会变，同一输入多次调用得到的内点集与 H 就不同（实测 fx 末位变化，
    ``cv2.setRNGSeed`` 也只能影响当前线程，救不了并行调度）。

    做法全部确定性、无随机采样：
    1. 候选 1：全点最小二乘 DLT（``method=0``）；
    2. 候选 2..k：从确定性锚点（格网 8 个方向极值点）里按固定顺序枚举
       四点组合，每个四点求精确单应；按"中位残差 -> 截尾均值"选最优
       （LMedS 思路）；
    3. 以 ``thresh_px`` 取内点后做最小二乘重拟合（最多迭代两次）。
    同一输入、任意线程/调用顺序下返回值逐位相同。
    """
    from itertools import combinations

    obj = np.asarray(obj, np.float64).reshape(-1, 2)
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    n = len(obj)
    if n < 4 or pts.shape != obj.shape:
        return None
    if not (np.all(np.isfinite(obj)) and np.all(np.isfinite(pts))):
        return None
    hom = np.hstack([obj, np.ones((n, 1), dtype=np.float64)])

    def _fit_ls(mask: np.ndarray | None) -> np.ndarray | None:
        m_obj = obj if mask is None else obj[mask]
        m_pts = pts if mask is None else pts[mask]
        if len(m_obj) < 4:
            return None
        try:
            H, _ = cv2.findHomography(m_obj, m_pts, 0)
        except cv2.error:
            return None
        if H is None or not np.all(np.isfinite(H)):
            return None
        h22 = float(H[2, 2])
        if abs(h22) < 1e-12:
            return None
        H = H / h22
        return H if np.all(np.isfinite(H)) else None

    def _errors(H: np.ndarray) -> np.ndarray | None:
        ph = hom @ H.T
        den = ph[:, 2]
        if np.any(np.abs(den) < 1e-12):
            return None
        proj = ph[:, :2] / den[:, None]
        err = np.linalg.norm(proj - pts, axis=1)
        return err if np.all(np.isfinite(err)) else None

    scored: list[tuple[float, float, np.ndarray]] = []

    def _consider(H: np.ndarray | None) -> None:
        if H is None:
            return
        err = _errors(H)
        if err is None:
            return
        k = max(1, n // 2)
        trimmed = float(np.mean(np.sort(err)[:k]))
        scored.append((float(np.median(err)), trimmed, H, err))

    _consider(_fit_ls(None))

    x, y = obj[:, 0], obj[:, 1]
    anchors: list[int] = []
    for expr in (x + y, x - y, -x + y, -x - y, x, -x, y, -y):
        idx = int(np.argmin(expr))
        if idx not in anchors:
            anchors.append(idx)
    for quad in combinations(anchors, 4):
        idx = np.asarray(quad, dtype=np.intp)
        try:
            H4, _ = cv2.findHomography(obj[idx], pts[idx], 0)
        except cv2.error:
            continue
        if H4 is None or not np.all(np.isfinite(H4)):
            continue
        h22 = float(H4[2, 2])
        if abs(h22) < 1e-12:
            continue
        _consider(H4 / h22)

    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], item[1]))
    H = scored[0][2]
    err = scored[0][3]
    for _ in range(2):
        inlier = err <= thresh_px
        n_in = int(inlier.sum())
        if n_in < 4 or n_in == n:
            break
        H2 = _fit_ls(inlier)
        if H2 is None:
            break
        H = H2
        err2 = _errors(H)
        if err2 is None:
            break
        err = err2
    return H


def _fit_single_image(
    ij: np.ndarray, uv: np.ndarray,
    cx0: float, cy0: float, w: int, h: int, *,
    square_m: float, trim_px: float,
) -> _ViewFit:
    """单图"单应 + 径向畸变"初拟，并剔除残差 > ``trim_px`` 的外缘离群点。

    ⚠ 这里的畸变是按 ``max(w, h)`` 归一化的**临时**口径（``k1_norm`` /
    ``k2_norm``），与 OpenCV 按焦距归一化的 ``k1`` 差一个 ``(f/s_norm)²`` 的
    幂次 —— 因为此刻还不知道 ``f``。真正求解时由 :func:`solve_axial_pairs`
    换算回 OpenCV 口径。
    """
    ij = np.asarray(ij)
    uv = np.asarray(uv, dtype=np.float64)
    if (ij.ndim != 2 or ij.shape[1] != 2 or uv.shape != ij.shape
            or len(ij) < 4):
        raise ValueError(
            f"_fit_single_image: 格网/角点形状不合法或点太少（{ij.shape} / {uv.shape}）")
    if not (np.all(np.isfinite(ij)) and np.all(np.isfinite(uv))):
        raise ValueError("_fit_single_image: 格网或角点含 NaN/Inf")
    from scipy.optimize import least_squares

    obj_2d = (ij * square_m).astype(np.float64)
    s_norm = float(max(w, h))

    def _fit(obj: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        H = _deterministic_robust_homography(obj, pts, thresh_px=3.0)
        if H is None or not np.all(np.isfinite(H)):
            raise ValueError(
                f"单应初拟失败（{len(pts)} 个角点）：角点可能全共线，检查检测结果")
        H0 = H / H[2, 2]
        p0 = np.concatenate([H0.ravel()[:8], [-0.13, 0.05]])
        hom = np.hstack([obj, np.ones((len(obj), 1))])

        def resid(params: np.ndarray) -> np.ndarray:
            Hm = np.append(params[:8], 1.0).reshape(3, 3)
            k1, k2 = params[8], params[9]
            ph = hom @ Hm.T
            uu = ph[:, 0] / ph[:, 2]
            vu = ph[:, 1] / ph[:, 2]
            dx = (uu - cx0) / s_norm
            dy = (vu - cy0) / s_norm
            r2 = dx * dx + dy * dy
            fac = 1.0 + k1 * r2 + k2 * r2 * r2
            return np.concatenate([cx0 + dx * fac * s_norm - pts[:, 0],
                                   cy0 + dy * fac * s_norm - pts[:, 1]])

        res = least_squares(resid, p0, method="lm")
        if not np.all(np.isfinite(res.x)):
            raise ValueError("初拟最小二乘发散（参数含 NaN/Inf）：角点可能错配")
        r = res.fun.reshape(2, -1)
        return res.x, np.hypot(r[0], r[1])

    params, err = _fit(obj_2d, uv)
    keep = err < trim_px
    if int(keep.sum()) >= _TRIM_MIN_KEEP and bool((~keep).any()):
        obj_2d = obj_2d[keep]
        uv = uv[keep]
        ij = ij[keep]
        params, err = _fit(obj_2d, uv)

    Hm = np.append(params[:8], 1.0).reshape(3, 3)
    rms = float(np.sqrt(np.mean(err ** 2)))
    return _ViewFit(ij=ij, uv=uv, H=Hm,
                    k1_norm=float(params[8]), k2_norm=float(params[9]),
                    rms_px=rms)


def _undistorted_center_pitch(
    H: np.ndarray, cx: float, cy: float, square_m: float,
) -> tuple[float, float]:
    """``H`` 在**光心处**的一格方格边长（像素，已去畸变）。

    为什么必须取光心处：径向畸变的雅可比在 ``r = 0`` 处恰为 1，所以这里的
    节距就是 ``f·L/Z`` 本身，不掺任何畸变修正 —— 而 ``f`` 只能从节距反推。
    取画面平均节距会把畸变"平均进去了"，`f` 随之系统性偏小。
    """
    H = np.asarray(H, np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) <= 1e-12:
        raise ValueError("单应矩阵 H 奇异或含 NaN/Inf，无法由节距反推焦距")
    cen = np.linalg.inv(H) @ np.array([cx, cy, 1.0])
    if abs(float(cen[2])) <= 1e-12:
        raise ValueError("单应矩阵把光心映到无穷远，无法由节距反推焦距")
    x0, y0 = cen[0] / cen[2], cen[1] / cen[2]

    def proj(x: float, y: float) -> np.ndarray:
        v = H @ np.array([x, y, 1.0])
        return v[:2] / v[2]

    p0 = proj(x0, y0)
    px = float(np.linalg.norm(proj(x0 + square_m, y0) - p0))
    py = float(np.linalg.norm(proj(x0, y0 + square_m) - p0))
    return px, py


def _to_gray(img: np.ndarray, tag: str) -> np.ndarray:
    """BGR / BGRA / 灰度 → 单通道 ``uint8``（非 8 位先归一化）。"""
    if img is None:
        raise ValueError(f"{tag}: 图像为空（None）")
    arr = np.asarray(img)
    if arr.size == 0:
        raise ValueError(f"{tag}: 图像为空（0 像素），shape={arr.shape}")
    if np.iscomplexobj(arr):
        raise ValueError(f"{tag}: 不支持复数图像 dtype={arr.dtype}")
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise ValueError(f"{tag}: 图像含 NaN/Inf")
    if arr.ndim == 3:
        if arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(
                f"{tag}: 需要 3/4 通道 BGR 或 2D 灰度，收到 shape={arr.shape}")
    elif arr.ndim != 2:
        raise ValueError(
            f"{tag}: 需要 3/4 通道 BGR 或 2D 灰度，收到 shape={arr.shape}")
    if arr.ndim == 2 and (arr.shape[0] == 0 or arr.shape[1] == 0):
        raise ValueError(f"{tag}: 图像为空（0 像素），shape={arr.shape}")
    if arr.dtype != np.uint8:
        if np.all(arr == arr.flat[0]):
            raise ValueError(f"{tag}: 图像是纯色（灰度恒为 {arr.flat[0]}），没有棋盘")
        arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return arr


@dataclass(frozen=True)
class AxialSubgridResult:
    """一次轴向（ΔZ 推进）内参标定的结果。

    Attributes
    ----------
    fx, fy : float
        焦距（像素）。由 ``ΔZ`` 这条物理约束打破 ``f/Z`` 歧义后解出。
    cx, cy : float
        主点（像素），在全画幅坐标系里。
    dist : np.ndarray
        OpenCV 口径的 5 元畸变系数 ``[k1, k2, p1, p2, k3]``；
        **``p1 = p2 = k3 = 0`` 是"未标定"，不是"标出来是 0"**。
    rms_px : float
        逐张**无约束** ``solvePnP`` 复算的重投影 RMS 的合成值（像素）。
        它是"给定这套内参，每张图各自最好能对齐到什么程度"，不含位姿约束，
        所以不会因为 `ΔZ` 约束把数据拧过头而虚低。
    image_size : tuple[int, int]
        ``(宽, 高)``。
    per_view_rms : list[float]
        逐张 RMS，顺序与展平后的视图一致（pair0 近、pair0 远、pair1 近…）。
    dz_verify_mm : list[float]
        每组用独立 ``solvePnP`` 的 ``tz`` 复算出的推进量（毫米）。与传入的
        ``delta_z_mm`` 差得大 = 内参或数据有问题，这一项是**唯一的自检证据**。
    pnp_verify : list[dict]
        逐张明细：``index`` / ``pair`` / ``role``（``"near"`` / ``"far"``）/
        ``corners`` / ``rms_px`` / ``z_mm``。
    square_mm, delta_z_mm : float
        本次求解用的两个**物理输入**（方格边长、推进量），原样回填，便于存档。
    """

    fx: float
    fy: float
    cx: float
    cy: float
    dist: np.ndarray
    rms_px: float
    image_size: tuple[int, int]
    per_view_rms: list[float]
    dz_verify_mm: list[float]
    pnp_verify: list[dict]
    square_mm: float
    delta_z_mm: float

    @property
    def K(self) -> np.ndarray:
        """OpenCV 口径的 ``(3, 3)`` 内参矩阵（派生属性，不重复存）。"""
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]], dtype=np.float64)


def solve_axial_pairs(
    pairs: list[tuple[np.ndarray, np.ndarray]], *,
    square_mm: float, delta_z_mm: float,
) -> AxialSubgridResult:
    """由 1 组或多组「近图 / 远图」解出相机内参（**轴向推进约束**）。

    每组 ``(near, far)`` 是同一块**正对相机**的满屏棋盘在两个深度上的照片，
    两次拍摄之间板沿光轴被精确推进 ``delta_z_mm``（远图更深）。推进量是
    **物理已知量**，它打破了正对时 ``f`` 与 ``Z`` 的尺度歧义：

        p_near = f·L/Z,      p_far = f·L/(Z+ΔZ)
        ⇒  Z = ΔZ / (p_near/p_far - 1),      f = p_near·Z/L

    求解分三步（与已实测验证的算法一致，见模块文档的精度数字）：

    1. **逐图初拟**：单应 + 径向畸变 ``(k1, k2)``，剔除残差 > 0.5 px 的外缘
       离群点（棋盘边缘常常缺半格，或沾到反光）；
    2. **联合光束法平差**：用真实的 ``cv2.projectPoints`` 作残差，联合优化
       ``fx, fy, cx, cy, k1, k2`` 与所有位姿，并对每组施加
       ``tz_far = tz_near + ΔZ`` 的**硬约束**；
    3. **独立复算**：用解出的内参逐张做**无约束** ``cv2.solvePnP``，报告逐张
       RMS 与每组复算出的 ΔZ —— 这是唯一能发现"约束把数据拧过头"的证据。

    Parameters
    ----------
    pairs : ``[(near, far), ...]``，元素是 BGR/BGRA 三/四通道或二维灰度数组。
        所有图像必须同尺寸。
    square_mm : 棋盘方格边长（毫米），**必须由人量**，不是可优化的量。
    delta_z_mm : 近 → 远的推进量（毫米，必须为正）。

    Returns
    -------
    AxialSubgridResult

    Raises
    ------
    ValueError
        ``pairs`` 为空、``square_mm <= 0``、``delta_z_mm <= 0``、图像尺寸不一致、
        节距关系反了（远图没变小）、由 ΔZ 反推的焦距不合理、检不出格网、
        或初值/复算的 ``solvePnP`` 失败。
    """
    if not pairs:
        raise ValueError("pairs 为空：至少需要 1 组 (近图, 远图)")
    try:
        square_mm = float(square_mm)
    except (TypeError, ValueError):
        raise ValueError(
            f"square_mm 必须为正（毫米），收到 {square_mm!r} —— 它是物理量，不能猜") from None
    try:
        delta_z_mm = float(delta_z_mm)
    except (TypeError, ValueError):
        raise ValueError(
            f"delta_z_mm 必须为正（远图比近图深多少毫米），收到 {delta_z_mm!r}") from None
    if not (np.isfinite(square_mm) and square_mm > 0.0):
        raise ValueError(
            f"square_mm 必须为正（毫米），收到 {square_mm} —— 它是物理量，不能猜")
    if not (np.isfinite(delta_z_mm) and delta_z_mm > 0.0):
        raise ValueError(
            f"delta_z_mm 必须为正（远图比近图深多少毫米），收到 {delta_z_mm}")

    grays: list[np.ndarray] = []
    for k, pair in enumerate(pairs):
        try:
            near, far = pair
        except (TypeError, ValueError):
            try:
                n_items = len(pair)                       # type: ignore[arg-type]
            except TypeError:
                n_items = None
            raise ValueError(
                f"pairs[{k}] 必须是 (近图, 远图) 二元组，实际有 "
                f"{n_items if n_items is not None else '未知数量'} 个元素"
                f"（类型 {type(pair).__name__}）") from None
        grays.append(_to_gray(near, f"pairs[{k}][0]"))
        grays.append(_to_gray(far, f"pairs[{k}][1]"))

    sizes = {g.shape[::-1] for g in grays}                     # {(w, h)}
    if len(sizes) != 1:
        raise ValueError(
            f"所有图像必须同尺寸，实际出现 {sorted(sizes)} —— "
            f"混用不同尺寸会让内参无从统一")
    w, h = grays[0].shape[1], grays[0].shape[0]

    square_m = float(square_mm) / 1000.0
    dz_m = float(delta_z_mm) / 1000.0
    s_norm = float(max(w, h))
    cx0, cy0 = w * 0.5, h * 0.5
    n_pairs = len(pairs)

    # ---- 1. 逐图检出 + 初拟 ------------------------------------------------
    # 帧级独立计算（cv2 / 原生鞍点检测在 C++/Rust 侧释放 GIL）→ 线程池并行，
    # pool.map 保序；异常按首个出错图的索引抛出，与串行循环语义一致。
    def _detect_fit(g: np.ndarray) -> _ViewFit:
        ij, uv = detect_saddle_lattice(g)
        return _fit_single_image(
            ij, uv, cx0, cy0, w, h,
            square_m=square_m, trim_px=_INIT_TRIM_PX)

    if len(grays) <= 1:
        fits: list[_ViewFit] = [_detect_fit(grays[0])] if grays else []
    else:
        with ThreadPoolExecutor(max_workers=min(4, len(grays))) as pool:
            fits = list(pool.map(_detect_fit, grays))

    # ---- 初值：由节距比反推 f（ΔZ 打破尺度歧义） --------------------------
    pitch = [_undistorted_center_pitch(f.H, cx0, cy0, square_m) for f in fits]
    fx_est: list[float] = []
    fy_est: list[float] = []
    for p in range(n_pairs):
        px_n, py_n = pitch[2 * p]
        px_f, py_f = pitch[2 * p + 1]
        if not (px_f < px_n and py_f < py_n):
            raise ValueError(
                f"pairs[{p}]: 远图的方格节距没有变小"
                f"（近 ({px_n:.2f}, {py_n:.2f}) px → 远 ({px_f:.2f}, {py_f:.2f}) px）。"
                f"说明远图其实更近、或两组图次序反了 —— 推进量是物理事实，"
                f"不按观测符号猜")
        fx_est.append(dz_m / (square_m * (1.0 / px_f - 1.0 / px_n)))
        fy_est.append(dz_m / (square_m * (1.0 / py_f - 1.0 / py_n)))

    fx0 = float(np.median(fx_est))
    fy0 = float(np.median(fy_est))
    if not (0.2 * s_norm <= fx0 <= 20.0 * s_norm
            and 0.2 * s_norm <= fy0 <= 20.0 * s_norm):
        raise ValueError(
            f"由 ΔZ 反推的焦距不合理（fx={fx0:.1f}, fy={fy0:.1f} px，图像 {w}x{h}）："
            f"检查 square_mm / delta_z_mm 的单位，或远近图是否真的相差 "
            f"{delta_z_mm} mm")

    f_avg = 0.5 * (fx0 + fy0)
    k1_init = float(np.median([f.k1_norm for f in fits])) * (f_avg / s_norm) ** 2
    k2_init = float(np.median([f.k2_norm for f in fits])) * (f_avg / s_norm) ** 4
    K_init = np.array([[fx0, 0.0, cx0],
                       [0.0, fy0, cy0],
                       [0.0, 0.0, 1.0]], dtype=np.float64)
    D_init = np.array([k1_init, k2_init, 0.0, 0.0, 0.0], dtype=np.float64)

    objs3: list[np.ndarray] = []
    for fit in fits:
        obj = (fit.ij * square_m).astype(np.float64)
        objs3.append(np.hstack([obj, np.zeros((len(obj), 1), dtype=np.float64)]))

    poses0: list[tuple[np.ndarray, np.ndarray]] = []
    for k, fit in enumerate(fits):
        try:
            ok, rvec, tvec = cv2.solvePnP(
                objs3[k], fit.uv.reshape(-1, 1, 2), K_init, D_init,
                flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error as exc:
            head = (str(exc).splitlines() or [""])[0][:120]
            raise ValueError(f"第 {k} 张图用初值 solvePnP 抛错：{head}") from exc
        if not ok:
            raise ValueError(
                f"第 {k} 张图（{len(fit.uv)} 个角点）用初值 solvePnP 失败："
                f"角点与格网坐标可能不对应")
        r0, t0 = (np.asarray(rvec, np.float64).ravel(),
                  np.asarray(tvec, np.float64).ravel())
        if not (np.all(np.isfinite(r0)) and np.all(np.isfinite(t0))):
            raise ValueError(f"第 {k} 张图初值位姿含 NaN/Inf：角点可能退化")
        poses0.append((r0, t0))

    # ---- 2. 联合光束法平差（tz_far = tz_near + ΔZ 硬约束） -----------------
    p0: list[float] = [fx0, fy0, cx0, cy0, k1_init, k2_init]
    for p in range(n_pairs):
        r_n, t_n = poses0[2 * p]
        r_f, t_f = poses0[2 * p + 1]
        # 远图只带走 tx / ty：tz 由约束算出，不进参数向量。
        p0.extend([*r_n, *t_n, *r_f, float(t_f[0]), float(t_f[1])])

    cx_span = 0.15 * min(w, h)
    lower: list[float] = [0.3 * fx0, 0.3 * fy0, cx0 - cx_span, cy0 - cx_span,
                          -2.0, -5.0]
    upper: list[float] = [3.0 * fx0, 3.0 * fy0, cx0 + cx_span, cy0 + cx_span,
                          2.0, 5.0]
    for _ in range(n_pairs):
        lower.extend([-np.inf] * _PARAMS_PER_PAIR)
        upper.extend([np.inf] * _PARAMS_PER_PAIR)
    lb = np.array(lower, dtype=np.float64)
    ub = np.array(upper, dtype=np.float64)
    x0 = np.clip(np.array(p0, dtype=np.float64), lb + 1e-6, ub - 1e-6)

    def residual(params: np.ndarray) -> np.ndarray:
        fx, fy, cx, cy, k1, k2 = (float(v) for v in params[:6])
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                     dtype=np.float64)
        D = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)
        out: list[np.ndarray] = []
        for p in range(n_pairs):
            base = 6 + p * _PARAMS_PER_PAIR
            t_near = np.asarray(params[base + 3: base + 6], dtype=np.float64)
            t_far = np.array([params[base + 9], params[base + 10],
                              t_near[2] + dz_m], dtype=np.float64)
            for slot, (rvec, tvec) in enumerate((
                    (params[base: base + 3], t_near),
                    (params[base + 6: base + 9], t_far))):
                idx = 2 * p + slot
                proj, _ = cv2.projectPoints(
                    objs3[idx], np.asarray(rvec, np.float64).reshape(3, 1),
                    np.asarray(tvec, np.float64).reshape(3, 1), K, D)
                out.append((proj.reshape(-1, 2) - fits[idx].uv).ravel())
        return np.concatenate(out)

    from scipy.optimize import least_squares

    if not np.all(np.isfinite(x0)):
        raise ValueError("联合光束法平差的初值含 NaN/Inf：检查输入角点与节距")
    sol = least_squares(residual, x0, bounds=(lb, ub), method="trf",
                        ftol=1e-12, xtol=1e-12)
    if not (np.all(np.isfinite(sol.x)) and np.all(np.isfinite(sol.fun))):
        raise ValueError(
            f"联合光束法平差发散（{sol.message}）：检查角点是否成片错位"
            f"（例如两组图被弄反）")

    fx, fy, cx, cy, k1, k2 = (float(v) for v in sol.x[:6])
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)

    # ---- 3. 独立无约束 solvePnP 复算 RMS 与 ΔZ ----------------------------
    per_view_rms: list[float] = []
    pnp_verify: list[dict] = []
    zs_mm: list[float] = []
    for k, fit in enumerate(fits):
        try:
            ok, rvec, tvec = cv2.solvePnP(
                objs3[k], fit.uv.reshape(-1, 1, 2), K, dist,
                flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error as exc:
            head = (str(exc).splitlines() or [""])[0][:120]
            raise ValueError(f"复算时第 {k} 张图的 solvePnP 抛错：{head}") from exc
        if not ok:
            raise ValueError(
                f"复算时第 {k} 张图的 solvePnP 失败（{len(fit.uv)} 个角点）")
        proj, _ = cv2.projectPoints(objs3[k], rvec, tvec, K, dist)
        err = np.linalg.norm(proj.reshape(-1, 2) - fit.uv, axis=1)
        rms = float(np.sqrt(np.mean(err ** 2)))
        z_mm = float(np.asarray(tvec, np.float64).ravel()[2]) * 1000.0
        if not (np.isfinite(rms) and np.isfinite(z_mm)):
            raise ValueError(f"复算时第 {k} 张图的 RMS/深度非有限（NaN/Inf）")
        per_view_rms.append(rms)
        zs_mm.append(z_mm)
        pnp_verify.append({
            "index": k,
            "pair": k // 2,
            "role": "near" if k % 2 == 0 else "far",
            "corners": int(len(fit.uv)),
            "rms_px": rms,
            "z_mm": z_mm,
        })

    dz_verify = [zs_mm[2 * p + 1] - zs_mm[2 * p] for p in range(n_pairs)]
    total_rms = float(np.sqrt(np.mean(np.square(per_view_rms))))

    return AxialSubgridResult(
        fx=fx, fy=fy, cx=cx, cy=cy, dist=dist, rms_px=total_rms,
        image_size=(w, h), per_view_rms=per_view_rms,
        dz_verify_mm=dz_verify, pnp_verify=pnp_verify,
        square_mm=float(square_mm), delta_z_mm=float(delta_z_mm),
    )
