"""双路视频同步。

两台独立相机拍到的帧**不是同一时刻**的。这一点的影响要说清楚：

  - **标定不需要同步**：标定只收"板停稳"的帧，静止目标在任意时刻看起来都一样；
  - **拍运动物体必须同步**：否则三角测量会把"左相机 t1 时刻的球"和
    "右相机 t2 时刻的球"当成同一个点，算出来的三维坐标是错的，
    而且错得很隐蔽（看起来只是个正常的点）。

同步办法（按投入排序，本模块实现第 1 种）：

  1. **闪光/拍手对齐**（本模块）：录一段有闪光或拍手的视频，
     两路的亮度序列会在同一物理事件处出现尖峰，尖峰的位置差就是帧偏移。
  2. 硬件同步：工业相机的外触发，最可靠但要换设备。
  3. UVC 时间戳：需要相机支持。

用法::

    from stereo.sync import SyncConfig, find_offset, brightness_series

    sl = brightness_series(left_frames)     # 逐帧亮度
    sr = brightness_series(right_frames)
    res = find_offset(sl, sr, SyncConfig())
    print(res)                              # offset = 8，表示 left[i] 对应 right[i+8]
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class SyncConfig:
    max_offset: int = 180        # 最多搜索多少帧的偏移
    min_overlap: int = 30        # 重叠帧数少于这个就不算数（否则相关性不可信）
    smooth: int = 1              # 亮度序列平滑窗口（1 = 不平滑）
    flash_min_jump: float = 2.0  # 最大亮度跳变低于这个，不认成"闪光"（防弱光/噪声误判）


def config_for_fps(fps: float, **overrides) -> SyncConfig:
    """按帧率派生 ``SyncConfig`` 的搜索窗与最小重叠（两者的语义是**时长**，不是帧数）。

    ``max_offset`` = 6 秒、``min_overlap`` = 1 秒，各自设 180 / 30 帧的下限 ——
    这两个下限恰好就是 30 fps 下的旧常量，所以 24 与 30 fps 得到的结果与旧的
    硬编码 ``SyncConfig(max_offset=180, min_overlap=30)`` **完全一致**（24 fps 时
    180 帧=7.5 秒、30 帧=1.25 秒，仍在同量级，不改变现有相机行为）。
    """
    f = float(fps)
    if not math.isfinite(f) or f < 1e-9:
        f = 1e-9
    cfg = SyncConfig(
        max_offset=max(180, int(round(6.0 * f))),
        min_overlap=max(30, int(round(1.0 * f))),
    )
    for name, value in overrides.items():
        setattr(cfg, name, value)
    return cfg


@dataclass
class SyncResult:
    offset: int                  # left[i] 对应 right[i + offset]
    confidence: float            # 归一化互相关系数峰值（1 = 完全一致）
    peak_count: int = 0          # 有几个明显的闪光事件（越多越可信）
    note: str = ""

    def __str__(self) -> str:
        return (f"帧偏移 {self.offset:+d}（left[i] <-> right[i{self.offset:+d}]），"
                f"置信度 {self.confidence:.3f}，闪光事件 {self.peak_count} 个")

    @property
    def usable(self) -> bool:
        return self.confidence >= 0.35 and self.peak_count >= 1


def brightness_series(frames, smooth: int = 1) -> np.ndarray:
    """逐帧平均亮度。frames 可以是 ndarray 序列，也可以是灰度图序列。

    ⚠️ ``None`` 帧**拒绝**（不是跳过）：偏移量是按**帧序号**说的，跳过一帧会
    让后面每一帧的序号整体前移一位 —— ``find_offset`` 返回 +3 实际可能是 +4，
    而且从结果上完全看不出来（三维整体错一帧）。宁可在这里报错，让人先补齐
    帧序列。
    """
    vals = []
    for i, f in enumerate(frames):
        if f is None:
            raise ValueError(
                f"brightness_series: 第 {i} 帧是 None —— 亮度序列不能跳帧，"
                "否则后续帧号整体前移、算出的偏移量会静默错 1 帧。"
                "请先补齐/过滤帧序列。")
        arr = f if isinstance(f, np.ndarray) else np.asarray(f)
        if arr.ndim not in (2, 3):
            raise ValueError(
                f"brightness_series: 第 {i} 帧维度是 {arr.ndim}（需要二维灰度或"
                "三维 BGR 图像）")
        g = arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        if g.size == 0:
            vals.append(0.0)
        elif g.dtype == np.uint8:
            # 8-bit 帧是视频主路径：cv2.mean 在 C++ 里按 double 累加，不分配
            # 与画面同尺寸的 float64 临时数组（1080p 灰度 mean 约快 15x）。
            # 与 g.mean() 的差在 1e-13 量级（仅求和顺序），不影响同步判定。
            try:
                vals.append(float(cv2.mean(g)[0]))
            except cv2.error:
                vals.append(float(g.mean()))
        else:
            # 浮点帧（已有 NaN/Inf 语义）保留 numpy 的累加精度与行为。
            vals.append(float(g.mean()))
    arr = np.asarray(vals, dtype=np.float64)
    k = int(smooth)
    if k > 1 and arr.size >= k:
        kernel = np.ones(k) / k
        arr = np.convolve(arr, kernel, mode="same")
    return arr


def _corr_at(da: np.ndarray, db: np.ndarray, offset: int) -> tuple[float, int]:
    """left[i] 对应 right[i+offset] 时，两条差分序列的归一化相关系数。"""
    n = len(da)
    if offset >= 0:
        a, b = da[0: n - offset], db[offset: n]
    else:
        a, b = da[-offset: n], db[0: n + offset]
    m = len(a)
    if m < 2:
        return 0.0, 0
    # 左右帧数不等时，某个 offset 下两条切片可能不一样长；按短的重叠段算，
    # 既避免 "Mean of empty slice"，也避免把长度差当成相关性。
    m = min(m, len(b))
    if m < 2:
        return 0.0, 0
    a, b = a[:m], b[:m]
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return 0.0, 0
    a = a - a.mean()
    b = b - b.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if not (np.isfinite(na) and np.isfinite(nb)) or na < 1e-9 or nb < 1e-9:
        return 0.0, m
    return float(np.dot(a, b) / (na * nb)), m


@dataclass
class TimestampSync:
    """主机时间戳对齐结果（不是硬件同步，只是"两路帧到达时间"的近似）。"""

    offset: int
    median_abs_ms: float
    confidence: float
    usable: bool
    note: str = ""


def timestamp_offset(
    left_times,
    right_times,
    fps: float,
    *,
    max_offset: int = 5,
) -> TimestampSync:
    """用每帧 `perf_counter` 时间戳对齐两路，作为"没有闪光"时的自动兜底。

    语义与 `find_offset` 一致：`left[i]` 对应 `right[i+offset]`。
    时间戳是**主机读帧完成时刻**，不是曝光时刻，所以只适合慢速场景的近似对齐；
    真正精确同步仍然要靠闪光/硬件触发。`median_abs_ms` 超过半帧就不接受。
    """
    L = np.asarray(left_times, dtype=np.float64).ravel()
    R = np.asarray(right_times, dtype=np.float64).ravel()
    if L.size < 5 or R.size < 5:
        return TimestampSync(0, float("inf"), 0.0, False, "时间戳太少")
    bad_l = int(np.count_nonzero(~np.isfinite(L)))
    bad_r = int(np.count_nonzero(~np.isfinite(R)))
    if bad_l or bad_r:
        return TimestampSync(
            0, float("inf"), 0.0, False,
            f"时间戳含非有限值（左 {bad_l} / 右 {bad_r} 个 NaN/Inf），无法对齐")
    # 常量时间戳没有可分辨的平移：每个候选偏移的中位差都一样（旧实现会把
    # 第一个候选 -max_offset 当成“最佳”并给出 confidence=1、usable=True）。
    if bool(np.all(L == L[0])) or bool(np.all(R == R[0])):
        return TimestampSync(0, float("inf"), 0.0, False,
                             "时间戳没有变化（常量），无法估计偏移")
    try:
        f = float(fps)
    except (TypeError, ValueError, OverflowError):
        f = 0.0
    if not math.isfinite(f) or f <= 0.0:
        return TimestampSync(0, float("inf"), 0.0, False, "帧率无效")
    period = 1.0 / max(f, 1e-9)
    try:
        max_off = max(0, int(max_offset))
    except (TypeError, ValueError, OverflowError):
        max_off = 5
    max_off = min(max_off, max(L.size, R.size))

    best_off, best_med = 0, float("inf")
    for off in range(-max_off, max_off + 1):
        if off >= 0:
            a, b = L[: L.size - off], R[off: off + (L.size - off)]
        else:
            a, b = L[-off:], R[: R.size + off]
        m = min(len(a), len(b))
        if m < 5:
            continue
        med = float(np.median(np.abs(a[:m] - b[:m])))
        if med < best_med:
            best_off, best_med = off, med
    if not math.isfinite(best_med):
        return TimestampSync(0, float("inf"), 0.0, False,
                             "时间戳没有可用的重叠段，无法估计偏移")
    half = period / 2.0
    conf = max(0.0, min(1.0, 1.0 - best_med / max(half, 1e-9)))
    usable = best_med < half and conf >= 0.35
    note = (f"主机时间戳近似对齐：中位差 {best_med*1000:.1f} ms"
            f"（半帧 {half*1000:.1f} ms）；非硬件触发")
    return TimestampSync(best_off, best_med * 1000.0, conf, usable, note)


def brightness_jumps(series, min_jump: float = 1.0) -> dict:
    """逐帧亮度突变的诊断：最大跳变、阈值、明显事件数 / 位置。

    为什么单独拿出来：`find_offset` 只能用"相关系数"回答"偏多少"，
    但**没有闪光时它也会给出一个候选偏移**（普通场景变化也能相关）。
    录制端需要先回答"到底有没有拍到闪光"，再谈偏移。
    """
    arr = np.asarray(series, np.float64).ravel()
    try:
        floor = float(min_jump)
    except (TypeError, ValueError, OverflowError):
        floor = 1.0
    if not math.isfinite(floor) or floor < 0.0:
        floor = 0.0
    if arr.size < 2:
        return {"max_jump": 0.0, "median_abs_diff": 0.0, "threshold": floor,
                "peak_count": 0, "peak_indices": np.zeros(0, dtype=int)}
    d = np.diff(arr)
    finite = np.isfinite(d)
    if not bool(np.any(finite)):
        return {"max_jump": 0.0, "median_abs_diff": 0.0, "threshold": floor,
                "peak_count": 0, "peak_indices": np.zeros(0, dtype=int)}
    abs_d = np.abs(d[finite])
    med = float(np.median(abs_d))
    threshold = max(4.0 * med, floor)
    idx = np.flatnonzero(finite & (np.abs(d) > threshold))
    return {
        "max_jump": float(np.max(abs_d)),
        "median_abs_diff": med,
        "threshold": threshold,
        "peak_count": int(idx.size),
        "peak_indices": idx,
    }


def find_offset(
    series_left: np.ndarray,
    series_right: np.ndarray,
    cfg: SyncConfig | None = None,
) -> SyncResult:
    """用亮度突变（闪光/拍手）估计两路视频的帧偏移。

    做法：对两条亮度序列求差分（突变被放大、缓慢变化被压掉），
    再在候选偏移上做归一化互相关，取相关系数最大的那个偏移。
    比"只找最大尖峰"稳，因为多个闪光事件会一起投票。
    """
    cfg = cfg or SyncConfig()
    l = np.asarray(series_left, np.float64).ravel()
    r = np.asarray(series_right, np.float64).ravel()
    if l.size < 3 or r.size < 3:
        return SyncResult(0, 0.0, 0, "序列太短")
    # 非有限值必须**明确拒绝**（2026-12-14）：NaN 会让每个候选偏移的相关系数都是
    # NaN → `c > best_c` 永远不成立 → 返回 offset=0、置信度 0，却打一句
    # "相关性偏低，可能没拍到闪光" —— 那句话把"输入坏了"说成了"场景没闪光"，
    # 是会把排障带向反方向的假诊断。
    bad_l = int(np.count_nonzero(~np.isfinite(l)))
    bad_r = int(np.count_nonzero(~np.isfinite(r)))
    if bad_l or bad_r:
        return SyncResult(
            0, 0.0, 0,
            f"亮度序列含非有限值（左 {bad_l} / 右 {bad_r} 个 NaN/Inf）："
            "差分没有意义，未估计偏移；请先查读帧失败或除零。")

    dl, dr = np.diff(l), np.diff(r)
    n = min(len(dl), len(dr))

    # 初始置信度取 0：常量/零方差信号的相关性全是 0，不能让第一个候选
    # （-max_offset）因为 0 > -1 被选中并当成"最佳偏移"。
    best_off, best_c, best_m = 0, 0.0, 0
    try:
        max_off = max(0, int(cfg.max_offset))
    except (TypeError, ValueError, OverflowError):
        max_off = 0
    # 偏移超过序列长度后没有任何重叠帧，搜索再大也不会有候选；夹住避免死循环。
    max_off = min(max_off, n)
    for off in range(-max_off, max_off + 1):
        c, m = _corr_at(dl[:n], dr[:n], off)
        if m < cfg.min_overlap:
            continue
        if c > best_c:
            best_off, best_c, best_m = off, c, m

    # 数一数有几个明显的闪光事件：差分绝对值超过 4 倍中位绝对偏差的峰。
    # 左右都数、取较大者：闪光可能只在一路里明显（另一路曝光/增益不同）。
    stat_l, stat_r = brightness_jumps(l), brightness_jumps(r)
    max_jump = max(stat_l["max_jump"], stat_r["max_jump"])
    peaks = max(stat_l["peak_count"], stat_r["peak_count"])
    note = ""
    if max_jump < cfg.flash_min_jump:
        # 弱光/自动曝光/普通场景变化也能让相关系数很高；没有足够大的亮度跳变
        # 就不认成闪光，否则会把 offset=0 的假同步写进 session。
        peaks = 0
        note = (f"最大亮度跳变 {max_jump:.2f} < {cfg.flash_min_jump:.1f}，"
                "不像闪光；请重录并在“开始”后闪一次")
    elif best_c < 0.35:
        note = ("相关性偏低，可能没拍到闪光，或两路拍的不是同一段。"
                "建议重新录一段：先静止，中间打一次闪光/拍一次手。")
    return SyncResult(best_off, max(best_c, 0.0), peaks, note)


def apply_offset(offset: int) -> str:
    """把偏移换算成"取帧"的说法，避免正负号搞反。"""
    if offset == 0:
        return "两路逐帧对齐"
    if offset > 0:
        return f"左路第 i 帧 对应 右路第 i+{offset} 帧（左路比右路早 {offset} 帧）"
    return f"左路第 i 帧 对应 右路第 i{offset} 帧（左路比右路晚 {-offset} 帧）"
