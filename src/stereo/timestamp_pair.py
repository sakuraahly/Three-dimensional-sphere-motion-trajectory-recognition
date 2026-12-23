"""时间戳配对（金丝雀路径的底层计划器）。

为什么需要它
------------
原来 `PairSource` 假设左右帧号只差一个常数 `sync_offset`。普通 USB 相机
自由运行，采集线程偶尔会卡 0.3–0.9 s，卡顿期间少写一帧；从丢帧位置开始，
常数偏移就再也对不齐，三维结果会系统性错位。

本模块只做**纯计算**：吃两路 `perf_counter_s`，吐一张一一对应、单调递增的
`(left_index, right_index)` 计划。它不碰 OpenCV、不碰相机，因此可以单独测。

金丝雀策略
----------
默认仍走原来的索引配对；只有显式启用 `pairing="timestamp"`，或在
`pairing="canary"` 下计划通过覆盖率 / 残差门禁时才启用本模块。
计划不通过时由 `PairSource` 回退到原方案，不改变旧行为。
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TimestampPairPlan:
    """一张只读的配对计划。"""

    pairs: tuple[tuple[int, int], ...]
    skipped_left: int
    skipped_right: int
    median_residual_ms: float
    max_residual_ms: float
    tolerance_ms: float

    @property
    def coverage(self) -> float:
        total = len(self.pairs) + self.skipped_left
        return len(self.pairs) / total if total else 0.0

    def summary(self) -> str:
        return (f"{len(self.pairs)} 对，覆盖 {self.coverage * 100:.1f}%，"
                f"残差中位 {self.median_residual_ms:.1f} ms / "
                f"最大 {self.max_residual_ms:.1f} ms，"
                f"跳过左 {self.skipped_left} / 右 {self.skipped_right}")


def read_time_sidecar(path: str | Path) -> np.ndarray:
    """读 `*_times.csv`，返回按帧号排序的 perf_counter 秒数组。

    兼容 BOM、空行、列顺序变化；只依赖 `frame` / `perf_counter_s` 两列。
    时间戳必须严格递增，否则直接报错 —— 静默排序会把“配对”变成猜。
    """
    p = Path(path)
    rows: list[tuple[int, float]] = []
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{p} 没有表头")
        need = {"frame", "perf_counter_s"}
        if not need.issubset(reader.fieldnames):
            raise ValueError(f"{p} 缺列 {sorted(need - set(reader.fieldnames))}")
        for row in reader:
            raw_i = (row.get("frame") or "").strip()
            raw_t = (row.get("perf_counter_s") or "").strip()
            if not raw_i or not raw_t:
                continue
            rows.append((int(raw_i), float(raw_t)))
    if not rows:
        raise ValueError(f"{p} 没有时间戳")
    rows.sort(key=lambda x: x[0])
    times = np.asarray([t for _i, t in rows], dtype=np.float64)
    # NaN/inf 必须拦住：NaN 与任何数比较都是 False，于是下面的"严格递增"
    # 检查会**静默通过**，plan_timestamp_pairs 再把它当成普通时间戳去搜索 ——
    # 结果是一半帧被无声跳过、覆盖率偏低却查不出原因。手改/截断的 CSV 很常见。
    if not np.all(np.isfinite(times)):
        raise ValueError(f"{p} 的 perf_counter_s 含 NaN/inf")
    if len(times) > 1 and np.any(np.diff(times) <= 0):
        raise ValueError(f"{p} 的 perf_counter_s 不是严格递增")
    return times


def write_time_sidecar(
    path: str | Path,
    rows: "list[tuple[int, float, float]] | tuple",
) -> Path:
    """写逐帧时间戳 sidecar（``<stem>_times.csv`` 的唯一写入实现）。

    ``rows`` 的每一项是 ``(frame, perf_counter_s, unix_time_s)``，与
    :func:`read_time_sidecar` 期望的列一致。录制链（``record_stereo``）与实时
    双目（``run_realtime_stereo``）都调这里，避免两处各写一份格式串。
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "perf_counter_s", "unix_time_s"])
        for idx, perf, unix in rows:
            w.writerow([int(idx), f"{float(perf):.6f}", f"{float(unix):.6f}"])
    return p


def sidecar_for_video(video: str | Path) -> Path | None:
    """给 `left.mkv` 找 `left_times.csv`；不存在返回 None。"""
    p = Path(video)
    candidates = [
        p.with_name(f"{p.stem}_times.csv"),
        p.with_suffix(".times.csv"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def interpolate_async_detection(
    t_target: float,
    right_times: np.ndarray,
    right_dets: dict[int, Any],
    *,
    max_span_s: float = 0.065,
    max_step_px: float = 150.0,
    nearest_tol_s: float = 0.012,
) -> tuple[Any | None, int, str]:
    """把异步右路检测按时间线性插值对齐到左路时刻 ``t_target``。

    纯计算：不碰 OpenCV / 磁盘 / 相机。右路时间戳按帧号严格递增
    （`read_time_sidecar` 的契约），``right_dets`` 只保存该帧的有效检测。

    线性插值只在 ``t_target`` 被两个真实右路时间戳夹住、两帧都有有效检测、
    帧间距 ``<= max_span_s`` 且两帧圆心步长 ``<= max_step_px`` 时进行
    （**零外推**）。此时构造与 ``d0`` 同类型的新检测，圆心/半径按
    ``alpha = (t_target - t[j0]) / (t[j1] - t[j0])`` 线性插值，
    ``score`` 保守取两帧较小值，并在 ``extra`` 标记 ``temporal_aligned``。

    不满足插值条件时退到最近邻兜底：只在相邻两帧 ``(j-1, j)`` 中找距离
    ``t_target`` 最近、且时间差 ``<= nearest_tol_s`` 的有效检测，原样返回
    （不复制/不改写其 ``extra``）。仍不满足则返回 ``(None, 最近帧下标或 0,
    "none")`` —— 端点之外或间距/步长过大时绝不做外推。

    返回 ``(det_aligned, nearest_right_idx, mode)``，``mode`` 为
    ``"interp"`` / ``"nearest"`` / ``"none"``。
    """
    times = np.asarray(right_times, dtype=np.float64).reshape(-1)
    n = int(times.size)
    dets = right_dets or {}
    try:
        target = float(t_target)
    except (TypeError, ValueError, OverflowError):
        return None, 0, "none"
    if not math.isfinite(target) or n == 0:
        return None, 0, "none"

    j = int(np.searchsorted(times, target))
    if 0 < j < n:
        j0, j1 = j - 1, j
        dt_span = float(times[j1] - times[j0])
        if 0.0 < dt_span <= float(max_span_s):
            d0 = dets.get(j0)
            d1 = dets.get(j1)
            if d0 is not None and d1 is not None:
                try:
                    dx = float(d1.x) - float(d0.x)
                    dy = float(d1.y) - float(d0.y)
                    step = math.hypot(dx, dy)
                except (TypeError, ValueError, AttributeError, OverflowError):
                    step = float("inf")
                if math.isfinite(step) and step <= float(max_step_px):
                    alpha = float((target - float(times[j0])) / dt_span)
                    x = (1.0 - alpha) * float(d0.x) + alpha * float(d1.x)
                    y = (1.0 - alpha) * float(d0.y) + alpha * float(d1.y)
                    radius = ((1.0 - alpha) * float(d0.radius)
                              + alpha * float(d1.radius))
                    score = min(float(d0.score), float(d1.score))
                    parts = dict(getattr(d0, "parts", {}) or {})
                    extra = dict(getattr(d0, "extra", {}) or {})
                    extra.update({
                        "temporal_aligned": True,
                        "dt_span_ms": round(dt_span * 1000.0, 2),
                        "alpha": round(alpha, 4),
                    })
                    det = type(d0)(
                        x=float(x), y=float(y), radius=float(radius),
                        score=float(score),
                        method=getattr(d0, "method", "unknown"),
                        parts=parts,
                        contour=getattr(d0, "contour", None),
                        mask=getattr(d0, "mask", None),
                        extra=extra,
                    )
                    nearest_idx = j0 if alpha < 0.5 else j1
                    return det, int(nearest_idx), "interp"

    def _in_range(cand: int) -> bool:
        return 0 <= cand < n

    candidates = [c for c in (j - 1, j) if _in_range(c)]
    best_j = -1
    best_dt = float("inf")
    for cand in candidates:
        cand_det = dets.get(cand)
        if cand_det is None:
            continue
        dt = abs(float(times[cand]) - target)
        if math.isfinite(dt) and dt < best_dt:
            best_j, best_dt = cand, dt

    if best_j >= 0 and best_dt <= float(nearest_tol_s):
        return dets[best_j], int(best_j), "nearest"

    # 没有任何可用的近邻：给展示/调用方一个安全的帧下标（仍只从相邻里取，
    # 绝不外推）；数组为空已在上面返回 0。
    if best_j >= 0:
        near_idx = best_j
    elif candidates:
        near_idx = min(
            candidates,
            key=lambda c: abs(float(times[c]) - target))
    else:
        near_idx = min(max(j, 0), n - 1)
    return None, int(near_idx), "none"


def _spike_point_frame(point: Any, fallback: float) -> float:
    """取点上的帧号：优先 `.frame`，其次 `.idx`，都没有就回落到位置。"""
    for attr in ("frame", "idx"):
        if hasattr(point, attr):
            raw = getattr(point, attr)
            if raw is None:
                continue
            try:
                val = float(raw)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(val):
                return val
    return float(fallback)


def _spike_point_xyz(point: Any) -> tuple[float, float, float] | None:
    """取有限三维坐标（`.xyz` 或本身可索引的三元组）。"""
    try:
        xyz = getattr(point, "xyz", None)
        if xyz is None:
            xyz = point
        if len(xyz) < 3:
            return None
        vals = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    return vals if all(math.isfinite(v) for v in vals) else None


def filter_isolated_3d_spikes(
    trajectory: list[Any],
    *,
    jump_m: float = 0.12,
    span_m: float = 0.06,
    max_frame_gap: int = 3,
) -> set[int]:
    """找出三维轨迹里的孤立单帧瞬移尖峰（返回其识别标识集合）。

    `trajectory` 按时间顺序，每个点带 `.frame`（或 `.idx`）与 `.xyz` 三元组。
    只检查内部点 ``k``（``1 <= k < len(trajectory) - 1``）：记前点 ``a``、
    当前点 ``b``、后点 ``c``。若相邻帧号间隔都在 ``(0, max_frame_gap]`` 内，
    且 ``|b-a| > jump_m`` 与 ``|c-b| > jump_m`` 同时成立，而 ``|c-a| < span_m``
    —— 即轨迹在 b 处猛地跳出去又立刻跳回原处 —— 判 b 为孤立单帧瞬移尖峰，
    把它的识别标识（点带整数 `.idx` 时用 `.idx`，否则用轨迹下标 k）加入返回
    集合。真反弹/拐弯时前后点本身相距很远，``|c-a|`` 不会同时很小，因此不会被
    误杀。只做一轮独立判定：不满足"两侧同时恢复"的点一律放行。

    纯函数：只读输入，不改动任何点。
    """
    removed: set[int] = set()
    n = len(trajectory) if trajectory is not None else 0
    if n < 3:
        return removed
    gap_max = float(max_frame_gap)
    jump = float(jump_m)
    span = float(span_m)
    for k in range(1, n - 1):
        a, b, c = trajectory[k - 1], trajectory[k], trajectory[k + 1]
        fa = _spike_point_frame(a, float(k - 1))
        fb = _spike_point_frame(b, float(k))
        fc = _spike_point_frame(c, float(k + 1))
        if not (0.0 < fb - fa <= gap_max and 0.0 < fc - fb <= gap_max):
            continue
        pa, pb, pc = _spike_point_xyz(a), _spike_point_xyz(b), _spike_point_xyz(c)
        if pa is None or pb is None or pc is None:
            continue
        d_ba = math.dist(pb, pa)
        d_cb = math.dist(pc, pb)
        d_ca = math.dist(pc, pa)
        if not (math.isfinite(d_ba) and math.isfinite(d_cb)
                and math.isfinite(d_ca)):
            continue
        if d_ba > jump and d_cb > jump and d_ca < span:
            ident = k
            if hasattr(b, "idx"):
                raw_idx = getattr(b, "idx")
                if not isinstance(raw_idx, bool):
                    try:
                        ident = int(raw_idx)
                    except (TypeError, ValueError, OverflowError):
                        ident = k
            removed.add(int(ident))
    return removed


def plan_timestamp_pairs(
    left_times: np.ndarray,
    right_times: np.ndarray,
    tolerance_s: float = 0.020,
) -> TimestampPairPlan:
    """为每个左帧找最近的右帧；单调、一一对应、超差就跳过。

    不能“每个左帧独立找最近右帧”：右路卡顿时，连续多个左帧会同时指向
    同一个右帧，产生重复配对。这里强制 `right_idx > last_right`，宁可跳过，
    也不让同一右帧被用两次。
    """
    lt = np.asarray(left_times, dtype=np.float64).reshape(-1)
    rt = np.asarray(right_times, dtype=np.float64).reshape(-1)
    if lt.size == 0 or rt.size == 0:
        return TimestampPairPlan((), len(lt), len(rt), 0.0, 0.0,
                                 float(tolerance_s) * 1000.0)
    if np.any(np.diff(lt) <= 0) or np.any(np.diff(rt) <= 0):
        raise ValueError("左右时间戳必须严格递增")

    tol = float(tolerance_s)
    pairs: list[tuple[int, int]] = []
    residuals: list[float] = []
    last_right = -1
    skipped_left = 0
    used_right: set[int] = set()
    for li, t in enumerate(lt):
        j = int(np.searchsorted(rt, t))
        best_j = -1
        best_dt = float("inf")
        for cand in (j - 1, j):
            if 0 <= cand < rt.size and cand > last_right:
                dt = abs(float(rt[cand]) - t)
                if dt < best_dt:
                    best_j, best_dt = cand, dt
        if best_j >= 0 and best_dt <= tol:
            pairs.append((li, best_j))
            used_right.add(best_j)
            last_right = best_j
            residuals.append(best_dt * 1000.0)
        else:
            skipped_left += 1

    skipped_right = rt.size - len(used_right)
    med = float(np.median(residuals)) if residuals else 0.0
    mx = float(np.max(residuals)) if residuals else 0.0
    return TimestampPairPlan(tuple(pairs), skipped_left, skipped_right, med, mx,
                             tol * 1000.0)


def canary_safe(plan: TimestampPairPlan, min_coverage: float = 0.75) -> tuple[bool, str]:
    """金丝雀是否允许接管。

    只要有一项不满足就回退旧方案；这不是“质量警告”，是路由门禁。
    覆盖率门槛 75%：掉帧严重的会话仍能保住大部分有效帧，但不能再低到
    只剩零散数据。
    """
    if not plan.pairs:
        return False, "时间戳没有产生任何配对"
    if plan.coverage < min_coverage:
        return False, (f"覆盖率 {plan.coverage * 100:.1f}% < {min_coverage * 100:.0f}%")
    if plan.max_residual_ms > plan.tolerance_ms:
        return False, (f"最大残差 {plan.max_residual_ms:.1f} ms > "
                       f"容差 {plan.tolerance_ms:.1f} ms")
    return True, plan.summary()
