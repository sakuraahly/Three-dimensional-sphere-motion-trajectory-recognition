"""多线索投票融合检测器。

## 与旧版的三处差别（2026-11-06）

1. **每个成员交 top-K 候选，而不是只交最好的一个。**
   旧版 `best = found[0]`，于是"画面里两个同色圆"时 color 只能交一个、
   hough 也只能交一个 —— 投票投的是"各成员碰巧都排第一的那一个"，而不是
   "多个成员都看见的那一个"（`纯色球检测方案.md` §2 记着这个失效）。
2. **先聚类再投票。** 候选按中心距离聚成簇（同一簇 = 同一个目标），每簇的
   票数 = 有多少个**不同成员**支持它。这样"color 和 hough 都看见真球、
   只有 color 看见干扰物"会得到 2:1，而不是旧版的 1:1 由分数决胜负。
3. **同分时看时间连续性。** 两簇票数、分数都接近时，取离"上一帧位置 +
   速度"更近的那一簇 —— 同色干扰物通常不会沿着球的轨迹走。

## 什么时候仍然会输

两个同色、同大小、都在动、且三个成员都只看见其中一个的物体，本方法无法
区分（没有任何信息可分）。真正的解法是采集时移走干扰物，或给 color 一个
"跟住这一颗"的种子（`seed()` 会透传给支持的成员）。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import copy
import threading

import cv2
import math
import numpy as np

from ..config import DetectorConfig
from .base import BaseDetector
from .factory import build_single_detector
from ..types import Detection


class FusionDetector(BaseDetector):
    """多后端投票融合。

    规则：
      1. 依次跑各个子检测器，各取 **top-K** 候选（`cfg.fusion_topk`）；
      2. 候选按中心距离聚类：距离 < max(agree_px, agree_ratio×半径) 算同一目标；
      3. 每簇得分 = 簇内最高分 + 0.12×(支持它的**不同成员数** − 1)；
      4. 只有**一个成员**支持、且得分低于 `cfg.min_score` 的簇判为不可信；
      5. 票数与分数都接近时，取离上一帧预测位置更近的簇。
    """

    name = "fusion"

    #: 只有画面达到这个面积（H*W）且成员 >= 2 时才并发跑成员。小图串行：
    #: 建线程池与唤醒的开销大于收益，而且与既有小图回归逐字节一致更省心。
    PARALLEL_MIN_AREA = 640 * 480

    def __init__(self, cfg: DetectorConfig) -> None:
        super().__init__(cfg)
        self.members: dict[str, BaseDetector] = {}
        for name in cfg.fusion_members:
            det = build_single_detector(name, cfg)
            if det is not None:
                self.members[name] = det
        self.last_parts: dict[str, Detection | None] = {}
        self.last_error = ""
        self._prev_center: tuple[float, float] | None = None
        # 持久线程池按实例复用（不每帧新建）；close() / __del__ 负责收尾。
        self._executor: ThreadPoolExecutor | None = None
        self._executor_workers = 0

    def reset(self) -> None:
        for det in self.members.values():
            det.reset()
        self._prev_center = None

    def close(self) -> None:
        """关闭成员并发线程池（幂等；FusionDetector 不拥有相机/文件句柄）。"""
        ex = getattr(self, "_executor", None)
        self._executor = None
        self._executor_workers = 0
        if ex is not None:
            try:
                ex.shutdown(wait=True, cancel_futures=True)
            except Exception:                                     # noqa: BLE001
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:                                         # noqa: BLE001
            pass

    def _should_run_parallel(self, frame: np.ndarray) -> bool:
        if len(self.members) < 2:
            return False
        shape = getattr(frame, "shape", None)
        if not shape or len(shape) < 2:
            return False
        try:
            area = int(shape[0]) * int(shape[1])
        except (TypeError, ValueError):
            return False
        return area >= int(self.PARALLEL_MIN_AREA)

    def _ensure_executor(self) -> ThreadPoolExecutor:
        workers = max(1, min(3, len(self.members)))
        ex = self._executor
        if ex is None or self._executor_workers != workers:
            if ex is not None:
                try:
                    ex.shutdown(wait=False)
                except Exception:                                 # noqa: BLE001
                    pass
            ex = ThreadPoolExecutor(max_workers=workers,
                                    thread_name_prefix="fusion-det")
            self._executor = ex
            self._executor_workers = workers
        return ex

    #: Members that would otherwise each run their own 1080p BGR2GRAY when
    #: no valid ``ctx.gray`` was supplied. ``color`` does not need a full-frame
    #: gray (it converts only its tiny refine crop), so a color-only fusion
    #: still skips the conversion entirely.
    _GRAY_MEMBERS = frozenset({"hough", "motion", "generic", "metal"})

    def _member_context(self, frame: np.ndarray, ctx):
        """Return a context carrying one shared full-frame ``gray`` for members.

        When ``ctx`` already has a valid gray buffer of the frame's size it is
        passed through unchanged. Otherwise, if any member would need gray, it
        is computed once here and attached to a shallow copy of ``ctx`` (or a
        standalone namespace when ``ctx`` is None). This removes the duplicate
        1080p ``BGR2GRAY`` that ``hough`` and ``motion`` each did concurrently.

        Semantics of a ``None`` context are preserved for members that use it
        to distinguish "no pipeline lighting" (notably ``color``'s local
        lighting analyzer) via ``_preserve_local_lighting``.
        """
        gray = getattr(ctx, "gray", None) if ctx is not None else None
        shape = getattr(frame, "shape", None)
        if (isinstance(gray, np.ndarray) and gray.ndim == 2
                and gray.dtype == np.uint8 and gray.size > 0
                and shape is not None and len(shape) >= 2
                and gray.shape[:2] == (shape[0], shape[1])):
            return ctx
        needs_gray = any(
            getattr(det, "name", name) in self._GRAY_MEMBERS
            for name, det in self.members.items())
        if not needs_gray:
            return ctx
        if (not isinstance(frame, np.ndarray) or frame.ndim != 3
                or frame.shape[2] != 3 or frame.dtype != np.uint8
                or frame.size == 0):
            return ctx
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        except cv2.error:
            return ctx
        if ctx is None:
            derived = SimpleNamespace(
                t=0.0, gray=gray, motion=None, camera_moving=False,
                want_mask=False, lighting=None, _preserve_local_lighting=True)
            return derived
        try:
            derived = copy.copy(ctx)
            setattr(derived, "gray", gray)
            return derived
        except Exception:                                         # noqa: BLE001
            attrs = {}
            try:
                attrs.update(vars(ctx))
            except TypeError:
                attrs.update({
                    "t": getattr(ctx, "t", 0.0),
                    "motion": getattr(ctx, "motion", None),
                    "camera_moving": bool(getattr(ctx, "camera_moving", False)),
                    "want_mask": bool(getattr(ctx, "want_mask", False)),
                    "lighting": getattr(ctx, "lighting", None),
                })
            attrs["gray"] = gray
            return SimpleNamespace(**attrs)

    def _run_members(self, frame: np.ndarray, ctx):
        """跑全部成员，返回 ``[(name, found), ...]``，顺序恒等于 ``self.members``。

        并发只改变**启动方式**，不改变收集顺序：结果按成员顺序返回，后续
        聚类/投票/``last_parts`` 与串行逐项一致（成员各持独立状态、只读共享
        ``frame``/``ctx``，没有任何共享可变状态）。
        """
        items = list(self.members.items())
        if not self._should_run_parallel(frame):
            results = []
            for name, det in items:
                try:
                    found = det.detect(frame, ctx)
                except cv2.error:
                    found = []
                results.append((name, found))
            return results
        # ``hough`` 的 1080p 中值滤波在原生核的单任务线程池上跑（~5 ms）；
        # 若别的成员正占着池子，它会被静默降级成单线程（20+ ms）。先提交 hough
        # 并等它真的进入原生调用（ctypes 释放 GIL 的那一刻），再启动其余成员：
        # 其余成员此时退回单线程各自也只花 0.5~3.5 ms，完全藏在 hough 的 7 ms 里。
        hough_item = next(((n, d) for n, d in items
                           if str(getattr(d, "name", n)) == "hough"), None)
        gate = None
        futures_by_name: dict[str, object] = {}
        try:
            ex = self._ensure_executor()
            if hough_item is not None:
                gate = threading.Event()
                try:
                    setattr(hough_item[1], "_notify_pool_enter", gate.set)
                except AttributeError:
                    gate = None
                futures_by_name[hough_item[0]] = ex.submit(
                    hough_item[1].detect, frame, ctx)
                if gate is not None:
                    gate.wait(timeout=0.05)
            for name, det in items:
                if name in futures_by_name:
                    continue
                futures_by_name[name] = ex.submit(det.detect, frame, ctx)
        except RuntimeError:
            # 线程池已进入关闭流程（解释器退出等）：回退串行，不丢帧。
            futures_by_name = None
        finally:
            if hough_item is not None:
                try:
                    setattr(hough_item[1], "_notify_pool_enter", None)
                except Exception:                                   # noqa: BLE001
                    pass
        if futures_by_name is not None:
            results = []
            for name, det in items:
                fut = futures_by_name[name]
                try:
                    found = fut.result()
                except cv2.error:
                    found = []
                results.append((name, found))
            return results
        results = []
        for name, det in items:
            try:
                found = det.detect(frame, ctx)
            except cv2.error:
                found = []
            results.append((name, found))
        return results

    def _lighting_weights(self, ctx, results) -> dict[str, float] | None:
        """光照自适应权重（Wave 14）。normal 场景返回 ``None`` → 逐字节走原逻辑。

        * ``abs(delta_luma) >= 8``（曝光突变 / 交流频闪 → 运动差分容易全屏误爆）：
          把 ``motion`` 的投票/得分权重下调到 0.75（形状/颜色成员不变）；
        * ``color_cast`` / ``overexposed`` 且颜色成员得分掉到 0.70 以下：
          把 ``hough`` / ``generic`` 相对权重上调 1.18×（颜色不可信时几何线索补位）。
        """
        if not bool(getattr(self.cfg, "adaptive_lighting", True)):
            return None
        light = getattr(ctx, "lighting", None) if ctx is not None else None
        if light is None:
            return None
        regime = str(getattr(light, "regime", "normal") or "normal")
        try:
            delta = float(getattr(light, "delta_luma", 0.0) or 0.0)
        except (TypeError, ValueError, OverflowError):
            delta = 0.0
        if not math.isfinite(delta):
            delta = 0.0
        weights: dict[str, float] = {}
        if abs(delta) >= 8.0 and "motion" in self.members:
            weights["motion"] = 0.75
        if regime in ("color_cast", "overexposed"):
            color_score = 0.0
            try:
                topk = max(1, int(self.cfg.fusion_topk))
            except (TypeError, ValueError, OverflowError):
                topk = 1
            for name, found in results:
                if name == "color":
                    for item in found[:topk]:
                        try:
                            color_score = max(color_score, float(item.score))
                        except (TypeError, ValueError):
                            pass
                    break
            if color_score < 0.70:
                for member in ("hough", "generic"):
                    if member in self.members:
                        weights[member] = weights.get(member, 1.0) * 1.18
        return weights or None

    def seed(self, x: float, y: float, radius: float, frame_index: int = 0) -> None:
        """把种子透传给**支持种子的成员**（当前是 color / specular）。

        不支持种子的成员不报错、也不假装收到了 —— 它们继续在整幅画面里找
        自己那一票，这正是融合想要的"独立第二意见"。
        """
        for det in self.members.values():
            fn = getattr(det, "seed", None)
            if callable(fn):
                fn(x, y, radius, frame_index=frame_index)

    # ------------------------------------------------------------------
    @staticmethod
    def _tol(a: Detection, b: Detection, agree_px: float, agree_ratio: float) -> float:
        return max(agree_px, agree_ratio * max(a.radius, b.radius))

    def detect(self, frame: np.ndarray, ctx=None) -> list[Detection]:
        cands: list[tuple[str, Detection]] = []
        self.last_parts = {}
        member_ctx = self._member_context(frame, ctx)
        results = self._run_members(frame, member_ctx)
        weights = self._lighting_weights(ctx, results)
        has_real_candidate = any(
            not ((getattr(item, "extra", None) or {}).get("seed_anchor"))
            for _n, found in results for item in found
        )
        for name, found in results:
            self.last_parts[name] = found[0] if found else None
            for item in found[: max(1, int(self.cfg.fusion_topk))]:
                cands.append((name, item))
        if not cands:
            notes = [f"{n}: {getattr(d, 'last_error', '')}".strip(": ")
                     for n, d in self.members.items()
                     if getattr(d, "last_error", "")]
            self.last_error = ("融合成员都没有候选"
                               + ("（" + "；".join(notes) + "）" if notes else ""))
            return []

        # ---- 聚类：高分候选先当簇心，避免低分噪声先占位 ----
        if weights is None:
            ordered = sorted(cands, key=lambda p: p[1].score, reverse=True)
        else:
            ordered = sorted(
                cands,
                key=lambda p: p[1].score * weights.get(p[0], 1.0),
                reverse=True)
        clusters: list[list[tuple[str, Detection]]] = []
        for name, det in ordered:
            placed = False
            for cl in clusters:
                ref = cl[0][1]
                if math.hypot(det.x - ref.x, det.y - ref.y) <= self._tol(
                        det, ref, self.cfg.agree_px, self.cfg.agree_ratio):
                    cl.append((name, det))
                    placed = True
                    break
            if not placed:
                clusters.append([(name, det)])

        def summarise(cl: list[tuple[str, Detection]]):
            members = sorted({n for n, _ in cl})
            # 代表候选按**成员顺序**取（`fusion_members` 的先后是精度排序：
            # color 直接给轮廓 + 亚像素，hough 只有累加器圆心）。
            # 不能按 score 取：hough 在合成圆上能报 0.99，而它的圆心比 color
            # 差 2~5 px（2026-11-06 实测：按 score 取会让融合比单跑 color 更差）。
            order = {name: i for i, name in enumerate(self.members)}
            if weights is None:
                top = min(cl, key=lambda p: (order.get(p[0], 99), -p[1].score))
                total = min(1.0, float(top[1].score) + 0.12 * (len(members) - 1))
                return total, len(members), top
            # 光照自适应路径：按成员权重加权得分；票数加成也按权重缩放。
            top_name, top_det, top_weighted = min(
                ((p[0], p[1], float(p[1].score) * weights.get(p[0], 1.0))
                 for p in cl),
                key=lambda p: (-p[2], order.get(p[0], 99)))
            bonus = 0.12 * sum(weights.get(n, 1.0)
                               for n in members if n != top_name)
            total = min(1.0, float(top_weighted) + bonus)
            return total, len(members), (top_name, top_det)

        scored = [(summarise(cl), cl) for cl in clusters]
        # 先按 (得分, 成员数) 排；两者的差值都很小时交给时间连续性
        scored.sort(key=lambda item: (item[0][0], item[0][1]), reverse=True)

        (best_total, best_members, (best_name, best)), best_cl = scored[0]
        if len(scored) > 1 and self._prev_center is not None:
            second_total, second_members, _ = scored[1][0]
            if (abs(best_total - second_total) <= 0.03
                    and best_members == second_members):
                px, py = self._prev_center
                def dist(item):
                    return math.hypot(item[0][2][1].x - px, item[0][2][1].y - py)
                (best_total, best_members, (best_name, best)), best_cl = min(
                    scored[:3], key=dist)

        if best_members == 1 and best_total < self.cfg.min_score:
            self.last_error = (f"融合只有一路（{best_name}）支持、得分 {best_total:.2f} "
                               f"< {self.cfg.min_score:.2f}，判为不可信")
            return []

        # 代表候选是锚点时，「为什么退回锚点」这句话属于**这一次输出**，
        # 不能被这里清掉：`pipeline` 靠 `last_error` 决定要不要把「这一帧
        # 返回的其实是点选位置」说出口。2026-11-07 之前这里无条件清空，
        # 于是成员（color / generic / specular）写的原因全白写，fusion
        # 这一路又变回静默。
        if (best.extra or {}).get("seed_anchor"):
            reason = str(
                getattr(self.members.get(best_name), "last_error", "") or "").strip()
            if not reason:
                reason = (f"成员 {best_name} 返回点选锚点但未说明原因"
                          "（本帧没有真实测量）")
            if not has_real_candidate:
                # 所有成员都没给出真实候选（空或锚点）：把每路失败原因都留下，
                # 不让锚点输出变成一句空泛的"没有真实测量"（B-186）。
                parts = []
                for n, found in results:
                    err = str(getattr(self.members.get(n), "last_error", "") or "").strip()
                    if not err:
                        err = "只返回点选锚点" if found else "无候选"
                    parts.append(f"{n}: {err}")
                self.last_error = (
                    f"融合成员都没有真实检测（{'；'.join(parts)}）；"
                    f"按 {best_name} 的点选锚点输出")
            else:
                self.last_error = reason
        else:
            self.last_error = ""
        self._prev_center = (best.x, best.y)
        out = Detection(
            x=best.x, y=best.y, radius=best.radius, score=best_total,
            method=f"{self.name}:{best_name}", contour=best.contour, mask=best.mask,
            parts={**best.parts, "votes": float(best_members - 1)},
            extra={**best.extra,
                   "fusion_members": sorted({n for n, _ in best_cl})},
        )
        return [out]

    def debug_snapshot(self) -> dict:
        return {"error": self.last_error,
                "members": {n: (None if d is None else d.method)
                            for n, d in self.last_parts.items()}}
