"""镜面球（金属摆锤）检测器：人工 seed + CSRT 跟踪 + 模板/运动门控。

为什么不是 Hough/颜色
--------------------
实测（1920×1080，`20261019-193809`）：

- 真球半径 **35~40 px**，不是 640 宽预览里的 8~12 px；
- 球速可达 **~80 px/帧**；
- 饱和度与背景白袋几乎一样（S≈30 vs 26），颜色阈值不可分；
- Hough 的窄半径 6~14 命中率 0%，宽半径 14~34 也只有 22.7%，
  且会锁到背景圆（右路 frame 37 起锁在 ~(645,605)）；
- **CSRT + 人工 seed** 实测 86.4%@15 px、100%@20 px、20.5 ms/帧。

所以本检测器**要求人工 seed**（`--seed x,y,r`，右路另给 `--seed-right`）。
自动初始化不可靠（Hough top-1 可偏 528 px），不假装全自动。
丢失时返回空列表，**绝不** snap 到远处的 Hough 圆。

圆心与半径**出处不同**（`B-130` / `B-132`）
--------------------------------------------
- **半径**只能来自人工 seed / CSRT 框：镜面球整圈只有 25%~35% 有梯度，且球内
  强反射的半径明显更小，边缘法**量不出**真半径；
- **圆心**不能来自高光斑：球面反射是视角相关的，高光斑在左右视图落在球面不同
  位置，于是"追高光的框中心"在左右图天然错位（实测约 6 px），**双目三角化要的是
  轮廓圆心**。

因此跟踪出框后，默认再用亚像素射线拟合把圆心钉到球轮廓上（`refine_center`），
半径仍取框；拟合不出足够梯度时原样保留框中心。产出的 `Detection.extra`
里记 `center_source`（`"contour"` / `"box"`）与 `center_shift_px`，让"这个圆心
是怎么来的"可自证，而不是靠下游猜。

边界姿态（2026-12-14 审计）
--------------------------
`detect()` 先在入口验帧（`None` / 空帧 / 非 `uint8` / 通道数不对）与 seed 合法性，
任何一条不满足都返回 `[]` 并写 `last_error`，**不抛异常** —— 旧实现会让
`cvtColor` / CSRT 的 `cv2.error` 抛穿整条流水线，而且"没有 seed"时每帧还要
白算一次 1080p 灰度图。`_bbox_at` 把跟踪框夹进画面（极小帧也能安全建轨），
CSRT `update` 的异常按"跟丢"处理而不是崩掉进程；`reset()` 会一并清掉回捕账本
（换源后旧位置没有意义）。判据在 `tests/selftest_highspeed.py` ⑮。

性能（Wave 12，2026-12-15）
--------------------------
1080p 下 `detect()` 原先 ~20–24 ms/帧，主因是默认 `TrackerCSRT` 的
分割/颜色名通道与 33 档尺度（update 独占 ~21 ms）外加每帧整帧 `BGR2GRAY`。
现在：① `TrackerCSRT_Params` 关掉 `use_segmentation` / `use_color_names`、
尺度 33→5、ADMM 4→1、HOG 通道 18→12 等（search padding=3.0 与
template_size=200 保持默认，避免快速运动跟丢），update 降到 ~5 ms；
② `requires_full_gray()` 返回 False，模板/细化/局部回捕只转换所需局部
灰度裁片（与整帧转换逐位相同），只有全图回捕才转换整帧。实测 1080p
合成镜面球场景 `detect()` 中位 ~6 ms（对默认 CSRT 基线快 3–5×），
跟踪精度持平。判据在 `tests/selftest_highspeed.py` ㉑。
"""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from ..config import DetectorConfig
from ..geometry import refine_circle_subpixel_checked
from ..types import Detection
from .base import BaseDetector


class SpecularBallDetector(BaseDetector):
    name = "specular"

    def __init__(self, cfg: DetectorConfig) -> None:
        super().__init__(cfg)
        self._seed: tuple[float, float, float] | None = None
        self._seed_frame = 0
        self._frame_idx = -1
        self._tracker = None
        self._bbox: tuple[int, int, int, int] | None = None
        self._template: np.ndarray | None = None
        self._prev_patch: np.ndarray | None = None
        self._prev_center: tuple[float, float] | None = None
        self._started = False
        self._frames_since_seed = 0
        self._static_frames = 0
        self._recent = deque(maxlen=25)
        self.last_error = ""
        self.last_warning = ""
        # 初始框半径：输出半径按"当前框 / 初始框"的倍率锚到种子半径上
        # （见 config.SpecularConfig.seed_scale_lo/hi 的注释）。
        self._box0_r: float | None = None
        self._snapshot: dict = {}
        # ---- 回捕状态（见 config.SpecularConfig 的 reacquire_*）----
        self._last_good: tuple[float, float, float] | None = None   # 最后一次正常跟踪的 (x,y,r)
        self._last_patch: np.ndarray | None = None                  # 当时的模板（回捕用）
        self._lost = 0                                              # 连续丢了多少帧
        self._relock: dict | None = None                            # 回捕后的校验窗口
        self._reacquire_cooldown = 0                                # 撤销后的冷却
        self._req_hits: list[tuple[float, float]] = []              # 回捕候选的连续命中
        self._vel = (0.0, 0.0)                                      # 速度（px/帧），用于外推
        self._seed_error = ""                                       # seed 被拒的原因（非法输入）

    # ------------------------------------------------------------------
    def requires_full_gray(self, need_mask: bool = False) -> bool:
        """不需要整帧灰度：只在球附近局部转灰度（与 Hough/Metal 同口径）。

        ``detect()`` 在 ``ctx.gray`` 缺失或形状不符时，只对当前框 ∪ 亚像素
        细化窗口这一小块做 ``BGR2GRAY``。``BGR2GRAY`` 是逐像素运算，裁片转换
        与整帧转换后切片逐位相同；回捕只有走到"全图搜索"那一步才需要整帧
        灰度。``need_mask`` 不影响本检测器（它不产出可视化掩膜）。
        """
        return False

    def seed(self, x: float, y: float, radius: float, frame_index: int = 0) -> None:
        """人工给一个初始球心/半径；第 frame_index 帧才初始化 CSRT。

        非法输入（``NaN`` / ``Inf`` / ``r <= 0``）**不抛异常**：清空种子并写
        ``last_error``，让调用方在状态条上看到原因，而不是让 ``int(round(nan))``
        在 ``_bbox_at`` 里炸掉整个进程（2026-12-14 审计）。
        """
        try:
            ok = (np.isfinite(x) and np.isfinite(y) and np.isfinite(radius)
                  and float(radius) > 0.0)
        except (TypeError, ValueError):
            ok = False
        if not ok:
            self._seed = None
            self._seed_error = (f"seed 非法（x={x!r}, y={y!r}, r={radius!r}）："
                                "要求有限坐标与 r>0，已忽略；请重新点选球心")
            self.last_error = self._seed_error
            return
        self._seed_error = ""
        self._seed = (float(x), float(y), float(radius))
        self._seed_frame = max(0, int(frame_index))
        self._frame_idx = -1
        self._last_good = None
        self._last_patch = None
        self._lost = 0
        self._req_hits = []
        self._vel = (0.0, 0.0)
        self._tracker = None
        self._bbox = None
        self._template = None
        self._prev_patch = None
        self._prev_center = None
        self._started = False
        self._frames_since_seed = 0
        self._static_frames = 0
        self._recent.clear()
        self.last_error = ""
        self.last_warning = ""
        self._box0_r = None

    def reset(self) -> None:
        """重置跟踪器，但**保留**人工 seed（换源后仍可重新初始化）。

        回捕账本（``_last_good`` / ``_last_patch`` / 速度 / 冷却）也一起清掉：
        换源之后"上一段视频的位置"没有意义，留着只会让第一次回捕往旧位置找
        （2026-12-14 审计）。
        """
        self._tracker = None
        self._bbox = None
        self._template = None
        self._prev_patch = None
        self._prev_center = None
        self._started = False
        self._frames_since_seed = 0
        self._static_frames = 0
        self._recent.clear()
        self._frame_idx = -1
        self._last_good = None
        self._last_patch = None
        self._lost = 0
        self._relock = None
        self._reacquire_cooldown = 0
        self._req_hits = []
        self._vel = (0.0, 0.0)

    # ------------------------------------------------------------------
    @staticmethod
    def _bbox_at(x: float, y: float, side: int, shape) -> tuple[int, int, int, int]:
        """``(x, y, side)`` → 完全落在画面内的正方形框（side 会被夹到画面尺寸）。

        旧实现只把**左上角**夹进画面，``side`` 大于画面时框会比画面还大：
        ``TrackerCSRT.init`` 会抛 ``cv2.error``（被 ``_lock_at`` 兜住，但每个
        种子帧都要白走一次异常）。小画幅（预览缩略图、裁片）现在能正常建轨。
        """
        h, w = int(shape[0]), int(shape[1])
        max_side = max(1, min(w, h))
        side = max(8, int(side))
        side = min(side, max_side)
        if not (np.isfinite(x) and np.isfinite(y)):
            x, y = w / 2.0, h / 2.0
        x0 = int(round(float(x) - side / 2))
        y0 = int(round(float(y) - side / 2))
        x0 = max(0, min(w - side, x0))
        y0 = max(0, min(h - side, y0))
        return x0, y0, side, side

    @staticmethod
    def _patch(gray: np.ndarray, bbox, size: int = 64) -> np.ndarray | None:
        x, y, w, h = bbox
        if w <= 2 or h <= 2:
            return None
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(gray.shape[1], x + w), min(gray.shape[0], y + h)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        p = gray[y0:y1, x0:x1]
        return cv2.resize(p, (size, size), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _ncc(a: np.ndarray, b: np.ndarray) -> float:
        if a is None or b is None or a.shape != b.shape:
            return 0.0
        aa = a.astype(np.float32).ravel()
        bb = b.astype(np.float32).ravel()
        aa -= aa.mean()
        bb -= bb.mean()
        na, nb = float(np.linalg.norm(aa)), float(np.linalg.norm(bb))
        if na < 1e-6 or nb < 1e-6:
            return 0.0
        return float(np.dot(aa, bb) / (na * nb))

    # CSRT 参数折中（Wave 12 实测 1080p）：关掉分割通道与颜色名通道、尺度数
    # 33→5、ADMM 迭代 4→1，update 20~23 ms → 5~7 ms（3~5×）；合成慢/快/
    # 抛物线场景跟踪误差与默认参数持平或更好。padding=3.0 与 template_size=200
    # 保持默认——实测缩小它们会在 ~55 px/帧 的快速运动下跟丢。
    _CSRT_TUNED_PARAMS = (
        ("use_segmentation", False),
        ("use_color_names", False),
        ("number_of_scales", 5),
        ("admm_iterations", 1),
        ("use_channel_weights", False),
        ("histogram_bins", 8),
        ("num_hog_channels_used", 12),
    )

    @classmethod
    def _csrt_params(cls):
        """构造调优后的 ``TrackerCSRT_Params``；老 OpenCV 没有该类型时返回 None。"""
        params_cls = getattr(cv2, "TrackerCSRT_Params", None)
        if params_cls is None:
            return None
        try:
            params = params_cls()
            for key, value in cls._CSRT_TUNED_PARAMS:
                setattr(params, key, value)
            return params
        except Exception:                                   # noqa: BLE001
            return None

    def _make_tracker(self):
        factories = []
        top = getattr(cv2, "TrackerCSRT_create", None)
        if top is not None:
            factories.append(top)
        legacy = getattr(cv2, "legacy", None)
        legacy_create = getattr(legacy, "TrackerCSRT_create", None)
        if legacy_create is not None:
            factories.append(legacy_create)
        if not factories:
            return None
        params = self._csrt_params()
        attempts = ((params,), ()) if params is not None else ((),)
        for factory in factories:
            for args in attempts:
                try:
                    tracker = factory(*args)
                    if tracker is not None:
                        return tracker
                except Exception:                           # noqa: BLE001
                    continue
        return None

    def _refine_search(self, radius: float) -> float:
        """细化搜索半径（配置非有限/非正时退回按半径推导的默认值）。"""
        c = self.cfg.specular
        search = float(c.refine_center_search_px) or float(np.clip(
            0.25 * radius, c.refine_center_min_search_px, c.refine_center_max_search_px))
        if not np.isfinite(search) or search <= 0.0:
            lo = float(c.refine_center_min_search_px)
            hi = float(c.refine_center_max_search_px)
            if not (np.isfinite(lo) and np.isfinite(hi)):
                return 0.0
            search = float(np.clip(0.25 * radius, min(lo, hi), max(lo, hi)))
            if not np.isfinite(search) or search <= 0.0:
                return 0.0
        return search

    def _refine_rect(self, cx: float, cy: float, radius: float):
        """亚像素细化所需的最小局部灰度矩形（全帧坐标，闭开区间）；关闭时 None。"""
        if not self.cfg.specular.refine_center:
            return None
        search = self._refine_search(radius)
        if search <= 0.0:
            return None
        margin = float(radius) + float(search) + 4.0
        if not all(np.isfinite(v) for v in (cx, cy, margin)):
            return None
        return (int(math.floor(cx - margin)), int(math.floor(cy - margin)),
                int(math.ceil(cx + margin)) + 1, int(math.ceil(cy + margin)) + 1)

    @staticmethod
    def _union_rect(a, b):
        if a is None:
            return b
        if b is None:
            return a
        return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))

    def _local_gray(self, frame: np.ndarray, ctx, rect):
        """只把 ``rect``（全帧坐标）这一块转成灰度，返回 ``(gray, ox, oy)``。

        ``ctx.gray`` 可用时直接切片；否则 BGR 帧只对裁片做 ``BGR2GRAY``。
        ``BGR2GRAY`` 逐像素计算，所以结果与整帧转换后切同一块逐位相同。
        """
        h, w = int(frame.shape[0]), int(frame.shape[1])
        x0 = max(0, min(w, int(rect[0])))
        y0 = max(0, min(h, int(rect[1])))
        x1 = max(x0, min(w, int(rect[2])))
        y1 = max(y0, min(h, int(rect[3])))
        ctx_gray = getattr(ctx, "gray", None) if ctx is not None else None
        if (isinstance(ctx_gray, np.ndarray) and ctx_gray.ndim == 2
                and ctx_gray.shape[:2] == (h, w)):
            return ctx_gray[y0:y1, x0:x1], x0, y0
        if frame.ndim == 2:
            return frame[y0:y1, x0:x1], x0, y0
        if frame.ndim == 3 and frame.shape[2] == 1:
            return frame[y0:y1, x0:x1, 0], x0, y0
        if x1 <= x0 or y1 <= y0:
            return np.zeros((0, 0), dtype=np.uint8), x0, y0
        return cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), x0, y0

    def _full_gray(self, frame: np.ndarray, ctx) -> np.ndarray:
        """整帧灰度（只在回捕的全图搜索分支使用）。"""
        h, w = int(frame.shape[0]), int(frame.shape[1])
        ctx_gray = getattr(ctx, "gray", None) if ctx is not None else None
        if (isinstance(ctx_gray, np.ndarray) and ctx_gray.ndim == 2
                and ctx_gray.shape[:2] == (h, w)):
            return ctx_gray
        if frame.ndim == 2:
            return frame
        if frame.ndim == 3 and frame.shape[2] == 1:
            return frame[:, :, 0]
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def _refine_center(self, gray: np.ndarray, cx: float, cy: float,
                       radius: float) -> tuple[float, float, str, float]:
        """把跟踪框中心钉到球**轮廓**上，返回 ``(cx, cy, 来源, 位移 px)``。

        为什么只取圆心、不用它拟合出的半径：镜面球的**半径**无法从边缘量
        （`B-130`：整圈只有 25%~35% 有梯度，球内强反射的半径又明显更小），
        所以半径仍以人工 seed / CSRT 框为准；而**圆心**必须来自轮廓、不能来自
        高光斑（`B-132`：高光斑随视角落在球面不同位置，左右视图中心天然错位
        约 6 px，直接拿它配对会三角化出一个"看起来正常"的错点）。

        拟合不出足够梯度、或拟合结果离原中心太远（多半吸到了背景边缘/内部反射）
        时，**原样保留框中心**（来源记 ``"box"``）—— 只改善，不劣化。
        """
        c = self.cfg.specular
        if not c.refine_center:
            return cx, cy, "box", 0.0
        search = self._refine_search(radius)
        nx, ny, _nr, ok = refine_circle_subpixel_checked(gray, cx, cy, radius,
                                                         search=search)
        if not ok:
            return cx, cy, "box", 0.0
        shift = float(np.hypot(nx - cx, ny - cy))
        if shift > 0.5 * radius:
            return cx, cy, "box", shift
        return float(nx), float(ny), "contour", shift

    def _refine_in_gray(self, gray: np.ndarray, ox: int, oy: int,
                        cx: float, cy: float, radius: float):
        """在局部灰度（原点 ``ox, oy``）上细化，返回的圆心换回全帧坐标。"""
        lx, ly, csrc, cshift = self._refine_center(
            gray, cx - ox, cy - oy, radius)
        if csrc == "contour":
            return float(lx + ox), float(ly + oy), csrc, cshift
        return cx, cy, csrc, cshift

    # -- 建轨 / 回捕 ----------------------------------------------------
    def _lock_side(self, r: float) -> int:
        c = self.cfg.specular
        side = max(24, int(round(1.8 * r)))
        if r >= 20.0:
            # 金属球那一档（r 实测 35~40，早期还量过 91）继续用 `init_box` 作下限：
            # 64 是当时调出来的，改它会动到已验证的行为。小球（r<20，塑料球常见）
            # 才按 1.8r 给 —— 固定 64 对 r=10 等于把 3 倍球径的背景框进来。
            side = max(side, int(c.init_box))
        return min(side, int(c.max_box))

    def _lock_at(self, track_frame, gray: np.ndarray, x: float, y: float, r: float,
                 *, gray_origin: tuple[int, int] = (0, 0),
                 frame_shape=None) -> bool:
        """在 (x,y,r) 处建一条新轨（seed 与回捕共用同一份逻辑）。

        ``gray`` 可以是局部灰度裁片（``gray_origin`` 为它在全帧里的左上角，
        ``frame_shape`` 为全帧 (h, w)）；此时 ``x, y`` 仍是全帧坐标，框夹取
        按全帧尺寸做，模板只从裁片里取对应子块。
        """
        # 框大小按 **1.8×r** 给（下限 24 px，r≥20 时再抬到 `init_box`，上限 `max_box`）：
        # 旧版固定 `init_box=64`，对 r=10 的塑料小球等于把 3 倍球径的背景也框进来，
        # CSRT 会跟到背景边缘上。金属球 r≈36 时 1.8r≈65、再取 64 下限 —— 与旧值一致；
        # 大球 r≈92 时仍是 max_box=140，**不改变已验证的那档行为**。
        side = self._lock_side(r)
        shape = frame_shape if frame_shape is not None else gray.shape[:2]
        bbox = self._bbox_at(x, y, side, shape)
        if bbox[2] < 8 or bbox[3] < 8:
            self.last_error = (f"建轨失败：可用画面只有 {shape[1]}x{shape[0]}，"
                               "不足以放下一个 8px 的跟踪框")
            return False
        tracker = self._make_tracker()
        if tracker is None:
            self.last_error = "OpenCV 没有 CSRT tracker（需要 opencv-contrib）"
            return False
        try:
            tracker.init(track_frame, bbox)
        except Exception as exc:                            # noqa: BLE001
            self.last_error = f"CSRT init 失败：{exc}"
            return False
        self._tracker = tracker
        self._bbox = bbox
        if self._box0_r is None:
            # 只在**第一次**建轨时记初始框半径。回捕重建轨时保留它，否则
            # "半径 = 种子半径 × 框缩放"的基准会被重置，半径会跳回种子值。
            self._box0_r = max(1.0, side / 2.0)
        ox, oy = int(gray_origin[0]), int(gray_origin[1])
        self._template = self._patch(
            gray, (bbox[0] - ox, bbox[1] - oy, bbox[2], bbox[3]))
        self._prev_center = (x, y)
        self._started = True
        self._frames_since_seed = 0
        self._recent.clear()
        self._recent.append((x, y))
        self.last_error = ""
        return True

    def _lock_near(self, track_frame, frame: np.ndarray, ctx,
                   x: float, y: float, r: float):
        """围绕 (x,y,r) 取刚好够用的局部灰度并建轨，返回 ``(ok, gray, ox, oy)``。"""
        side = self._lock_side(r)
        bbox = self._bbox_at(x, y, side, frame.shape[:2])
        rect = self._union_rect(
            (bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]),
            self._refine_rect(x, y, r))
        gray, ox, oy = self._local_gray(frame, ctx, rect)
        ok = self._lock_at(track_frame, gray, x, y, r,
                           gray_origin=(ox, oy), frame_shape=frame.shape[:2])
        return ok, gray, ox, oy

    def _scaled_radius(self, box_radius: float) -> float:
        """框半径 → 球半径：以种子为尺度锚，只跟随框的**相对**缩放。

        CSRT 框回答"框多大"，不是"球多大"（B-130）。直接拿 `max(w,h)/2` 当球半径，
        等于把 Z 锁成一个常数；而完全不跟随框，又丢掉"球走近/走远"的变化。
        折中：``seed_r × (当前框半径 / 初始框半径)``，倍率夹在
        ``[seed_scale_lo, seed_scale_hi]`` 内，既保留景深变化又压掉框抖动。
        """
        if self._seed is None or not self._box0_r:
            return float(box_radius)
        c = self.cfg.specular
        scale = float(box_radius) / float(self._box0_r)
        scale = min(max(scale, c.seed_scale_lo), c.seed_scale_hi)
        return float(self._seed[2] * scale)

    def _search_template(self, gray: np.ndarray, center, r: float,
                         thresh: float, side: float | None):
        """用上一次的模板找球。返回 ``(cx, cy, ncc)`` 或 ``None``。

        ``side`` 给了就在「center ± side」里找（快、误吸风险低）；
        给 ``None`` 就全图找（慢，所以降采样一半，并把阈值抬高 —— 全图找最容易
        吸到台灯、白袋子这类大亮块，那会让"回捕"变成"锁到背景"）。
        """
        tpl = self._last_patch
        if tpl is None or tpl.size == 0:
            return None
        th, tw = tpl.shape[:2]
        if side is None:
            small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            tpl_s = cv2.resize(tpl, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            if small.shape[0] < tpl_s.shape[0] or small.shape[1] < tpl_s.shape[1]:
                return None
            res = cv2.matchTemplate(small, tpl_s, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if mx < thresh:
                return None
            return ((loc[0] + tpl_s.shape[1] / 2.0) * 2.0,
                    (loc[1] + tpl_s.shape[0] / 2.0) * 2.0, float(mx))
        half = int(max(side, 2.0 * r))
        x0 = max(0, int(center[0]) - half)
        y0 = max(0, int(center[1]) - half)
        x1 = min(gray.shape[1], int(center[0]) + half)
        y1 = min(gray.shape[0], int(center[1]) + half)
        if (x1 - x0) < tw or (y1 - y0) < th:
            return None
        roi = gray[y0:y1, x0:x1]
        res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx < thresh:
            return None
        return (x0 + loc[0] + tw / 2.0, y0 + loc[1] + th / 2.0, float(mx))

    def _reacquire(self, frame: np.ndarray, ctx, track_frame) -> list[Detection]:
        """跟丢之后找回球。返回 [] 表示这一帧还没找回来（不是"永远找不回"）。

        三道闸，缺一不可：
          ① 先等 ``reacquire_after`` 帧：CSRT 偶发抖一下会自己恢复，急着找反而抢；
          ② 局部优先、全图其次：局部窗口以"上次位置 + 速度外推"为中心，
             全图搜索要更久（``reacquire_global_after``）且阈值更高；
          ③ 连续 ``reacquire_confirm`` 帧命中同一处才重建轨 —— 一闪而过的假目标不算。

        局部搜索只转换预测位置附近的局部灰度；只有走到全图回捕那一档才转整帧。
        """
        c = self.cfg.specular
        if not c.reacquire or self._last_good is None:
            return []
        self._lost += 1
        if self._reacquire_cooldown > 0:
            self._reacquire_cooldown -= 1
            self.last_error = f"回捕冷却中（还剩 {self._reacquire_cooldown} 帧）"
            return []
        if self._lost < c.reacquire_after:
            self.last_error = f"跟踪丢失（第 {self._lost} 帧），{c.reacquire_after} 帧后再找"
            return []

        cx0, cy0, r0 = self._last_good
        vx, vy = self._vel
        k = min(self._lost, 3)                # 最多外推 3 帧的量，飞太远就别猜了
        pred = (cx0 + vx * k, cy0 + vy * k)

        side_local = max(3.0 * r0, 160.0)
        half = int(max(side_local, 2.0 * r0))
        px, py = int(pred[0]), int(pred[1])
        local_gray, ox, oy = self._local_gray(
            frame, ctx, (px - half, py - half, px + half, py + half))
        cand = self._search_template(
            local_gray, (pred[0] - ox, pred[1] - oy), r0,
            c.reacquire_ncc_local, side=side_local)
        if cand is not None:
            cand = (cand[0] + ox, cand[1] + oy, cand[2])
        if cand is None and self._lost >= c.reacquire_global_after:
            full_gray = self._full_gray(frame, ctx)
            cand = self._search_template(
                full_gray, None, r0, c.reacquire_ncc_global, side=None)
        if cand is None:
            self.last_error = f"回捕中：未找到（已丢 {self._lost} 帧）"
            return []

        mx, my, ncc = cand
        if self._req_hits:
            px, py = self._req_hits[-1]
            if float(np.hypot(mx - px, my - py)) > max(0.8 * r0, 40.0):
                self._req_hits.clear()        # 跳得太远：重新计数
        self._req_hits.append((mx, my))
        if len(self._req_hits) < c.reacquire_confirm:
            self.last_error = (f"回捕候选 ncc={ncc:.2f}，确认中 "
                               f"{len(self._req_hits)}/{c.reacquire_confirm}")
            return []

        locked, gray, lox, loy = self._lock_near(
            track_frame, frame, ctx, mx, my, r0)
        if not locked:
            return []
        self._lost = 0
        self._req_hits.clear()
        self._last_good = (mx, my, r0)
        self._relock = {"start": (mx, my), "n": 0, "from": "reacquire"}
        rx, ry, csrc, cshift = self._refine_in_gray(
            gray, lox, loy, mx, my, r0)
        self._snapshot = {"center": (round(mx, 1), round(my, 1)), "radius": round(r0, 1),
                          "ncc": round(ncc, 3), "state": "reacquire",
                          "center_source": csrc}
        return [Detection(x=rx, y=ry, radius=r0,
                          score=float(max(0.0, min(1.0, ncc))), method=self.name,
                          parts={"ncc": float(ncc), "center_shift_px": cshift},
                          extra={"state": "reacquire", "bbox": self._bbox,
                                 "center_source": csrc})]

    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray, ctx=None) -> list[Detection]:
        c = self.cfg.specular
        # ---- 入口护栏（2026-12-14 审计）----
        # 空帧 / 非 8U / 通道数不对时，旧实现会在 cvtColor 或 CSRT 里抛
        # cv2.error，直接打断整条 pipeline。这类输入没有"找到球"的语义，
        # 只能明确说"这帧不能用"，返回 [] 让调用方按丢失处理。
        if frame is None or not isinstance(frame, np.ndarray):
            self.last_error = "specular：收到的不是图像（None 或非 ndarray）"
            return []
        if frame.size == 0 or frame.ndim < 2 or min(frame.shape[:2]) < 1:
            self.last_error = f"specular：空帧（shape={getattr(frame, 'shape', None)}）"
            return []
        if frame.dtype != np.uint8:
            self.last_error = f"specular：只支持 uint8 图像（收到 {frame.dtype}）"
            return []
        if frame.ndim == 3 and frame.shape[2] not in (1, 3, 4):
            self.last_error = f"specular：不支持 {frame.shape[2]} 通道图像"
            return []
        if frame.ndim > 3:
            self.last_error = f"specular：不支持 {frame.ndim} 维图像"
            return []

        if self._seed is None:
            self.last_error = (self._seed_error
                               or "specular 需要人工 seed：--seed x,y,r（右路 --seed-right）")
            return []
        self._frame_idx += 1
        if self._frame_idx < self._seed_frame:
            return []

        # CSRT 在**彩色图**上明显更稳：实测左路灰度 1/11，BGR 10/11@15px。
        # 种子检查放在任何灰度转换之前：没 seed / 未到种子帧时连灰度都不算。
        # CSRT 仍在**整帧 BGR** 上 init/update（它绑定 init 时的固定坐标系）；
        # 灰度只在模板/回捕/亚像素细化需要的局部矩形上转换（`requires_full_gray`
        # 因此返回 False），避免每帧 1080p 整帧 BGR2GRAY。
        track_frame = frame

        if self._tracker is None:
            if not self._started:
                x, y, r = self._seed
                if not (c.min_radius <= r <= c.max_radius):
                    # seed 半径只做软提示，不硬拒绝（用户可能量的是外径）
                    self.last_error = (f"seed 半径 {r:.1f} 超出建议范围 "
                                       f"{c.min_radius:.0f}~{c.max_radius:.0f}，仍尝试")
                locked, gray, ox, oy = self._lock_near(
                    track_frame, frame, ctx, x, y, r)
                if not locked:
                    # 种子帧**一定**给出 Detection：用户点过的地方不许报"没看见"。
                    # 后续帧仍会重试 CSRT；只有种子帧走这条兜底，不会拿旧位置
                    # 一直冒充"这一帧的观测"。
                    if self._frame_idx == self._seed_frame:
                        # 构造走 `BaseDetector.anchor_detection`（2026-11-07 收敛）：
                        # `seed_anchor` 是跨检测器契约，`state`/`center_source`
                        # 是本插件额外的口径，三维那边按后者分 seed/contour/box。
                        return [self.anchor_detection(
                            x, y, r,
                            extra={"state": "seed-anchor",
                                   "center_source": "seed",
                                   "bbox": None},
                            note="CSRT 在种子处锁定失败（那里没有可跟踪的"
                                 "纹理/对比度）：本帧返回点选位置")]
                    return []
                self._last_good = (x, y, r)
                if self._bbox:
                    bx, by, bw, bh = self._bbox
                    self._last_patch = self._patch(
                        gray, (bx - ox, by - oy, bw, bh))
                else:
                    self._last_patch = None
                self._lost = 0
                self._req_hits.clear()
                rx, ry, csrc, cshift = self._refine_in_gray(
                    gray, ox, oy, x, y, r)
                return [Detection(x=rx, y=ry, radius=r, score=1.0, method=self.name,
                                  parts={"center_shift_px": cshift},
                                  extra={"state": "seed", "bbox": self._bbox,
                                         "center_source": csrc})]
            # 已经建过轨但 tracker 没了 = 跟丢过：交给回捕，而不是从此永远返回空。
            return self._reacquire(frame, ctx, track_frame)

        ok, bbox = False, None
        try:
            ok, bbox = self._tracker.update(track_frame)
        except Exception as exc:                            # noqa: BLE001
            # 分辨率/通道在流中途变化、或 OpenCV 内部断言失败时，旧实现会把
            # cv2.error 抛穿 detect()；和"跟丢"一样处理，别打断整条流水线。
            self.last_error = f"CSRT update 异常，判为跟丢：{exc}"
            self._tracker = None
            return []
        if not ok or bbox is None:
            self.last_error = "CSRT 跟丢；不 snap 到背景圆，请检查 seed 或重新录制"
            self._tracker = None
            return []
        x, y, w, h = [int(round(v)) for v in bbox]
        cx, cy = x + w / 2.0, y + h / 2.0
        box_radius = max(w, h) / 2.0
        radius = self._scaled_radius(box_radius)
        self._frames_since_seed += 1

        # 有种子时半径已经被夹在 seed 尺度的 [lo, hi] 倍内（`_scaled_radius`），
        # 不再用全局 min/max_radius 去拦 —— 那道门是为"自动检测"设的物理约束，
        # 拿它拦人工点选的小球（例如 r=10 的塑料球）会把整段判成 0 检出。
        if self._seed is None and not (c.min_radius <= radius <= c.max_radius):
            self.last_error = (f"跟踪框半径 {radius:.1f} 超出 "
                               f"{c.min_radius:.0f}~{c.max_radius:.0f}")
            return []

        jump = 1e9
        if self._prev_center is not None:
            jump = float(np.hypot(cx - self._prev_center[0], cy - self._prev_center[1]))
            if jump > c.max_jump_px:
                self.last_error = f"单帧跳 {jump:.1f}px > {c.max_jump_px:.0f}，判为跟丢"
                self._tracker = None
                return []

        # 局部灰度：框 ∪ 亚像素细化窗口（与整帧灰度的对应子块逐位相同）
        rect = self._union_rect(
            (x, y, x + w, y + h),
            self._refine_rect(cx, cy, radius))
        gray, ox, oy = self._local_gray(frame, ctx, rect)
        patch = self._patch(gray, (x - ox, y - oy, w, h))
        ncc = self._ncc(self._template, patch) if patch is not None else 0.0
        motion = 0.0
        if self._prev_patch is not None and patch is not None:
            motion = float(cv2.absdiff(patch, self._prev_patch).mean())
        if motion < c.static_motion_eps and jump < 1.0:
            self._static_frames += 1
        else:
            self._static_frames = 0
        if self._static_frames > c.max_static_frames:
            self.last_error = (f"连续 {self._static_frames} 帧中心/局部都不动，"
                               "判为丢了（不再报背景）")
            self._tracker = None
            return []
        if c.min_ncc > 0 and ncc < c.min_ncc:
            self.last_error = f"模板 NCC {ncc:.2f} < {c.min_ncc:.2f}，判为跟丢"
            self._tracker = None
            return []
        if (c.min_motion > 0
                and self._frames_since_seed > c.motion_grace_frames
                and motion < c.min_motion and jump < 1.0):
            self.last_error = (f"局部运动 {motion:.1f} < {c.min_motion:.1f} 且中心几乎不动，"
                               "判为锁到静止背景")
            self._tracker = None
            return []

        self._bbox = (x, y, w, h)
        self._prev_patch = patch
        self._prev_center = (cx, cy)
        self._recent.append((cx, cy))
        if len(self._recent) >= self._recent.maxlen:
            xs = [p[0] for p in self._recent]
            ys = [p[1] for p in self._recent]
            if max(xs) - min(xs) < 5.0 and max(ys) - min(ys) < 5.0:
                self.last_error = (f"最近 {self._recent.maxlen} 帧中心跨度 <5px，"
                                   "判为丢了（不再报静止背景）")
                self._tracker = None
                return []
        # 回捕后的校验：静止亮块（灯管/白墙）外观和球很像，靠"有没有位移"区分。
        # 只在回捕建立的那条轨上查，正常 seed 的轨不受影响（球可能就该不动）。
        if self._relock is not None:
            self._relock["n"] += 1
            if self._relock["n"] >= self.cfg.specular.reacquire_verify_frames:
                sx, sy = self._relock["start"]
                travel = float(np.hypot(cx - sx, cy - sy))
                need = self.cfg.specular.reacquire_min_travel_px
                self._relock = None
                if travel < need:
                    self.last_error = (f"回捕后 {self.cfg.specular.reacquire_verify_frames} 帧只移动 "
                                       f"{travel:.0f}px < {need:.0f}px，判为锁到静止物，撤销")
                    self._tracker = None
                    self._reacquire_cooldown = self.cfg.specular.reacquire_cooldown
                    return []
        # 记账：模板与速度都给"回捕"用 —— 没有这两样，回捕只能瞎猜。
        self._last_good = (cx, cy, radius)
        self._last_patch = patch
        self._lost = 0
        self._req_hits.clear()
        if len(self._recent) >= 2:
            vx = self._recent[-1][0] - self._recent[-2][0]
            vy = self._recent[-1][1] - self._recent[-2][1]
            self._vel = (0.35 * self._vel[0] + 0.65 * vx,
                         0.35 * self._vel[1] + 0.65 * vy)
        # ⚠️ 所有门控（跳变 / 模板 / 静止）都用**框中心**：它们是"CSRT 有没有跟丢"
        # 的判据，混进口径不同的轮廓圆心只会让门限变得无法解释。轮廓圆心只在
        # 出口处替换，供三角化用。
        rx, ry, csrc, cshift = self._refine_in_gray(
            gray, ox, oy, cx, cy, radius)
        self._snapshot = {
            "center": (round(cx, 1), round(cy, 1)), "radius": round(radius, 1),
            "box_radius": round(box_radius, 1),
            "ncc": round(ncc, 3), "motion": round(motion, 2), "jump": round(jump, 2),
            "bbox": (x, y, w, h), "frame": self._frames_since_seed,
            "center_source": csrc, "center_shift_px": round(cshift, 2),
        }
        self.last_error = ""
        return [Detection(
            x=rx, y=ry, radius=radius,
            score=float(max(0.0, min(1.0, 0.6 * max(0.0, ncc) + 0.4 * min(1.0, motion / 30.0)))),
            method=self.name,
            parts={"ncc": float(ncc), "motion": float(motion), "jump": float(jump),
                   "center_shift_px": cshift, "box_radius": box_radius},
            extra={"state": "track", "bbox": (x, y, w, h),
                   "frames_since_seed": self._frames_since_seed,
                   "center_source": csrc},
        )]

    def debug_snapshot(self) -> dict:
        return dict(self._snapshot, error=self.last_error, has_seed=self._seed is not None)
