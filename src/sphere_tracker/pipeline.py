"""单帧总流程：检测 -> 跟踪 -> 三维 -> 预测 -> 画图。

一站式用法::

    from sphere_tracker import AppConfig, SpherePipeline, open_source  # open_source 在 sources 里
    pipe = SpherePipeline(AppConfig())
    src = open_source(camera=0)
    while True:
        ok, frame, t = src.read()
        if not ok:
            break
        result = pipe.process(frame, t)
        vis = pipe.render(frame, result)
        cv2.imshow("ball", vis)
"""

from __future__ import annotations

import math
import re
import time
import weakref
from collections import deque
from itertools import islice

import cv2
import numpy as np

from . import track as _track_plugins  # noqa: F401  import 只为触发 tracker 注册（R1）
from .camera_motion import GlobalMotionEstimator, MotionEstimate
from .config import AppConfig
from .detectors import build_detector
from .geometry import (
    CameraModel,
    circle_radial_gradient_stats,
    refine_circle_subpixel,
)
from .lighting import LightingAnalyzer
from .plugins import default, resolve
from .predict import TrajectoryPredictor
from .track import RadiusGate
from .types import FrameContext, FrameResult, TrailPoint
from .viz import (
    draw_3d_panel,
    draw_detection,
    draw_hud,
    draw_prediction,
    draw_trail,
    hud_lines,
    paste_mask_preview,
)

# ---------------------------------------------------------------------------
# 亚像素半径细化 + 帧层门：实时与离线**唯一**的共享实现
#
# 原状：`apps/run_video.py` 在 `pipe.process()` 之外又 `cvtColor` 一次、自己
# 写 refine + RadiusGate + apply_depth；`run_realtime.py` 只走 `pipe.process()`，
# 于是两端半径/深度/漂移口径不同，离线还每帧多转一遍灰度图。
# 现在这些纯函数住在库层，由 `SpherePipeline` 统一调用，两个 app 只接结果。
# ---------------------------------------------------------------------------

#: 无种子时判断"检测器半径有没有边缘证据"的三个门（2026-10-30）。
#: 数值从 `apps/run_video.py` 搬来，**单点**在这里；app 侧薄封装读自己的
#: 同名全局（老单测会 monkeypatch 它），但实现只有下面这一份。
RADIUS_EVIDENCE_MIN_SUPPORT = 0.5
RADIUS_EVIDENCE_MIN_DELTA = 0.05
RADIUS_EVIDENCE_NEIGHBOR = 0.15
#: 亚像素细化只在 ±3 px 内找边缘（宽搜会挑到球内部反射亮斑）。
REFINE_SEARCH_PX = 3.0


def _sample_luma(frame: np.ndarray) -> np.ndarray:
    """1/8 边长采样灰度图；与 ``cvtColor(frame[::8, ::8], BGR2GRAY)`` 逐位相同。

    宽高都是 8 的倍数时（1920x1080 / 1280x720 / 640x480 …），OpenCV 的
    ``INTER_NEAREST`` 下采样恰好取 (0,8,16,…) 网格，与步长切片逐位相等，
    但走的是连续内存 SIMD 路径（1080p 约 0.03 ms vs 步长切片 cvtColor 约
    0.10–0.20 ms，省掉 ROI 路径上一半的固定开销）。非对齐尺寸回退原切片
    口径，数值与旧行为完全一致。
    """
    h, w = int(frame.shape[0]), int(frame.shape[1])
    is_bgr = frame.ndim == 3 and frame.shape[2] == 3
    if h >= 8 and w >= 8 and h % 8 == 0 and w % 8 == 0:
        small = cv2.resize(frame, (w // 8, h // 8),
                           interpolation=cv2.INTER_NEAREST)
        if is_bgr:
            return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return small
    if is_bgr:
        return cv2.cvtColor(frame[::8, ::8], cv2.COLOR_BGR2GRAY)
    return np.ascontiguousarray(frame[::8, ::8])


def radius_evidence(
    gray: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    *,
    min_support: float = RADIUS_EVIDENCE_MIN_SUPPORT,
    min_delta: float = RADIUS_EVIDENCE_MIN_DELTA,
    neighbor: float = RADIUS_EVIDENCE_NEIGHBOR,
) -> tuple[float, str]:
    """返回 ``(轮廓支持度, 判定)``，判定 ∈ ``{"ok", "weak"}``。

    纯函数：在 r 与 r±15% 两圈上各算一次"沿半径方向梯度占比"，对照着判断
    r 这一圈是不是真的比里外更像边缘。只读 gray，不碰全局状态。
    """
    if gray is None or r is None or r < 3.0:
        return 0.0, "weak"
    support = float(circle_radial_gradient_stats(gray, float(cx), float(cy), float(r))[0])
    lo = float(circle_radial_gradient_stats(
        gray, float(cx), float(cy), float(r) * (1.0 - neighbor))[0])
    hi = float(circle_radial_gradient_stats(
        gray, float(cx), float(cy), float(r) * (1.0 + neighbor))[0])
    delta = max(abs(support - lo), abs(support - hi))
    verdict = "ok" if (support >= min_support and delta >= min_delta) else "weak"
    return support, verdict


def radius_evidence_lines(radius: float, support: float, verdict: str) -> list[str]:
    """把判定翻成人话（纯函数，便于断言 weak 必须说"未经验证"）。"""
    if verdict == "ok":
        return [f"[半径] {radius:.1f} px（来自检测器框半宽；轮廓 {support * 100:.0f}% 有梯度，"
                "边缘验证通过）"]
    return [
        f"[半径] {radius:.1f} px（来自检测器框半宽，**未经边缘验证**："
        f"球轮廓只有 {support * 100:.0f}% 有梯度）",
        "  · 影响：Z = f·D/(2r)，半径偏 15% 就是深度偏 15%",
        "  · 要准确深度：点一次「点选球心」，或换背景更干净的一段",
    ]


def _shift_detection(det, dx: int, dy: int):
    """Translate a Detection from ROI-local to full-frame coordinates.

    Contour points are shifted on a copy; ``mask`` is dropped (like
    ``Detection.scaled`` — a cropped local mask cannot stand for a full-frame
    mask). ``dx``/``dy`` are the integer slice origins of the ROI.
    """
    from .types import Detection
    if dx == 0 and dy == 0:
        return det
    if det.contour is None:
        shifted = None
    else:
        arr = np.asarray(det.contour)
        if np.issubdtype(arr.dtype, np.integer):
            shifted = arr.copy()
            shifted[..., 0] += dx
            shifted[..., 1] += dy
        else:
            shifted = arr.astype(np.float64, copy=True)
            shifted[..., 0] += float(dx)
            shifted[..., 1] += float(dy)
    return Detection(
        x=float(det.x) + dx,
        y=float(det.y) + dy,
        radius=det.radius,
        score=det.score,
        method=det.method,
        parts=dict(det.parts or {}),
        contour=shifted,
        mask=None,
        extra=dict(det.extra or {}),
    )


class SpherePipeline:
    """把各个模块串起来的编排器。

    三个实现（检测/跟踪/预测）都是**注入点**（`docs/插件化架构.md` §4）：

    - 不传 = 按配置从注册表取，与重构前**逐字同行为**；
    - 传了 = 就用传进来的对象，pipeline 不检查类型（只要求满足既有调用面：
      `detect/reset`、`update/reset`、`predict`）—— 鸭子类型，不为了"类型正确"
      逼着测试去继承一堆基类。

    为什么要有注入点：单测能塞假实现，不必开相机、不必真跑推理就能验证
    "编排顺序 / 三维重建 / 画图" 这些 pipeline 自己的职责；反过来，
    "换一个跟踪器"也不必再改这个文件 —— 改成一行配置（`tracker` 目前只有
    一种实现，按 R4 取注册表里唯一的默认项，`TrackerConfig` 还没有 method 字段）。

    `predictor` 保留 `TrajectoryPredictor` 这个**门面**（不是某个具体实现）：
    真正的"按 `cfg.predict.method` 选实现"发生在 `predict.py` 的注册表分派处；
    pipeline 只认 `.predict(...)`，这样 `enable` 开关与参数映射仍然只有一处实现。
    """

    def __init__(
        self,
        cfg: AppConfig | None = None,
        *,
        detector: object | None = None,
        tracker: object | None = None,
        predictor: object | None = None,
        radius_gate: RadiusGate | None = None,
        enable_subpixel_refine: bool = False,
        enable_roi_tracking: bool = False,
    ) -> None:
        self.cfg = cfg or AppConfig()
        # 亚像素细化 + 帧层半径门：**默认关**，老单测/老调用方（不期望门控
        # 拒帧）行为一分不变。实时/离线两端显式打开，走同一套步骤。
        self.enable_subpixel_refine = bool(enable_subpixel_refine)
        self.radius_gate = radius_gate
        # Realtime-first adaptive ROI tracking: **default False** so every
        # legacy test/caller gets identical full-frame behavior. Realtime
        # entrypoints turn it on with `set_roi_tracking(True)`.
        self.enable_roi_tracking = bool(enable_roi_tracking)
        self._roi_hits = 0
        self._roi_fallbacks = 0
        self._roi_prev_state = None
        self._roi_prev_ok = False
        # Most recent ROI prediction error (full-frame px); adapts ROI margin
        # when KF prediction drifts (e.g. oscillating/accelerating motion).
        self._roi_pred_err = 0.0
        self._roi_last_pred = None
        # process() 算过的灰度图留在这里给细化/证据诊断复用，避免 app 端
        # 再做一次 `cv2.cvtColor(frame, BGR2GRAY)`（离线端原有技术债）。
        self._last_gray: np.ndarray | None = None
        # 检测器仍走 build_detector：它在 detectors 那层还要做名字别名归一化，
        # 直接 resolve("detector", …) 会绕过那一层（R7 的清单只有一份）。
        self.detector = detector if detector is not None else build_detector(self.cfg.detector)
        self.tracker = (
            tracker if tracker is not None
            else resolve("tracker", default("tracker"))(self.cfg.tracker)
        )
        self.predictor = (
            predictor if predictor is not None else TrajectoryPredictor(self.cfg.predict)
        )
        self.camera: CameraModel | None = None
        self.history3d: deque[TrailPoint] = deque(maxlen=self.cfg.tracker.trail_length)
        self._frame_index = 0
        self._prev_t: float | None = None
        self._fps_ema = 0.0
        self._t0: float | None = None
        self._detector_error: str | None = None
        # 检测输入宽度（None = 用原始分辨率）。见 set_detect_width。
        self._detect_width: int | None = None
        # 相机自运动估计（手持/云台/平移拍摄时用它区分"画面在动"与"球在动"）
        self.motion_estimator = GlobalMotionEstimator(
            work_width=self.cfg.detector.motion_work_width,
            threshold_px=self.cfg.detector.camera_motion_threshold_px,
            feature_fallback=self.cfg.detector.motion_feature_fallback,
        )
        self._prev_gray: np.ndarray | None = None
        # 光照画像分析器（1/8 采样；每帧挂到 FrameContext.lighting 供检测器消费）
        self.lighting_analyzer = LightingAnalyzer()
        # 全分辨率灰度 / 1/8 采样灰度**分开缓存**：两条运动估计路径各自的"上一帧"。
        # 混用一个字段会让"从采样切到全图"时报形状不一致（估计器直接返回 none），
        # 而那一刻正是相机刚启动、最需要判"在不在动"的时候。
        self._prev_sample: np.ndarray | None = None
        self._last_frame: np.ndarray | None = None
        # Process keeps only a weak reference to the current BGR frame by
        # default: holding a strong 1080p (6 MB) reference meant assigning the
        # next frame freed the previous one *inside* process() (~0.2-0.4 ms of
        # allocator churn on every ROI frame). The caller still owns the frame
        # during process() and while calling diagnostics right after it, so a
        # weakref stays valid for patch refinement / explain_radius_evidence.
        # Tests (and callers that need a sticky frame) can still assign a
        # strong ``_last_frame`` directly; it takes precedence.
        self._last_frame_ref: weakref.ReferenceType | None = None
        self._motion_idle_frames = 0
        self._motion_recent: deque[float] = deque(maxlen=6)   # 最近几帧的全局位移幅值
        # 0 检出时的诊断：**按前 24 字去重 + 全程最多 10 条**。
        # 为什么不是"字符串变了就打印"：specular 的丢失提示里带帧号/跳变像素，
        # 每帧都不同；按全串比较会变成每帧一行日志，把真正有用的信息淹掉。
        self._notes_seen: set[str] = set()
        self._warnings_seen: set[str] = set()

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """清空轨迹（换目标/球飞出画面后手动调用）。"""
        self.tracker.reset()
        self.history3d.clear()
        self.detector.reset()
        self.motion_estimator.reset()
        self.lighting_analyzer.reset()
        self._prev_gray = None
        self._prev_sample = None
        self._last_gray = None
        self._last_frame = None
        self._last_frame_ref = None
        self._motion_idle_frames = 0
        # 半径门不在这里重建：它记的是"上一帧接受的半径"与种子尺度，
        # 换轨迹不改尺度基准（与旧 run_video 的 reset 语义一致）。
        self._frame_index = 0
        self._prev_t = None
        self._notes_seen.clear()
        self._warnings_seen.clear()
        self._roi_hits = 0
        self._roi_fallbacks = 0
        self._roi_prev_state = None
        self._roi_prev_ok = False
        self._roi_pred_err = 0.0
        self._roi_last_pred = None

    def set_roi_tracking(self, enabled: bool) -> None:
        """Enable/disable realtime adaptive ROI tracking (default off)."""
        self.enable_roi_tracking = bool(enabled)

    def _roi_detector_safe(self) -> bool:
        """Whether the current detector can be fed a cropped ROI frame.

        Excludes motion detectors (need full-frame background model / camera
        motion), specular (stateful CSRT tracker bound to full-frame coords),
        seeded detectors (seed gate coordinates are full-frame), and fusion
        with any stateful/motion member. Stateless detectors (generic, hough,
        unseeded color/metal) are fine; a ROI hit is always validated by the
        full-frame fallback path when nothing is found in the ROI.
        """
        if self._detector_needs_motion():
            return False
        det = self.detector
        name = str(getattr(det, "name", "") or "")
        if name in ("motion", "specular"):
            return False
        members = getattr(det, "members", None)
        if isinstance(members, dict):
            for mname, m in members.items():
                nm = str(getattr(m, "name", mname) or mname)
                if nm in ("motion", "specular", "color"):
                    return False
                if getattr(m, "consumes_camera_motion", False):
                    return False
                if getattr(m, "_seed", None) is not None:
                    return False
        if getattr(det, "_seed", None) is not None:
            return False
        needs_seed = getattr(det, "requires_seed", False)
        if callable(needs_seed):
            try:
                needs_seed = bool(needs_seed())
            except Exception:                              # noqa: BLE001
                needs_seed = False
        if needs_seed and getattr(det, "_seed", None) is None:
            return False
        return True

    def _roi_plan(self, detect_frame: np.ndarray, detect_scale: float,
                  t: float):
        """Return ``(x0, y0, x1, y1)`` ROI in detect_frame coords, or None."""
        self._roi_last_pred = None
        if not (self.enable_roi_tracking and self._roi_prev_ok):
            return None
        state = self._roi_prev_state
        if state is None:
            return None
        try:
            sx = float(state.x); sy = float(state.y)
            vx = float(state.vx); vy = float(state.vy)
            ax = float(state.ax); ay = float(state.ay)
            radius = float(state.radius)
            state_t = float(state.t)
            confirmed = bool(state.confirmed)
            coasting = bool(state.coasting)
        except (TypeError, ValueError, AttributeError):
            return None
        if not confirmed or coasting or radius <= 0.0:
            return None
        if not all(math.isfinite(v) for v in (sx, sy, vx, vy, ax, ay, radius)):
            return None
        dt = float(t) - state_t
        if not math.isfinite(dt) or dt < -1e-6 or dt > 0.5:
            return None
        dt = max(dt, 0.0)
        px = sx + vx * dt + 0.5 * ax * dt * dt
        py = sy + vy * dt + 0.5 * ay * dt * dt
        if not (math.isfinite(px) and math.isfinite(py)):
            return None
        h, w = int(detect_frame.shape[0]), int(detect_frame.shape[1])
        if h <= 0 or w <= 0:
            return None
        s = float(detect_scale)
        cx = px * s
        cy = py * s
        base = max(radius, 8.0) * s
        speed_work = math.hypot(vx, vy) * s
        # Keep the ROI tight enough that 1080p hough stays well under the
        # realtime latency budget: median blur + Hough voting dominate and scale
        # with ROI area. 2.5x the ball radius leaves a 1.5r margin around the
        # predicted centre for a well-behaved KF track (typically <1px error);
        # when the prediction actually drifts (accelerating / oscillating ball),
        # the observed prediction error widens the margin on the next frame
        # instead of clipping the ball. Any genuinely missed ball still triggers
        # the same-frame full-frame fallback below — correctness never depends
        # on the ROI containing it.
        pred_margin = 2.0 * max(0.0, float(self._roi_pred_err)) * s
        half = int(max(
            2.5 * base,
            1.75 * speed_work * dt + 16.0 * s,
            base + pred_margin + 16.0 * s,
        ))
        half = max(half, 24)
        x0 = max(0, int(math.floor(cx)) - half)
        x1 = min(w, int(math.ceil(cx)) + half + 1)
        y0 = max(0, int(math.floor(cy)) - half)
        y1 = min(h, int(math.ceil(cy)) + half + 1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        if (x1 - x0) * (y1 - y0) >= 0.4 * float(w * h):
            return None
        self._roi_last_pred = (float(t), px, py, float(s))
        return (x0, y0, x1, y1)

    def set_detect_width(self, width: int | None) -> None:
        """让检测跑在**缩小的图**上（坐标会自动换算回原图）。

        None / 0 = 不缩（默认，保持既有精度）。
        见 process() 里那段长注释：真实纹理下 hough 在 1080p 上要 4.4 秒一帧，
        降到 960 宽是唯一有效的杠杆。
        """
        self._detect_width = int(width) if width else None

    def _ensure_camera(self, frame: np.ndarray) -> None:
        if self.camera is not None:
            return
        h, w = frame.shape[:2]
        c = self.cfg.camera
        if c.ball_diameter_m is None:
            # 没有球径 = 不估深。`Z = f·D/(2r)` 对 D 是 1:1 的，猜一个数只会得到
            # "看起来对、其实按比例错"的深度；而这一层也可能只被用来出**像素轨迹**
            # （检测/跟踪根本不需要球径），拒跑会把它一起废掉。所以这里静默跳过，
            # 由 `run_video` 在启动前明确拦一次（那里才知道用户要不要三维）。
            return
        self.camera = CameraModel(
            width=w, height=h, fx=c.fx, fy=c.fy, cx=c.cx, cy=c.cy,
            hfov_deg=c.hfov_deg, ball_diameter_m=c.ball_diameter_m,
            distortion=getattr(c, "distortion", None),
        )

    def _detector_needs_motion(self) -> bool:
        """当前检测器是否真的读 ``ctx.motion``（= 需要**精确**的全局运动）。

        **唯一判据、唯一产地。** 只有两种检测器消费它：

        - `detectors/motion.MotionDetector`：相机补偿要用矩阵 warp 上一帧；
        - `FusionDetector` 的成员里含 motion（它把 `ctx` 原样转发给每个成员）。

        为什么 HUD / 预测的 ``camera_moving`` **不**算"需要精确运动"：它们只要
        "相机在不在动"这个判断，采样估计（8 倍下采样 + 每 12 帧复查）就够用 ——
        这正是 `fast_motion` 分支一直以来对非细化路径做的事。精确到亚像素的
        全局位移只有在**要拿它变换图像**时才值得每帧付 1.7 ms。
        """
        from .detectors.motion import MotionDetector     # 局部 import：避免 import 环

        det = self.detector
        if getattr(det, "consumes_camera_motion", False):
            return True
        if isinstance(det, MotionDetector):
            return True
        members = getattr(det, "members", None)          # FusionDetector.members
        if isinstance(members, dict):
            return any(getattr(m, "consumes_camera_motion", False)
                       or isinstance(m, MotionDetector)
                       for m in members.values())
        return False

    # ------------------------------------------------------------------
    def process(self, frame: np.ndarray, t: float | None = None) -> FrameResult:
        """处理一帧。t 是秒（视频文件用帧号/fps，摄像头用 perf_counter）。"""
        now = time.perf_counter()
        if t is None:
            if self._t0 is None:
                self._t0 = now
            t = now - self._t0

        if self._prev_t is not None and t > self._prev_t:
            inst = 1.0 / (t - self._prev_t)
            self._fps_ema = inst if self._fps_ema == 0.0 else 0.9 * self._fps_ema + 0.1 * inst
        self._prev_t = t

        self._ensure_camera(frame)

        # ---- 每帧只算一次：灰度图 + 相机自运动 ----
        # 灰度图给 color/hough/亚像素细化共用；相机自运动用来区分
        # "画面在动"到底是因为相机在动，还是因为球在动。
        self._last_frame = None
        try:
            self._last_frame_ref = weakref.ref(frame)
        except TypeError:
            self._last_frame_ref = None
        # 灰度图是否**必须**算：检测器自己不要（color 的红色预设等）且没开
        # 亚像素细化时可以为 None。
        gray_optional = (
            callable(getattr(self.detector, "requires_full_gray", None))
            and not self.detector.requires_full_gray(bool(self.cfg.viz.show_mask))
        )
        # 相机自运动的"精度档位"与灰度图**分开判**（2026-12-14 性能整改）：
        # 只有真要拿运动矩阵去 warp 图像的检测器（motion / fusion 含 motion）
        # 才值得每帧在全分辨率灰度上跑特征点 + RANSAC。其余检测器用采样估计
        # （1/8 边长、静止时每 12 帧复查一次）—— 与"没开亚像素细化"时的既有
        # `fast_motion` 路径**完全同一套**代码，HUD 的位移与预测的
        # `camera_moving` 门限照常拿到值，只是精度是采样级。
        sample_motion = not self._detector_needs_motion()
        # 亚像素细化不再强制整帧灰度：`_refine_and_gate` 在 gray=None 时只把
        # 圆心邻域的一小块 BGR 裁片转灰度（与整帧 BGR2GRAY 逐位一致，1080p 上
        # 省掉约 2M 像素的整帧转换）。只有检测器本身要整帧灰度（gray_optional
        # 为 False）或运动估计要精确全分辨率灰度时才转整帧。
        need_gray = (not gray_optional) or not sample_motion
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if need_gray else None
        self._last_gray = gray
        if sample_motion:
            # A tiny sample detects broad scene changes between full checks.
            # 已经有全分辨率灰度时**从它取**，不再对 BGR 做第二次 cvtColor ——
            # 判据 `selftest_synthetic` 盯着「每帧 BGR2GRAY 只转一次」。
            if gray is not None:
                sample = _sample_luma(gray)
            else:
                sample = _sample_luma(frame)
            previous = self._prev_sample
            scene_changed = (previous is not None and previous.shape == sample.shape and
                             cv2.countNonZero(cv2.absdiff(previous, sample)) > sample.size // 6)
            check_motion = (self._motion_idle_frames < 3 or
                            self._motion_idle_frames % 12 == 0 or scene_changed)
            if check_motion:
                motion = self.motion_estimator.estimate(previous, sample)
                # The estimator sees an eighth-scale image; report source pixels.
                motion.dx *= 8.0
                motion.dy *= 8.0
                if motion.matrix is not None:
                    motion.matrix[0, 2] *= 8.0
                    motion.matrix[1, 2] *= 8.0
                camera_moving = self.motion_estimator.is_moving(motion)
                self._motion_idle_frames = 0 if camera_moving else self._motion_idle_frames + 1
            else:
                motion = MotionEstimate(method="idle", response=1.0)
                camera_moving = False
                self._motion_idle_frames += 1
            self._prev_sample = sample
        else:
            motion = self.motion_estimator.estimate(self._prev_gray, gray)
            camera_moving = self.motion_estimator.is_moving(motion)
            self._prev_gray = gray
            self._motion_idle_frames = 0
        self._motion_recent.append(float(motion.magnitude))
        # 区分"匀速移动"和"抖动/加速"：
        #   匀速平移只是给图像叠加一个常数速度，不引入额外的表观加速度，
        #   所以"已知像素重力"这一招依然成立；
        #   而抖动/加减速会污染加速度项，必须退回自由二次拟合。
        steady = False
        if camera_moving and len(self._motion_recent) >= 3:
            recent = list(self._motion_recent)[-5:]
            lo, hi = min(recent), max(recent)
            # 容差要能容忍"亚像素位移被取整"造成的 1 px 跳动，
            # 又要能把真正的抖动/加减速区分出来
            steady = (hi - lo) <= max(1.0, 0.5 * hi)
        lighting = None
        adaptive_lighting = True
        if hasattr(self.cfg.detector, "adaptive_lighting"):
            adaptive_lighting = bool(self.cfg.detector.adaptive_lighting)
        if adaptive_lighting:
            # 1/8 采样统计（不转全帧灰度、不新增 BGR2GRAY），非 normal 光照才
            # 会在检测器里触发区间/白平衡调整。复用上面相机自运动已经算好的
            # 1/8 灰度采样，避免同一帧对 frame[::8, ::8] 读两遍。
            luma_sample = None
            if sample_motion:
                luma_sample = sample
            elif gray is not None and isinstance(gray, np.ndarray):
                try:
                    luma_sample = _sample_luma(gray)
                except (TypeError, ValueError):
                    luma_sample = None
            lighting = self.lighting_analyzer.analyze(
                frame, luma_sample=luma_sample)
        ctx = FrameContext(t=t, gray=gray, motion=motion, camera_moving=camera_moving,
                           want_mask=bool(self.cfg.viz.show_mask))
        # 光照画像挂到上下文上（getattr(ctx, "lighting", None) 对老调用方仍安全）。
        ctx.lighting = lighting

        t_det = time.perf_counter()
        # ---- 检测可以在**更小的图**上跑（2026-10-14 加）----
        #
        # ## 为什么这是必需的，不是优化
        #
        # 实测（1920x1080，**有真实纹理**的画面 —— 书架/床/杂物那种）：
        #
        #     color    17.8 ms  ->  56 fps
        #     motion   15.5 ms  ->  64 fps
        #     hough  4384.9 ms  -> 0.2 fps   ← **4.4 秒一帧**
        #     fusion 3740.5 ms  -> 0.3 fps   ← **3.7 秒一帧**
        #
        # 而同样的画面如果是"纯色底 + 一个圆"，`hough` 只要 132 ms。
        # 差别在于 `HoughCircles` 要先做 Canny，**纹理一多边缘就爆炸**，
        # 累加器搜索量随边缘数暴涨。真实房间**永远**是纹理丰富的，
        # 所以"合成图上测得挺快"完全没有参考价值 —— 这是本项目的老教训。
        #
        # 降分辨率是这里**唯一有效**的杠杆：像素少 4 倍，边缘与累加器都少一个量级。
        # 代价是小目标的定位精度下降，所以：
        #   · 默认**不降**（保持既有行为，避免悄悄改变精度）；
        #   · 由 app 通过 `--detect-width` 显式打开，并在启用时打印代价。
        detect_frame = frame
        detect_scale = 1.0
        if self._detect_width and 0 < self._detect_width < frame.shape[1]:
            detect_scale = float(self._detect_width) / float(frame.shape[1])
            detect_frame = cv2.resize(
                frame, None, fx=detect_scale, fy=detect_scale,
                interpolation=cv2.INTER_AREA)
        detections = None
        roi_attempted = False
        if (self.enable_roi_tracking and self._roi_prev_ok
                and not camera_moving and not ctx.want_mask
                and self._roi_detector_safe()):
            plan = self._roi_plan(detect_frame, detect_scale, t)
            if plan is not None:
                roi_attempted = True
                x0, y0, x1, y1 = plan
                roi_frame = detect_frame[y0:y1, x0:x1]
                roi_gray = None
                gsrc = ctx.gray
                if (
                    isinstance(gsrc, np.ndarray) and gsrc.ndim == 2
                    and gsrc.dtype == np.uint8
                    and gsrc.shape[:2] == detect_frame.shape[:2]
                ):
                    roi_gray = gsrc[y0:y1, x0:x1]
                roi_ctx = FrameContext(
                    t=t, gray=roi_gray, motion=ctx.motion,
                    camera_moving=camera_moving, want_mask=False)
                roi_ctx.lighting = getattr(ctx, "lighting", None)
                try:
                    raw_roi = self.detector.detect(roi_frame, roi_ctx) or []
                except RuntimeError:
                    raw_roi = []
                real_roi = [
                    d for d in raw_roi
                    if not ((getattr(d, "extra", None) or {}).get("seed_anchor"))
                ]
                if real_roi:
                    pred = self._roi_last_pred
                    if pred is not None and abs(pred[0] - t) <= 1e-6:
                        _, px_pred, py_pred, s_pred = pred
                        try:
                            err = min(
                                math.hypot(
                                    (float(x0) + float(d.x)) / s_pred - px_pred,
                                    (float(y0) + float(d.y)) / s_pred - py_pred)
                                for d in real_roi)
                        except (TypeError, ValueError, OverflowError):
                            err = 0.0
                        if math.isfinite(err) and err >= 0.0:
                            self._roi_pred_err = max(
                                err, 0.85 * float(self._roi_pred_err))
                    detections = [_shift_detection(d, x0, y0) for d in real_roi]
                    self._roi_hits += 1
        if detections is None:
            if roi_attempted:
                # ROI 0 检出（球跳出了预测区 / 遮挡后重现 / 意外反弹）：
                # 同一帧立刻整帧检测，跟踪可靠性绝不为 ROI 让路。
                self._roi_fallbacks += 1
            try:
                detections = self.detector.detect(detect_frame, ctx)
            except RuntimeError as exc:  # AI 后端未安装时给出清晰提示
                detections = []
                if self._detector_error is None:
                    self._detector_error = str(exc)
                    print(f"[检测器不可用] {exc}")
        detect_ms = (time.perf_counter() - t_det) * 1000.0

        # 检测是在缩小的图上做的 -> **坐标必须换算回原图**。
        # 不换算的话，圈会画在错位置、三维反投影也会全错
        # （半径直接决定深度，半径错一倍深度就错一倍）。
        if detect_scale < 1.0 and detections:
            detections = [d.scaled(1.0 / detect_scale) for d in detections]

        # ---- 跟踪（**先于** best 选择）--------------------------------
        # 多候选裁决要用到"本帧跟踪器真正关联了哪一个检测"，所以跟踪必须先跑。
        track = self.tracker.update(detections, t)
        state = track.state() if track is not None else None

        # 下一帧是否允许做自适应 ROI 跟踪：必须已确认、本帧有观测（非外推）、
        # 命中 >= 3 且无 miss。条件不满足（漏检/遮挡/新建轨迹）就回整帧。
        self._roi_prev_ok = False
        if track is not None and state is not None:
            try:
                _confirmed = bool(getattr(track, "confirmed", False))
                _coasting = bool(getattr(track, "coasting", True))
                _hits = int(getattr(track, "hits", 0) or 0)
                _misses = int(getattr(track, "misses", 1))
                _st_coast = bool(getattr(state, "coasting", False))
            except (TypeError, ValueError):
                _confirmed = False
                _coasting = True
                _hits = 0
                _misses = 1
                _st_coast = True
            if (_confirmed and not _coasting and not _st_coast
                    and _hits >= 3 and _misses == 0
                    and bool(getattr(state, "confirmed", False))):
                self._roi_prev_state = state
                self._roi_prev_ok = True

        best = detections[0] if detections else None
        # B-184：检测器在"同色近圆多候选"时会如实返回全部候选并标
        # `geometry_ambiguous`，但 `detections[0]` 只是分数最高的那个 ——
        # 分数高 ≠ 就是那颗球（干扰物常常更"标准"）。这时用跟踪器本帧真正
        # 关联上的检测替换 best：纯几何不可区分，能裁决的只有时序连续性。
        # 新建轨迹的 `last_detection` 是 None（构造函数不调 update），所以
        # 首帧没有可用时序证据时仍取 detections[0]。
        if len(detections) > 1 and track is not None and not track.coasting:
            matched = getattr(track, "last_detection", None)
            if matched is not None and any(d is matched for d in detections):
                best = matched
                if (best.extra or {}).get("geometry_ambiguous"):
                    best.extra["geometry_disambiguated"] = "temporal"
        # 0 检出 + 检测器给了原因 → 说一次。以前的静默失败（预设不匹配、同色背景）
        # 只能靠人从"一条空 CSV"倒推，这里把原因带到调用方面前。
        #
        # **「有 detections」不等于「检到了球」**：`generic` 在种子门内一个候选都
        # 没有时会返回**点选锚点**（`extra["seed_anchor"]`，圆心就是用户手指的位置），
        # 好让带种子的流程继续跑。这时 last_error 才是唯一的真话。只在
        # `best is None` 时读它，等于把诊断丢在消费端 —— 2026-11-07 Critic 75b 的
        # P1：`pipeline` stdout 空、`FrameResult.detector_note` 为 `''`，而下游看到
        # 的是 `detected=1`、圆心=点击值，一路当成正常检测（`grep seed_anchor`
        # 在生产端零命中）。所以锚点这一路也必须把原因说出来。
        note = ""
        anchor_only = bool(
            best is not None
            and (getattr(best, "extra", None) or {}).get("seed_anchor"))
        if best is None or anchor_only:
            note = str(getattr(self.detector, "last_error", "") or "")
            if not note and anchor_only:
                # 有的检测器走锚点兜底时**故意不写** last_error（它们认为"人给的位置
                # 不算错误"）：`color` 的 `_anchor_detection` 就是空的，`fusion`
                # 还会在成功分支把 last_error 清成 `''`。可对下游来说，
                # `detected=1` + 圆心=点击值 和"真的量到了"长得一模一样 ——
                # 所以这里补一句，保证**任何**检测器的锚点都有话说。
                # （2026-11-07 Critic 75c：只认 `last_error` 的话，四个检测器里
                #  只有 generic 一路能被看见，color/specular/fusion 全被静默。）
                note = (f"本帧返回点选锚点（{best.x:.0f},{best.y:.0f}）"
                        f"r={best.radius:.1f}：检测器没有给出真实测量，"
                        f"这是用户点选的位置")
            # 数字（帧号/百分比/像素）替换掉再取前缀：同类提示只打印一次
            key = re.sub(r"\d+", "#", note)[:40] if note else ""
            if note and key not in self._notes_seen and len(self._notes_seen) < 10:
                self._notes_seen.add(key)
                # 前缀带 [锚点]：一眼分清"真的检到了"和"退回用户点选值"
                print(f"[检测器]{'[锚点]' if anchor_only else ''} {note}")
        # 有检测结果、但检测器自己说"这一帧可疑"（例如掩膜把背景吃进来）：
        # 不能当成错误去中断，也不能完全不说。同样按前缀去重、最多 5 条。
        warning = str(getattr(self.detector, "last_warning", "") or "")
        wkey = re.sub(r"\d+", "#", warning)[:40] if warning else ""
        if warning and wkey not in self._warnings_seen and len(self._warnings_seen) < 5:
            self._warnings_seen.add(wkey)
            print(f"[检测器][注意] {warning}")
        # 多候选且这一帧**没有**被时序裁决（首帧 / 跟踪器没关联上）：把检测器
        # 写的判据带到终端一次，别让"取第一个"变成静默行为。与上面的注意
        # 提示共用去重集合（数字替换成 #、最多 5 条）。
        if (best is not None
                and (best.extra or {}).get("geometry_ambiguous")
                and not (best.extra or {}).get("geometry_disambiguated")):
            geo_note = str((best.extra or {}).get("geometry_note")
                           or "画面里存在多个几何不可区分的近圆候选")
            gkey = re.sub(r"\d+", "#", geo_note)[:40]
            if gkey not in self._warnings_seen and len(self._warnings_seen) < 5:
                self._warnings_seen.add(gkey)
                print(f"[检测器][多候选] {geo_note}")

        result = FrameResult(
            t=t, frame_index=self._frame_index, detection=best, track=state,
            fps=self._fps_ema, detect_ms=detect_ms,
            camera_motion=motion, camera_moving=camera_moving,
            camera_steady=steady, detector_note=note,
        )
        self._frame_index += 1

        # ---- 半径权威：亚像素细化 + 帧层门（实时/离线同一套）---------
        # 默认关：老调用方仍用检测器半径，行为逐字不变。打开后，这一帧的
        # "哪个半径进 Z"在这里一次定死，不再由 app 层二次覆写。
        authoritative_r = best.radius if best is not None else None
        if self.enable_subpixel_refine and best is not None:
            accepted_r, verdict = self._refine_and_gate(best, gray)
            result.radius_refined_px = accepted_r
            result.gate = verdict
            authoritative_r = accepted_r

        # ---- 三维：像素 + 由球半径反推的深度 -------------------------
        # `apply_depth` 是"半径 → 深度"的**唯一**出口（见该方法的文档）。
        #
        # 用"原始观测"的圆心与半径做三维重建：半径直接决定深度，用滤波后的半径
        # 会引入滞后，深度就会跟着飘。**必须带上圆心坐标**：有畸变模型时要按该位置
        # 的局部缩放校正半径，否则同一个球在画面边缘会比中心"看起来更大"，深度随之
        # 偏近（2026-10-28 接 P1a 时发现只传半径等于校正没生效）。
        if (
            self.cfg.camera.enable_3d
            and self.camera is not None
            and state is not None
            and best is not None
        ):
            if authoritative_r is not None:
                self.apply_depth(result, float(authoritative_r), best.x, best.y)
            else:
                # 没过门的帧没有可信深度：连 position_3d 一起清掉，
                # 别让深度只从 CSV 消失、却还挂在画面上。
                result.position_3d = None

        # ---- 轨迹拖尾（画图用） -------------------------------------
        result.trail = list(track.trail) if track is not None else []

        # ---- 预测 ----------------------------------------------------
        if self.cfg.predict.enable and track is not None and not track.coasting:
            dims = 2
            if self.cfg.predict.use_gravity and len(self.history3d) >= self.cfg.predict.min_points:
                dims = 3
            if dims == 3:
                # 三维拟合的残差容差要换算成米：tol_m = tol_px * Z / f
                z_now = state.z if state.z else 1.0
                f_now = 0.5 * (self.camera.fx + self.camera.fy) if self.camera else 1.0
                tol_m = self.cfg.predict.residual_tol * z_now / max(f_now, 1e-6)
                pred = self.predictor.predict(
                    list(islice(self.history3d, max(0, len(self.history3d) - 60), None)),
                    state, dims=3, residual_tol=tol_m, t_now=state.t,
                    t_break=state.last_maneuver_t,
                )
                if pred is not None:
                    result.prediction_3d = pred
                    projected = np.array([self.camera.project(p) for p in pred], dtype=np.float64)
                    result.prediction = projected
            if result.prediction is None:
                # 二维像素重力：g_px = fy * g / Z（Z 由球的像素半径反推）
                g_px = None
                if (
                    self.cfg.predict.use_pixel_gravity
                    and self.camera is not None
                    and state.z is not None
                    # 相机在动时不能用"像素重力"：球在图像里的表观加速度 =
                    # 球的重力 + 相机自身的运动加速度，两者混在一起没法分离，
                    # 硬套 g_px 反而会给出错误的抛物线。此时退回自由二次拟合。
                    and (not camera_moving or steady)
                ):
                    g_px = self.camera.fy * self.cfg.predict.gravity / max(state.z, 1e-6)
                result.prediction = self.predictor.predict(
                    result.trail, state, dims=2, t_now=state.t, gravity_value=g_px,
                    t_break=state.last_maneuver_t,
                )

        return result

    # ------------------------------------------------------------------
    def _current_frame(self) -> np.ndarray | None:
        """Most recent frame: strong ``_last_frame`` override, else weakref."""
        frame = self._last_frame
        if frame is not None:
            return frame
        ref = self._last_frame_ref
        if ref is None:
            return None
        frame = ref()
        return frame if isinstance(frame, np.ndarray) else None

    def _refine_and_gate(self, det, gray: np.ndarray | None) -> tuple[float | None, str]:
        """边缘亚像素细化 + 帧层半径门（**唯一的调用点**在 `process()`）。

        `gray` 是 `process()` 算好的整帧灰度图；快路径（color 等
        ``gray_optional`` 检测器）为了省掉 1080p 整帧 ``BGR2GRAY`` 会传
        ``gray=None`` —— 那时只从 ``self._last_frame`` 裁圆心周围
        ``r_anchor + REFINE_SEARCH_PX + 8`` 的一小块 BGR 转灰度再做细化，
        与整帧灰度结果逐位/数值一致（``<1e-9``）。
        门限来自 `self.cfg.tracker` / `self.cfg.detector.subpixel_rays`；
        外部可注入 `radius_gate`（例如离线端 `--seed` 给的尺度基准）。
        """
        gate = self.radius_gate
        if gate is None:
            gate = RadiusGate(cfg=self.cfg.tracker)
            self.radius_gate = gate
        r_anchor = gate.r_prev if gate.r_prev is not None else float(det.radius)
        cx, cy = float(det.x), float(det.y)
        if gray is None:
            r_ref = float(r_anchor)
            frame = self._current_frame()
            if frame is not None and getattr(frame, "size", 0):
                h, w = int(frame.shape[0]), int(frame.shape[1])
                pad = float(r_anchor) + REFINE_SEARCH_PX + 8.0
                if (h > 0 and w > 0 and math.isfinite(cx) and math.isfinite(cy)
                        and math.isfinite(pad)):
                    x0 = max(0, int(math.floor(cx - pad)))
                    y0 = max(0, int(math.floor(cy - pad)))
                    x1 = min(w, int(math.ceil(cx + pad)) + 1)
                    y1 = min(h, int(math.ceil(cy + pad)) + 1)
                    if x1 > x0 and y1 > y0:
                        patch = frame[y0:y1, x0:x1]
                        patch_gray = None
                        if patch.ndim == 3 and patch.shape[2] == 3:
                            patch_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                        elif patch.ndim == 2:
                            patch_gray = patch
                        if patch_gray is not None and patch_gray.size:
                            _rx, _ry, r_ref = refine_circle_subpixel(
                                patch_gray, cx - x0, cy - y0, float(r_anchor),
                                n_rays=int(self.cfg.detector.subpixel_rays),
                                search=REFINE_SEARCH_PX)
            return gate.accept(float(r_ref))
        _rx, _ry, r_ref = refine_circle_subpixel(
            gray, cx, cy, float(r_anchor),
            n_rays=int(self.cfg.detector.subpixel_rays),
            search=REFINE_SEARCH_PX)
        return gate.accept(float(r_ref))

    def explain_radius_evidence(self, det) -> list[str]:
        """用 `process()` 算好的灰度图解释"这个半径有没有边缘证据"。

        app 只在**一次性诊断**时调（例如 `run_video` 的无种子首帧告警），
        不逐帧调 —— 那三次 `circle_radial_gradient_stats` 没必要每帧都做。
        快路径（``gray_optional`` + ROI / patch 细化）下 `_last_gray` 可能是
        None：这里在这唯一一次调用上懒转一次整帧灰度并缓存。
        """
        gray = self._last_gray
        if gray is None:
            frame = self._current_frame()
            if frame is None:
                return []
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            self._last_gray = gray
        support, evidence = radius_evidence(
            gray, float(det.x), float(det.y), float(det.radius))
        return radius_evidence_lines(float(det.radius), support, evidence)

    # ------------------------------------------------------------------
    def apply_depth(self, result: FrameResult, radius: float,
                    x: float | None = None, y: float | None = None) -> bool:
        """用**给定的像素半径**重建这一帧的三维，写入 ``state.z`` / ``history3d`` / ``position_3d``。

        ## 为什么单独抽出来（S1c，2026-10-31）

        单目深度 ``Z = f·D/(2r)`` 完全由半径决定，而半径有两个来源：

        - `process()` 默认用**检测器给的**半径（``best.radius``）。在 specular 下
          它就是 CSRT 框的 ``max(w,h)/2`` —— 回答"框多大"，不是"球多大"；
        - `enable_subpixel_refine=True` 时用**过帧层门**
          （`RadiusGate.accept`）的细化半径 —— 回答"这一帧真的从边缘量到、
          且过门"的半径。实时/离线两端都走这条路径。

        两个来源若各自算一次，**同一趟就会有两个深度**（2026-10-30 实测差 29%：
        视频 HUD 报框半径的 Z、CSV/可视化文件报细化半径的 Z）。所以这里把
        "半径 → 深度"收敛成**只有一处实现**：`process()` 一次定死半径，
        只调这里一次；app 端只读结果，不再二次覆写。

        重复调用同一帧时**替换**那一点（而不是追加），``history3d`` 不会多出
        一个点，``vz`` 仍基于真正的上一帧。

        返回是否真的写入了三维（半径非法 / 相机缺失 / 深度越界时为 ``False``）。
        """
        state = result.track
        if state is None or self.camera is None or radius is None or radius <= 1e-3:
            return False
        if x is None or y is None:
            x, y = state.x, state.y
        z = self.camera.depth_from_radius(radius, x, y)
        if not (np.isfinite(z) and 0.01 < z < 100.0):
            result.position_3d = None
            return False
        pos = self.camera.backproject(x, y, z)
        state.z = float(z)
        # 同一帧被重算（先框半径、后过门半径）时，先撤掉该帧上一个历史点 ——
        # 保证 history3d 一帧只有一个点。
        if self.history3d and abs(self.history3d[-1].t - state.t) < 1e-9:
            self.history3d.pop()
        if self.history3d:
            prev = self.history3d[-1]
            dt = state.t - prev.t
            if dt > 1e-6 and prev.z is not None:
                state.vz = float((z - prev.z) / dt)
        result.position_3d = pos
        self.history3d.append(
            TrailPoint(t=state.t, x=float(pos[0]), y=float(pos[1]), z=float(pos[2]),
                       radius=float(radius), score=1.0)
        )
        return True

    # ------------------------------------------------------------------
    def render(self, frame: np.ndarray, result: FrameResult,
               health=None, display_width: int | None = None,
               render_scale: float = 1.0) -> np.ndarray:
        """把结果画到帧上，返回新图（不修改输入）。

        ## 两个缩放参数**不是一回事**，别混

        | 参数 | 管什么 | 什么时候用 |
        | ---- | ------ | ---------- |
        | `display_width` | **先缩图再画叠加**：把输出图缩到指定宽度 | 实时显示（省 imshow 的缩放开销） |
        | `render_scale` | **先放大再画叠加**：整张画布（含叠加）等比放大 | 想把叠加层画大些看细节 |

        ## ⚠️ 顺序：**先缩图/放大，再画叠加**（2026-10-14 修的真回归）

        我第一版把 `display_width` 折进同一个 `scale`，于是变成
        **先 resize、再用原尺寸字号画 HUD** —— `cv2.putText` 在 1920 的画布上
        写完字，整张图（连字一起）被压到 960，**字就糊了**。
        用户的原话是"连参数文字也变得模糊了"，这是对的。

        正确做法是**先定画布尺寸、再在上面画**：字在最终分辨率上渲染，
        永远清晰。所以 `display_width` 走"先 resize 再作画"这条路，
        而 `render_scale` 走"先放大再作画"。

        `health`：可选的 `stats.Health`。**为什么由调用方传、而不是 pipeline 自己持有** ——
        pipeline 是编排层，不该持有一个"随运行不断变化的累加器"：

        - 采集侧的数据**只有 app 拿得到**（它持有 `LatestFrameCamera`）；
        - 同一份 `Health` 还要被序列化落盘（P1-4 的会话记录），那是 app 的事；
        - pipeline 若自己累加，就会出现"pipeline 的和 app 的各算一遍"，
          正是 `stats.py` 刻意消除的那种"同一个量两处各算"。

        不传时 HUD 退化成一行明确的 `loop ...`（不再有裸 `FPS`）。
        """
        viz = self.cfg.viz
        # `render_scale` 是"放大画布"的语义（用户显式要的）；
        # `display_width` 是"把输出图控制到多宽"（显示用，通常缩小）。
        scale = render_scale * (viz.scale if viz.scale and viz.scale > 0 else 1.0)
        # ── 文字倍率：**不含 display_width**（2026-10-14 修）────────────────
        # `display_width` 存在的唯一理由是省掉 `cv2.imshow` 的缩放开销
        # （实测 17.74 ms → 1.84 ms/帧），它是**性能手段，不是显示意图**。
        # 而原来字号是 `0.52 * scale`，于是 960/1920 把信息面板缩成
        # `fscale=0.26`、笔画 1 px、行高 10 px —— 字小到认不出来，
        # 用户反馈"字还是如此模糊，这种文字应该设置为不受清晰度设置影响"。
        # 所以文字只跟**用户显式的放大意图**（`render_scale` / `viz.scale`）走。
        # 几何（拖尾/圆/预测线）仍用 `scale`，否则会画到画面外。
        overlay_scale = render_scale * (viz.scale if viz.scale and viz.scale > 0 else 1.0)
        if display_width and frame.shape[1] > 0:
            scale *= float(display_width) / float(frame.shape[1])
        if abs(scale - 1.0) > 1e-6:
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            img = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=interp)
        else:
            img = frame.copy()

        # ---- 以下所有叠加都画在 `img`（已是最终尺寸）上 ----
        # 几何坐标乘 `scale`（原始帧坐标 → 画布坐标）；
        # 文字大小乘 `overlay_scale`（与画布被显示缩放宽无关）。
        if viz.trail_enabled and result.trail:
            draw_trail(img, result.trail, fade=viz.trail_fade,
                       thickness=max(1, int(2 * scale)), scale=scale)

        if viz.show_circle and result.detection is not None:
            label = f"r={result.detection.radius:.1f}"
            draw_detection(img, result.detection, color=(0, 255, 0), label=label,
                           contour=True, scale=scale, text_scale=overlay_scale)

        if viz.show_prediction and result.prediction is not None and len(result.prediction) > 1:
            tag = "pred 3D+g" if result.prediction_3d is not None else "pred 2D"
            # 不在这里预乘 scale —— 交给 draw_prediction，让"画布缩放"只有一个负责处
            draw_prediction(img, result.prediction, color=(0, 140, 255), label=tag,
                            thickness=max(1, int(2 * scale)), scale=scale,
                            text_scale=overlay_scale)

        if viz.show_mask and result.detection is not None and result.detection.mask is not None:
            paste_mask_preview(img, result.detection.mask, width=int(200 * scale))

        if viz.show_hud:
            draw_hud(img, hud_lines(result, self.cfg, health=health), scale=scale,
                     text_scale=overlay_scale)

        if viz.show_axes_3d:
            hist = np.array([[p.x, p.y, p.z] for p in self.history3d if p.z is not None], dtype=np.float64)
            pred3d = result.prediction_3d
            panel = draw_3d_panel(
                size=(int(320 * scale), int(240 * scale)),
                history=hist if len(hist) else None,
                prediction=pred3d,
                # 面板内部的字号/线宽也要跟 scale，否则放大后 3D 内容相对变小
                scale=scale,
            )
            ph, pw = panel.shape[:2]
            h, w = img.shape[:2]
            if ph < h and pw < w:
                img[10 : 10 + ph, w - pw - 10 : w - 10] = panel
        return img

    # ------------------------------------------------------------------
    def process_and_render(self, frame: np.ndarray, t: float | None = None,
                           health=None, display_width: int | None = None,
                           render_scale: float = 1.0) -> tuple[np.ndarray, FrameResult]:
        result = self.process(frame, t)
        return self.render(frame, result, health=health,
                           display_width=display_width,
                           render_scale=render_scale), result
