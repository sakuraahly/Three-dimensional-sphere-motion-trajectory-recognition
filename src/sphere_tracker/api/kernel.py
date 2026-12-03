"""新内核入口：**包装**现有实现，去掉 `argparse.Namespace`、去掉 `print`。

三个函数都在回答同一个问题：**旧实现把结果写进了"给人看"的通道**
（`args.*` 回写、中文字符串、stdout），于是一旦换一个消费方（Electron、
脚本、另一个 UI），就必须把它重新猜回来。这里把"给人看的"换成"给机器吃的"，
但**判定与算法一律不重写**。

与旧实现的边界（逐条）
======================

1. `assess_calibration` —— **不重新判定标定好坏**。
   判定的唯一职责仍在 `calib/stereo_calib.py`：
   * chain：`_apply_chain_verdict(res, cfg, c, same_board_TAB=...)`
     （该模块文档串自称"唯一实现，供自测直接构造假结果调用"）；
   * joint：`calibrate_stereo()` 收尾处那段四分支（`stereo_calib.py:1460-1487`），
     **不可单独调用**。所以本函数对已落盘的记录**直接读**它写下的
     `quality["grade"]`（那是那段逻辑的产物），对未判定的 chain 结果才现调
     `_apply_chain_verdict` 补判。这一点写在返回值的 `reasons` 里
     （`"grade_from_record"` / `"grade_rederived_chain"`），不假装是同一条路。

2. `check_frame` —— **复用** `calib.board.detect_board()` 的真实测量
   （它内部由 `_finish()` 算出 sharpness / square_px / focus / area_ratio），
   门限复用 `calib.capture.CaptureConfig`，焦点判据复用
   `calib.capture.focus_gate()`。旧实现把这三件事算完后就地丢掉、只留一句
   print（`calib/capture.py:325`）+ 一个没出口的 `BoardObservation`，
   所以这里**不可能"取旧值"**——只能把同一批量再接一次出口。
   `mean_brightness` 是**整帧**灰度均值（与「平均亮度」那行同口径），
   与 `BoardObservation.brightness`（板区均值）是两个量，见函数文档串。

3. `open_pair` —— **不重写取帧**。构造一个最小的参数对象喂给
   `stereo.pair_source.from_args()`（`pair_source.py:1411`），并用
   `sphere_tracker.api.events.capture_prints` 把它的 27 处 print 逐行转成
   `PairEvent`。异常不外抛：转成 `ok=False` 的结构化结果 + 一条 `failed` 事件。

依赖方向
--------
`sphere_tracker/api/` **不 import `apps/`**（AGENTS.md §5）。
`calib/` 与 `stereo/` 在本模块里是**函数内惰性 import**：让
`import sphere_tracker.api` 保持纯 stdlib（不拉 cv2/scipy），
也不给 `sphere_tracker` 增加"兄弟包必须存在"的硬依赖。
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Mapping

from .events import capture_prints, classify
from .result import (CODE_TO_LEGACY_GRADE, GRADE_CODES, CalibQuality, FrameCheck,
                     PairEvent, grade_code_of)

__all__ = [
    "assess_calibration",
    "check_frame",
    "open_pair",
    "OpenPairResult",
    "ParamShim",
]


def _finite(value: Any) -> float:
    """任何取值 -> float；拿不到 / 不是数 -> ``nan``（**不填 0**）。"""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out


def _metrics_of(quality: Mapping[str, Any] | None, *,
                 baseline_mm: Any = None) -> dict[str, float]:
    """把旧记录里的数值键原样搬进 ``metrics``（缺失保留 nan）。

    **只搬数值**，不搬 `verdict` / `grade` 这类中文，也不做归一化 ——
    口径变了就是另一件事，这里只负责"给出口"。
    """
    q = quality if isinstance(quality, Mapping) else {}
    keys = ("rms", "err_left", "err_right", "epipolar_rms", "epipolar_max",
            "board_area", "n_pairs_used", "n_pairs_in", "fx_sigma_px",
            "depth_sigma_mm_at_0_6m")
    out = {k: _finite(q.get(k)) for k in keys}
    out["baseline_mm"] = _finite(
        baseline_mm if baseline_mm is not None else q.get("baseline_mm"))
    return out


# --------------------------------------------------------------------------
# ① 标定质量
# --------------------------------------------------------------------------
def _record_from(obj: Any) -> tuple[dict, dict, str, str, Any]:
    """把任意入参归一成 ``(quality, meta, verdict, grade, ok_or_None)``。

    支持的四种入参（都来自**现有实现**，不新增格式）：

    * ``dict``：`config/*.json` 的内容（顶层 ``quality`` / ``verdict`` / ``grade``）；
    * ``StereoRig``：`calib.params.StereoRig`（``.quality`` / ``.meta``）；
    * 路径：交给 ``calib.params.load_stereo_rig()`` —— 唯一加载口径；
    * ``StereoCalibrationResult``：``.grade`` / ``.ok`` 直接就是判定结果。
    """
    if isinstance(obj, Mapping):
        quality = dict(obj.get("quality") or {})
        verdict = str(quality.get("verdict") or obj.get("verdict") or "")
        grade = str(quality.get("grade") or obj.get("grade") or "")
        # `baseline_mm` 在**顶层**（`calib/params.py:417` 的 `meta["baseline_mm"]`），
        # 不在 `quality` 里 —— 只看 quality 会让这个数永远缺失（实测踩到过）。
        if quality.get("baseline_mm") is None and obj.get("baseline_mm") is not None:
            quality["baseline_mm"] = obj.get("baseline_mm")
        meta = {k: v for k, v in obj.items() if k != "quality"}
        return quality, meta, verdict, grade, None

    path_like = isinstance(obj, (str, bytes)) or hasattr(obj, "suffix")
    if path_like and not hasattr(obj, "quality"):
        from calib.params import load_stereo_rig          # 惰性：加载口径唯一
        rig = load_stereo_rig(obj)
        return _record_from(rig)

    quality = getattr(obj, "quality", None)
    meta = getattr(obj, "meta", None)
    has_judgement = hasattr(obj, "grade") and hasattr(obj, "verdict")
    if isinstance(quality, Mapping):
        q = dict(quality)
        if isinstance(meta, Mapping) and "baseline_mm" not in q:
            q["baseline_mm"] = meta.get("baseline_mm")
        if has_judgement:                                  # StereoCalibrationResult 优先
            q.setdefault("grade", str(getattr(obj, "grade", "") or ""))
        verdict = str(q.get("verdict") or getattr(obj, "verdict", "") or "")
        grade = str(q.get("grade") or getattr(obj, "grade", "") or "")
        return q, dict(meta or {}), verdict, grade, None

    if has_judgement:
        ok = bool(getattr(obj, "ok", False))
        baseline = getattr(obj, "baseline_mm", None)
        q = {}
        for attr in ("rms", "err_left", "err_right", "epipolar_rms", "epipolar_max",
                     "board_area", "n_pairs_used", "n_pairs_in"):
            q[attr] = getattr(obj, attr, None)
        q["baseline_mm"] = baseline
        return q, {}, str(getattr(obj, "verdict", "") or ""), \
            str(getattr(obj, "grade", "") or ""), ok

    raise TypeError(
        "assess_calibration 只接受 dict / StereoRig / StereoCalibrationResult / "
        f"标定文件路径，收到 {type(obj).__name__}")


def _grade_from_verdict(verdict: str) -> str:
    """旧记录只有 verdict 时，按它的前缀反推 grade。

    **只为兼容 2026-10 之前的老文件**（那时 quality 里没有 grade 键）。
    这条能成立是因为 `stereo_calib.py` 的 verdict 一律以 grade 原文开头
    （"优秀 —— …" / "勉强可用 —— …"）。命中时在 reasons 里记
    ``"legacy_grade_missing"``，让调用方知道这不是记录里的原值。
    """
    text = verdict.strip()
    # 长的先比：`勉强可用` 以 `可用` 结尾，顺序错了会把「勉强可用」判成「可用」。
    for grade in ("勉强可用", "优秀", "可用", "不可用"):
        if text.startswith(grade):
            return grade
    return ""


def _rederive_chain_grade(result: Any, quality: Mapping[str, Any]) -> str:
    """拿 ``_apply_chain_verdict``（现有实现）补判一次 chain 结果。

    只在"记录里没有 grade、但有 consistency 数据"时走这条路：
    ``_apply_chain_verdict`` 需要的正是 ``res.consistency`` + 门限配置，
    这两样记录里都有。**不改调用方的对象**（shallow copy 后判）。
    """
    from calib.stereo_calib import CalibConfig, _apply_chain_verdict

    consistency = quality.get("consistency")
    if not isinstance(consistency, Mapping):
        return ""
    try:
        c = {"n": int(consistency.get("n") or 0),
             "rot_max_deg": _finite(consistency.get("rot_max_deg")),
             "trans_max_mm": _finite(consistency.get("trans_max_mm"))}
        if not math.isfinite(c["rot_max_deg"]) or not math.isfinite(c["trans_max_mm"]):
            return ""
        probe = copy.copy(result)
        same_board = bool(quality.get("same_board") or quality.get("same_board_ref"))
        _apply_chain_verdict(probe, CalibConfig(), c, same_board_TAB=same_board)
        return str(getattr(probe, "grade", "") or "")
    except Exception:                                       # noqa: BLE001
        # 判不出来不是"数据坏"，是"这次补判不适用"；交给上层按记录说话。
        return ""


def assess_calibration(rig_or_result: Any, *,
                        rederive: bool = False) -> CalibQuality:
    """把"这份标定能不能用"变成 ``CalibQuality``。

    ``rig_or_result``：``StereoRig`` / 标定 json 的 dict / 标定文件路径 /
    ``StereoCalibrationResult``（四种都来自现有实现，见 `_record_from`）。

    ``rederive=True``：即使记录里有 grade，也再跑一次现有判定逻辑并**交叉核对**；
    两者不一致时 ``reasons`` 追加 ``"grade_disagrees_with_rederive"``
    （判据用它证明"新内核读的确实是旧判定"）。

    **不抛异常**是刻意的：这是一条读历史文件的路径，一份 2026-10 的坏记录
    不该让调用方崩掉；读不出来时返回 ``code="insufficient"`` 且 reasons 说明。
    """
    try:
        quality, _meta, verdict, grade, ok = _record_from(rig_or_result)
    except Exception as exc:                                # noqa: BLE001
        return CalibQuality(code="insufficient", ok=False, forced_unusable=False,
                            metrics={}, reasons=("record_unreadable",),
                            original=f"{type(exc).__name__}: {exc}")

    reasons: list[str] = []
    code_source = "grade_from_record"

    if not grade and verdict:
        grade = _grade_from_verdict(verdict)
        if grade:
            reasons.append("legacy_grade_missing")
            code_source = "grade_from_verdict"

    if rederive and not grade:
        probe = rig_or_result
        if isinstance(probe, Mapping) or not hasattr(probe, "consistency"):
            probe = SimpleNamespace(consistency=quality.get("consistency"),
                                    board_area=_finite(quality.get("board_area")),
                                    err_left=_finite(quality.get("err_left")),
                                    err_right=_finite(quality.get("err_right")),
                                    warnings=[])
        derived = _rederive_chain_grade(probe, quality)
        if derived:
            grade = derived
            code_source = "grade_rederived_chain"
    elif rederive and grade and hasattr(rig_or_result, "consistency"):
        derived = _rederive_chain_grade(rig_or_result, quality)
        if derived and derived != grade:
            reasons.append("grade_disagrees_with_rederive")

    if grade and grade not in CODE_TO_LEGACY_GRADE.values():
        reasons.append("legacy_grade_unknown")
    if not grade and not verdict:
        reasons.append("no_grade_recorded")

    code = grade_code_of(grade)

    # ---- ok：有原值就用原值；旧记录不存 ok，按等级推出（并在 reasons 里说明）----
    if ok is None:
        ok = code in ("excellent", "usable", "marginal")
        reasons.append("ok_derived")
    if not ok:
        reasons.append("not_ok")

    # ---- forced_unusable：判定逻辑在 `stereo/record_plan.is_forced_unusable` ----
    from stereo.record_plan import is_forced_unusable     # 惰性：唯一判定口径
    forced = bool(is_forced_unusable(SimpleNamespace(quality=dict(quality))))
    if forced:
        reasons.append("forced_unusable")

    # ---- 数值口径的自查（只看数字与配置常量，不看中文）----
    metrics = _metrics_of(quality)
    from calib.stereo_calib import CalibConfig              # 门限的唯一产地
    cfg = CalibConfig()
    # 只有**记录里真有这个键**时才说"没测到"：整份记录只有 grade 时，
    # 报 8 条 `metric_not_finite` 是把"这份文件不存指标"说成"指标坏了"。
    for key in ("rms", "epipolar_rms", "board_area"):
        if key in quality and not math.isfinite(metrics.get(key, float("nan"))):
            reasons.append(f"metric_not_finite:{key}")
    area = metrics.get("board_area")
    if area is not None and math.isfinite(area) and area < cfg.min_board_area_for_good:
        reasons.append("board_area_below_good")
    if code == "marginal":
        reasons.append("below_target_precision")
    if isinstance(quality.get("consistency"), Mapping):
        reasons.append("cross_check_present")

    return CalibQuality(code=code, ok=bool(ok), forced_unusable=forced,
                        metrics=metrics, reasons=tuple(reasons),
                        original=verdict)


# --------------------------------------------------------------------------
# ② 单帧检查
# --------------------------------------------------------------------------
def check_frame(gray: Any, spec: Any = None, *,
                side: str = "frame", cfg: Any = None) -> FrameCheck:
    """一帧 -> ``FrameCheck``（旧实现里这些量算完就丢，只留一句 print）。

    ## 每个字段的口径（**别猜，这里写死**）

    ``mean_brightness``
        **整帧**灰度均值。与 `apps/record_stereo.py:398`
        （``float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())``）和
        `stereo.sync.brightness_series` **同一个表达式**；色图会先按
        ``cv2.COLOR_BGR2GRAY`` 转换，和旧路径完全一致。
        ⚠️ 它**不是** `BoardObservation.brightness`（后者只取角点像素），
        旧实现里那两个数同名不同义，这里只出口整帧那个（因为「平均亮度」
        那行、以及 `apps/_workbench.py:103` 的正则，用的都是它）。

    ``sharpness``
        `calib.board._finish()` 算的棋盘区 Laplacian 方差（`BoardObservation.sharpness`）。
        按 `calib/board.py:83-85` 的明示，它**随板大小漂移**，只能显示用；
        判定一律走 ``focus``（= sharpness × square_px），见下。

    ``board_area_ratio``
        角点凸包面积 / 画面面积（`BoardObservation.area_ratio`），
        与标定闸 `CalibConfig.min_board_area_for_good` 同口径。
        没检出棋盘时为 ``nan``（**不填 0**：0 是一个"测得的值"）。

    ## ``ok`` 是怎么算的（消费方应当能自己复现）

    只用**返回值里拿得到的**量 + `CaptureConfig` 的现成门限：

      1. 没检出棋盘                          -> False
      2. ``mean_brightness`` 不在 [min_brightness, max_brightness] -> False
      3. ``board_area_ratio`` 越界（*_area_ratio）                 -> False
      4. ``focus_gate(obs.focus, …)`` 不通过                        -> False

    刻意**不覆盖**：`margin_px`（贴边）、板区曝光（`obs.brightness`）、
    两路角点出身一致性 —— 前两个在返回类型里没有对应字段，第三个本质是**成对**
    判据，属 `calib.capture.AutoPairCollector.offer()` 的职责，抄到这里就是第二份实现。

    不抛异常：读不了图（None / 空 / 形状不对）就返回 ``ok=False`` +
    ``("frame_unreadable",)``。
    """
    cfg = cfg or _capture_config()
    try:
        import cv2
        import numpy as np

        from calib.board import BoardSpec, detect_board
    except Exception as exc:                                # noqa: BLE001
        return FrameCheck(side=side, mean_brightness=float("nan"),
                          sharpness=float("nan"), board_area_ratio=float("nan"),
                          ok=False, reasons=("dependency_unavailable",))

    if spec is None:
        spec = BoardSpec()

    frame = gray
    if frame is None:
        return FrameCheck(side=side, mean_brightness=float("nan"),
                          sharpness=float("nan"), board_area_ratio=float("nan"),
                          ok=False, reasons=("frame_unreadable",))
    frame = np.asarray(frame)
    if frame.size == 0 or frame.ndim not in (2, 3):
        return FrameCheck(side=side, mean_brightness=float("nan"),
                          sharpness=float("nan"), board_area_ratio=float("nan"),
                          ok=False, reasons=("frame_unreadable",))

    # 整帧亮度：**与旧实现同一个表达式**（record_stereo.py:398）
    mean_brightness = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()) \
        if frame.ndim == 3 else float(frame.mean())

    obs = detect_board(frame, spec, exhaustive=True)
    reasons: list[str] = []
    if not obs.found:
        reasons.append("board_not_found")
        return FrameCheck(side=side, mean_brightness=mean_brightness,
                          sharpness=float("nan"), board_area_ratio=float("nan"),
                          ok=False, reasons=tuple(reasons))

    if not (cfg.min_brightness <= mean_brightness <= cfg.max_brightness):
        reasons.append("too_dark" if mean_brightness < cfg.min_brightness
                       else "overexposed")
    if obs.area_ratio < cfg.min_area_ratio:
        reasons.append("board_too_far")
    elif obs.area_ratio > cfg.max_area_ratio:
        reasons.append("board_too_close")
    # 焦点判据用现成的 focus_gate（**绝对下限那两条**）：单帧没有"本组中位数"，
    # 相对判据在 `AutoPairCollector` 里，不在这里重写。
    can_focus, _why = _focus_gate(obs.focus, side=side, cfg=cfg)
    if not can_focus:
        reasons.append("focus_too_low")

    return FrameCheck(side=side, mean_brightness=mean_brightness,
                      sharpness=float(obs.sharpness),
                      board_area_ratio=float(obs.area_ratio),
                      ok=not reasons, reasons=tuple(reasons))


def _capture_config() -> Any:
    from calib.capture import CaptureConfig
    return CaptureConfig()


def _focus_gate(focus: float, *, side: str, cfg: Any) -> tuple[bool, str]:
    """调 `calib.capture.focus_gate` 的两条**绝对**判据（无组内中位数）。"""
    from calib.capture import focus_gate
    return focus_gate(float(focus), label=side, median_focus=float("nan"),
                      n_samples=0, min_ratio=cfg.min_focus_ratio,
                      floor=cfg.focus_floor, min_samples=cfg.focus_min_samples,
                      abs_min=cfg.min_sharpness)


# --------------------------------------------------------------------------
# ③ 成对取帧
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class OpenPairResult:
    """`open_pair` 的返回值：**成功与否都在这里，不靠异常也不靠 stdout**。

    ``source`` 是 `stereo.pair_source.PairSource` 实例（失败时 ``None``）；
    调用方用完必须 ``source.release()`` —— 拿相机的是它，不是本模块。
    """

    ok: bool
    code: str
    message: str = ""
    hint: str = ""
    source: Any = None
    events: tuple[PairEvent, ...] = ()
    #: 实际生效的取帧参数（高速预设会**改写** width/height/fps/exposure，
    #: 旧实现是直接写回 `args` 的 —— 这里改成显式返回，不碰调用方的对象）。
    applied: Mapping[str, Any] = field(default_factory=dict)

    def codes(self) -> tuple[str, ...]:
        """收到过的事件码（去重保序）。"""
        seen: list[str] = []
        for event in self.events:
            if event.code not in seen:
                seen.append(event.code)
        return tuple(seen)


@dataclass
class ParamShim:
    """`stereo.pair_source.from_args()` 认的最小参数对象。

    为什么不能直接传 `argparse.Namespace`：那是 **CLI 的形状**（库层不该反向
    依赖它），而且 `from_args` 会**写回** `args.exposure_us / width / height /
    fps`（`pair_source.py:1432-1437`）。用一个自有类，写回就落在这里的字段上，
    调用方的对象一个字节都不动。

    字段名**必须**与 `from_args` 的 `getattr` 对齐（那 17 个 `getattr` 是契约）：

        left right capture_api width height fps exposure_us high_speed pairing
        backup_camera backend left_video right_video left_dir right_dir
        auto_cameras timestamp_tolerance
    """

    left: Any = None
    right: Any = None
    capture_api: str = "opencv"
    width: int = 0
    height: int = 0
    fps: float = 0.0
    exposure_us: float = 0.0
    high_speed: bool = False
    pairing: str = "canary"
    backup_camera: int | None = None
    backend: str | None = None
    left_video: Any = None
    right_video: Any = None
    left_dir: Any = None
    right_dir: Any = None
    auto_cameras: bool = False
    timestamp_tolerance: float = 0.033

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in _SHIM_FIELDS}

    def applied(self) -> dict[str, Any]:
        """高速预设真正落地的四个值（旧实现的"写回"出口）。"""
        return {"width": int(self.width or 0), "height": int(self.height or 0),
                "fps": _finite(self.fps), "exposure_us": _finite(self.exposure_us),
                "high_speed": bool(self.high_speed)}


_SHIM_FIELDS: tuple[str, ...] = (
    "left", "right", "capture_api", "width", "height", "fps", "exposure_us",
    "high_speed", "pairing", "backup_camera", "backend", "left_video",
    "right_video", "left_dir", "right_dir", "auto_cameras",
    "timestamp_tolerance")


def open_pair(*, left: str, right: str, capture_api: str = "opencv",
              width: int = 0, height: int = 0, fps: float = 0.0,
              exposure_us: float = 0.0, high_speed: bool = False,
              pairing: str = "canary",
              on_event: Callable[[PairEvent], None] | None = None,
              backup_camera: int | None = None,
              backend: str | None = None) -> OpenPairResult:
    """按左右角色/编号打开一对帧源 —— `stereo.pair_source.from_args()` 的
    **无 Namespace、无 print** 版本。

    ## 怎么做到"不重写取帧"

    `from_args` 的全部输入都是 ``getattr(args, "...")``（15 个键，见
    `ParamShim`），全部输出是"一个 `PairSource` 或一个异常"，中间的进度
    全走 `print`。所以这里：

    1. 自己造一个 `ParamShim`（**不是** `argparse.Namespace`，调用方的对象
       不会被写回）；
    2. `with capture_prints(...)` 包住 `from_args` —— 把 `sys.stdout`
       换成行式缓冲，每写完一行就转成 `PairEvent`（`events.DEFAULT_RULES`）；
    3. 成功 -> ``ok=True`` + ``source``；异常 -> ``ok=False`` + ``code`` +
       ``failed`` 事件。**绝不让异常穿出本函数**：调用方要的是"能不能用"，
       不是"你自己去 try/except"。

    ## 事件码

    ``opening`` / ``opened`` / ``negotiated`` / ``fallback`` / ``warning`` /
    ``high_speed`` / ``auto_pick`` / ``backend`` / ``camera_info`` / ``pairing``
    / ``log``（兜底）/ ``failed``（本函数补发）。

    ## 硬约束

    不写 stdout / stderr：捕获到的行**只**进事件流。本模块里一个 print 都没有。
    """
    events: list[PairEvent] = []

    def forward(event: PairEvent) -> None:
        events.append(event)
        if on_event is not None:
            on_event(event)

    def feed(line: str) -> None:
        code, level = classify(line)
        forward(PairEvent(code=code, level=level, detail=line))

    shim = ParamShim(left=left, right=right, capture_api=capture_api,
                     width=int(width or 0), height=int(height or 0),
                     fps=float(fps or 0.0), exposure_us=float(exposure_us or 0.0),
                     high_speed=bool(high_speed), pairing=pairing,
                     backup_camera=backup_camera, backend=backend,
                     auto_cameras=(str(left).strip().lower() == "auto"
                                   or str(right).strip().lower() == "auto"))

    try:
        from stereo.pair_source import from_args        # 惰性：不拉 cv2 到 import 期
    except Exception as exc:                            # noqa: BLE001
        msg = f"取帧库不可用（{type(exc).__name__}: {exc}）"
        forward(PairEvent(code="failed", level="error", detail=msg))
        return OpenPairResult(
            ok=False, code="internal", message=msg,
            hint="python -c \"import cv2\" 确认 opencv 已装",
            applied=shim.applied(), events=tuple(events))

    # 事件必须**逐行**转：打开相机可能等几十秒（单台 MSMF 实测 29.8~51.4 s），
    # 一次性交付等于让调用方在整个等待期间没有任何进度。
    source = None
    error: BaseException | None = None
    try:
        with capture_prints(feed):
            source = from_args(shim)
    except BaseException as exc:                        # noqa: BLE001
        error = exc

    applied = shim.applied()
    if error is not None:
        message = str(error) or type(error).__name__
        forward(PairEvent(code="failed", level="error", detail=message,
                          data={"exception": type(error).__name__}))
        return OpenPairResult(
            ok=False, code=_classify_failure(error), message=message,
            hint=_hint_for(message), applied=applied, events=tuple(events))

    return OpenPairResult(ok=True, code="ok", message="", hint="",
                          source=source, applied=applied, events=tuple(events))


def _classify_failure(exc: BaseException) -> str:
    """异常 -> 稳定错误码（调用方据此决定"重试 / 换配置 / 报硬件"）。

    刻意**不**看中文文本：`RuntimeError` 在旧实现里同时用于"配置错"和
    "硬件打不开"，所以这里只按异常类型分档，具体原因仍在 ``message`` 里。
    """
    if isinstance(exc, (TimeoutError,)):
        return "timeout"
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return "bad_params"
    if isinstance(exc, (FileNotFoundError,)):
        return "not_found"
    if isinstance(exc, (RuntimeError, OSError)):
        return "hardware_unavailable"
    return "internal"


def _hint_for(message: str) -> str:
    """给"下一步能照做"的提示（**不看中文**，只看旧的固定英文/ASCII 词）。"""
    if "cv2" in message or "cv2." in message:
        return "python -c \"import cv2\" 确认 opencv 已装"
    return "python apps/tools/cameras.py list 看当前设备与端口；" \
           "或改用显式编号 ——left 0 --right 2（别把 PnP 位次当后端编号）"
