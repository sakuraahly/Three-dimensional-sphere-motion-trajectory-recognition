"""单目内参标定：一组棋盘图 → K/D → **带质量判定**的结果对象。

为什么单独一个模块（2026-10-27 计划书 §3.2）
--------------------------------------------
库里其实早就有单目内参标定的算法 —— ``calib/stereo_calib.py:641
calibrate_mono_points``（``cv2.calibrateCameraExtended``），chain 方法的左右两支
一直在用它。缺的是三样东西：

1. **对外的契约**：那个函数返回裸 ``dict``，没有质量判定，谁调都得自己判"这组图够不够"；
2. **可保存**：没有 ``MonoCalib`` 这种带 schema 的对象，也就没有文件格式；
3. **可解释**：内参标定最常见的失败是"图不够/板没摆开"，而裸 ``dict`` 只会给一个
   好看的 RMS —— 这正是 ``AGENTS.md`` 反复警告的"**RMS 好看就通过**"。

所以本模块的产出不是"一个 K、D"，是**一个敢不敢用的结论**。

质量判定（缺一不可，全在这里定义，界面与报告都读同一份）
--------------------------------------------------------
========================================  =========  ======================================
判据                                      阈值       为什么
========================================  =========  ======================================
``rms_px``                                ≤ 0.5 px   正常水平，超过就在报告里警告一行
``rms_px``                                ≤ 0.8 px   硬上限，与双目 ``ok_rms`` 同一个数
留一法 ``fx`` 极差 ÷ 中位 ``fx``          ≤ 3%       深度误差 1:1 跟着 fx 走，飘了别做定量
留一法 ``fx`` 极差 ÷ 中位 ``fx``          ≤ 8%       硬上限，超过判"焦距定不出来"
有效视角数                                ≥ 8        少于 8 个姿态时 ``fy`` 与畸变系数不可辨
姿态覆盖（板中心落在 5 个区域里的数）      ≥ 4/5      全挤在画面中央会让畸变系数失真
每张的板占比                              ≥ 1.2%     太小 = 角点定位不准（与采集端同源）
========================================  =========  ======================================

**判定分两条线，各自回答一个不同的问题**（2026-10-29 重定，见下方"为什么 RMS 让位"）：

1. **RMS 回答"角点对齐得好不好"** —— 它只说明重投影残差，**不说明焦距能不能定出来**。
   所以它只分三档：≤0.5 干净、0.5~0.8 报告里警告、>0.8 拒。
2. **留一法 fx 极差回答"这组图能不能定出焦距"** —— 这才是单目真正该守的线：
   ``Z = f·D/(2r)``，fx 的相对误差 **1:1** 变成测深误差。
   所有姿态都近似正对时，fx 与距离互相抵消，**RMS 可以低到 0.5 而 fx 错一倍**。

**不够就抛 ``MonoCalibError``，不返回"勉强能用"的结果** —— 沿用项目既有的
"不可用不得保存"口径（``calib/stereo_calib.py`` 的 verdict 一脉）。
"""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from .board import BoardSpec, detect_board
from .capture import CaptureConfig
from .stereo_calib import CalibConfig, calibrate_mono_points

__all__ = [
    "MonoCalib", "MonoCalibError", "MonoFields", "QUALITY",
    "calibrate_mono", "save_mono", "load_mono", "derive_roi_mono",
    "report_text", "apply_to",
    "session_label", "session_id", "camera_note", "CAMERA_SOURCES",
    "SCHEMA", "VERSION",
]

#: 畸变系数的**列表字段名**。单目产物在不同工具/不同时期里用过这四种写法，
#: 读取方一律按这个顺序认（``dist`` 是本模块自己的落盘名）。
DIST_KEYS = ("dist", "distortion", "D", "dist_coeffs")

#: 扁平畸变字段与 ``dist`` 列表下标的一一对应。
_DIST_FLAT = ("k1", "k2", "p1", "p2", "k3")

SCHEMA = "sphere-mono-calibration"
VERSION = 1

#: ``camera_source`` 的取值集合（机器可读枚举）：写进 JSON 供脚本比较，
#: 报告再把它翻成人话（见 :func:`report_text`）。不在集合里的一律落 "unknown"。
CAMERA_SOURCES = ("identity", "role-only", "unknown")

#: 质量门限的**唯一来源**（界面显示、报告文字、测试断言都从这里读）。
QUALITY = {
    # RMS 只分档，不单独否决。上限 0.8 与双目路径的 ``CalibConfig.ok_rms = 0.80``
    # **对齐同一个数**：单目凭什么比双目更严？双目都在 0.8 收工，单目原先把 0.5
    # 当否决线，纯粹是抄来的数字，没有依据（实测批次 4：RMS 0.587 但留一法 fx
    # 只飘 2.8%，比"通过"的批次 2 的 5.1% 还稳 —— 这条门限一直在误杀）。
    "rms_px_warn": 0.5,
    "rms_px_max": 0.8,
    # 单目真正该守的硬判据：留一法 fx 极差 ÷ 中位 fx。
    # 3% 是从"深度误差预算"反推的：0.6 m 处 ±7 mm 的预算 = 1.2%，3% 已经吃掉
    # 两倍半；8% 是"再差就不该拿它做定量"的线（8% 在 0.6 m 就是 48 mm）。
    "fx_spread_warn": 0.03,
    "fx_spread_max": 0.08,
    "min_views": 8,
    # 板面积门限与采集端**同源**（``CaptureConfig.min_area_ratio`` = 1.2%）。
    # 一开始这里自己写了 3%，结果采集端明明收下的图在标定端被判"板太小" ——
    # 同一概念两处门限，正是项目最忌讳的那种"第二份真相"。
    "min_area_ratio": float(CaptureConfig.min_area_ratio),
    "min_regions": 4,
    "regions_total": 5,
}

#: 留一法的时间预算。**判据再好，不能把一次标定从 5 秒拖成 5 分钟。**
#: 依据（2026-10-29 实测，15 张 1920×1080）：读图+检测角点约 5.4 s（357 ms/张，
#: 全分辨率 SB 检测是主要成本），单次求解约 50 ms。所以逐张留一（15 次求解）
#: 只多 0.7 s。真正的风险是"图越收越多"：60 张时单次求解 145 ms、检测 21 s，
#: 60 次求解要 8.4 s —— 仍可接受，但再翻几倍就会逼近 30 s，因此留两条闸。
LOO_BUDGET_S = 12.0        # 留一法自己的绝对上限（总耗时仍要 < 30 s）
LOO_EXTRA_RATIO = 2.0      # 相对上限：额外耗时 ≤ 原耗时×2（总 ≤ 原来的 3 倍）

#: 会话切分阈值：按文件名毫秒时间戳排序后，相邻两张间隔**超过**它就算两次采集。
#: 依据（2026-10-29 实测本机 4 批数据）：
#:   · 一次采集 15 张的时间跨度 = 34~57 s（四批分别 57/38/36/34 s）；
#:   · 两次采集之间人要挪板、改参数、重开程序，实测间隔 134 s / 183 s；
#: 60 s 落在"同一趟最慢也不超过"与"两趟最快也不低于"之间。
#: **为什么不用 `_capture.json` 判会话**：它每次采集都被覆盖，目录里只剩最后一次，
#: 拿它切会话等于把历史抹掉 —— 而"这个目录混了几次采集"恰恰是要查清的事。
SESSION_GAP_S = 60.0


class MonoCalibError(ValueError):
    """这组图**不可用**（不是"程序跑挂了"）。

    携带 ``rejected``（逐图拒收原因），这样界面能直接告诉用户"哪几张不行、为什么"，
    而不是只说一句"标定失败"。
    """

    def __init__(self, message: str, rejected: Sequence[tuple[str, str]] = ()) -> None:
        super().__init__(message)
        self.rejected = list(rejected)


@dataclass(frozen=True)
class MonoCalib:
    """一次单目内参标定的结果。

    字段与 ``config/mono_calibration.json`` 一一对应；``K``/``D`` 是派生属性，
    不重复存（避免"文件里一份、对象里一份"两处真相）。
    """

    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0
    rms_px: float = 0.0
    image_size: tuple[int, int] = (0, 0)
    board: dict = field(default_factory=dict)
    per_view_rms: tuple[float, ...] = ()
    pose_coverage: dict = field(default_factory=dict)
    views: int = 0
    #: 被剔除的离群观测（文件名, 该张的 RMS）。**必须写进报告**：
    #: "剔了几张、为什么"是标定结果的一部分，不能悄悄丢数据。
    outliers: tuple[tuple[str, float], ...] = ()
    #: 留一法 fx 极差 ÷ 中位 fx（**小数**，0.028 = 2.8%）。判据直接读它。
    #: ``< 0`` 表示"没算"（视角太少，去掉一张就不够解算）。
    #: 老 json 里没有这个键 —— 默认 0.0 会读成"非常稳"，所以 from_dict 里
    #: 缺键时显式落 -1（见 ``_missing``）。
    fx_spread: float = 0.0
    #: 留一法是**逐张**还是**按区域**做的（"每张" / "按区域" / ""）。
    #: 两种模式算的是同一个量（fx 极差 ÷ 中位 fx），但"按区域"看不到区域内
    #: 单张坏图的影响，所以这个标识必须写进报告，不能让人以为是逐张。
    fx_spread_mode: str = ""
    #: 这批图是哪台相机拍的，**只放标识**（机器可读，配置里要能 diff/比较）：
    #: ``"aoni webcam A25 left | 0"`` 或 ``"left"`` 或 ``""``。
    #: **角色名不是身份**：``config/cameras.json`` 里 ``left`` 指向的设备可以换、
    #: 也可以离线后回退到别的索引（实测同一批 61 张 fx 在 1268~1457 之间差 15%，
    #: 却查不出是哪台拍的 —— 就是边车只记了 "left" 的代价）。
    camera: str = ""
    #: ``camera`` 的**可信度**（枚举，机器可读）：``identity`` = 有设备名+设备号，
    #: 能核对到物理设备；``role-only`` = 只有角色名，查不到是哪台；
    #: ``unknown`` = 连角色名都没有。
    #: 中文说明只进报告、不进配置 —— 配置存事实，报告讲人话。
    camera_source: str = "unknown"
    #: 工业相机（GenTL / USB3 Vision）的 **serial**。GenTL 设备没有 OpenCV 编号，
    #: serial 就是它的身份；写进 JSON 才能回答"这份内参是哪台相机标的"。
    #: OpenCV 相机留空串。
    camera_serial: str = ""
    #: 相机型号（如 ``Hikrobot MV-CS004-10UC``），只做记录，不参与判定。
    camera_model: str = ""
    #: 设备的**稳定身份**（USB instance id，来自边车 `camera_identity` 或
    #: `config/cameras.json` 的 roles）。2026-11-08 加：只有 `camera="left"` 时，
    #: 换一台相机到 left 角色会静默沿用旧 fx（实测 15% 偏差无从归因）。
    #: 空串 = 老标定没绑定；读取方必须据此显式提示"请重标"，不许当合格。
    device_identity: str = ""
    created_at: str = ""
    source_dir: str = ""
    #: 每个视角的角点来自谁与张数（整板 SB / 局部鞍点格网）。
    #: 为什么必须记：满屏/裁切无白边的棋盘会让 SB 拒检，自动降级后若报告里
    #: 看不出"这次有几张是局部格网"，用户会把降级结果当成整板结果用（2026-12-06）。
    detectors: dict = field(default_factory=dict)
    #: 降级提示（人话）。只有发生降级或拒检时才非空，报告与 JSON 都写。
    detector_note: str = ""
    quality_warnings: tuple[str, ...] = ()
    user_adopted: bool = False

    # ---------- 派生 ----------
    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]], dtype=np.float64)

    @property
    def D(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3],
                        dtype=np.float64)

    @property
    def has_distortion(self) -> bool:
        """五个系数全 0 等于"没有畸变"，此时去畸变是空操作（不必白算）。"""
        return bool(np.any(np.abs(self.D) > 1e-12))

    def report(self) -> str:
        """人可读报告。也提供模块级 :func:`report_text` —— 两种写法都对，
        因为调用方直觉上会写 ``calib.report()``。"""
        return report_text(self)

    def to_dict(self) -> dict:
        dist = [float(self.k1), float(self.k2), float(self.p1),
                float(self.p2), float(self.k3)]
        return {
            "schema": SCHEMA,
            "version": VERSION,
            "fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
            "k1": self.k1, "k2": self.k2, "p1": self.p1, "p2": self.p2,
            "k3": self.k3,
            # 列表与扁平两份**同时写**：老的读取方（按 k1…k3 读）与新的
            # 归一化读取方（`load_mono` 优先认 dist）都能拿到全量。
            # 少写一份就得让某一方去猜另一份的顺序，那是第二份真相。
            "dist": dist,
            "rms_px": self.rms_px,
            # `usable` / `grade` 是**给人看也给人判**的两个键：读取方不必知道
            # 门限是多少就能回答"这份能不能用"（门限本身仍只有 QUALITY 一份）。
            "usable": bool(self.usable),
            "grade": self.grade,
            "image_size": list(self.image_size),
            "board": dict(self.board),
            "per_view_rms": list(self.per_view_rms),
            "pose_coverage": dict(self.pose_coverage),
            "views": self.views,
            "outliers": [{"name": n, "rms_px": r} for n, r in self.outliers],
            "fx_spread": self.fx_spread,
            "fx_spread_mode": self.fx_spread_mode,
            "camera": self.camera,
            "camera_source": self.camera_source,
            "camera_serial": self.camera_serial,
            "camera_model": self.camera_model,
            "device_identity": self.device_identity,
            "created_at": self.created_at,
            "source_dir": self.source_dir,
            "detectors": dict(self.detectors),
            "detector_note": self.detector_note,
            "quality": ({**QUALITY, "usable": True, "user_adopted": True,
                         "forced_override": True, "forced_unusable": False,
                         "original_verdict": "；".join(self.quality_warnings),
                         "warnings": list(self.quality_warnings),
                         "verdict": "用户强制采用（已保留原始告警）"}
                        if self.user_adopted else dict(QUALITY)),
            "user_adopted": self.user_adopted,
        }

    @property
    def usable(self) -> bool:
        """这份结果能不能用：**与本模块的两条判据同源**（不要另写一份口径）。

        只有 ``calibrate_mono`` 通过判定才会返回对象，所以"存在即可用"；
        但 ``grade`` 必须能表达"可用 / 不可用"，因为落盘文件要与
        ``--axial-pairs`` 产物（同样是 ``grade="可用"``）对齐。
        """
        return self.user_adopted or self.grade != "不可用"

    @property
    def grade(self) -> str:
        """质量档位（与 ``MonoCalib.usable`` 一一对应，供配置与报告读）。"""
        return "可用" if (self.rms_px <= QUALITY["rms_px_max"]
                          and (self.fx_spread < 0
                               or self.fx_spread <= QUALITY["fx_spread_max"])) \
            else "不可用"

    @classmethod
    def from_dict(cls, raw: dict) -> "MonoCalib":
        if not isinstance(raw, dict):
            raise MonoCalibError(f"标定文件必须是对象，收到 {type(raw).__name__}")
        if raw.get("schema") not in (None, SCHEMA):
            raise MonoCalibError(f"不是单目标定文件（schema={raw.get('schema')!r}）")

        def _f(key: str, default: float = 0.0) -> float:
            v = raw.get(key, default)
            return float(v) if isinstance(v, (int, float)) else default

        # 畸变一律走 `_dist_of_raw`：扁平（k1…k3）与列表（dist/D/distortion）
        # 两种写法都认，且顺序只有一处定义。以前这里只读扁平键，于是
        # "只写了 dist 的文件"读回来畸形系数全 0 —— 去畸变静默变成空操作。
        dist = _dist_of_raw(raw)
        size = raw.get("image_size") or [0, 0]
        return cls(
            fx=_f("fx"), fy=_f("fy"), cx=_f("cx"), cy=_f("cy"),
            k1=dist[0], k2=dist[1], p1=dist[2], p2=dist[3], k3=dist[4],
            rms_px=_f("rms_px"),
            image_size=(int(size[0]), int(size[1])) if len(size) >= 2 else (0, 0),
            board=dict(raw.get("board") or {}),
            per_view_rms=tuple(float(x) for x in (raw.get("per_view_rms") or [])
                               if isinstance(x, (int, float))),
            pose_coverage=dict(raw.get("pose_coverage") or {}),
            views=int(raw.get("views") or 0),
            outliers=tuple((str(o.get("name") or ""), float(o.get("rms_px") or 0.0))
                           for o in (raw.get("outliers") or [])
                           if isinstance(o, dict)),
            # 缺键必须落 -1（"没算过"）。落 0.0 等于谎报"fx 一点都没飘"，
            # 而老 json 恰恰全都没有这个键 —— 这种"默认值恰好是最乐观值"的坑，
            # 本项目踩过一次（`s²` 那次），所以这里显式区分"没算"与"算出来是 0"。
            fx_spread=(_f("fx_spread")
                       if isinstance(raw.get("fx_spread"), (int, float)) else -1.0),
            fx_spread_mode=str(raw.get("fx_spread_mode") or ""),
            camera=str(raw.get("camera") or ""),
            # 缺键落 "unknown"（不是 ""）：老 json 里既没有 camera 也没有来源，
            # 说"不知道"才是真话；落 "" 会变成一个既非枚举值又像个合法空值的坑。
            camera_source=(str(raw.get("camera_source") or "unknown")
                           if raw.get("camera_source") in CAMERA_SOURCES
                           else "unknown"),
            camera_serial=str(raw.get("camera_serial") or ""),
            camera_model=str(raw.get("camera_model") or ""),
            device_identity=str(raw.get("device_identity") or ""),
            created_at=str(raw.get("created_at") or ""),
            source_dir=str(raw.get("source_dir") or ""),
            detectors=dict(raw.get("detectors") or {}),
            detector_note=str(raw.get("detector_note") or ""),
            quality_warnings=tuple(str(x) for x in
                                   (raw.get("quality") or {}).get("warnings", [])),
            user_adopted=bool(raw.get("user_adopted") or
                              (raw.get("quality") or {}).get("user_adopted")),
        )


# --------------------------------------------------------------------------- #
# 几何小工具
# --------------------------------------------------------------------------- #
def _object_points(spec: BoardSpec) -> np.ndarray:
    """棋盘角点的 3D 坐标（z=0 平面，单位任意 —— 内参标定里它只定尺度）。

    用**毫米**与 ``square_mm`` 一致；单目内参本身与尺度无关，但保持与双目一致
    能省掉一次"这里单位是什么"的疑问。
    """
    xs, ys = np.meshgrid(np.arange(spec.cols, dtype=np.float32),
                         np.arange(spec.rows, dtype=np.float32))
    pts = np.zeros((spec.cols * spec.rows, 3), np.float32)
    pts[:, 0] = xs.ravel() * spec.square_mm
    pts[:, 1] = ys.ravel() * spec.square_mm
    return pts


def _partial_board_from_lattice(
    gray: np.ndarray, spec: BoardSpec, image_size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, dict]:
    """整板 SB 拒检时，用**这一帧专属**的鞍点格网代替整板观测。

    为什么能这么做（2026-12-06）：张正友单目标定 ``cv2.calibrateCamera`` 原生
    支持**逐帧不同的物体点数组**，不需要跨帧共享同一块物理板中心。棋盘铺满
    画面、或裁切后没有白边时 ``findChessboardCornersSB`` 必然拒检（它靠外圈
    背景定位角点序列），但角点本身还在 —— ``detect_saddle_lattice`` 能把它们
    长成 2D 整数格网 ``ij``。取 ``obj_i = (ij - ij.mean(axis=0)) * square_mm``
    （减均值只平移原点，由每帧自己的 ``tvec`` 吸收，不影响内参）即可参与求解。

    Returns
    -------
    ``(obj_i, uv, meta)``
        ``obj_i`` 为 ``(M,3) float32``（z=0），``uv`` 为对应的亚像素坐标，
        ``meta`` 含 ``area_ratio`` / ``focus`` / ``center`` / ``grid``。
    Raises
    ------
    ValueError
        不是有效 2D 整数格网、角点不足 25、格网步长不连续、覆盖过小。
    """
    # 惰性 import：subgrid_axial 顶层会拉起 scipy（约 1 s），整板能检出的
    # 常规单目标定不该为降级路径背这份成本。
    from .subgrid_axial import detect_saddle_lattice

    ij, uv = detect_saddle_lattice(gray)
    ij = np.asarray(ij)
    uv = np.asarray(uv, np.float64)
    if ij.ndim != 2 or ij.shape[1] != 2 or len(ij) < 25:
        raise ValueError(f"局部格网只有 {len(ij)} 个角点（需要 ≥ 25）")
    if len(np.unique(ij[:, 0])) < 5 or len(np.unique(ij[:, 1])) < 5:
        raise ValueError("局部格网不是有效的二维整数格网（行/列都不足 5）")
    if not np.isfinite(uv).all():
        raise ValueError("局部格网角点含非有限坐标")

    # 裁掉最外一圈：局部裁切的边界格子被 NMS margin / cornerSubPix 窗口截断，
    # 那里检出的"角点"其实是内侧一格的鞍点，却被 BFS 记成外侧格号 —— 实测
    # 最外圈物体点偏 0.2 格（约 10 px），整体 RMS 从 0.18 涨到 3.2 px 且
    # 焦距跟着偏。裁掉后配对 100% 正确；只有裁完还剩 ≥ 25 点、行列仍 ≥ 5
    # 才裁，避免小格网被裁空。
    imin, imax = int(ij[:, 0].min()), int(ij[:, 0].max())
    jmin, jmax = int(ij[:, 1].min()), int(ij[:, 1].max())
    if imax - imin >= 6 and jmax - jmin >= 6:
        keep = ((ij[:, 0] > imin) & (ij[:, 0] < imax)
                & (ij[:, 1] > jmin) & (ij[:, 1] < jmax))
        if int(keep.sum()) >= 25:
            ij, uv = ij[keep], uv[keep]

    # 步长连续性：BFS 用局部步长生长，断格/串行会让相邻格点的像素间距突变，
    # 物体点就会和错误的像素点配对 —— 这种错在 RMS 上未必看得出来。
    lookup = {(int(a), int(b)): k for k, (a, b) in enumerate(ij)}
    steps: list[float] = []
    for di, dj in ((1, 0), (0, 1)):
        for (a, b), k in lookup.items():
            j2 = lookup.get((a + di, b + dj))
            if j2 is not None:
                steps.append(float(np.linalg.norm(uv[j2] - uv[k])))
    if not steps:
        raise ValueError("局部格网没有相邻点")
    med_step = float(np.median(steps))
    if (med_step <= 0 or min(steps) < 0.4 * med_step
            or max(steps) > 2.5 * med_step):
        raise ValueError(
            f"局部格网步长不连续（{min(steps):.1f}~{max(steps):.1f} px，"
            f"中位 {med_step:.1f}）")

    hull = cv2.convexHull(uv.astype(np.float32))
    area = float(cv2.contourArea(hull) / float(image_size[0] * image_size[1]))
    if area < QUALITY["min_area_ratio"]:
        raise ValueError(
            f"局部格网覆盖太小（{area:.1%}，至少 {QUALITY['min_area_ratio']:.0%}）")

    # 与 board._sharpness 同口径（尺度无关的 focus = sharpness × 格子像素数），
    # 仅作报告；focus 在单目标定里不参与门限（见 BoardObservation 注释）。
    x0, y0 = int(uv[:, 0].min()), int(uv[:, 1].min())
    x1, y1 = int(uv[:, 0].max()) + 1, int(uv[:, 1].max()) + 1
    roi = gray[max(0, y0 - 4):min(gray.shape[0], y1 + 4),
               max(0, x0 - 4):min(gray.shape[1], x1 + 4)]
    sharp = float(cv2.Laplacian(roi, cv2.CV_64F).var()) if roi.size >= 100 else 0.0

    obj3 = np.zeros((len(ij), 3), np.float32)
    obj3[:, :2] = (ij - ij.mean(axis=0)).astype(np.float32) * spec.square_mm
    return obj3, uv, {
        "area_ratio": area,
        "focus": sharp * med_step,
        "center": (float(uv[:, 0].mean()), float(uv[:, 1].mean())),
        "grid": {"cols": int(ij[:, 0].max() - ij[:, 0].min() + 1),
                 "rows": int(ij[:, 1].max() - ij[:, 1].min() + 1)},
    }


def _detect_one_image(
    item: tuple[Path, np.ndarray, tuple[int, int], BoardSpec],
) -> tuple:
    """一帧的完整检测：整板 SB → 失败则降级局部鞍点格网。

    纯帧级独立计算，OpenCV 在 C++ 侧释放 GIL，因此可以在线程池里并行跑，
    结果与原串行循环**逐位相同**。返回
    ``(reject_reason, detector, pts, obj_i, extra)``；``reject_reason`` 非空
    表示这一帧被拒，其余字段为 ``None``。整板帧的 ``obj_i`` 为 ``None``，
    由调用方统一填共享 ``objp``（局部帧才有自己专属的物体点）。
    """
    p, gray, size, spec = item
    if gray is None or getattr(gray, "size", 0) == 0 or getattr(gray, "ndim", 0) != 2:
        return ("图像为空或维度不支持（需要二维灰度图）", None, None, None, None)
    if np.issubdtype(gray.dtype, np.floating) and not np.all(np.isfinite(gray)):
        return ("图像含非有限值（NaN/Inf）", None, None, None, None)
    obs = detect_board(gray, spec)
    if obs.found and obs.corners is not None:
        if obs.area_ratio < QUALITY["min_area_ratio"]:
            return (f"板太小（占画面 {obs.area_ratio:.1%}，"
                    f"至少要 {QUALITY['min_area_ratio']:.0%}）",
                    None, None, None, None)
        pts = obs.corners.reshape(-1, 2).astype(np.float64)
        return (None, obs.detector or "sb", pts, None,
                {"area_ratio": float(obs.area_ratio),
                 "focus": float(obs.focus)})
    # 整板拒检（铺满画幅 / 裁切无白边）→ 自动降级到局部鞍点格网。
    # 失败要说清两级原因，不许只写"没检出棋盘"，否则用户以为图全废了。
    try:
        obj_i, pts, extra = _partial_board_from_lattice(gray, spec, size)
    except (ValueError, cv2.error) as exc:
        # 两级的失败原因都要说清（局部格网失败原因在 exc 里）。
        return (f"整板没检出（{obs.note or '未知原因'}），"
                f"局部格网也不可用（{exc}）", None, None, None, None)
    return (None, "partial_subgrid", pts, obj_i, extra)


def _region_index(cx: float, cy: float, w: int, h: int) -> int:
    """板中心落到 5 个区域里的哪一个（0..4；无角点/尺寸非法才返回 -1）。

    2026-11-08 改：**3×3 九个格子全部有归属**。原来只认四角 + 正中央，
    四个「边中点」格子返回 -1 被静默丢弃；真机 `outputs/chain_frames/left`
    前 60 张里 **38 张（63%）** 落在边中点 —— 板每张都检出了，HUD 却
    一个格子都不亮。用户说的「中间拍不到」其实是「程序没给这一张算区域」。

    现在按板中心到五个区域锚点的**归一化欧氏距离**取最近的一个：
    0/1/2/3 锚在四角格中心，4 锚在正中央。五区编号、每区需几张、
    至少几区、HUD 五格这些口径一个都不改，只是不再有"白拍"的格子。
    """
    if w <= 0 or h <= 0:
        return -1
    # 4 放在第一个：极少数"到三个锚点完全等距"的点归中央，避免偏袒 0 号角。
    anchors = ((4, 0.5, 0.5), (0, 1 / 6, 1 / 6), (1, 5 / 6, 1 / 6),
               (2, 1 / 6, 5 / 6), (3, 5 / 6, 5 / 6))
    x, y = float(cx) / w, float(cy) / h
    return min(anchors, key=lambda a: (x - a[1]) ** 2 + (y - a[2]) ** 2)[0]


# --------------------------------------------------------------------------- #
# 会话切分（"这个目录是几次采集？"）
# --------------------------------------------------------------------------- #
#: 文件名里的 13 位毫秒时间戳（``shot_03_1793272978741.png``）。要求前后不是数字，
#: 免得把 15 位的纳秒串或 10 位秒级串截错。
_TS_RE = re.compile(r"(?<!\d)(\d{13})(?!\d)")


def _view_timestamp(path: Path) -> int | None:
    """从文件名里取毫秒时间戳；取不到返回 None（= 归入"未知"组）。"""
    m = _TS_RE.search(path.stem)
    return int(m.group(1)) if m else None


def session_label(ts_ms: int) -> str:
    """会话的**人读**标签：``2026-10-28 14:54``。"""
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts_ms / 1000.0))


def session_id(ts_ms: int) -> str:
    """会话的**可复制**编号（``--session`` 的取值）：``20261028-1454``。"""
    return time.strftime("%Y%m%d-%H%M", time.localtime(ts_ms / 1000.0))


def _split_sessions(paths: Sequence[Path]) -> tuple[list[dict], list[Path]]:
    """按毫秒时间戳把图分成"采集会话"，返回 (会话列表, 没有时间戳的图)。

    会话 = 按时间排序后相邻间隔 ≤ :data:`SESSION_GAP_S` 的一段。每条记录
    ``{start_ts, last_ts, paths}``，路径保持时间升序（标定结果不该依赖文件名顺序）。
    """
    stamped: list[tuple[int, Path]] = []
    unknown: list[Path] = []
    for p in paths:
        t = _view_timestamp(p)
        if t is None:
            unknown.append(p)
        else:
            stamped.append((t, p))
    stamped.sort(key=lambda tp: tp[0])
    sessions: list[dict] = []
    for t, p in stamped:
        if sessions and (t - sessions[-1]["last_ts"]) <= SESSION_GAP_S * 1000.0:
            sessions[-1]["paths"].append(p)
            sessions[-1]["last_ts"] = t
        else:
            sessions.append({"start_ts": t, "last_ts": t, "paths": [p]})
    return sessions, unknown


def _session_table(sessions: Sequence[dict], per_line: int = 2) -> str:
    """会话清单（每行 ``per_line`` 条），供拒绝信息与命令行报告共用。"""
    items = [f"{session_label(s['start_ts'])}  {len(s['paths']):2d} 张"
             for s in sessions]
    return "\n".join("  " + "    ".join(items[i:i + per_line])
                     for i in range(0, len(items), per_line))


def _pick_session(paths: Sequence[Path], session: str | None) -> list[Path]:
    """决定**这次标定用哪些图**：多会话默认拒，``--session`` 显式选一次。

    为什么默认拒（2026-10-29 实测，这不是理论风险）：``outputs/mono_calib_frames``
    里躺着 4 次采集、跨两天。60 张混着标 → fx=1369、留一法只有 **1.8%**（"看起来
    很稳"），而分批真实值是 1268/1268/1380/1388 —— **同一台机器上差 15%**。
    混标之所以"稳"，是因为它把 4 组不同的位姿混成一个大样本，抖动被平均掉了；
    这种"稳"是假的，它掩盖的正是要查的差异。

    没有时间戳的图归入"未知"组，任何选择都带上它 —— 它们无法归属，静默丢掉
    等于悄悄少算数据（本项目对"悄悄丢数据"的规矩是必须报告）。
    """
    sessions, unknown = _split_sessions(paths)
    if not sessions:                          # 全都解析不出时间戳：无从判断
        return list(paths)

    if session is None:
        if len(sessions) == 1:
            return list(sessions[0]["paths"]) + unknown
        extra = (f"\n  另外还有 {len(unknown)} 张没时间戳的图（会一起算进去）"
                 if unknown else "")
        raise MonoCalibError(
            f"这个目录里有 {len(sessions)} 次采集（不是一次）：\n"
            + _session_table(sessions) + extra + "\n"
            "  混在一起标会得到一个「看起来稳」的焦距（本机实测：60 张混标 "
            "fx=1369、留一法只有 1.8%），\n"
            "  但它们是不同时间、可能不同相机拍的，分批真实值在 1268~1457 之间差 15%。\n"
            f"  请选一次来标：--session last（最近一次）或 "
            f"--session {session_id(sessions[-1]['start_ts'])}")

    want = str(session).strip().lower()
    if want in ("last", "latest", "最近", "最新"):
        return list(sessions[-1]["paths"]) + unknown
    for s in sessions:
        sid = session_id(s["start_ts"])
        full = time.strftime("%Y%m%d-%H%M%S",
                             time.localtime(s["start_ts"] / 1000.0))
        if want == sid or full.startswith(want) or sid.startswith(want):
            return list(s["paths"]) + unknown
    raise MonoCalibError(
        f"没找到会话 {session!r}。这个目录里有 {len(sessions)} 次采集：\n"
        + _session_table(sessions)
        + f"\n  可用 --session last 或 --session {session_id(sessions[-1]['start_ts'])}")


# --------------------------------------------------------------------------- #
# 标定
# --------------------------------------------------------------------------- #
#: OpenCV 内部线程数的全局互斥：见 `_deterministic_opencv()`。
_CV_THREAD_LOCK = threading.RLock()


@contextmanager
def _deterministic_opencv():
    """临时把 OpenCV 内部线程数压到 1，保证标定求解逐位可复现。

    为什么必须这样做（2026-12-15 实测）：OpenCV 5 的
    ``cv2.calibrateCameraExtended`` 内部有 parallel_for 归约，16 线程下
    同一组角点连续两次调用得到的 ``fx`` 末位会变（1e-13 量级，RMS 同样），
    不满足"同一输入结果逐位相同"的可复现要求；``setNumThreads(1)`` 后
    重复调用与串行/并行折结果逐位一致。外层 ``ThreadPoolExecutor`` 已经
    在视图/折之间并行，不需要 OpenCV 再在每个调用内部开线程。
    用全局锁避免两个并发标定互相把线程数改回去；嵌套调用由 RLock 保护。
    """
    with _CV_THREAD_LOCK:
        try:
            prev = int(cv2.getNumThreads())
        except Exception:       # pragma: no cover - 桩/精简构建
            prev = 1
        changed = prev != 1
        if changed:
            try:
                cv2.setNumThreads(1)
            except Exception:   # pragma: no cover
                changed = False
        try:
            yield
        finally:
            if changed:
                try:
                    cv2.setNumThreads(prev)
                except Exception:   # pragma: no cover
                    pass


def _leave_one_out_fx(objp: np.ndarray | Sequence[np.ndarray],
                      imgpoints: Sequence[np.ndarray],
                      image_size: tuple[int, int], cfg: CalibConfig, *,
                      region_of_view: Sequence[int], names: Sequence[str],
                      elapsed: float, t_solve: float
                      ) -> tuple[float, str, float, float]:
    """留一法：每次去掉一组视图重标，返回 fx 的（极差÷中位 fx, 模式, 最小, 最大）。

    为什么是这条而不是 RMS
    ----------------------
    单目测深 ``Z = f·D/(2r)``：**fx 的相对误差 1:1 就是深度误差**。而 RMS 是
    "所有角点的重投影残差"，它与 fx 能不能定出来**几乎不相关** —— 实测 2026-10-29
    的 4 批真实数据里，RMS 0.587 那批 fx 只飘 2.8%（比被判"通过"的 0.269 批的
    5.1% 还稳），RMS 0.269 那批反而飘 5.1%。拿 RMS 当否决线，挡的是错的人。

    为什么是"去掉一张"而不是只用残差
    --------------------------------
    焦距-距离歧义（所有姿态近似正对时 f 与 z 互相抵消）**在残差上完全看不出来**：
    残差小、内参可以错一倍。去掉一张重标，把"同一物理量在数据轻微变化下的抖动"
    暴露出来 —— 这才是"定得住 / 定不住"的直接证据。

    两种模式，同一个定义
    --------------------
    极差 ÷ 中位 fx，逐张与按区域**算的是同一个量**，不许出现两种口径。
    退化到按区域时少看到的是："某个区域内单张坏图"的影响会被同区域其它图摊平，
    所以它对"局部坏图"不敏感（对"整体姿态太相似"仍然敏感，那才是主要目标）。

    时间预算见 :data:`LOO_BUDGET_S` / :data:`LOO_EXTRA_RATIO`：角点只检测一次、
    这里只重复**求解**，所以 15 张的额外成本约 15×50 ms。
    """
    n = len(imgpoints)
    if n < 4:                       # 去掉一张后还要 ≥3 个视图才可解
        return -1.0, "", float("nan"), float("nan")

    budget = min(LOO_BUDGET_S, LOO_EXTRA_RATIO * max(elapsed, 1e-3))
    folds: list[list[int]]
    mode: str
    if max(t_solve, 1e-3) * n <= budget:
        folds = [[j for j in range(n) if j != i] for i in range(n)]
        mode = "逐张"
        fold_desc = [names[i] for i in range(n)]
    else:
        # 退化的原因只有一个：图太多，逐张重标会让"5 秒的标定"变成"几分钟"，
        # 而用户要的是判据不是跑分。按区域折 = 最多 5 次拟合，成本恒定。
        by_region: dict[int, list[int]] = {}
        for i, r in enumerate(region_of_view):
            if r >= 0:
                by_region.setdefault(int(r), []).append(i)
        folds = []
        fold_desc = []
        for r, idxs in sorted(by_region.items()):
            drop = set(idxs)
            rest = [j for j in range(n) if j not in drop]
            if len(rest) >= 4:      # 剩不到 4 个视图的折没有判别力，跳过
                folds.append(rest)
                fold_desc.append(f"区域 {r}（{len(idxs)} 张）")
        mode = "按区域"

    # ``objp`` 既可以是整板共用的单个 (N,3) 数组（旧接口），也可以是逐帧一份的
    # 列表（局部鞍点格网降级）。两种形态的留一法都必须按同一批 sub 索引取子集，
    # 否则"去掉一张"会去掉错的物体点，fx 极差就失去意义。
    per_frame_obj = isinstance(objp, (list, tuple))

    def _one_fold(item: tuple[int, list[int]]) -> tuple[int, float | None, str | None]:
        k, sub = item
        sub_obj = [objp[i] for i in sub] if per_frame_obj else objp
        try:
            r = calibrate_mono_points(sub_obj, [imgpoints[i] for i in sub],
                                      image_size, cfg)
        except cv2.error as exc:
            # 去掉这一组就解不出来 —— 这本身就是"焦距定不住"的最硬证据，
            # 不能当成"这次留一法没算"跳过（那会把最坏的情况报成"没问题"）。
            return k, None, (str(exc).splitlines()[0][:80] if str(exc) else "cv2.error")
        fx = float(np.asarray(r["K"], np.float64).reshape(3, 3)[0, 0])
        return k, fx, None

    # 各折都是独立的 cv2.calibrateCamera（C++ 侧释放 GIL）→ 线程池并行，
    # 用 pool.map 保持折序；错误按最小失败折号报出，与串行循环语义一致。
    work = list(enumerate(folds))
    # 折级并行由本线程池负责（pool.map 保序）；OpenCV 内部压成单线程以保证
    # 每次 `calibrateCameraExtended` 的浮点归约逐位可复现（见 context manager）。
    with _deterministic_opencv():
        if len(work) <= 1:
            fold_results = [_one_fold(it) for it in work]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(work))) as pool:
                fold_results = list(pool.map(_one_fold, work))
    fxs: list[float] = []
    for k, fx, err in fold_results:
        if err is not None:
            raise MonoCalibError(
                f"焦距不稳定：去掉{fold_desc[k]}后标定直接失败（{err}）—— "
                f"这组图撑不住任何一张的变化，别用这组结果")
        if fx is not None and np.isfinite(fx) and fx > 0:
            fxs.append(fx)

    if len(fxs) < 2:
        return -1.0, "", float("nan"), float("nan")
    med = float(np.median(fxs))
    if med <= 0:
        return -1.0, "", float("nan"), float("nan")
    return (max(fxs) - min(fxs)) / med, mode, min(fxs), max(fxs)


def calibrate_mono(image_paths: Iterable[str | Path], spec: BoardSpec, *,
                   allow_unusable: bool = False,
                   fix_principal_point: bool = False,
                   rational_model: bool = False,
                   min_views: int | None = None,
                   rms_max: float | None = None,
                   min_regions: int | None = None,
                   fx_spread_max: float | None = None,
                   session: str | None = None,
                   camera: str = "",
                   camera_source: str = "unknown") -> MonoCalib:
    """从一组棋盘图标定单目内参。

    参数都给了默认值（来自 :data:`QUALITY`），测试时可以收紧/放开来验证判定本身
    是否真的会红 —— 这是"判据可自证"的要求，不是给生产用的旋钮。
    ``fx_spread_max=99`` 等于**关掉**焦距判据（反向自证用，见
    ``tests/selftest_mono_calib.py``）。
    ``camera`` 只做记录（"这批是谁拍的"），不参与判定。

    ``session``：目录里混了多次采集时选哪一次 —— ``"last"`` 取最近一次，
    ``"20261029-1922"`` 按起始时间匹配（可只给到分钟）。不给且检出 ≥2 次采集
    → 直接拒（理由见 :func:`_pick_session`）。

    抛 :class:`MonoCalibError`（带 ``rejected`` 明细）表示**这组图不可用**；
    其他异常（读图 OSError 之类）原样上抛。
    """
    t_start = time.perf_counter()
    paths = [Path(p) for p in image_paths]
    if not paths:
        raise MonoCalibError("没有图片")
    # 会话守卫在读图**之前**：混标一次要白跑 27 秒，而且会给出一个假的"稳定"。
    paths = _pick_session(paths, session)
    need = QUALITY["min_views"] if min_views is None else int(min_views)
    rms_limit = QUALITY["rms_px_max"] if rms_max is None else float(rms_max)
    regions_need = (QUALITY["min_regions"] if min_regions is None
                    else int(min_regions))
    fx_limit = (QUALITY["fx_spread_max"] if fx_spread_max is None
                else float(fx_spread_max))

    objp = _object_points(spec)
    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    meta: list[dict] = []
    rejected: list[tuple[str, str]] = []
    degraded = 0
    image_size: tuple[int, int] | None = None

    # ---- 读图：会话守卫在上面 _pick_session，严格先于任何读图 -------------
    # 留一法只重复**求解**、不重复 imread+detect_board：全分辨率检测是端到端
    # 耗时的大头（12 张满屏图 26.6 s，实测），15 张重测一遍就是半分钟，
    # 而重复求解只要几十毫秒。把"检测"和"求解"分开是这条判据能落地的前提。
    def _read_gray(p: Path):
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.size == 0 or gray.ndim != 2:
            return p, None
        if np.issubdtype(gray.dtype, np.floating) and not np.all(np.isfinite(gray)):
            return p, None
        return p, gray

    if len(paths) <= 1:
        loaded = [_read_gray(p) for p in paths]
    else:
        # imread 在 C++ 侧释放 GIL；pool.map 保序，结果与串行循环逐位一致。
        with ThreadPoolExecutor(max_workers=min(4, len(paths))) as pool:
            loaded = list(pool.map(_read_gray, paths))

    read_items: list[tuple[Path, np.ndarray, tuple[int, int]]] = []
    for p, gray in loaded:
        if gray is None:
            rejected.append((p.name, "读不出来"))
            continue
        size = (int(gray.shape[1]), int(gray.shape[0]))
        if image_size is None:
            image_size = size
        elif size != image_size:
            rejected.append((p.name, f"尺寸不一致 {size[0]}×{size[1]}"))
            continue
        read_items.append((p, gray, size))

    # ---- 检测：帧级独立，线程池并行，ex.map 保序（结果逐位一致） ----------
    # detect_board / detect_saddle_lattice 都是纯帧级计算，OpenCV 在 C++ 侧
    # 释放 GIL；4 线程实测 26.6 s → 13.3 s（2.0x）。单帧或极少帧时直接串行，
    # 不付线程池开销。任何一帧抛异常都不会吞掉 —— 与旧的串行循环同语义。
    items = [(p, g, s, spec) for p, g, s in read_items]
    if len(items) <= 1:
        detected = [_detect_one_image(it) for it in items]
    else:
        with ThreadPoolExecutor(max_workers=min(4, len(items))) as pool:
            detected = list(pool.map(_detect_one_image, items))

    for (p, _gray, _size), (why, det, pts, obj_i, extra) in zip(read_items, detected):
        if why is not None:
            rejected.append((p.name, why))
            continue
        imgpoints.append(pts)
        # 整板帧 obj_i=None → 共享 objp；局部帧用自己的逐帧物体点。
        objpoints.append(objp if obj_i is None else obj_i)
        meta.append({"name": p.name, "detector": det,
                     "center": (float(pts[:, 0].mean()),
                                float(pts[:, 1].mean())), **extra})
        if det == "partial_subgrid":
            degraded += 1

    if image_size is None:
        raise MonoCalibError("一张图都读不出来", rejected)
    if len(imgpoints) < need:
        detail = "；".join(f"{n}：{why}" for n, why in rejected[:5])
        raise MonoCalibError(
            f"有效视角只有 {len(imgpoints)} 个，至少需要 {need} 个"
            + (f"（前几个拒收原因：{detail}）" if detail else ""), rejected)

    cfg = CalibConfig(fix_principal_point=fix_principal_point,
                      rational_model=rational_model)

    def _unpack(r: dict):
        per = np.asarray(r["per_view"], np.float64).ravel()
        K_out = np.asarray(r["K"], np.float64).reshape(3, 3)
        D_out = np.asarray(r["D"], np.float64).ravel()
        rms_out = float(r["rms"])
        if not (np.all(np.isfinite(K_out)) and np.all(np.isfinite(D_out))
                and np.isfinite(rms_out)):
            raise MonoCalibError(
                "单目标定得到非有限结果（内参或 RMS 是 NaN/Inf）："
                "角点退化、严重错位或图集不一致，请换更多角度重拍后再标",
                rejected)
        return K_out, D_out, rms_out, per

    def _solve(objp_sub, img_sub):
        try:
            with _deterministic_opencv():
                return calibrate_mono_points(objp_sub, img_sub, image_size, cfg)
        except cv2.error as exc:
            # cv2 的断言文本（`objectPoints.size() == imagePoints.size()` 一类）对用户
            # 没有信息量。几何退化（姿态全一样 / 角点共线 / 角点错位）是最常见原因，
            # 把它换成一句能照着做的事 —— 与 `_leave_one_out_fx` 对 cv2.error 的处置同源。
            head = (str(exc).splitlines() or [""])[0][:120]
            raise MonoCalibError(
                f"OpenCV 解不出内参（{head}）。"
                "常见原因：所有图的姿态几乎相同、角点共线/严重错位，或有一张图的角点"
                "与其它图不一致。请换更多角度（倾斜、远近、画面四角）重拍后再标。",
                rejected) from exc
        except ValueError as exc:
            raise MonoCalibError(
                f"单目内参求解失败（{str(exc).splitlines()[0][:160]}）。"
                "请检查角点是否含 NaN/Inf、是否退化或图集不一致，重拍后再标。",
                rejected) from exc

    t0 = time.perf_counter()
    K, D, rms, per_view_arr = _unpack(_solve(objpoints, imgpoints))
    t_solve = time.perf_counter() - t0

    # ---- 剔除离群观测后重标 ------------------------------------------------
    # 为什么必须做：RMS 是**所有点一起去平均**，一张 5 px 的坏图（角点检错/
    # 轻微遮挡）就能把 24 张 0.3 px 的好图拉到 1.1 px，于是整组被判"不可用"。
    # 实测 2026-10-28：30 张中位数 0.32 px、最差一张 5.24 px，全用 RMS=1.10，
    # 剔掉 6 张后 RMS=0.271。**这不是放宽门限**（门限仍是 0.8），
    # 而是先把明显错的观测拿掉再重新求解 —— 标定的标准做法。
    # 剔除必须**报告**（outliers 字段 + 报告文字），不许悄悄丢数据。
    outliers: list[tuple[str, float]] = []
    med = float(np.median(per_view_arr)) if per_view_arr.size else 0.0
    limit = max(1.0, 4.0 * med)          # 至少 1.0 px 才考虑剔，避免好数据互剔
    bad_idx = [i for i, r in enumerate(per_view_arr) if r > limit]
    if bad_idx and (len(imgpoints) - len(bad_idx)) >= need:
        keep_idx = [i for i in range(len(imgpoints)) if i not in set(bad_idx)]
        outliers = [(meta[i]["name"], float(per_view_arr[i])) for i in bad_idx]
        res2 = _solve([objpoints[i] for i in keep_idx],
                      [imgpoints[i] for i in keep_idx])
        K, D, rms, per_view_arr = _unpack(res2)
        meta = [meta[i] for i in keep_idx]
        imgpoints = [imgpoints[i] for i in keep_idx]
        # 逐帧物体点必须与像素点、meta 同步剔除；漏掉这一行会让局部格网
        # 的 obj_i 和别的视角的像素点配对，cv2 直接报"矩阵尺寸不对"。
        objpoints = [objpoints[i] for i in keep_idx]
        kept_paths = [paths[i] for i in keep_idx]
    else:
        kept_paths = paths
    per_view = tuple(float(x) for x in per_view_arr)

    # 姿态覆盖：板中心落在哪些区域（留一法的"按区域"折也要用这份映射）
    region_of_view = [_region_index(m["center"][0], m["center"][1],
                                    image_size[0], image_size[1])
                      for m in meta]
    regions: dict[int, int] = {}
    for idx in region_of_view:
        if idx >= 0:
            regions[idx] = regions.get(idx, 0) + 1

    # ---- 留一法：fx 到底定不定得住 -----------------------------------------
    # 放在覆盖检查之前算：即使这组图因其它原因被拒，"fx 飘多少"也要能报出来
    # （诊断表要的是全部数字，不是第一道闸的数字）。成本约 n×50 ms。
    fx_spread, fx_mode, fx_lo, fx_hi = _leave_one_out_fx(
        objpoints, imgpoints, image_size, cfg,
        region_of_view=region_of_view,
        names=[m["name"] for m in meta],
        elapsed=time.perf_counter() - t_start,
        t_solve=t_solve)

    # ---- 判定：按"实际失败的那一条"说话 -----------------------------------
    quality_warnings: list[str] = []
    if len(regions) < regions_need:
        reason = (
            f"姿态只覆盖了 {len(regions)}/{QUALITY['regions_total']} 个区域"
            f"（至少 {regions_need} 个）—— "
            f"板要摆到画面四角与中央，全挤在中间会让畸变系数失真")
        if not allow_unusable:
            raise MonoCalibError(reason, rejected)
        quality_warnings.append(reason)

    if rms > rms_limit:
        # 具体点出最差的三张：只说"图糊、板太小或角点检错"等于让用户自己猜。
        worst = sorted(zip(per_view, [m["name"] for m in meta]))[::-1][:3]
        detail = "、".join(f"{n} {r:.2f} px" for r, n in worst) or "（无逐图数据）"
        reason = (
            f"重投影 RMS {rms:.2f} px 超过 {rms_limit:.2f} px。\n"
            f"  最差的 3 张：{detail}\n"
            f"  · 先看这几张：有没有拖影、反光、板边被裁掉、棋盘被手挡住\n"
            f"  · RMS 是「所有角点一起平均」的残差，它高只说明有点没对齐；\n"
            f"    焦距稳不稳另有一条判据（留一法 fx 极差），这里先修角点")
        if not allow_unusable:
            raise MonoCalibError(reason, rejected)
        quality_warnings.append(reason)

    if fx_spread >= 0 and fx_spread > fx_limit:
        verb = ("去掉任意一张" if fx_mode == "逐张"
                else "每次去掉一个区域")
        reason = (
            f"焦距不稳定：{verb}后 fx 在 {fx_lo:.0f}~{fx_hi:.0f} 之间"
            f"（{fx_spread:.1%}），超过 {fx_limit:.0%}\n"
            f"  · 说明这组图的姿态太相似（多半都接近正对），fx 与距离互相抵消\n"
            f"  · 建议：同一距离下拍 3~5 张明显倾斜的（±20° 以上），而不是只平移\n"
            f"  · 单目测深 Z=f·D/(2r)，fx 飘 {fx_spread:.1%} 就是深度飘 "
            f"{fx_spread:.1%}，这组结果拿去做定量会系统性偏")
        if not allow_unusable:
            raise MonoCalibError(reason, rejected)
        quality_warnings.append(reason)

    # 整板 / 局部各自检出张数：从**最终参与求解**的 meta 统计（离群剔除后也算准）。
    # 有降级就必须留痕，否则用户会把局部格网的结果当成整板结果用。
    detectors: dict[str, int] = {}
    for m in meta:
        d = str(m["detector"])
        detectors[d] = detectors.get(d, 0) + 1
    full_count = sum(v for k, v in detectors.items() if k != "partial_subgrid")
    partial_count = detectors.get("partial_subgrid", 0)
    detector_note = ""
    if partial_count:
        detector_note = (
            f"{partial_count} 张整板 SB 拒检（铺满画幅/裁切无白边），已自动降级为"
            f"局部鞍点格网（partial_subgrid）参与标定；整板 {full_count} 张"
        )
    if rejected:
        detector_note += (("；" if detector_note else "")
                          + f"另有 {len(rejected)} 张被拒（见逐图原因）")

    d5 = np.zeros(5, np.float64)
    d5[:min(5, D.size)] = D[:5]
    return MonoCalib(
        fx=float(K[0, 0]), fy=float(K[1, 1]),
        cx=float(K[0, 2]), cy=float(K[1, 2]),
        k1=float(d5[0]), k2=float(d5[1]), p1=float(d5[2]), p2=float(d5[3]),
        k3=float(d5[4]),
        rms_px=rms,
        image_size=image_size,
        board={"cols": spec.cols, "rows": spec.rows,
               "square_mm": spec.square_mm},
        per_view_rms=per_view,
        pose_coverage={"regions": sorted(regions), "count": len(regions),
                       "total": QUALITY["regions_total"]},
        views=len(per_view),
        outliers=tuple(outliers),
        fx_spread=fx_spread,
        fx_spread_mode=fx_mode,
        camera=str(camera),
        camera_source=(str(camera_source) if camera_source in CAMERA_SOURCES
                       else "unknown"),
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        source_dir=str(kept_paths[0].parent) if kept_paths else "",
        detectors=detectors,
        detector_note=detector_note,
        quality_warnings=tuple(quality_warnings),
        user_adopted=bool(allow_unusable and quality_warnings),
    )


# --------------------------------------------------------------------------- #
# 存 / 读 / 报告
# --------------------------------------------------------------------------- #
def save_mono(calib: MonoCalib, path: str | Path) -> Path:
    """写 ``config/mono_calibration.json``。父目录不存在就建。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(calib.to_dict(), ensure_ascii=False, indent=2) + "\n",
                 encoding="utf-8")
    return p


class MonoFields(dict):
    """归一化后的单目内参：**既是 dict、也能按属性读**。

    为什么不是普通 dict（2026-12-02 统一读写格式时定）：``load_mono`` 原来返回
    :class:`MonoCalib`，而 ``apps/_common.apply_mono_calibration`` 与
    ``apps/tools/mono_vs_stereo`` 已经在用 ``calib.fx`` / ``calib.D`` 这种属性
    写法读它。统一成 dict 之后如果只留 ``["fx"]``，这两处会在运行期
    ``AttributeError``（而且只在"有标定文件"这条路上炸，最容易漏测）。
    继承 ``dict`` 再加属性兜底，两边都不用改，且新增的归一化键（``dist`` /
    ``usable`` / ``camera_serial`` …）对旧调用方完全透明。
    """

    #: ``MonoCalib.D`` 的同义属性；本类不存 ``D`` 键（键名统一成 ``dist``）。
    @property
    def D(self) -> np.ndarray:
        return np.asarray(self["dist"], dtype=np.float64)

    @property
    def has_distortion(self) -> bool:
        return bool(np.any(np.abs(self.D) > 1e-12))

    def __getattr__(self, name: str):
        # 只兜底"dict 本来没有的同名键"；缺键仍按 AttributeError 报，
        # 免得 hasattr() 把所有拼错的字段都认成"存在"。
        try:
            return self[name]
        except KeyError:
            raise AttributeError(
                f"{type(self).__name__} 没有字段 {name!r}"
                f"（现有：{sorted(self)}）") from None


def _dist_of_raw(raw: dict) -> list[float]:
    """从扁平（k1/k2/p1/p2/k3）或列表（dist/distortion/D/dist_coeffs）取 5 元畸变。

    列表优先：``dist`` 是**唯一能表达 5 项全量**的形态，扁平字段只是它的展开。
    不足 5 项补 0（缺的那几项本来就是"没标"）。
    """
    for key in DIST_KEYS:
        value = raw.get(key)
        if isinstance(value, (list, tuple)) and value:
            out: list[float] = []
            for v in value[:5]:
                try:
                    out.append(float(v))
                except (TypeError, ValueError):
                    raise ValueError(
                        f"{key} 里有非数字项 {v!r} —— 畸形畸变系数不能猜"
                    ) from None
            return out + [0.0] * (5 - len(out))
    out = []
    for key in _DIST_FLAT:
        v = raw.get(key, 0.0)
        out.append(float(v) if isinstance(v, (int, float)) else 0.0)
    return out


def _size_of_raw(raw: dict) -> list[int]:
    """``image_size`` → ``[w, h]``；缺失/畸形给空列表（**不猜**一个尺寸）。"""
    value = raw.get("image_size")
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return [int(value[0]), int(value[1])]
        except (TypeError, ValueError):
            return []
    return []


def load_mono(path: str | Path, *, strict: bool = False) -> "MonoFields | None":
    """读一份单目内参，**归一化成统一字段**（扁平 / 列表两种写法都认）。

    返回的 :class:`MonoFields` 一定包含：``fx, fy, cx, cy, k1, k2, p1, p2, k3,
    dist``（5 元 float 列表）、``image_size``（2 元 int 列表，缺失为 ``[]``）、
    ``usable``（bool）、``camera``、``camera_serial``、``camera_model``、
    ``rms_px``。原始 JSON 的其余键（``quality`` / ``board`` / ``dz_verify_mm`` …）
    **原样保留**，读的一方不必为"多一个字段"写第二份解析。

    ``strict`` 决定"文件不在 / 读不动 / 缺 fx"时怎么办，这是**两种真实调用场景**：

    * ``strict=False``（默认，保持既有契约）：返回 ``None``。
      运行期读默认路径 ``config/mono_calibration.json`` 时，"还没标定"不是错误
      —— ``run_realtime``/``run_video`` 要照常跑、只是按 hfov 估焦距。
      这里抛异常会让"没标过"直接变成启动失败。
    * ``strict=True``：抛 ``ValueError`` 并带清晰中文说明。离线工具
      （``merge_mono_intrinsics`` 等）要的就是"输入不对就立刻停"，而不是拿
      ``None`` 继续算出一份没有内参的结果。

    非 JSON 对象、缺 ``fx/fy/cx/cy`` 在任何模式下都算**格式不对**；
    区别只是 ``strict=False`` 静默给 ``None``（调用方自己决定要不要报）。
    """
    p = Path(path)
    if not p.is_file():
        if strict:
            raise ValueError(
                f"找不到单目内参文件：{p}\n"
                f"  先标一次：python apps/calibrate_mono.py --dir <标定图目录>")
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        if strict:
            raise ValueError(
                f"读不了单目内参文件 {p}：{type(exc).__name__}: {exc}") from exc
        return None
    if not isinstance(raw, dict):
        if strict:
            raise ValueError(
                f"{p} 不是 JSON 对象（收到 {type(raw).__name__}）"
                f"—— 单目内参文件必须是一个对象")
        return None

    required = ("fx", "fy", "cx", "cy")
    missing = [k for k in required
               if not isinstance(raw.get(k), (int, float))]
    if missing:
        if strict:
            raise ValueError(
                f"{p} 缺字段 {', '.join(missing)}（或不是数字）"
                f"—— 不是 calibrate_mono / merge_mono_intrinsics 的产物？")
        return None

    dist = _dist_of_raw(raw)
    grade = str(raw.get("grade") or "")
    if not grade and isinstance(raw.get("quality"), dict):
        grade = str(raw["quality"].get("grade") or "")
    if isinstance(raw.get("usable"), bool):
        usable = bool(raw["usable"])
    else:
        # 老文件没有 usable 键：按 grade 推断。**没有 grade 视为可用** ——
        # 能写出来的正式产物本来就只有"通过质量判定"才会有（判不过抛异常，
        # 另存旁路文件）。
        usable = grade != "不可用"

    out = MonoFields(raw)
    out.update({
        "fx": float(raw["fx"]), "fy": float(raw["fy"]),
        "cx": float(raw["cx"]), "cy": float(raw["cy"]),
        "k1": dist[0], "k2": dist[1], "p1": dist[2],
        "p2": dist[3], "k3": dist[4],
        "dist": dist,
        "image_size": _size_of_raw(raw),
        "usable": usable,
        "grade": grade or ("可用" if usable else "不可用"),
        "camera": str(raw.get("camera") or ""),
        "camera_serial": str(raw.get("camera_serial") or ""),
        "camera_model": str(raw.get("camera_model") or ""),
        "rms_px": (float(raw["rms_px"])
                   if isinstance(raw.get("rms_px"), (int, float)) else 0.0),
        # `views` 不在"必含"清单里，但旧调用方拿它拼说明文字，缺了会在
        # f-string 里 AttributeError —— 归一化时就补 0，别把坑留给调用方。
        "views": (int(raw["views"])
                  if isinstance(raw.get("views"), (int, float)) else 0),
    })
    return out


def derive_roi_mono(mono: dict, dst_size: tuple[int, int], *,
                    offset_x: int | None = None,
                    offset_y: int | None = None) -> dict:
    """把一份单目内参**精确搬到居中裁剪后的 ROI 坐标系**，返回新的 dict。

    裁剪只平移主点：``cx' = cx - ox``、``cy' = cy - oy``，``fx/fy/dist`` 一字不动
    （推导见 :func:`calib.subgrid_axial.crop_intrinsics_roi`）。所以这里**不重算
    几何**，只把那份实现调一次 —— 同样的变换在库里有第二份手写版本，迟早
    会出现"一边减了 offset、一边忘了减"。

    ``dst_size`` 与 ``offset_x/offset_y`` 的语义与
    :func:`~calib.subgrid_axial.crop_intrinsics_roi` 完全一致：偏移不给 = 居中裁剪。

    Parameters
    ----------
    mono : 至少含 ``fx, fy, cx, cy`` 与 ``image_size=[w, h]`` 的 dict
        （:func:`load_mono` 的产物直接可用）。
    dst_size : ROI ``(宽, 高)``。

    Returns
    -------
    新 dict（原 dict 不被修改）：``image_size`` 改成 ``[dst_w, dst_h]``，
    并写 ``"roi_derived_from": {"source_size": [src_w, src_h],
    "offset": [ox, oy]}`` —— 下游必须能看出"这份内参是从全画幅裁出来的"，
    否则拿它去配全画幅画面，主点会稳定偏一个 ``(ox, oy)``。

    Raises
    ------
    ValueError
        缺 ``image_size``（不知道源坐标系就没法裁）、或 ROI 越界
        （具体原因由 ``crop_intrinsics_roi`` 给出）。
    """
    src = _size_of_raw(mono)
    if len(src) != 2 or src[0] <= 0 or src[1] <= 0:
        raise ValueError(
            f"这份单目内参没有可用的 image_size（收到 {mono.get('image_size')!r}）"
            f"—— 不知道源画幅大小就无法计算 ROI 偏移")
    for key in ("fx", "fy", "cx", "cy"):
        if not isinstance(mono.get(key), (int, float)):
            raise ValueError(f"单目内参缺字段 {key}（或不是数字）")

    # 惰性 import：subgrid_axial 会拉起 scipy（约 1 s）。单目主链路
    # （run_realtime）只调 load_mono，不该为一次 ROI 派生背这份代价。
    from .subgrid_axial import crop_intrinsics_roi

    K = np.array([[float(mono["fx"]), 0.0, float(mono["cx"])],
                  [0.0, float(mono["fy"]), float(mono["cy"])],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.asarray(_dist_of_raw(mono), dtype=np.float64)
    src_size = (int(src[0]), int(src[1]))
    dst_w, dst_h = int(dst_size[0]), int(dst_size[1])
    K_new, D_new, (ox, oy) = crop_intrinsics_roi(
        K, D, src_size, (dst_w, dst_h),
        offset_x=offset_x, offset_y=offset_y)

    out = dict(mono)
    dist = [float(v) for v in np.asarray(D_new, np.float64).ravel()[:5]]
    dist += [0.0] * (5 - len(dist))
    out.update({
        "fx": float(K_new[0, 0]), "fy": float(K_new[1, 1]),
        "cx": float(K_new[0, 2]), "cy": float(K_new[1, 2]),
        "k1": dist[0], "k2": dist[1], "p1": dist[2],
        "p2": dist[3], "k3": dist[4],
        "dist": dist,
        "image_size": [dst_w, dst_h],
        "roi_derived_from": {
            "source_size": [src_size[0], src_size[1]],
            "offset": [int(ox), int(oy)],
        },
    })
    return out


def apply_to(calib: MonoCalib, camera) -> None:
    """把标定写进任意带 ``fx/fy/cx/cy`` 属性的对象（``CameraConfig`` 等）。

    用 duck typing 而不是 import ``sphere_tracker.config``：``calib`` 是下层，
    不该反过来依赖上层配置类 —— 那会让"标定库"只能给这一个上层用。
    ``distortion`` 只在目标对象确实有该属性时才写，兼容老配置对象。
    """
    camera.fx = float(calib.fx)
    camera.fy = float(calib.fy)
    camera.cx = float(calib.cx)
    camera.cy = float(calib.cy)
    if hasattr(camera, "distortion"):
        camera.distortion = tuple(float(x) for x in calib.D)


def camera_note(camera: str, source: str) -> str:
    """``camera`` + ``camera_source`` → **人话**（报告与命令行共用同一句）。

    这两个东西的可信度差一个量级，措辞必须一样，否则命令行说"是这台"、
    报告说"不知道"——"同一件事两处各写一份"正是本项目最忌讳的那种矛盾。
    """
    if source == "identity" and camera:
        return f"{camera}（设备身份可核对）"
    if source == "role-only":
        return (f"{camera or '?'}（旧边车只记了角色名，"
                f"无法核对是哪台物理设备）")
    if camera:
        return f"{camera}（来源不明）"
    return "未知（没有 _capture.json，或边车没记身份）"


def _camera_line(calib: MonoCalib) -> str:
    """报告里那一行：配置存事实，报告讲人话。"""
    return "  相机：" + camera_note(calib.camera, calib.camera_source)


def report_text(calib: MonoCalib) -> str:
    """人可读报告：一行结论 + 关键数字 + 覆盖情况 + **两条判据各自的档位**。"""
    cov = calib.pose_coverage or {}
    rms_warn = float(QUALITY["rms_px_warn"])
    rms_max = float(QUALITY["rms_px_max"])
    fx_warn = float(QUALITY["fx_spread_warn"])
    fx_max = float(QUALITY["fx_spread_max"])
    lines = [
        f"单目内参标定 · {calib.views} 个有效视角，RMS {calib.rms_px:.3f} px",
        f"  fx = {calib.fx:.1f} px，fy = {calib.fy:.1f} px",
        f"  主点 = ({calib.cx:.1f}, {calib.cy:.1f})，图 {calib.image_size[0]}×{calib.image_size[1]}",
        f"  畸变 k1={calib.k1:+.4f} k2={calib.k2:+.4f} p1={calib.p1:+.4f} "
        f"p2={calib.p2:+.4f} k3={calib.k3:+.4f}"
        + ("（无畸变，去畸变是空操作）" if not calib.has_distortion else ""),
        _camera_line(calib),
        *([f"  已剔除离群观测 {len(calib.outliers)} 张："
           + "、".join(f"{n}({r:.1f}px)" for n, r in calib.outliers[:4])
           + (f" 等 {len(calib.outliers)} 张" if len(calib.outliers) > 4 else "")]
          if calib.outliers else []),
        f"  姿态覆盖 {cov.get('count', '?')}/{cov.get('total', QUALITY['regions_total'])} 个区域"
        f"，板 {calib.board.get('cols', '?')}×{calib.board.get('rows', '?')}"
        f"，方格 {calib.board.get('square_mm', '?')} mm",
        *([f"  角点来源：整板 {sum(v for k, v in calib.detectors.items() if k != 'partial_subgrid')} 张"
           f"、局部格网 {calib.detectors.get('partial_subgrid', 0)} 张"]
          if calib.detectors else []),
        *([f"  [降级] {calib.detector_note}"] if calib.detector_note else []),
    ]
    if calib.fx_spread >= 0:
        lines.append(f"  焦距稳定性：留一法 fx 极差 {calib.fx_spread:.1%}"
                     + (f"（{calib.fx_spread_mode}）" if calib.fx_spread_mode else "")
                     + f"，门限 {fx_warn:.0%} 警告 / {fx_max:.0%} 拒")
    else:
        lines.append("  焦距稳定性：留一法未计算（视角太少，去掉一组就不够解算）")
    # 0.5~0.8 不拒，但必须留一行痕迹 —— "能用但有瑕疵"和"好用"是两件事。
    if rms_warn < calib.rms_px <= rms_max:
        if calib.fx_spread < 0:
            lines.append(f"  [注意] RMS {calib.rms_px:.2f} px 偏软（> {rms_warn:.1f}），"
                         f"焦距稳定性没算出来，可用但别做定量")
        elif calib.fx_spread <= fx_warn:
            lines.append(f"  [注意] RMS {calib.rms_px:.2f} px 偏软（> {rms_warn:.1f}），"
                         f"但焦距稳定（{calib.fx_spread:.1%}），可用")
        else:
            lines.append(f"  [注意] RMS {calib.rms_px:.2f} px 偏软，"
                         f"且焦距也在飘（{calib.fx_spread:.1%}），可用但别做定量")
    elif calib.fx_spread > fx_warn:
        lines.append(f"  [注意] 焦距偏飘（{calib.fx_spread:.1%} > {fx_warn:.0%}），"
                     f"深度误差会同比例放大，定量用途加倾斜重拍")
    ok = calib.rms_px <= rms_max and (calib.fx_spread < 0 or calib.fx_spread <= fx_max)
    lines.append("  判定：可用 —— 满足三维重建对单目的要求" if ok
                 else "  判定：不可用（多半是老判据下存的旧文件，建议重标）")
    return "\n".join(lines)
