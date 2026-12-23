"""画质指标：清晰度 / 亮度 / 反差 / 过曝 / 死黑。

**纯计算**：只吃灰度帧（`np.ndarray` 列表），不碰相机、不读文件、不依赖 `cv2.VideoCapture`。
正因为纯计算，`.apps` 与 `.stereo` 可以共用同一份口径 ——
"一套清晰度算法"是这里的全部意义：若各写一份，两个工具迟早给出两个数。

调用方：
- `apps/tools/camera_quality.py`（实时相机会诊，CLI 入口）
- `stereo/sessions.py`（会话校验时的"清晰度偏低"提示，吃录像帧）

本模块在库层（`sphere_tracker/`），**不许反向 import `apps.`**。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import _native_core


@dataclass
class FrameMetrics:
    """一组成片的画质指标（中位数）。

    抽成独立纯函数是为了让**只有一套清晰度算法**：校验器（``stereo/sessions.py``）
    也要给"清晰度"提示，若各写一份，两个工具迟早给出两个数。
    """
    sharp: float = 0.0
    bright: float = 0.0
    contrast: float = 0.0
    over: float = 0.0
    under: float = 0.0


def _frames_quality_python(grays: list[np.ndarray]) -> FrameMetrics:
    """Reference pure Python/OpenCV path (native unavailable / unsupported input)."""
    h, w = grays[0].shape[:2]
    cy0, cy1 = int(h * 0.25), int(h * 0.75)
    cx0, cx1 = int(w * 0.25), int(w * 0.75)
    sharps, brights, contrasts, overs, unders = [], [], [], [], []
    for g in grays:
        crop = g[cy0:cy1, cx0:cx1]
        if crop.size < 100:
            crop = g
        sharps.append(float(cv2.Laplacian(crop, cv2.CV_64F).var()))
        brights.append(float(crop.mean()))
        contrasts.append(float(crop.std()))
        overs.append(float((crop > 245).mean()))
        unders.append(float((crop < 12).mean()))
    return FrameMetrics(
        sharp=float(np.median(sharps)),
        bright=float(np.median(brights)),
        contrast=float(np.median(contrasts)),
        over=float(np.median(overs)),
        under=float(np.median(unders)),
    )


def _native_frames_quality(
    grays: list[np.ndarray],
) -> FrameMetrics | None:
    """v8 Rust fast path; ``None`` whenever native eligibility is not certain.

    Eligibility is deliberately strict so the fallback is bit-for-bit the old
    implementation: every frame must be a 2-D ``uint8`` array of the same
    shape as the first, and the centre crop must be at least 100 px and have
    both dimensions >= 2 (matching the OpenCV reflect-101 border case; tiny
    crops/frames keep the existing Python path).
    """
    if not grays:
        return None
    first = grays[0]
    if not isinstance(first, np.ndarray) or first.ndim != 2 or first.dtype != np.uint8:
        return None
    h, w = first.shape[:2]
    cy0, cy1 = int(h * 0.25), int(h * 0.75)
    cx0, cx1 = int(w * 0.25), int(w * 0.75)
    if (cy1 - cy0) < 2 or (cx1 - cx0) < 2 or (cy1 - cy0) * (cx1 - cx0) < 100:
        return None
    for g in grays:
        if (not isinstance(g, np.ndarray) or g.ndim != 2
                or g.dtype != np.uint8 or g.shape != first.shape):
            return None
    rows = _native_core.frames_quality(grays)
    if rows is None or len(rows) != len(grays):
        return None
    sharps = [r[0] for r in rows]
    brights = [r[1] for r in rows]
    contrasts = [r[2] for r in rows]
    overs = [r[3] for r in rows]
    unders = [r[4] for r in rows]
    return FrameMetrics(
        sharp=float(np.median(sharps)),
        bright=float(np.median(brights)),
        contrast=float(np.median(contrasts)),
        over=float(np.median(overs)),
        under=float(np.median(unders)),
    )


def frames_quality(grays: list[np.ndarray]) -> FrameMetrics:
    """中景（避开边缘暗角）的清晰度 / 亮度 / 反差 / 过曝 / 死黑，各取中位数。

    纯计算：只吃灰度帧，不碰相机、不读文件。空输入返回全 0。
    v8：优先走 Rust 单遍批核（`sm_frames_quality_u8_batch`），与
    OpenCV/NumPy 口径在 1e-9 相对误差内一致；不支持/极小帧回退 Python。
    """
    if not grays:
        return FrameMetrics()
    fast = _native_frames_quality(grays)
    if fast is not None:
        return fast
    return _frames_quality_python(grays)
