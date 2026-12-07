"""双目两路 `SpherePipeline` 的**唯一装配点**（实时 / 离线严格同构）。

## 为什么要有它

`apps/run_realtime_stereo.py::make_pipeline` 与
`apps/run_stereo_video.py::_make_pipeline` 原来各写一遍：同样的
"按 side 取 K1/K2 → 有球径才建 CameraModel → 否则保持 pipe.camera=None"。
两份代码只要有一边改了内参口径或深度开关，离线回放同一段双目视频就会与
实时采集算出不同的半径 / 深度，而且**不会报错**（两个产物看起来都正常）。

这里把装配逻辑收成一处；两个入口只保留薄包装（老单测仍 import 那个名字）。

## detect_width 默认值：刻意不同，不是漂移

实时默认 `DEFAULT_STEREO_DETECT_WIDTH = 960`（全分辨率 color 两路 35.6 ms，
达不到 >=20 fps；960 宽实测 4~5 ms/路）。离线默认 0（原图）是**精度优先**，
而且 `seeds.json` / `--seed` 的坐标是原图坐标，缩图会静默错位 —— 离线不能
把 960 当默认值硬塞。两者的缩放**处理逻辑**由同一个 `SpherePipeline`
(`set_detect_width`) 负责，所以给定同一个 `detect_width`，两端逐字同构。
"""

from __future__ import annotations

from sphere_tracker.config import AppConfig
from sphere_tracker.geometry import CameraModel
from sphere_tracker.pipeline import SpherePipeline

from calib import StereoRig

#: 检测默认宽度（实时用）。离线保持 0 的原图语义，理由见模块 docstring。
DEFAULT_STEREO_DETECT_WIDTH = 960


def make_stereo_pipeline(
    cfg: AppConfig,
    rig: StereoRig,
    side: str,
    *,
    enable_subpixel_refine: bool = False,
) -> SpherePipeline:
    """装配一路 pipeline：内参取**该路**的 K，不用 hfov 估算。

    有球径时直接塞标定内参，避免 `SpherePipeline._ensure_camera` 用 hfov
    估一个 fx 去算"单目深度"，与旁边真正的三角测量结果并列却无法分辨。
    没球径时保持 `pipe.camera = None`（双目 Z 来自视差，本来就不需要球径）。
    """
    pipe = SpherePipeline(cfg, enable_subpixel_refine=enable_subpixel_refine)
    K = rig.K1 if side == "left" else rig.K2
    if cfg.camera.ball_diameter_m:
        pipe.camera = CameraModel(
            width=int(rig.image_size[0]), height=int(rig.image_size[1]),
            fx=float(K[0, 0]), fy=float(K[1, 1]),
            cx=float(K[0, 2]), cy=float(K[1, 2]),
            ball_diameter_m=float(cfg.camera.ball_diameter_m),
        )
    return pipe


def apply_detect_width(pipes, width: int | None) -> None:
    """把同一个 `detect_width` 下发给两路（None / 0 = 不缩图）。

    坐标换算只由 `SpherePipeline` 负责，这里不重复实现缩放/换算。
    """
    if not width:
        return
    for pipe in pipes:
        pipe.set_detect_width(int(width))
