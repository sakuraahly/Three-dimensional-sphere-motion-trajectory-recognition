"""GUI 采集参数的纯校验（不依赖 tkinter，可在无界面环境单测）。

为什么单独成模块
----------------
宽/高/fps/曝光的解析曾经写在 `_gui_stereo._cap_mode_fields()` 里，而
「这组参数硬件到底支不支持」的判断又要另写一遍。两边口径一漂，界面上填的
数字和真正打开相机用的数字就对不上 —— 而且只在真机上才看得见。

这里只收**纯函数**：解析、格式化、能力表核对；不碰 Tk、不打开相机。
Tk 窗口只负责把控件文本喂进来、把错误文案显示出去。
"""

from __future__ import annotations

from typing import Any

from sphere_tracker.camera_capabilities import (
    CameraCapabilities,
    NativeMode,
    choose_best_mode,
)

__all__ = [
    "format_mode_choices",
    "parse_capture_params",
    "validate_against_capabilities",
]


def parse_capture_params(
    width_text: str,
    height_text: str,
    fps_text: str = "",
    exposure_text: str = "",
) -> tuple[dict[str, Any], str]:
    """解析界面上的采集参数；成功返回 ``(参数, "")``，失败返回 ``({}, 错误)``。

    宽高同空 = 不指定（自动/标定档）；只填一半 = 明确报错，**不**替用户补另一半。
    fps 可空或 > 0；曝光可空或 >= 0（空按 0 = 不动相机曝光）。
    """
    w_text = str(width_text or "").strip()
    h_text = str(height_text or "").strip()
    f_text = str(fps_text or "").strip()
    e_text = str(exposure_text or "").strip()

    if not w_text and not h_text:
        w: int | None = None
        h: int | None = None
    elif not w_text or not h_text:
        return {}, "采集宽和高要一起填（或都留空 = 自动/标定档）"
    else:
        try:
            w, h = int(w_text), int(h_text)
        except ValueError:
            return {}, "采集宽/高必须是整数"
        if w <= 0 or h <= 0:
            return {}, "采集宽/高必须 > 0"

    fps: float | None = None
    if f_text:
        try:
            fps = float(f_text)
        except ValueError:
            return {}, "采集 fps 必须是数字"
        if fps <= 0:
            return {}, "采集 fps 必须 > 0"

    exposure = 0.0
    if e_text:
        try:
            exposure = float(e_text)
        except ValueError:
            return {}, "曝光必须是数字"
        if exposure < 0:
            return {}, "曝光必须 >= 0"

    return {"width": w, "height": h, "fps": fps, "exposure_us": exposure}, ""


def format_mode_choices(caps: CameraCapabilities | None) -> list[str]:
    """把硬件原生档格式化成人类可读列表（去重、降序，不依赖 Tk）。

    降序键 = ``(width*height, fps, pixel_format)`` —— 与
    ``camera_capabilities.choose_best_mode`` 的"高分辨率优先"口径一致。
    """
    if caps is None or not caps.modes:
        return []
    unique: dict[tuple[int, float, str], NativeMode] = {}
    for mode in caps.modes:
        key = (int(mode.width) * int(mode.height), float(mode.fps),
               str(mode.pixel_format or ""))
        unique.setdefault(key, mode)
    ordered = sorted(unique.values(), key=lambda m: (
        -(int(m.width) * int(m.height)), -float(m.fps),
        str(m.pixel_format or "")))
    return [f"{int(m.width)}x{int(m.height)} @ {float(m.fps):.1f} fps "
            f"({m.pixel_format})" for m in ordered]


def validate_against_capabilities(
    width: int | None,
    height: int | None,
    fps: float | None,
    caps: CameraCapabilities | None,
) -> tuple[bool, str, NativeMode | None]:
    """核对请求档位是否被硬件声明支持。

    没有能力表 / 没填宽高 → 放行（``(True, "", None)``），绝不因为
    "查不到"就拦住用户。精确命中分辨率且（若指定 fps）有不低于请求 85% 的档
    → 放行并回最佳匹配；否则交给 ``choose_best_mode`` 给一个确定性建议。
    """
    if caps is None or not caps.modes or width is None or height is None:
        return True, "", None

    modes = list(caps.modes)
    requested_fps = float(fps or 0.0)
    exact = [m for m in modes
             if int(m.width) == int(width) and int(m.height) == int(height)]
    if exact:
        pool = exact
        if requested_fps > 0:
            pool = [m for m in exact if float(m.fps) >= requested_fps * 0.85]
        if pool:
            best = sorted(pool, key=lambda m: (-float(m.fps),
                                               str(m.pixel_format or "")))[0]
            return True, "", best

    rec = choose_best_mode(modes, int(width), int(height),
                           target_fps=requested_fps or 30.0)
    if rec is None:
        return True, "", None
    return (False,
            f"硬件未声明 {width}x{height}，建议用 "
            f"{rec.width}x{rec.height} ({rec.pixel_format})",
            rec)
