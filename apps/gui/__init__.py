"""Tk 桌面界面层统一命名空间（架构阶段 3B，AGENTS.md §7.5）。

新代码应通过本包访问界面组件，而不是直接引用散落在 ``apps/`` 顶层的私有文件名；
内部采用 PEP 562 延迟导入（``__getattr__``），import 本包不会提前拉起 ``tkinter`` 或 ``cv2``。
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str | None]] = {
    # 主外壳与门厅
    "App": ("apps._gui_app", "App"),
    "AppState": ("apps._gui_app", "AppState"),
    "GuiPrefs": ("apps._gui_app", "GuiPrefs"),
    "HubWindow": ("apps._gui_app", "HubWindow"),
    "run": ("apps._gui_app", "run"),
    # 模式窗口与对话框
    "MonoWindow": ("apps._gui_mono", "MonoWindow"),
    "StereoWindow": ("apps._gui_stereo", "StereoWindow"),
    "BenchWindow": ("apps._gui_bench", "BenchWindow"),
    "ToolsDialog": ("apps.tools_dialog", "ToolsDialog"),
    "CamerasDialog": ("apps.cameras_dialog", "CamerasDialog"),
    "FovDialog": ("apps.fov_dialog", "FovDialog"),
    "ProfileDialog": ("apps.profile_dialog", "ProfileDialog"),
    "HelpWindow": ("apps.help_window", "HelpWindow"),
    # 基础设施模块
    "privilege": ("apps.privilege", None),
    "i18n": ("apps.i18n", None),
    "app_identity": ("apps.app_identity", None),
    "run_policy": ("apps.run_policy", None),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = spec
    mod = importlib.import_module(mod_name)
    return mod if attr is None else getattr(mod, attr)
