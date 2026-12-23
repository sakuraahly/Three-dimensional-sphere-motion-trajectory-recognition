"""启动模式选择：把"中文未纳入多语言系统"的提示只给开发者看。

2026-11-26 用户裁决（方案见 ``docs/planbooks/2026-11-26_启动模式选择.md``）：

- **每次启动都弹**一个小窗，两个选项：开发者模式 / 用户模式；
  上一次的选择只作为预选默认值，不用来跳过弹窗。
- 开发者模式：主界面起来后后台跑 ``i18n_guard`` 门禁档，有 finding 才弹清单；
- 用户模式：完全不加载 guard，界面行为与以前一致；
- 没有配置 / 配置损坏 / 自动化环境未指定：**回落用户模式**，
  宁可少提示开发者，也不让普通用户看到开发信息。

配置文件 ``config/run_mode.txt`` 与 ``language.txt`` 同级，属于本机状态、不入库。
自动化可用 ``SM_RUN_MODE=developer|user`` 直接指定并跳过弹窗。
"""
from __future__ import annotations

import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from apps import i18n

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "src" / "sphere_tracker").is_dir())
MODE_FILE = ROOT / "config" / "run_mode.txt"
ENV_VAR = "SM_RUN_MODE"

DEVELOPER = "developer"
USER = "user"
MODES = (DEVELOPER, USER)
DEFAULT_MODE = USER

#: 选项标签的中文原文即 i18n key；英文由词典给出。
MODE_LABELS = {
    DEVELOPER: "开发者模式",
    USER: "用户模式",
}

#: 启动器把启动动画窗的命名事件名放在这个环境变量里。
SPLASH_EVENT_VAR = "SM_SPLASH_READY_EVENT"


def signal_splash_ready() -> None:
    """通知原生启动器：第一个窗口已显示，可以关闭启动动画窗。

    仅在 Windows、且环境变量给出事件名时生效；用 ctypes 直接 Win32 调用，
    零外部依赖。**幂等**（重复调用安全），任何异常静默忽略，绝不挡住启动。
    """
    if sys.platform != "win32":
        return
    name = os.environ.get(SPLASH_EVENT_VAR, "").strip()
    if not name:
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        event_modify_state = 0x0002
        handle = kernel32.OpenEventW(event_modify_state, False, name)
        if not handle:
            return
        try:
            kernel32.SetEvent(handle)
        finally:
            kernel32.CloseHandle(handle)
    except Exception:  # noqa: BLE001  握手失败不该影响 GUI 启动
        pass


def current() -> str:
    """本次 effective 模式：环境变量 > 配置文件 > 安全默认（用户模式）。"""
    forced = os.environ.get(ENV_VAR, "").strip().lower()
    if forced in MODES:
        return forced
    try:
        saved = MODE_FILE.read_text(encoding="utf-8").strip().lower()
    except OSError:
        return DEFAULT_MODE
    return saved if saved in MODES else DEFAULT_MODE


def save(mode: str) -> None:
    """记住用户的选择（只为下次预选；不影响这次已经生效的模式）。"""
    if mode not in MODES:
        raise ValueError(f"未知运行模式 {mode!r}；可选 {MODES}")
    try:
        MODE_FILE.parent.mkdir(parents=True, exist_ok=True)
        MODE_FILE.write_text(mode, encoding="utf-8")
    except OSError:
        pass                          # 存不下不该挡住启动


def is_forced() -> bool:
    """本次是否由 SM_RUN_MODE 强制（强制时不要把 CI 的选择写进用户偏好）。"""
    return os.environ.get(ENV_VAR, "").strip().lower() in MODES


def is_developer() -> bool:
    return current() == DEVELOPER


def choose(parent: tk.Misc | None = None) -> str:
    """弹一次模式选择窗，返回用户点选的模式。

    ``parent=None``（正常启动）时自建隐藏 root 并在返回前销毁；
    传 parent（测试 / 已建主窗）时不接管对方窗口的生命周期。
    关窗 / Esc 视为沿用默认选择，绝不把"没选"解释成开发者模式。

    ``SM_RUN_MODE`` 合法时**直接返回、不建窗**：自动化/CI 不该被等待选择的窗口卡住。
    """
    forced = os.environ.get(ENV_VAR, "").strip().lower()
    if forced in MODES:
        return forced
    default = current()
    modal = parent is None
    if modal:
        parent = tk.Tk()
        parent.withdraw()             # type: ignore[union-attr]
        # 这是**用户看到的第一个窗口**（早于 App() 的门厅）：不设图标的话
        # 每次启动第一眼都是 Tk 羽毛（2026-11-26 用户第二次报"图标没改"）。
        try:
            from apps import app_identity
            app_identity.apply_root(parent, title="run-mode")
        except Exception:                             # noqa: BLE001
            pass
    try:
        chosen = tk.StringVar(value="")

        def finish(mode: str) -> None:
            chosen.set(mode)
            dlg.destroy()

        dlg = tk.Toplevel(parent)
        dlg.title(i18n.t("选择运行模式"))
        # 这个 Toplevel 是真正显示给用户的那个（parent 被 withdraw 了），
        # 所以必须**逐窗口**设一次 —— Toplevel 不继承根窗图标。
        try:
            from apps import app_identity
            app_identity.apply_tk_icon(dlg)
        except Exception:                             # noqa: BLE001
            pass
        # §7.1：不许 transient / grab_set / resizable(False) / -toolwindow，
        # 每个窗口都必须保留最小化 / 最大化 / 关闭（tests/selftest_window_mode.py
        # 静态 + Win32 样式位双层判据）。这里是普通小窗，靠 lift + focus 露脸。
        dlg.protocol("WM_DELETE_WINDOW", lambda: finish(default))
        dlg.bind("<Escape>", lambda _e: finish(default))

        box = ttk.Frame(dlg, padding=(20, 16, 20, 12))
        box.pack(fill="both", expand=True)
        ttk.Label(box, text=i18n.t("本次启动用哪个模式？"),
                  font=("Segoe UI", 11, "bold")).pack(anchor="w")
        ttk.Label(
            box,
            text=i18n.t("开发者模式会在启动时检查未纳入多语言系统的中文，并把清单显示给你；"
                        "用户模式只显示正常界面。"),
            wraplength=360, justify="left",
        ).pack(anchor="w", pady=(6, 12))

        for mode in MODES:
            btn = ttk.Button(box, text=i18n.t(MODE_LABELS[mode]), width=26,
                             command=lambda m=mode: finish(m))
            btn.pack(fill="x", pady=3)
            if mode == default:
                btn.focus_set()

        ttk.Label(box, text=i18n.t("关闭窗口 = 沿用上次选择（默认用户模式）"),
                  foreground="#6b7280").pack(anchor="w", pady=(12, 0))

        dlg.update_idletasks()
        x = (dlg.winfo_screenwidth() - dlg.winfo_width()) // 2
        y = (dlg.winfo_screenheight() - dlg.winfo_height()) // 3
        dlg.geometry(f"+{x}+{y}")
        dlg.lift()
        dlg.focus_force()
        # 这是用户看到的第一个窗口：强制完成首绘后立即通知启动器关动画窗。
        # 同时绑 <Map> 兜底（update 已处理正常路径，重复调用幂等）。
        dlg.bind("<Map>", lambda _e: signal_splash_ready(), add="+")
        dlg.update()
        signal_splash_ready()
        # update() 会处理已经排队的点击/关窗事件：用户（或自动化）可能在
        # 首绘那一刻就点了按钮，finish() 随即销毁 dlg。此时再 wait_window
        # 会抛 `TclError: bad window path name`。窗口已经完成使命就不要再等。
        if dlg.winfo_exists():
            dlg.wait_window(dlg)
        result = chosen.get()
        return result if result in MODES else default
    finally:
        if modal:
            parent.destroy()          # type: ignore[union-attr]


def show_findings(parent: tk.Misc, findings, limit: int = 30) -> tk.Toplevel:
    """开发者模式的清单窗：**非模态**，主界面照常可用。"""
    dlg = tk.Toplevel(parent)
    dlg.title(i18n.t("开发者提示：中文未纳入多语言系统"))
    dlg.geometry("780x440")
    body = ttk.Frame(dlg, padding=12)
    body.pack(fill="both", expand=True)

    text = tk.Text(body, wrap="word", height=18)
    text.pack(fill="both", expand=True)
    text.insert("1.0", i18n.tf("扫描到 {n} 处界面中文未纳入多语言系统：",
                              n=len(findings)) + "\n\n")
    for finding in findings[:limit]:
        text.insert("end", finding.render() + "\n")
    if len(findings) > limit:
        text.insert("end", "\n" + i18n.tf(
            "还有 {n} 处未显示；运行 run.bat i18n-guard 查看全部。",
            n=len(findings) - limit))
    text.configure(state="disabled")

    ttk.Button(body, text=i18n.t("关闭"), command=dlg.destroy).pack(pady=(8, 0))
    return dlg


__all__ = ["DEVELOPER", "USER", "MODES", "DEFAULT_MODE", "MODE_FILE",
           "SPLASH_EVENT_VAR", "signal_splash_ready",
           "current", "save", "is_forced", "is_developer", "choose",
           "show_findings"]
