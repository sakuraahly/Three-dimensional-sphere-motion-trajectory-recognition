"""双模式运行策略的**唯一产地**（2026-11-27）。

背景：上一轮只做了"启动选模式 + 开发者模式跑 i18n_guard"这一处差异，
其余（异常提示、日志、工具条、身份标识）两模式完全一样，等于没真正分开。
本模块把差异收成一张可验证的矩阵，界面只负责调用，不许各自写 if/else。

| 维度 | 用户模式 | 开发者模式 |
| --- | --- | --- |
| 启动自检 | 不跑 | guard + standards + 解释器/依赖版本，汇总成报告 |
| 异常提示 | 只说"出了什么、去哪看日志" | 追加异常类型 / 文件:行号，并可展开完整堆栈 |
| 诊断日志 | 不写 | 落 ``logs/misc/<时间片>/dev-session_*.log`` |
| 功能入口 | 工具条保持原样 | 多一个 ``DEV diagnostics`` 入口 |
| 身份标识 | 无 | 品牌栏 ``[DEV]`` 徽标 |

## 为什么开发者专属文案是 ASCII

本轮有另一个 agent 正在改 ``apps/i18n_seed.py`` / ``i18n_data.py``
（双语文言的唯一产地）。新增中文词条必须同时改这两份文件，必然冲突，
而且 ``i18n_extract.py --check`` 会把未登记的新中文判红。开发者专属的
诊断标签用 ``[DEV]`` / ``DEV diagnostics`` 这类 ASCII 技术标记：
既不需要翻译，也不会被中文未纳入门禁扫到；**用户可见的界面文案一句没动**，
仍走原来的双语词典。对方提交后如需本地化，再单独补词条即可。

## 并发边界

本文件不 import 任何正在被改动的界面模块；只依赖 ``apps.i18n``、
``sphere_tracker.paths`` 与 stdlib。所有 GUI 弹窗都在本模块内自建 Toplevel，
调用方只传 parent。
"""
from __future__ import annotations

import contextlib
import io
import os
import platform
import sys
import time
import traceback
import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import ttk

from apps import _gui_run_mode as modes

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "sphere_tracker").is_dir())

#: 用户可见的中文原文**留在 ``_gui_app.py``**（它是提取器的扫描对象），
#: 本模块只接收调用方已经翻译好的 base 文本，自己不持有任何界面中文。
#: 这样新增开发者信息不会制造"没进词典的中文"，也不碰并发 agent 改的词典。
DEV_BADGE = "[DEV]"

_ACTIVE: "Policy | None" = None


@dataclass
class StartupReport:
    """开发者模式启动自检的结果（纯数据，方便判据直接断言）。"""

    mode: str = modes.USER
    python: str = ""
    cv2: str = "n/a"
    numpy: str = "n/a"
    platform: str = ""
    guard_findings: int = 0
    guard_lines: list[str] = field(default_factory=list)
    standards_ok: bool = True
    standards_tail: str = ""
    log_path: str = ""
    errors: list[str] = field(default_factory=list)

    def summary_lines(self) -> list[str]:
        """给开发者看的技术摘要（ASCII 标签 + 真实数据，不翻译）。"""
        lines = [
            f"{DEV_BADGE} Startup report  {time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"mode      : {self.mode}",
            f"python    : {self.python}",
            f"platform  : {self.platform}",
            f"cv2       : {self.cv2}",
            f"numpy     : {self.numpy}",
            f"i18n-guard: {self.guard_findings} finding(s)",
            f"standards : {'PASS' if self.standards_ok else 'FAIL'}",
        ]
        if self.guard_lines:
            lines.append("")
            lines.extend(self.guard_lines[:30])
            if len(self.guard_lines) > 30:
                lines.append(f"... {len(self.guard_lines) - 30} more (run.bat i18n-guard)")
        if self.standards_tail:
            lines.append("")
            lines.append("[standards tail]")
            lines.extend(self.standards_tail.splitlines()[-8:])
        if self.log_path:
            lines.extend(["", f"session log: {self.log_path}"])
        if self.errors:
            lines.extend(["", "[check errors]"])
            lines.extend(self.errors)
        return lines


class Policy:
    """一次启动的模式策略；界面层只读这个对象，不自己判断模式。"""

    def __init__(self, mode: str) -> None:
        self.mode = mode if mode in modes.MODES else modes.USER

    @property
    def developer(self) -> bool:
        return self.mode == modes.DEVELOPER

    @property
    def badge(self) -> str:
        return f"{DEV_BADGE} " if self.developer else ""

    # ---------- 提示分层 ----------
    def exception_status(self, base: str, exc_type, exc_value, tb) -> str:
        """状态条：用户模式只给友好句；开发者模式追加类型与出错位置。

        ``base`` 由调用方用 ``i18n.t()`` 翻好传进来 —— 本模块不碰界面中文，
        于是开发者专属后缀可以在英文界面里也是纯 ASCII，不需要新词条。
        """
        if not self.developer:
            return base
        where = ""
        if tb is not None:
            where = f" @ {Path(tb.tb_frame.f_code.co_filename).name}:{tb.tb_lineno}"
        return f"{base} {DEV_BADGE} {exc_type.__name__}: {exc_value}{where}"

    def exception_detail(self, exc_type, exc_value, tb) -> str:
        """完整堆栈，只在开发者模式展示；用户模式返回空串。"""
        if not self.developer:
            return ""
        return "".join(traceback.format_exception(exc_type, exc_value, tb))

    # ---------- 启动自检（只有开发者模式会调用） ----------
    def startup_report(self) -> StartupReport:
        """跑 guard + standards + 版本采集。**绝不抛异常**到调用方。"""
        rep = StartupReport(
            mode=self.mode,
            python=sys.version.split()[0],
            platform=f"{platform.system()} {platform.release()}",
        )
        try:
            import cv2
            rep.cv2 = getattr(cv2, "__version__", "unknown")
        except Exception as exc:                            # noqa: BLE001
            rep.errors.append(f"cv2: {type(exc).__name__}: {exc}")
        try:
            import numpy
            rep.numpy = getattr(numpy, "__version__", "unknown")
        except Exception as exc:                            # noqa: BLE001
            rep.errors.append(f"numpy: {type(exc).__name__}: {exc}")
        try:
            from apps.tools import i18n_guard
            findings = i18n_guard.scan_repo(
                registered=i18n_guard._registered())
            rep.guard_findings = len(findings)
            rep.guard_lines = [f.render() for f in findings]
        except Exception as exc:                            # noqa: BLE001
            rep.errors.append(f"i18n_guard: {type(exc).__name__}: {exc}")
        try:
            from apps.tools import check_standards
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = check_standards.main([])
            rep.standards_ok = (rc == 0)
            rep.standards_tail = buf.getvalue()
        except Exception as exc:                            # noqa: BLE001
            rep.standards_ok = False
            rep.errors.append(f"check_standards: {type(exc).__name__}: {exc}")
        return rep

    def write_session_log(self, rep: StartupReport) -> str:
        """诊断日志只属于开发者模式；路径唯一来源是 paths.log_dir('misc')。"""
        if not self.developer:
            return ""
        try:
            from sphere_tracker.paths import log_dir
            folder = log_dir("misc")
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"dev-session_{time.strftime('%Y%m%d_%H%M%S')}.log"
            path.write_text("\n".join(rep.summary_lines()) + "\n",
                            encoding="utf-8")
            rep.log_path = str(path)
            return str(path)
        except Exception:                                   # noqa: BLE001
            return ""                     # 写不了日志不该拖垮启动

    # ---------- 任务失败提示分层 ----------
    def task_failure_verbose(self, _task=None) -> bool:
        """给 TaskRunner 的钩子：开发者模式保留命令 / 退出码 / 日志路径。

        只回答"要不要详细"，**不生成任何中文文案** —— 文案继续留在
        `_task_runner.py`（库层既有字面量，i18n 已覆盖），避免并发词典冲突
        和库 ↔ app 反向依赖。
        """
        return self.developer

    # ---------- 开发者专属窗口（全部 ASCII 文案，非模态） ----------
    def show_report(self, parent: tk.Misc, rep: StartupReport) -> tk.Toplevel:
        return _text_window(parent, f"{DEV_BADGE} Startup checks",
                            "\n".join(rep.summary_lines()))

    def show_exception(self, parent: tk.Misc, detail: str) -> tk.Toplevel:
        return _text_window(parent, f"{DEV_BADGE} Callback exception", detail)

    def show_dev_tools(self, parent: tk.Misc) -> tk.Toplevel:
        """开发诊断入口：guard / standards / 打开日志目录，结果就地显示。"""
        dlg = tk.Toplevel(parent)
        dlg.title(f"{DEV_BADGE} Diagnostics")
        dlg.geometry("720x420")
        body = ttk.Frame(dlg, padding=12)
        body.pack(fill="both", expand=True)
        out = tk.Text(body, wrap="word", height=16)
        out.pack(fill="both", expand=True)

        def emit(text: str) -> None:
            out.configure(state="normal")
            out.delete("1.0", "end")
            out.insert("1.0", text)
            out.configure(state="disabled")

        def run_guard() -> None:
            try:
                from apps.tools import i18n_guard
                found = i18n_guard.scan_repo(
                    registered=i18n_guard._registered())
                emit(f"i18n-guard: {len(found)} finding(s)\n\n"
                     + ("\n".join(f.render() for f in found)
                        or "All UI strings are registered."))
            except Exception as exc:                        # noqa: BLE001
                emit(f"i18n-guard failed: {type(exc).__name__}: {exc}")

        def run_standards() -> None:
            try:
                from apps.tools import check_standards
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = check_standards.main([])
                emit(f"check_standards exit={rc}\n\n{buf.getvalue()}")
            except Exception as exc:                        # noqa: BLE001
                emit(f"check_standards failed: {type(exc).__name__}: {exc}")

        def open_logs() -> None:
            try:
                from sphere_tracker.paths import log_dir
                folder = log_dir("misc")
                folder.mkdir(parents=True, exist_ok=True)
                if hasattr(os, "startfile"):
                    os.startfile(str(folder))               # type: ignore[attr-defined]
                    emit(f"Opened {folder}")
                else:
                    emit(str(folder))
            except Exception as exc:                        # noqa: BLE001
                emit(f"Cannot open log dir: {type(exc).__name__}: {exc}")

        bar = ttk.Frame(body)
        bar.pack(fill="x", pady=(8, 0))
        ttk.Button(bar, text="Run i18n-guard", command=run_guard).pack(side="left")
        ttk.Button(bar, text="Run standards", command=run_standards).pack(side="left", padx=6)
        ttk.Button(bar, text="Open log dir", command=open_logs).pack(side="left")
        ttk.Button(bar, text="Close", command=dlg.destroy).pack(side="right")
        emit("Developer diagnostics. Run a check or open the log folder.")
        return dlg


def _text_window(parent: tk.Misc, title: str, content: str) -> tk.Toplevel:
    dlg = tk.Toplevel(parent)
    dlg.title(title)
    dlg.geometry("780x440")
    body = ttk.Frame(dlg, padding=12)
    body.pack(fill="both", expand=True)
    text = tk.Text(body, wrap="word", height=18)
    text.pack(fill="both", expand=True)
    text.insert("1.0", content)
    text.configure(state="disabled")
    ttk.Button(body, text="Close", command=dlg.destroy).pack(pady=(8, 0))
    return dlg


def configure(mode: str) -> Policy:
    """由启动入口在选完模式后调用一次；后续所有模块读 active()。"""
    global _ACTIVE
    _ACTIVE = Policy(mode)
    return _ACTIVE


def reset() -> None:
    global _ACTIVE
    _ACTIVE = None


def active() -> Policy:
    """读本次启动的策略。

    **只有 ``run()`` 会显式 configure。** 没配置的进程（回归测试直接建
    ``App()``、被别处 import）一律按用户模式：开发按钮 / 徽标绝不能因为
    本机 ``config/run_mode.txt`` 恰好是 developer 就悄悄出现在判据窗口里。
    这也是"宁可少提示开发者，也不让普通用户看到开发信息"的延伸。
    """
    return _ACTIVE if _ACTIVE is not None else Policy(modes.DEFAULT_MODE)


__all__ = ["DEV_BADGE", "Policy", "StartupReport",
           "configure", "reset", "active"]
