"""双模式运行策略的**唯一产地**（2026-11-27）。

背景：上一轮只做了"启动选模式 + 开发者模式跑 i18n_guard"这一处差异，
其余（异常提示、日志、工具条、身份标识）两模式完全一样，等于没真正分开。
本模块把差异收成一张可验证的矩阵，界面只负责调用，不许各自写 if/else。

| 维度 | 用户模式 | 开发者模式 |
| --- | --- | --- |
| 启动自检 | 不跑 | guard + standards + 解释器/依赖版本，汇总成报告 |
| 异常提示 | 只说"出了什么、去哪看日志" | 追加异常类型 / 文件:行号，并可展开完整堆栈 |
| 诊断日志 | 不写 | 落 ``logs/misc/<时间片>/dev-session_*.log`` |
| 功能入口 | 工具条保持原样 | 多一个「开发诊断」入口 |
| 身份标识 | 无 | 品牌栏 ``[DEV]`` 徽标 |

## 开发者自检为什么必须开子进程

``check_standards`` 是纯 Python 的 AST / 文件扫描，本机 6 秒左右几乎一直
占着 GIL；即使放在后台线程里，Tk 主循环也拿不到时间片，Windows 会标记
"停止交互"（2026-11-28 用户报"打不开 / 卡住"）。所以自检统一交给
``apps/tools/query_app_state.py`` 在**子进程**里跑，本模块只解析 JSON；
spawn 时必须带 ``CREATE_NO_WINDOW``，否则 GUI 宿主会为每个子进程闪一个
控制台黑框（2026-11-28 用户报"一直闪黑框"）。

## 开发者专属文案：中文原文 + i18n

2026-11-28 用户报"开发者模式校验只支持英文不支持中文"：本模块已登记进
``i18n_extract.SCAN_NAMES``，报告与诊断窗的标签一律写中文原文并走
``i18n.t()/tf()`` —— 中文模式显示中文、英文模式显示整句英文。只有
``[DEV]`` 徽标保持 ASCII（身份标记，不是自然语言）。

## 并发边界

本文件不 import 任何正在被改动的界面模块；只依赖 ``apps.i18n``、
``apps._bg``、``sphere_tracker.paths`` 与 stdlib。所有 GUI 弹窗都在本模块内
自建 Toplevel，调用方只传 parent。诊断窗的长检查走 ``apps._bg.Background``，
后台线程不碰任何 Tk 控件。
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
import traceback
import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import ttk

from apps import _gui_run_mode as modes
from apps import i18n
from apps._bg import Background

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "src" / "sphere_tracker").is_dir())

#: 用户可见的中文原文留在本模块（``i18n_extract.SCAN_NAMES`` 已收录），
#: 英文由词典给出；``[DEV]`` 是纯 ASCII 身份标记，不翻译。
DEV_BADGE = "[DEV]"

#: 子进程自检的最长等待。``check_standards`` 批量化后本机约 6 秒，
#: 180 秒是给慢机器 / 杀毒软件扫描留的余量。
DIAGNOSTICS_TIMEOUT_S = 180

_ACTIVE: "Policy | None" = None


def _query_diagnostics(command: str = "diagnostics") -> dict:
    """在**子进程**里跑只读自检，返回 JSON 的 ``data`` 段。

    界面进程不 import ``i18n_guard`` / ``check_standards``：后者是纯 Python
    的 AST / 文件扫描，长时间占 GIL，放在 GUI 进程里（含后台线程）会让 Tk
    主循环拿不到时间片。子进程还必须带 ``CREATE_NO_WINDOW``，否则 Windows
    会为每次自检闪一个控制台黑框。
    """
    from sphere_tracker.camera_registry import no_window_kwargs

    script = ROOT / "apps" / "tools" / "query_app_state.py"
    if not script.is_file():
        raise RuntimeError(f"query_app_state.py not found: {script}")
    cmd = [sys.executable or "python", "-B", str(script), command]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    try:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace",
            timeout=DIAGNOSTICS_TIMEOUT_S, env=env,
            stdin=subprocess.DEVNULL,
            **no_window_kwargs(),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"diagnostics timed out after {DIAGNOSTICS_TIMEOUT_S} s") from exc
    lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        tail = (proc.stderr or "").strip().splitlines()
        raise RuntimeError(
            f"exit code {proc.returncode}, no output"
            + (f": {tail[-1][:160]}" if tail else ""))
    try:
        payload = json.loads(lines[-1])
    except ValueError as exc:
        raise RuntimeError(f"not JSON: {lines[-1][:160]}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("diagnostics output is not a JSON object")
    if not payload.get("ok"):
        raise RuntimeError(str(payload.get("error") or "diagnostics failed"))
    data = payload.get("data")
    return data if isinstance(data, dict) else {}


def _apply_diagnostics(rep: StartupReport, data: dict) -> None:
    """把 query_app_state 的 ``data`` 段映射进报告；缺失的段记成错误。"""
    i18n_part = data.get("i18n")
    if isinstance(i18n_part, dict):
        if i18n_part.get("error"):
            rep.errors.append(f"i18n_guard: {i18n_part['error']}")
        else:
            rep.guard_findings = int(i18n_part.get("findings") or 0)
            rep.guard_lines = [str(x) for x in (i18n_part.get("items") or [])]
    else:
        rep.errors.append("diagnostics: missing i18n section")
    standards = data.get("standards")
    if isinstance(standards, dict):
        if standards.get("error"):
            rep.standards_ok = False
            rep.errors.append(f"check_standards: {standards['error']}")
        else:
            rep.standards_ok = bool(standards.get("ok"))
            rep.standards_skipped = bool(standards.get("skipped"))
            rep.standards_tail = "\n".join(
                str(x) for x in (standards.get("tail") or []))
    else:
        rep.standards_ok = False
        rep.errors.append("diagnostics: missing standards section")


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
    standards_skipped: bool = False
    standards_tail: str = ""
    log_path: str = ""
    errors: list[str] = field(default_factory=list)

    def _mode_label(self) -> str:
        if self.mode == modes.DEVELOPER:
            return i18n.t("开发者模式")
        return i18n.t("用户模式")

    def _standards_label(self) -> str:
        if self.standards_skipped:
            return i18n.t("跳过")
        if self.standards_ok:
            return i18n.t("通过")
        return i18n.t("不通过")

    def summary_lines(self) -> list[str]:
        """给开发者看的技术摘要：骨架走词典，版本号 / 路径等数据原样。"""
        lines = [
            f"{DEV_BADGE} {i18n.t('开发者自检报告')}  "
            f"{time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"{i18n.t('模式')}      : {self._mode_label()}",
            f"{i18n.t('平台')}      : {self.platform}",
            f"python    : {self.python}",
            f"cv2       : {self.cv2}",
            f"numpy     : {self.numpy}",
            i18n.tf("多语言门禁：{n} 处", n=self.guard_findings),
            i18n.tf("规范自查：{result}", result=self._standards_label()),
        ]
        if self.guard_lines:
            lines.append("")
            lines.extend(self.guard_lines[:30])
            if len(self.guard_lines) > 30:
                lines.append(f"... {len(self.guard_lines) - 30} more "
                             f"(run.bat i18n-guard)")
        if self.standards_tail:
            lines.append("")
            lines.append(i18n.t("规范自查输出"))
            lines.extend(self.standards_tail.splitlines()[-8:])
        if self.log_path:
            lines.extend(["", i18n.tf("会话日志：{path}", path=self.log_path)])
        if self.errors:
            lines.extend(["", i18n.t("自检错误")])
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

        ``base`` 由调用方用 ``i18n.t()`` 翻好传进来 —— 本模块只追加
        类型 / 位置这类技术信息。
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
        """子进程跑 guard + standards，再采集版本。**绝不抛异常**到调用方。"""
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
            data = _query_diagnostics("diagnostics")
        except Exception as exc:                            # noqa: BLE001
            rep.standards_ok = False
            rep.errors.append(f"diagnostics: {type(exc).__name__}: {exc}")
        else:
            _apply_diagnostics(rep, data)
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

    # ---------- 开发者专属窗口（中文原文 + i18n，非模态） ----------
    def show_report(self, parent: tk.Misc, rep: StartupReport) -> tk.Toplevel:
        return _text_window(parent, f"{DEV_BADGE} {i18n.t('开发者自检报告')}",
                            "\n".join(rep.summary_lines()))

    def show_exception(self, parent: tk.Misc, detail: str) -> tk.Toplevel:
        return _text_window(parent, f"{DEV_BADGE} {i18n.t('开发者回调异常')}",
                            detail)

    def show_dev_tools(self, parent: tk.Misc) -> tk.Toplevel:
        """开发诊断入口：guard / standards / 打开日志目录，结果就地显示。

        长检查在**子进程 + 后台线程**里跑（``check_standards`` 占 GIL，
        主线程同步跑会整窗无响应）。结果由 ``apps._bg.Background`` 回投
        主线程，后台线程不碰任何 Tk 控件。
        """
        dlg = tk.Toplevel(parent)
        dlg.title(i18n.t("开发者诊断"))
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

        guard_job = Background(dlg)
        standards_job = Background(dlg)

        def guard_done(section: dict) -> None:
            found = int(section.get("findings") or 0)
            items = [str(x) for x in (section.get("items") or [])]
            emit(i18n.tf("多语言门禁：{n} 处", n=found)
                 + "\n\n"
                 + ("\n".join(items)
                    or i18n.t("所有界面中文都已纳入多语言系统。")))

        def guard_error(exc: BaseException) -> None:
            emit(i18n.tf("多语言门禁运行失败：{err}",
                         err=f"{type(exc).__name__}: {exc}"))

        def standards_done(section: dict) -> None:
            rc = int(section.get("rc", 0 if section.get("ok") else 1))
            tail = "\n".join(str(x) for x in (section.get("tail") or []))
            emit(i18n.tf("规范自查退出码 {rc}", rc=rc) + "\n\n" + tail)

        def standards_error(exc: BaseException) -> None:
            emit(i18n.tf("规范自查运行失败：{err}",
                         err=f"{type(exc).__name__}: {exc}"))

        def run_guard() -> None:
            emit(i18n.t("正在检查界面中文是否都已登记……"))
            if not guard_job.start(lambda: _query_diagnostics("guard"),
                                   on_done=guard_done, on_error=guard_error,
                                   name="dev-guard"):
                emit(i18n.t("上一次检查还没结束，请稍候。"))

        def run_standards() -> None:
            emit(i18n.t("规范自查运行中……（约 1～2 分钟）"))
            if not standards_job.start(
                    lambda: _query_diagnostics("standards"),
                    on_done=standards_done, on_error=standards_error,
                    name="dev-standards"):
                emit(i18n.t("上一次检查还没结束，请稍候。"))

        def open_logs() -> None:
            try:
                from sphere_tracker.paths import log_dir
                folder = log_dir("misc")
                folder.mkdir(parents=True, exist_ok=True)
                if hasattr(os, "startfile"):
                    os.startfile(str(folder))               # type: ignore[attr-defined]
                    emit(i18n.tf("已打开 {path}", path=folder))
                else:
                    emit(str(folder))
            except Exception as exc:                        # noqa: BLE001
                emit(i18n.tf("无法打开日志目录：{err}",
                             err=f"{type(exc).__name__}: {exc}"))

        bar = ttk.Frame(body)
        bar.pack(fill="x", pady=(8, 0))
        ttk.Button(bar, text=i18n.t("运行多语言门禁"),
                   command=run_guard).pack(side="left")
        ttk.Button(bar, text=i18n.t("运行规范自查"),
                   command=run_standards).pack(side="left", padx=6)
        ttk.Button(bar, text=i18n.t("打开日志目录"),
                   command=open_logs).pack(side="left")
        ttk.Button(bar, text=i18n.t("关闭"),
                   command=dlg.destroy).pack(side="right")
        emit(i18n.t("开发者诊断：运行一项检查，或打开日志目录。"))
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
    ttk.Button(body, text=i18n.t("关闭"),
               command=dlg.destroy).pack(pady=(8, 0))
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
