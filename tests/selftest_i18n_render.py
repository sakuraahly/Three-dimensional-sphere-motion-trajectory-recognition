"""多语言**渲染级**判据：在 en-US 下真建窗口、注入报错、读控件文本。

为什么单独要这一层（2026-11-23 / 11-24 两次踩坑的教训）：
  * 静态词典自洽（i18n_extract --check 全绿）+ 提取器自证，都挡不住"整块漏翻"——
    上一版相机管理窗口的失败结论写在模块级常量与 f-string 里，提取器看不见，
    但 --check 报"与源码一致"，英文界面照旧满屏中文。
  * 所以必须**跑起来看**：切到 en-US，走一遍报错路径，递归扫控件 text，
    界面骨架里不许残留中文（用户自定义装置名 / 设备名是数据，不算）。

覆盖：
  1. 相机失败结论常量在 en-US 下翻成真英文；
  2. 注入 perror 事件后，卡片状态行 + 主状态条无中文残留；
  3. 切回 zh-CN 再触发，中文正确恢复（_i18n_refresh / forget 没把译文当原文）。

无 GUI 也能跑：Tk 用 withdraw() 隐藏根窗口，不 map、不看屏幕。
"""
from __future__ import annotations

import os
import re
import sys
import tkinter as tk
from pathlib import Path

# 按标记上溯到含 sphere_tracker/ 的仓库根（不能用 parents[1]：深度会变，
# selftest_entrypoints 的第 10 节专门守这条，2026-11-24 实测）。
ROOT = Path(__file__).resolve()
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# 构造即隐身（tests/_tksafe.py）：本判据只读控件文本，不需要窗口可见；
# 而 `CamerasDialog` / `App` 会在自己的 `__init__` 里 update 并映射，
# 先 `withdraw()` 根窗挡不住它们（2026-12-02 用户反馈）。
try:
    import _tksafe  # noqa: F401
except Exception:                                    # noqa: BLE001
    _tksafe = None                                   # 没有 tkinter 时由各用例跳过

_CN = re.compile(r"[\u4e00-\u9fff]")


def _widget_texts(widget) -> list[str]:
    out: list[str] = []
    try:
        txt = widget.cget("text")
        if isinstance(txt, str) and txt:
            out.append(txt)
    except Exception:                                     # noqa: BLE001
        pass
    for c in widget.winfo_children():
        out.extend(_widget_texts(c))
    return out


def _all_widgets(widget) -> list:
    out = [widget]
    for child in widget.winfo_children():
        out.extend(_all_widgets(child))
    return out


def main() -> int:
    checks: list[tuple[str, bool]] = []
    try:
        from apps import i18n
        from apps.cameras_dialog import (
            CamerasDialog, REASON_INVALIDATED, REASON_CANNOT_OPEN,
        )
    except Exception as exc:                              # noqa: BLE001
        print(f"  FAIL 无法导入 i18n / 相机窗口：{exc}")
        print("判定结果：有不达标项")
        return 1

    old_lang = i18n.language()
    old_file = i18n.LANG_FILE
    root = None
    dlg = None

    # 2026-11-26：i18n_guard 自身的判据（含反向自证，防空判据）。
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "i18n_guard_probe", ROOT / "apps" / "tools" / "i18n_guard.py")
        guard = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = guard       # dataclass 需要模块先入 sys.modules
        spec.loader.exec_module(guard)
        unregistered = "全新未登记提示_guard_probe"
        checks.append((
            "guard: set_status 里的新中文会被报出",
            len(guard.check_source(
                f'self.status.set_status("{unregistered}", "info")',
                "apps/_gui_probe.py")) == 1,
        ))
        checks.append((
            "guard: _events.put 状态元组里的新中文会被报出",
            len(guard.check_source(
                f'self._events.put(("pstatus", 0, "{unregistered}"))',
                "apps/cameras_probe.py")) == 1,
        ))
        checks.append((
            "guard: 走 i18n.t 的写入点不误报",
            not guard.check_source(
                f'i18n.t("{unregistered}")', "apps/_gui_probe.py"),
        ))
        checks.append((
            "guard: argparse help= 不是 GUI 文案",
            not guard.check_source(
                'ap.add_argument("--x", help="命令行帮助")',
                "apps/_gui_probe.py"),
        ))
        checks.append((
            "guard: 当前仓库无未登记界面中文",
            not guard.scan_repo(registered=guard._registered()),
        ))
    except Exception as exc:                              # noqa: BLE001
        checks.append((f"guard 判据本身不抛异常（{exc}）", False))

    # 2026-11-26 启动模式：配置优先级 / 安全默认 / 环境变量。
    try:
        import tempfile
        from apps import _gui_run_mode as run_mode

        old_mode_file = run_mode.MODE_FILE
        old_env = os.environ.get(run_mode.ENV_VAR)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                probe_file = Path(tmp) / "run_mode.txt"
                run_mode.MODE_FILE = probe_file
                os.environ.pop(run_mode.ENV_VAR, None)
                checks.append(("没有配置文件时默认用户模式",
                               run_mode.current() == run_mode.USER))
                probe_file.write_text("乱写的模式", encoding="utf-8")
                checks.append(("坏配置回落用户模式（不误入开发者模式）",
                               run_mode.current() == run_mode.USER))
                probe_file.write_text("developer", encoding="utf-8")
                checks.append(("有效配置读回开发者模式",
                               run_mode.current() == run_mode.DEVELOPER))
                os.environ[run_mode.ENV_VAR] = "user"
                checks.append(("SM_RUN_MODE 覆盖配置文件",
                               run_mode.current() == run_mode.USER))
                checks.append(("SM_RUN_MODE 标记为强制（不写回用户偏好）",
                               run_mode.is_forced()))
                os.environ.pop(run_mode.ENV_VAR, None)
                run_mode.save(run_mode.DEVELOPER)
                checks.append(("save 能持久化选择供下次预选",
                               probe_file.read_text(encoding="utf-8")
                               == "developer"))
        finally:
            run_mode.MODE_FILE = old_mode_file
            if old_env is None:
                os.environ.pop(run_mode.ENV_VAR, None)
            else:
                os.environ[run_mode.ENV_VAR] = old_env
    except Exception as exc:                              # noqa: BLE001
        checks.append((f"启动模式判据本身不抛异常（{exc}）", False))

    # 启动入口 + 双模式策略：策略只有一处产地，用户模式路径不许加载开发检查。
    try:
        app_src = (ROOT / "apps" / "_gui_app.py").read_text(encoding="utf-8")
        policy_src = (ROOT / "apps" / "run_policy.py").read_text(encoding="utf-8")
        run_body = app_src[app_src.index("def run()"):]
        checks.append(("每次启动都调用模式选择窗",
                       "_gui_run_mode.choose()" in run_body))
        checks.append(("run() 显式配置策略（App 建窗前）",
                       "policy = run_policy.configure(mode)" in run_body
                       and "app = App()" in run_body
                       and run_body.index("policy = run_policy.configure(mode)")
                       < run_body.index("app = App()")))
        checks.append(("只有开发者模式才跑启动自检",
                       "if policy.developer:" in run_body
                       and "_run_startup_checks(app)" in run_body))
        tool_src = (ROOT / "apps" / "tools" / "query_app_state.py").read_text(
            encoding="utf-8")
        checks.append(("开发自检只在工具脚本里跑（界面层不 import 检查器）",
                       "i18n_guard" not in app_src
                       and "check_standards" not in app_src
                       and "check_standards.main" not in policy_src
                       and "query_app_state" in policy_src
                       and "from apps.tools import i18n_guard" in tool_src
                       and "from apps.tools import check_standards" in tool_src))
        checks.append(("自检走子进程（不占 GUI 的 GIL、不闪黑框）",
                       "query_app_state" in policy_src
                       and "subprocess.run" in policy_src
                       and "CREATE_NO_WINDOW" in policy_src))
        checks.append(("异常钩子走策略分层（用户只见友好句）",
                       "policy.exception_status(" in app_src
                       and "policy.exception_detail(" in app_src))
    except Exception as exc:                              # noqa: BLE001
        checks.append((f"启动入口判据本身不抛异常（{exc}）", False))

    # 双模式策略矩阵：纯函数判据 + 反向自证（不含中文、不落用户模式日志）。
    try:
        import tempfile
        from apps import run_policy

        class _Boom(Exception):
            pass

        try:
            raise _Boom("developer-only detail")
        except _Boom:
            et, ev, tb = sys.exc_info()

        base = i18n.t("界面出过一次错（已自动恢复）：详情见 outputs/logs/gui_errors.log")
        user_p = run_policy.Policy("user")
        dev_p = run_policy.Policy("developer")
        checks.append(("用户模式无 [DEV] 徽标、开发者模式有",
                       user_p.badge == "" and dev_p.badge == "[DEV] "))
        checks.append(("反向自证：用户模式状态条不含异常类型与堆栈",
                       user_p.exception_status(base, et, ev, tb) == base
                       and "_Boom" not in user_p.exception_status(base, et, ev, tb)
                       and user_p.exception_detail(et, ev, tb) == ""))
        dev_status = dev_p.exception_status(base, et, ev, tb)
        checks.append(("开发者模式状态条追加类型 + 文件:行号",
                       "_Boom" in dev_status and "[DEV]" in dev_status
                       and f":{tb.tb_lineno}" in dev_status))
        checks.append(("开发者模式可展开完整堆栈",
                       "Traceback" in dev_p.exception_detail(et, ev, tb)
                       and "_Boom" in dev_p.exception_detail(et, ev, tb)))
        checks.append(("用户模式不写诊断日志",
                       user_p.write_session_log(
                           run_policy.StartupReport(mode="user")) == ""))

        # 诊断日志路径唯一来源 log_dir()；用临时目录覆盖，别污染真实 logs/。
        import sphere_tracker.paths as paths
        orig_log_dir = paths.log_dir
        try:
            with tempfile.TemporaryDirectory() as tmp:
                paths.log_dir = lambda _cat: Path(tmp)
                rep = run_policy.StartupReport(mode="developer", python="3.13")
                written = dev_p.write_session_log(rep)
                logged = (Path(written).read_text(encoding="utf-8")
                          if written and Path(written).is_file() else "")
                checks.append(("开发者模式落盘诊断日志（log_dir 唯一产地）",
                               bool(written) and Path(written).is_file()
                               and "[DEV]" in logged
                               and ("自检" in logged
                                    or "startup" in logged.lower())))
        finally:
            paths.log_dir = orig_log_dir

        # 任务失败提示分层（2026-11-27）：钩子只回答"要不要详细"，
        # 文案留在 _task_runner.py。用户档不漏命令/日志路径，开发者档保留。
        from types import SimpleNamespace
        from apps._task_runner import TaskRunner

        class _FakeTask:
            tid = 9
            exit_code = 2
            stdout_lines = 1
            elapsed = lambda self: 1.0
            cmdline = lambda self: "python app.py --secret-flag"
            log_path = Path("logs/tasks/probe.log")

        for mode, want_detail in (("user", False), ("developer", True)):
            for case in ("quick", "long"):
                emitted: list[str] = []
                runner = TaskRunner(
                    root=None, on_log=emitted.append,
                    detail_hook=run_policy.Policy(mode).task_failure_verbose)
                fake = _FakeTask()
                if case == "long":       # 跑够久、输出够多 → 走"一般失败"分支
                    fake.stdout_lines = 10
                    fake.elapsed = lambda: 20.0
                runner._report_failure(fake)
                text = emitted[0] if emitted else ""
                needle = ("--secret-flag" if case == "quick" else "probe.log")
                checks.append((f"任务失败提示/{mode}/{case}：细节={want_detail}",
                               (needle in text) == want_detail))
                checks.append((f"任务失败提示/{mode}/{case}：保留结论",
                               "失败" in text))
            checks.append((f"任务失败提示/{mode}：策略钩子返回档位正确",
                           run_policy.Policy(mode).task_failure_verbose() is
                           (mode == "developer")))

        # active() 未配置时一律用户模式：测试直接建 App() 不会冒出开发按钮。
        run_policy.reset()
        checks.append(("策略未配置时回落用户模式（测试防污染）",
                       not run_policy.active().developer))
        configured_dev = run_policy.configure("developer").developer
        run_policy.reset()
        checks.append(("configure 生效、reset 可还原",
                       configured_dev and not run_policy.active().developer))
    except Exception as exc:                              # noqa: BLE001
        checks.append((f"双模式策略判据本身不抛异常（{exc}）", False))
        run_policy.reset()

    # 2026-11-25：GenTL 按钮触发的状态句/弹窗提取器原先扫不到，编译期
    # 钉住写入点必须走 i18n.t，别再退回裸中文（否则 --check 又会假绿）。
    cam_src = (ROOT / "apps" / "cameras_dialog.py").read_text(encoding="utf-8")
    stereo_src = (ROOT / "apps" / "_gui_stereo.py").read_text(encoding="utf-8")
    for label, needle, src in (
        ("相机窗 GenTL 连接状态", 'i18n.t("正在连接（Harvester/GenTL）…")', cam_src),
        ("相机窗首帧状态", 'i18n.t("已连接，等第一帧…")', cam_src),
        ("相机窗重绑提示",
         'i18n.tf("已绑定 {role} = GenTL 序列号 {serial}（写入 {path}）"',
         cam_src),
        ("双目窗 GenTL 提示",
         'i18n.t("Harvester/GenTL 相机会自动使用自身最高分辨率/帧率，"',
         stereo_src),
    ):
        checks.append((f"{label} 写入点已 i18n 化", needle in src))

    try:
        i18n.LANG_FILE = ROOT / "config" / "language.txt"
        i18n._current = "en-US"
        checks.append(("en-US 下失败结论翻成真英文（不含中文）",
                       bool(i18n.t(REASON_INVALIDATED))
                       and not _CN.search(i18n.t(REASON_INVALIDATED))
                       and bool(i18n.t(REASON_CANNOT_OPEN))
                       and not _CN.search(i18n.t(REASON_CANNOT_OPEN))))

        root = tk.Tk()
        root.withdraw()
        dlg = CamerasDialog(root)
        dlg.update_idletasks()
        dlg._events.put(("perror", 77, REASON_INVALIDATED,
                         "detail (english-safe)", "QQ"))
        dlg._drain()
        texts = _widget_texts(dlg)
        cn = [t for t in texts if _CN.search(t)]
        checks.append((f"英文模式相机报错路径无中文残留（残留 {len(cn)} 条）",
                       not cn))

        # 切回中文：_i18n_refresh + forget 应让同一句正确恢复中文，
        # 而不是停留在英文（旧版会把译文当原文记账，切不回来）。
        i18n._current = "zh-CN"
        dlg._i18n_refresh()
        zh = [t for t in _widget_texts(dlg) if "采集会话失效" in t]
        checks.append(("切回中文后报错结论正确恢复", bool(zh)))

        # 2026-11-24 第二轮截图：双目窗（大角度）四段说明 + 动态状态行
        # 在英文模式仍是中文。这里真建 App + 双目窗，扫控件文本；用户自定义
        # 的装置名属数据（如"实验性质大角度1"），只剔除它，骨架必须全英文。
        i18n._current = "en-US"
        from apps._gui_app import App
        # 构造即隐身（见 tests/_tksafe.py）：本判据只读控件文本，不需要可见窗口。
        import _tksafe  # noqa: F401
        app = App()
        app.withdraw()
        app.update_idletasks()
        stereo = app.open_stereo("angled")
        stereo.update_idletasks()
        s_texts = _widget_texts(stereo) + [stereo.title()]
        # 剔除用户数据：装置名出现在 "Rig profile: …" 这类句子里
        s_cn = [t for t in s_texts
                if _CN.search(t) and "Rig profile:" not in t
                and "｜" not in t]
        checks.append((f"英文模式双目窗骨架无中文残留（残留 {len(s_cn)} 条）",
                       not s_cn))
        checks.append(("双目窗标题翻成英文",
                       "Wide-angle stereo" in stereo.title()))
        stereo.destroy()

        # 用户模式真建门厅：不许出现任何开发者专属标识 / 入口。
        hub_texts = _widget_texts(app.hub)
        checks.append(("用户模式门厅没有 [DEV] 徽标与开发诊断入口",
                       not any("[DEV]" in t or "DEV diagnostics" in t
                              or "开发诊断" in t
                              for t in hub_texts)))

        # 开发者专属窗口：英文模式无中文残留；中文模式必须是中文
        # （2026-11-28 用户报"开发者模式校验只支持英文不支持中文"）。
        from apps import run_policy                 # 显式导入，避免前面判据异常时未绑定
        dev_p = run_policy.Policy("developer")
        dev_win = dev_p.show_dev_tools(app)
        dev_win.update_idletasks()
        dev_texts = _widget_texts(dev_win) + [dev_win.title()]
        checks.append(("英文模式开发者诊断窗无中文残留",
                       not [t for t in dev_texts if _CN.search(t)]))
        checks.append(("开发者诊断窗非模态", dev_win.grab_current() is None))
        dev_win.destroy()

        i18n._current = "zh-CN"
        dev_zh = dev_p.show_dev_tools(app)
        dev_zh.update_idletasks()
        zh_texts = _widget_texts(dev_zh) + [dev_zh.title()]
        checks.append(("中文模式开发者诊断窗显示中文（不是一屏英文）",
                       any("开发者诊断" in t for t in zh_texts)
                       and any("运行" in t for t in zh_texts)))
        dev_zh.destroy()
        i18n._current = "en-US"

        # 2026-11-27 深度探针固化：真回调注入异常，两模式行为必须分叉。
        # 用户模式只改状态条、不弹窗；开发者模式追加类型并弹非模态堆栈窗。
        def _status_text() -> str:
            try:
                return str(app.hub.status._label.cget("text"))
            except Exception:                          # noqa: BLE001
                return ""

        def _boom_info():
            try:
                raise ZeroDivisionError("probe dev detail")
            except ZeroDivisionError as exc:
                return type(exc), exc, exc.__traceback__

        et2, ev2, tb2 = _boom_info()
        run_policy.configure("user")
        before_wins = list(app.winfo_children())
        app._log_callback_exception(et2, ev2, tb2)
        app.update_idletasks()
        user_status = _status_text()
        checks.append((f"真回调：用户模式状态条不漏异常类型（{user_status[:60]}）",
                       "ZeroDivisionError" not in user_status
                       and "[DEV]" not in user_status))
        checks.append(("真回调：用户模式不弹堆栈窗",
                       len(app.winfo_children()) == len(before_wins)))

        et2, ev2, tb2 = _boom_info()
        run_policy.configure("developer")
        app._log_callback_exception(et2, ev2, tb2)
        app.update()                     # after(0) 只有完整 update 才投递
        dev_status = _status_text()
        checks.append((f"真回调：开发者模式状态条带类型与标记（{dev_status[:80]}）",
                       "ZeroDivisionError" in dev_status
                       and "[DEV]" in dev_status))
        stack_wins = [w for w in app.winfo_children()
                      if isinstance(w, tk.Toplevel)
                      and "[DEV]" in w.title()]
        checks.append(("真回调：开发者模式弹非模态堆栈窗",
                       bool(stack_wins) and stack_wins[0].grab_current() is None))
        if stack_wins:
            stack_body = "\n".join(_widget_texts(stack_wins[0]))
            for widget in _all_widgets(stack_wins[0]):
                if widget.winfo_class() == "Text":
                    try:
                        stack_body += "\n" + widget.get("1.0", "end")
                    except Exception:      # noqa: BLE001
                        pass
            checks.append(("堆栈窗含完整 Traceback",
                           "Traceback" in stack_body
                           and "ZeroDivisionError" in stack_body))
            stack_wins[0].destroy()
        del tb2
        run_policy.reset()
        app.destroy()

        # 启动模式选择窗：真建窗、真点按钮，英文模式不许有中文残留。
        from apps import _gui_run_mode as run_mode
        seen: list[str] = []
        mapped_ok: list[bool] = []

        def _click_developer() -> None:
            for w in root.winfo_children():
                if not isinstance(w, tk.Toplevel):
                    continue
                try:
                    title = w.title()
                except Exception:                         # noqa: BLE001
                    continue
                if title != i18n.t("选择运行模式"):
                    continue
                seen.extend(_widget_texts(w))
                mapped_ok.append(w.winfo_ismapped() == 1
                                 and w.state() == "normal")
                for widget in _all_widgets(w):
                    if (widget.winfo_class() == "TButton"
                            and widget.cget("text") == i18n.t("开发者模式")):
                        widget.invoke()
                        return
                w.destroy()             # 没找到按钮就关这个窗，避免测试挂死
                return

        root.after(50, _click_developer)
        picked = run_mode.choose(parent=root)
        checks.append(("模式选择窗点开发者按钮返回 developer",
                       picked == run_mode.DEVELOPER))
        checks.append(("模式选择窗真可见（不是 withdrawn 的隐形窗）",
                       bool(mapped_ok) and all(mapped_ok)))
        cn_pick = [t for t in seen if _CN.search(t)]
        checks.append((f"英文模式选择窗无中文残留（残留 {len(cn_pick)} 条）",
                       bool(seen) and not cn_pick))

        # 开发者清单窗：非模态，按钮/标题走词典；清单正文是原文（数据）。
        finding = guard.Finding("apps/_gui_probe.py", 7,
                                "未登记的新文案", "原因")
        notice = run_mode.show_findings(root, [finding])
        notice.update_idletasks()
        notice_texts = _widget_texts(notice) + [notice.title()]
        cn_notice = [t for t in notice_texts if _CN.search(t)]
        checks.append((f"英文开发者清单窗无中文残留（残留 {len(cn_notice)} 条）",
                       not cn_notice))
        checks.append(("开发者清单窗不抢走键盘焦点（非模态）",
                       notice.grab_current() is None))
        notice.destroy()

        # 自动化：SM_RUN_MODE 合法时直接返回，不许再弹窗卡住 CI。
        before = len(root.winfo_children())
        os.environ[run_mode.ENV_VAR] = "developer"
        try:
            env_pick = run_mode.choose(parent=root)
        finally:
            os.environ.pop(run_mode.ENV_VAR, None)
        checks.append(("SM_RUN_MODE 跳过弹窗直接返回指定模式",
                       env_pick == run_mode.DEVELOPER
                       and len(root.winfo_children()) == before))
    except Exception as exc:                              # noqa: BLE001
        checks.append((f"渲染级检查本身不抛异常（{exc}）", False))
    finally:
        try:
            if dlg is not None:
                dlg.destroy()
        except Exception:                                 # noqa: BLE001
            pass
        try:
            if root is not None:
                root.destroy()
        except Exception:                                 # noqa: BLE001
            pass
        i18n.LANG_FILE = old_file
        i18n._current = old_lang

    bad = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(("  OK   " if ok else "  FAIL ") + name)
    print(f"判定结果：{'全部通过' if not bad else '有不达标项 ' + str(len(bad))}")
    print("=" * 70)
    for b in bad:
        print("  FAIL", b)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
