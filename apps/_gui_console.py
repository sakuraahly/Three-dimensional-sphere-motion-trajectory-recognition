"""控制台窗口：任务表 + 运行日志（单例，任何窗口都能开）。

为什么单独一个文件（2026-10-27 计划书 §2.5）：门厅、单目窗、双目窗都要能打开它，
而它又是**唯一**能中断任务的窗口。放在 ``_gui_app`` 里会与 App 互相引用；
独立之后依赖是单向的：console → (widgets, task_runner)，不认识任何模式窗。

为什么"快测 / 全套回归 / 规范自查"也在这里（计划书 P4）：它们是开发者工具，
不属于用户的标定流程。摆在用户流程里会让人以为"跑标定之前要先点快测"。
"""

from __future__ import annotations

import os
import time
import tkinter as tk
from collections import deque
from tkinter import ttk
from typing import TYPE_CHECKING

from apps import i18n
from apps._gui_widgets import BG, Surface
from apps._task_registry import (
    clear_finished_history, registry_stamp, request_action_cancel)
from apps.run_all import quality_note_of_task

if TYPE_CHECKING:                                   # 只为类型注解，不产生运行期依赖
    from apps._gui_app import App

__all__ = ["ConsoleWindow", "MAX_LOG_WIDGET_LINES"]

#: 控制台日志控件与内存缓冲的行数上限（只留最近这么多行，防长跑任务把
#: Tk Text 撑到几十万行拖死界面）。
MAX_LOG_WIDGET_LINES = 4000


def _with_live_state(state: str, stage: str = "",
                     progress: float | None = None) -> str:
    """在运行状态后拼上实时阶段 / 进度（无值则原样返回，兼容旧任务桩）。"""
    text = str(stage or "").strip()
    if text:
        state += " · " + i18n.dynamic(text)
    if progress is not None:
        try:
            state += f" {float(progress):.0f}%"
        except (TypeError, ValueError):
            pass
    return state


def _record_elapsed_text(rec: dict) -> str:
    """任务行「已运行」列文案（外部记录）。

    已结束记录（``op == "end"``）绝不能再按 ``time.time() - started`` 走秒：
      * ``ended`` 是有效数值且 ``ended >= started > 0`` → ``f"{ended-started:.1f}s"``；
      * ``ended is None``（如 ``exited_unrecorded`` 幽灵结束）→ ``"—"``。
    只有仍在跑的记录（``op != "end"``）才用当前时间减 ``started``。
    """
    try:
        started = float(rec.get("started") or 0.0)
    except (TypeError, ValueError):
        started = 0.0
    if rec.get("op") == "end":
        ended_raw = rec.get("ended")
        ended: float | None
        try:
            ended = (float(ended_raw) if ended_raw is not None else None)
        except (TypeError, ValueError):
            ended = None
        if ended is not None and started > 0 and ended >= started:
            return f"{ended - started:.1f}s"
        return "—"
    elapsed = max(0.0, time.time() - started) if started > 0 else 0.0
    return f"{elapsed:.1f}s"


def _selected_from_trees(tree, run_tree=None) -> tuple[str, str] | None:
    """从「正在运行」或「全部任务」树里取当前选中项 ``(src, iid)``。"""
    if run_tree is not None:
        try:
            rsel = run_tree.selection()
        except tk.TclError:
            rsel = ()
        if rsel:
            return ("run", str(rsel[0]))
    try:
        tsel = tree.selection()
    except tk.TclError:
        tsel = ()
    if tsel:
        return ("all", str(tsel[0]))
    return None


# --------------------------------------------------------------------------- #
# 控制台：任务表 + 日志（单例，任何窗口都能开）
# --------------------------------------------------------------------------- #
class ConsoleWindow(tk.Toplevel):
    """任务表 + 日志。**唯一**能中断任务的窗口。

    为什么把"快测 / 全套回归 / 规范自查"也放这里（计划书 P4）：它们是开发者
    工具，不属于用户的标定流程。放在用户流程里会让人以为"跑标定要先点快测"。
    """

    def __init__(self, app: App) -> None:
        super().__init__(app)
        self.app = app
        self._syncing_selection = False
        self.configure(bg=BG)
        # 做大：任务表 5 行 + 日志 14 行在 560 高里挤成一条缝。
        # 屏幕逻辑 1600x1000 下 1100x780 放得下，且仍可拖拽缩放。
        self.geometry("1100x780")
        self.minsize(760, 520)
        self.surface = Surface(self)

        box = self.surface.card(
            self, "任务",
            "卡住时在这里中断：直接关窗口不会杀掉子进程，相机可能仍被占着。"
            "「中断」先试优雅退出，3 秒不退再强制结束整棵进程树。")
        # 表格要**双向**拉伸：只写 sticky="we" 时 frame 的高度按"内容请求高度"
        # 算，而 Treeview 的 height=5 与字体行高对不上时会溢出——按钮行就压在
        # 第 2 行上（2026-10-28 用户截图）。
        box.columnconfigure(0, weight=1)         # 横向铺满
        # ⚠ **必须走游标**：写死 row=1 时游标仍停在 1（card() 的 hint 占了 row=0
        # 之后只推到 1），于是紧随其后的 action_row 也拿到 row=1 ——
        # 按钮直接压在第 2 行上（2026-10-28 用户截图）。
        cols = ("id", "title", "pid", "elapsed", "status")
        heads = ("#", "任务", "PID", "已运行", "状态")
        # ⚠ 列宽单位是**像素**（`ttk.Treeview.column(width=)` 吃像素，不是字符数）。
        # 之前按字符数的直觉写成 (4, 34, 8, 9, 14)，结果"任务"列只有 34 px，
        # 标题被裁成"管理"两个字、行内文字还挤在一起（2026-10-28 用户截图）。
        widths = (46, 380, 84, 96, 96)

        def _columns(tv: ttk.Treeview) -> None:
            for c, h, w in zip(cols, heads, widths):
                # 列头跟内容的对齐方式一致：标题/状态左对齐，其余居中
                tv.heading(c, text=h,
                           anchor="w" if c in ("title", "status") else "center")
                tv.column(c, width=w, minwidth=w,
                          # 只有标题列吸收额外宽度：窗口放大时该变宽的是
                          # "任务"（它最长），不是 PID / 已运行 这种短字段。
                          stretch=(c == "title"),
                          anchor="w" if c in ("title", "status") else "center")

        # ① 「正在运行」独立列表 —— 用户原话："过去任何和新任务混在一起可以，
        # 但是还不够。还要单独展示现在正在运行的任务列表。"所以这是**新增**，
        # 不是替换：下面那张混排全表原样保留。放在上方，始终可见。
        row_run = self.surface._next_row(box)
        box.rowconfigure(row_run, weight=4)      # 纵向：4 行高，与下表 6 行成比例
        self._run_lf = ttk.LabelFrame(box, text="正在运行（0）")
        self._run_lf.grid(row=row_run, column=0, columnspan=9,
                          sticky="nsew", pady=(4, 4))
        self.run_tree = ttk.Treeview(self._run_lf, columns=cols,
                                     show="headings", height=4,
                                     selectmode="browse")
        _columns(self.run_tree)
        bar_run = ttk.Scrollbar(self._run_lf, orient="vertical",
                                command=self.run_tree.yview)
        self.run_tree.configure(yscrollcommand=bar_run.set)
        self.run_tree.pack(side="left", fill="both", expand=True)
        bar_run.pack(side="right", fill="y")
        self.run_tree.bind("<<TreeviewSelect>>", self._on_run_select)

        # ② 全部任务：旧表逐字保留，只多包一层 LabelFrame 当标题。
        row_all = self.surface._next_row(box)
        box.rowconfigure(row_all, weight=6)
        self._all_lf = ttk.LabelFrame(box, text="全部任务")
        self._all_lf.grid(row=row_all, column=0, columnspan=9,
                          sticky="nsew", pady=(4, 4))
        frame = ttk.Frame(self._all_lf)
        frame.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(frame, columns=cols, show="headings",
                                 height=6, selectmode="browse")
        _columns(self.tree)
        bar = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=bar.set)
        self.tree.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        row = self.surface.action_row(box)
        self.btn_stop_selected = self.surface.primary(row, "中断选中", self._stop_selected)
        self.btn_stop_all = self.surface.secondary(row, "中断全部", self._stop_all)
        self.btn_open_log = self.surface.secondary(row, "打开日志文件", self._open_log_file)
        self.btn_retry_selected = self.surface.secondary(
            row, i18n.t("重试选中"), self._retry_selected)
        self.btn_clear_finished = self.surface.secondary(
            row, i18n.t("清理已完成"), self._clear_finished)

        # fill="both", expand=True：日志区必须随窗口长，否则窗口放大之后
        # 内容仍是左上角一块（2026-10-28 截图就是这个）。
        logbox = self.surface.card(self, "运行日志", "",
                                   fill="both", expand=True)
        # 日志缓冲（过滤 / 裁剪只动内存与 Text 控件，不改磁盘日志）。
        self._all_log_lines: deque[str] = deque(maxlen=MAX_LOG_WIDGET_LINES)
        self._log_filter_var = tk.StringVar(master=self, value="")
        self._only_selected_var = tk.BooleanVar(master=self, value=False)
        row_filter = self.surface._next_row(logbox)
        filter_row = ttk.Frame(logbox)
        filter_row.grid(row=row_filter, column=0, columnspan=9,
                        sticky="we", pady=(0, 4))
        ttk.Label(filter_row, text=i18n.t("搜索")).pack(
            side="left", padx=(0, 4))
        self.entry_log_filter = ttk.Entry(
            filter_row, textvariable=self._log_filter_var, width=24)
        self.entry_log_filter.pack(side="left", padx=(0, 8))
        self.chk_only_selected = ttk.Checkbutton(
            filter_row, text=i18n.t("仅看选中任务"),
            variable=self._only_selected_var,
            command=self._apply_log_filter)
        self.chk_only_selected.pack(side="left", padx=(0, 8))
        self.btn_clear_log = self.surface.secondary(
            filter_row, i18n.t("清空日志"), self._clear_log)
        # 14 → 10：腾出 4 行给上面新增的「正在运行」表；窗口 1100x780 与
        # minsize(760,520) 不变，日志区仍可随窗口拉伸。
        self.text = tk.Text(logbox, height=10, wrap="none", state="disabled",
                            font=("Consolas", 9), bg="#f8fafc")
        row_log = self.surface._next_row(logbox)   # Text 与滚动条共用这一行
        self.text.grid(row=row_log, column=0, columnspan=9, sticky="nsew")
        logbox.rowconfigure(row_log, weight=1)
        logbox.columnconfigure(0, weight=1)     # 列也要权重，否则只长高不长宽
        bar2 = ttk.Scrollbar(logbox, orient="vertical", command=self.text.yview)
        bar2.grid(row=row_log, column=9, sticky="ns")
        self.text.configure(yscrollcommand=bar2.set)
        try:
            self._log_filter_var.trace_add(
                "write", lambda *_a: self._apply_log_filter())
        except Exception:                           # noqa: BLE001
            pass
        for line in app.recent_log():
            self._append(line)
        self._log_cb = self._append
        app.subscribe_log(self._log_cb)
        self.refresh()
        #: 进程内行动任务（相机枚举 / 预览 / 角色绑定 / 导出…）不经过
        #: TaskRunner，没有 on_change 回调。轮询账本的 (mtime, size)，
        #: 一有新记录就自动刷新两张表 —— 否则用户盯着控制台永远看不到
        #: 那些"执行了却没记录"的任务。
        self._registry_stamp = registry_stamp()
        self._last_running_refresh = time.monotonic()
        self._registry_after = self.after(700, self._poll_registry)

    # ---------- 日志 ----------
    def _line_matches_filter(self, text: str) -> bool:
        """当前关键字 / 「仅看选中任务」两个条件是否都匹配这一行。"""
        line = str(text)
        try:
            query = str(self._log_filter_var.get()).strip().lower()
        except (AttributeError, tk.TclError):
            query = ""
        if query and query not in line.lower():
            return False
        try:
            only_selected = bool(self._only_selected_var.get())
        except (AttributeError, tk.TclError):
            only_selected = False
        if not only_selected:
            return True
        tid_fn = getattr(self, "_selected_tid", None)
        ext_fn = getattr(self, "_selected_ext_key", None)
        try:
            tid = tid_fn() if callable(tid_fn) else None
            ext_key = ext_fn() if callable(ext_fn) else None
        except Exception:                               # noqa: BLE001
            tid, ext_key = None, None
        if tid is not None:
            return (f"[{tid}]" in line or f"[任务 {tid}]" in line
                    or f"[任务 {tid} " in line)
        if ext_key:
            return str(ext_key) in line
        return False

    def _trim_log_widget(self) -> None:
        """把 Text 控件的行数裁到 ``MAX_LOG_WIDGET_LINES``（砍最旧的）。"""
        try:
            end_line = int(str(self.text.index("end-1c")).split(".")[0])
            if end_line > MAX_LOG_WIDGET_LINES:
                excess = end_line - MAX_LOG_WIDGET_LINES
                self.text.delete("1.0", f"{excess + 1}.0")
        except (tk.TclError, ValueError):
            pass

    def _insert_log_text(self, text: str) -> None:
        """把一行/一段文本插进 Text 控件（只在缓冲区过滤命中时调用）。"""
        try:
            at_bottom = self.text.yview()[1] >= 0.999
            self.text.configure(state="normal")
            self.text.insert("end", text + "\n")
            self._trim_log_widget()
            if at_bottom:
                self.text.see("end")
            self.text.configure(state="disabled")
        except tk.TclError:
            pass

    def _append(self, text: str) -> None:
        """追加一行；**只有本来就贴着底**才自动滚（用户往上翻时不许拽回来）。

        同时写入有界内存缓冲 ``_all_log_lines``（maxlen=4000），过滤/重绘
        以缓冲为准；未命中当前过滤条件的行只进缓冲，不进控件。
        """
        lines = getattr(self, "_all_log_lines", None)
        if lines is None:
            lines = self._all_log_lines = deque(maxlen=MAX_LOG_WIDGET_LINES)
        lines.append(text)
        if self._line_matches_filter(text):
            self._insert_log_text(text)

    def _apply_log_filter(self) -> None:
        """按当前搜索词 / 仅看选中任务，从内存缓冲重绘日志控件。"""
        lines = getattr(self, "_all_log_lines", None)
        text_widget = getattr(self, "text", None)
        if lines is None or text_widget is None:
            return
        try:
            matched = [line for line in lines
                       if self._line_matches_filter(line)]
            text_widget.configure(state="normal")
            text_widget.delete("1.0", "end")
            if matched:
                text_widget.insert("end", "\n".join(str(x) for x in matched) + "\n")
                self._trim_log_widget()
            text_widget.see("end")
            text_widget.configure(state="disabled")
        except tk.TclError:
            pass

    def _clear_log(self) -> None:
        """清空控制台日志缓冲与控件（不动磁盘日志，也不清 App 历史缓冲）。"""
        lines = getattr(self, "_all_log_lines", None)
        if lines is not None:
            lines.clear()
        try:
            self.text.configure(state="normal")
            self.text.delete("1.0", "end")
            self.text.configure(state="disabled")
        except tk.TclError:
            pass

    # ---------- 任务表 ----------
    def _poll_registry(self) -> None:
        """账本一变就刷新（running / 全部任务两张表都跟着走）。

        账本 stamp 没变但仍有任务在跑时，用单调时钟每 ~1 秒补一次刷新，
        让「已运行」列继续走秒（外部任务账本在运行期间不会写新行）；空闲
        时只做一次 stat，不触发全表重建，CPU 接近 0。
        """
        try:
            stamp = registry_stamp()
            now = time.monotonic()
            changed = stamp != getattr(self, "_registry_stamp", None)
            should_refresh = changed
            if changed:
                self._registry_stamp = stamp
                self._last_running_refresh = now
            else:
                last = getattr(self, "_last_running_refresh", 0.0)
                if now - last >= 1.0:
                    running = False
                    try:
                        running = bool(self.app.tasks.external_running())
                    except AttributeError:
                        pass
                    if not running:
                        try:
                            running = bool(self.app.tasks.running())
                        except AttributeError:
                            pass
                    if running:
                        self._last_running_refresh = now
                        should_refresh = True
            if should_refresh:
                self.refresh()
        except tk.TclError:
            return
        try:
            self._registry_after = self.after(700, self._poll_registry)
        except tk.TclError:
            pass

    def refresh(self) -> None:
        try:
            run_tree = getattr(self, "run_tree", None)
            try:
                run_was_selected = bool(run_tree is not None and run_tree.selection())
            except tk.TclError:
                run_was_selected = False
            sel = self._selected_tid()
            # getattr 兜底：质量状态那节的替身只给 `_selected_tid`，
            # 不给这张新增的辅助方法，表照旧渲染。
            sel_ext_fn = getattr(self, "_selected_ext_key", None)
            sel_ext = sel_ext_fn() if sel_ext_fn is not None else None
            for item in self.tree.get_children():
                self.tree.delete(item)
            for t in self.app.tasks.tasks():
                if t.running:
                    state = i18n.t("运行中")
                    state = _with_live_state(
                        state, getattr(t, "stage", ""),
                        getattr(t, "progress", None))
                elif t.exit_code == 0:
                    state = i18n.t("完成")
                    # 质量差也返回 0、也照常出结果；把质量状态并到这一行，
                    # 别让「完成」两个字把「仅供参考」盖过去。
                    # 解析只在结束后发生、内部已兜底；这里再包一层，
                    # 一行脏日志绝不能把整张任务表搞崩。
                    try:
                        note = quality_note_of_task(t)
                    except Exception:                       # noqa: BLE001
                        note = ""
                    if note:
                        state += note
                else:
                    state = i18n.tf("返回码 {code}", code=t.exit_code)
                if t.kill_note:
                    state += i18n.t("（未停干净）")
                self.tree.insert("", "end", iid=str(t.tid),
                                 values=(t.tid, i18n.dynamic(t.title), t.proc.pid,
                                         f"{t.elapsed():.1f}s", state))
            # 跨进程 / 进程内行动任务的历史：以前这张表只有本进程 runner 的
            # Task，data_manager 导出、相机预览、角色绑定跑完就彻底消失 ——
            # 用户看到的就是"任务执行了，管理器里完全没有记录"。
            # source=="runner" 的记录本进程已有 Task 行，跳过以免同一任务两行。
            try:
                history = list(self.app.tasks.external_history())
            except AttributeError:                         # 旧替身没有这方法
                history = []
            seen_ext: set[str] = set()
            for rec in history:
                if rec.get("source") == "runner":
                    continue
                key = str(rec.get("key") or "")
                if not key:
                    continue
                iid = f"ext-{key}"
                if iid in seen_ext or self.tree.exists(iid):
                    continue
                seen_ext.add(iid)
                elapsed_text = _record_elapsed_text(rec)
                code = rec.get("exit_code")
                if rec.get("op") == "end":
                    state = (i18n.t("完成") if code in (0, None)
                             else i18n.tf("返回码 {code}", code=code))
                    reason = str(rec.get("stop_reason") or "")
                    if reason:
                        state += i18n.tf("（{reason}）",
                                         reason=i18n.dynamic(reason))
                    st = str(rec.get("status") or "")
                    if st:
                        state += f" · {i18n.t(st)}"
                else:
                    state = i18n.t("运行中")
                    state = _with_live_state(
                        state, rec.get("stage", ""), rec.get("progress"))
                self.tree.insert("", "end", iid=iid,
                                 values=(rec.get("tid", "—"),
                                         i18n.dynamic(str(rec.get("title") or "?")),
                                         rec.get("pid", "?"),
                                         elapsed_text, state))
            # 独立「正在运行」列表：本进程 runner 的 + 跨进程账本里的外部任务。
            # getattr 兜底：替身/测试桩（如第 10 节的质量状态测试）没有这两个
            # 方法时表就空着，绝不破坏既有全表渲染。
            try:
                local = list(self.app.tasks.running())
            except AttributeError:                         # 旧替身没有这方法
                local = []
            # 跨进程：data_manager 的导出线程 / 它开的查看器都不在本进程的
            # TaskRunner 里，只能从账本读。这是"任务没进管理器"那半边的解药。
            try:
                external = list(self.app.tasks.external_running())
            except AttributeError:                         # 旧替身没有这方法
                external = []
            filler = getattr(self, "_fill_running", None)
            if filler is not None:
                filler(local, external)
            self._syncing_selection = True
            try:
                if run_was_selected and run_tree is not None:
                    if sel is not None and run_tree.exists(str(sel)):
                        run_tree.selection_set(str(sel))
                    elif sel_ext is not None and run_tree.exists(str(sel_ext)):
                        run_tree.selection_set(str(sel_ext))
                else:
                    if sel is not None and self.tree.exists(str(sel)):
                        self.tree.selection_set(str(sel))
                    elif sel_ext is not None and self.tree.exists(f"ext-{sel_ext}"):
                        self.tree.selection_set(f"ext-{sel_ext}")
            finally:
                self._syncing_selection = False
            btn_fn = getattr(self, "_refresh_buttons", None)
            if btn_fn is not None:
                btn_fn()
        except tk.TclError:
            pass

    def _fill_running(self, local: list, external: list[dict]) -> None:
        """填「正在运行」表并更新标题计数（旧替身没有这张表时直接返回）。"""
        run_tree = getattr(self, "run_tree", None)
        if run_tree is None:
            return
        for item in run_tree.get_children():
            run_tree.delete(item)
        rows: list[tuple[str, tuple]] = []
        for t in local:
            state = _with_live_state(
                i18n.t("运行中"), getattr(t, "stage", ""),
                getattr(t, "progress", None))
            rows.append((str(t.tid), (t.tid, i18n.dynamic(t.title), t.proc.pid,
                                      f"{t.elapsed():.1f}s", state)))
        for rec in external:
            # runner 写的记录本进程已有 Task 对象，跳过以免同一任务显示两行；
            # 只留 data_manager 那种跨进程的。
            if rec.get("source") == "runner":
                continue
            elapsed_text = _record_elapsed_text(rec)
            key = str(rec.get("key") or
                      f"ext-{rec.get('pid')}-{rec.get('tid')}")
            # 进程内行动任务（kind=action）用的是当前 GUI 进程自己的 PID，
            # 但它是"任务"不是"外部子进程" —— 状态列要说清这一点。
            state = (i18n.t("运行中") if rec.get("kind") == "action"
                     else i18n.t("运行中（外部）"))
            st = str(rec.get("status") or "")
            if st:
                state += f" · {i18n.dynamic(st)}"
            state = _with_live_state(
                state, rec.get("stage", ""), rec.get("progress"))
            rows.append((key, (rec.get("tid", "?"),
                               i18n.dynamic(str(rec.get("title") or "?")),
                               rec.get("pid", "?"), elapsed_text, state)))
        for iid, values in rows:
            run_tree.insert("", "end", iid=iid, values=values)
        lf = getattr(self, "_run_lf", None)
        if lf is not None:
            try:
                lf.configure(text=i18n.tf("正在运行（{n}）", n=len(rows)))
            except tk.TclError:
                pass

    def _selected_tid(self) -> int | None:
        active = _selected_from_trees(self.tree, getattr(self, "run_tree", None))
        if active is None:
            return None
        _src, iid = active
        if iid.startswith("ext-"):
            return None
        # 历史行 iid 是 "ext-<key>" 或外部任务 key，不是纯数字 tid
        try:
            return int(iid)
        except (TypeError, ValueError):
            return None

    def _selected_ext_key(self) -> str | None:
        active = _selected_from_trees(self.tree, getattr(self, "run_tree", None))
        if active is None:
            return None
        src, iid = active
        if src == "all":
            return iid[4:] if iid.startswith("ext-") else None
        # run_tree 中本进程任务用纯数字 tid，外部/行动任务直接以 key 作 iid
        try:
            int(iid)
            return None
        except (TypeError, ValueError):
            return iid

    def _refresh_buttons(self) -> None:
        btn_stop = getattr(self, "btn_stop_selected", None)
        btn_log = getattr(self, "btn_open_log", None)
        tid = self._selected_tid()
        ext_key = self._selected_ext_key()
        task = self._task_of_tid(tid)
        if btn_stop is not None:
            can_stop = False
            if task is not None:
                can_stop = bool(task.running)
            elif ext_key is not None:
                try:
                    running = list(self.app.tasks.external_running())
                except AttributeError:
                    running = []
                can_stop = any(str(r.get("key")) == ext_key for r in running)
            try:
                btn_stop.state(["!disabled"] if can_stop else ["disabled"])
            except tk.TclError:
                pass
        if btn_log is not None:
            can_log = task is not None and task.log_path is not None
            try:
                btn_log.state(["!disabled"] if can_log else ["disabled"])
            except tk.TclError:
                pass
        btn_retry = getattr(self, "btn_retry_selected", None)
        if btn_retry is not None:
            # 只允许重试**已结束**的本地任务（外部任务没有 cmd 可重放）。
            can_retry = task is not None and not bool(task.running)
            try:
                btn_retry.state(["!disabled"] if can_retry else ["disabled"])
            except tk.TclError:
                pass
        btn_clear = getattr(self, "btn_clear_finished", None)
        if btn_clear is not None:
            try:
                btn_clear.state(["!disabled"])
            except tk.TclError:
                pass

    def _on_select(self, _evt=None) -> None:
        if getattr(self, "_syncing_selection", False):
            return
        run_tree = getattr(self, "run_tree", None)
        try:
            has_sel = bool(self.tree.selection())
        except tk.TclError:
            has_sel = False
        if has_sel and run_tree is not None:
            self._syncing_selection = True
            try:
                if run_tree.selection():
                    run_tree.selection_set(())
            except tk.TclError:
                pass
            finally:
                self._syncing_selection = False
        tid = self._selected_tid()
        if tid is not None:
            self.app.tasks.select(tid)
        btn_fn = getattr(self, "_refresh_buttons", None)
        if btn_fn is not None:
            btn_fn()

    def _on_run_select(self, _evt=None) -> None:
        if getattr(self, "_syncing_selection", False):
            return
        run_tree = getattr(self, "run_tree", None)
        if run_tree is None:
            return
        try:
            has_sel = bool(run_tree.selection())
        except tk.TclError:
            has_sel = False
        if has_sel:
            self._syncing_selection = True
            try:
                if self.tree.selection():
                    self.tree.selection_set(())
            except tk.TclError:
                pass
            finally:
                self._syncing_selection = False
        tid = self._selected_tid()
        if tid is not None:
            self.app.tasks.select(tid)
        btn_fn = getattr(self, "_refresh_buttons", None)
        if btn_fn is not None:
            btn_fn()

    def _task_of_tid(self, tid: int | None):
        if tid is None:
            return None
        return next((t for t in self.app.tasks.tasks() if t.tid == tid), None)

    def _stop_selected(self) -> None:
        ext_key = self._selected_ext_key()
        if ext_key is not None:
            try:
                running = list(self.app.tasks.external_running())
            except AttributeError:
                running = []
            rec = next((r for r in running
                        if str(r.get("key")) == ext_key), None)
            if rec is not None and rec.get("cancelable"):
                ok = request_action_cancel(ext_key)
                self._append("[任务] " + ("已请求中断" if ok
                                        else "取消回调没接住请求，任务可能已结束"))
            elif rec is not None and rec.get("kind") != "action":
                try:
                    pid_val = int(rec.get("pid") or 0)
                except (TypeError, ValueError):
                    pid_val = 0
                kill_fn = getattr(self.app.tasks, "kill_pid_tree", None)
                if pid_val > 0 and pid_val != os.getpid() and kill_fn is not None:
                    ok = kill_fn(pid_val)
                    self._append(
                        i18n.tf("[外部任务 PID {pid}] 已确认停掉", pid=pid_val)
                        if ok else i18n.tf(
                            "[外部任务 PID {pid}] 未能确认停掉，可能已结束或无权限",
                            pid=pid_val))
                else:
                    self._append("[提示] 这个任务不可中断（瞬时操作或已结束）")
            else:
                # 瞬时操作（角色绑定 / 枚举 / 保存）跑得太快，没有取消点 ——
                # 如实说"不可中断"，绝不谎报"已停掉"。
                self._append("[提示] 这个任务不可中断（瞬时操作或已结束）")
            self.refresh()
            return
        task = self._task_of_tid(self._selected_tid())
        if task is None:
            self._append("[提示] 先在表里选一个任务")
            return
        ok = self.app.tasks.stop(task, graceful=True)
        self._append(f"[任务 {task.tid}] " + ("已确认停掉" if ok
                                             else "未能确认停掉，请看上面的原因"))
        self.refresh()

    def _stop_all(self) -> None:
        ok = self.app.tasks.stop_all(graceful=True)
        try:
            actions = [r for r in self.app.tasks.external_running()
                       if r.get("kind") == "action" and r.get("cancelable")]
        except AttributeError:
            actions = []
        asked = sum(1 for r in actions
                    if request_action_cancel(str(r.get("key") or "")))
        extra = (f"；行动任务请求中断 {asked}/{len(actions)} 个"
                 if actions else "")
        self._append(f"[任务] 确认停掉 {ok} 个" + extra)
        self.refresh()

    def _retry_selected(self) -> None:
        """重试选中的已结束本地任务（沿用原 cmd/title/owner/on_done）。"""
        task = self._task_of_tid(self._selected_tid())
        if task is None:
            self._append("[提示] 先在表里选一个已完成的任务")
            return
        if task.running:
            self._append(f"[任务 {task.tid}] 仍在运行，无需重试")
            return
        restart_fn = getattr(self.app.tasks, "restart", None)
        if restart_fn is None:
            self._append("[提示] 当前任务运行器不支持重试")
            return
        new_task = restart_fn(task)
        if new_task is task:
            self._append(f"[任务 {task.tid}] 仍在运行，未重复启动")
        else:
            new_tid = getattr(new_task, "tid", task.tid)
            self._append(f"[任务 {task.tid}] 已重试，新任务 {new_tid}")
        self.refresh()

    def _clear_finished(self) -> None:
        """清理已完成本地任务 + 账本里的已结束历史（不动磁盘日志文件）。"""
        local_n = 0
        clear_fn = getattr(self.app.tasks, "clear_finished", None)
        if clear_fn is not None:
            try:
                local_n = int(clear_fn() or 0)
            except Exception as exc:                    # noqa: BLE001
                self._append(f"[提示] 清理本地已完成任务失败：{exc}")
        try:
            hist_n = int(clear_finished_history() or 0)
        except Exception as exc:                        # noqa: BLE001
            hist_n = 0
            self._append(f"[提示] 清理任务历史失败：{exc}")
        self._append(f"[任务] 已清理 {local_n} 个已完成任务、"
                     f"{hist_n} 条历史记录")
        self.refresh()

    def _open_log_file(self) -> None:
        task = self._task_of_tid(self._selected_tid())
        if task is None or task.log_path is None:
            self._append("[提示] 这个任务没有日志文件")
            return
        try:
            import os
            os.startfile(str(task.log_path))            # noqa: S606
        except Exception as exc:                        # noqa: BLE001
            self._append(f"[提示] 打不开日志文件：{exc}")

    def _i18n_refresh(self) -> None:
        """切语言时重画两张任务表（`i18n.apply` 的约定钩子）。

        任务标题与状态是运行时拼的：`refresh()` 会按当前语言重算
        `i18n.dynamic(title)`。没有这个钩子时，`_apply_tree` 把创建时的
        英文记成"原文"，之后切回中文只能拿英文去查中文 key，永远切不回来。
        `apply()` 遇到钩子不会再遍历子树，所以这里补 `apply_self/children`。
        """
        try:
            self.refresh()
        finally:
            i18n.apply_self(self)
            i18n.apply_children(self)

    def on_close(self) -> None:
        self.app.unsubscribe_log(self._log_cb)
        after = getattr(self, "_registry_after", None)
        if after is not None:
            try:
                self.after_cancel(after)
            except tk.TclError:
                pass


