"""清理/回收站 GUI：先预览，再软删除；彻底删除只发生在回收站里。

`apps/_cleanup.py` 负责路径安全与移动，本文件只做确认和展示。
"""

from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, simpledialog, ttk

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from apps import i18n  # noqa: E402
from apps._bg import Background  # noqa: E402
from apps._cleanup import (  # noqa: E402
    MODES,
    CleanupPlan,
    _fmt_bytes,
    list_trash,
    move_to_trash,
    plan_cleanup,
    purge_batch,
    restore_batch,
    trash_root,
)

WARN = "#b45309"


class CleanupDialog(tk.Toplevel):
    """一次清理：整个会话或只清 derived/，只移到回收站。"""

    def __init__(self, parent, sessions_root: str | Path,
                 targets: list[str | Path], on_done=None) -> None:
        super().__init__(parent)
        self.title("清理会话（先移到回收站）")
        # 同垃圾管理器：去掉 `transient()`，标题栏才有标准的最小化/最大化/关闭。
        # 原来还带 `grab_set()`，窗口最小化后主窗口会整个点不动 —— 一并去掉，
        # 重复打开由数据管理里的单例挡住（这是移进回收站的操作，不是模态确认）。
        self.resizable(True, True)
        self.root_dir = Path(sessions_root).resolve()
        self.targets = [Path(t) for t in targets]
        self.on_done = on_done
        self.plan: CleanupPlan | None = None
        # 搬几 GB 目录是 IO：留在主线程会整窗"未响应"（2026-11-28）。
        self._job = Background(self)
        # 统计待清理文件大小（`_tree_size` 递归 stat）同样可能很慢（GB 级目录），
        # 单独一个后台任务，不能把打开窗口/切换清理方式卡住（2026-12-15）。
        self._plan_job = Background(self)
        self._plan_key: tuple[str, int] | None = None
        self._plan_gen = 0
        self._plan_pending: tuple[tuple[str, int], object] | None = None
        self._build()
        self._preview()

    def _build(self) -> None:
        top = ttk.Frame(self, padding=12)
        top.pack(fill="both", expand=True)
        ttk.Label(top, text="⚠ 这里只把目录移到回收站，不会直接永久删除。",
                  foreground=WARN, font=("Microsoft YaHei UI", 10, "bold")).pack(anchor="w")
        ttk.Label(top, text=i18n.tf("sessions 根目录：{path}",
                                    path=self.root_dir),
                  wraplength=760).pack(anchor="w", pady=(4, 2))
        ttk.Label(top, text=i18n.tf("回收站：{path}",
                                    path=trash_root(self.root_dir)),
                  wraplength=760).pack(anchor="w", pady=(0, 8))

        self.mode_var = tk.StringVar(value="session")
        box = ttk.LabelFrame(top, text="清理方式", padding=8)
        box.pack(fill="x", pady=(0, 8))
        for key, text in MODES.items():
            ttk.Radiobutton(box, text=i18n.t(text), value=key,
                            variable=self.mode_var,
                            command=self._preview).pack(anchor="w", pady=1)

        keep = ttk.Frame(top)
        keep.pack(fill="x", pady=(0, 8))
        ttk.Label(keep, text="保留最新").pack(side="left")
        self.keep_var = tk.StringVar(value="0")
        ttk.Spinbox(keep, from_=0, to=max(0, len(self.targets)), width=5,
                    textvariable=self.keep_var,
                    command=self._preview).pack(side="left", padx=(4, 4))
        ttk.Label(keep, text="个（按会话名倒序；0=不保留）").pack(side="left")

        self.summary = ttk.Label(top, text="", font=("Consolas", 10))
        self.summary.pack(anchor="w", pady=(0, 4))
        paths_box = ttk.Frame(top)
        paths_box.pack(fill="both", expand=True, pady=(0, 8))
        self.paths = tk.Text(paths_box, height=10, wrap="none")
        self.paths.pack(side="left", fill="both", expand=True)
        psb = ttk.Scrollbar(paths_box, orient="vertical", command=self.paths.yview)
        psb.pack(side="right", fill="y")
        self.paths.configure(yscrollcommand=psb.set)

        bar = ttk.Frame(top)
        bar.pack(fill="x")
        ttk.Button(bar, text="刷新预览", command=self._preview).pack(side="left")
        ttk.Button(bar, text="移到回收站", command=self._move).pack(side="right")
        ttk.Button(bar, text="取消", command=self.destroy).pack(side="right", padx=(0, 6))

    def _keep_latest(self) -> int:
        try:
            return max(0, int(self.keep_var.get().strip() or "0"))
        except ValueError:
            return 0

    def _alive(self) -> bool:
        try:
            return bool(self.winfo_exists())
        except tk.TclError:
            return False

    def _job_error(self, title: str, exc: BaseException) -> None:
        if not self._alive():
            return
        try:
            messagebox.showerror(
                title, f"{type(exc).__name__}: {exc}", parent=self)
        except tk.TclError:
            pass

    def _preview(self, then=None) -> None:
        """统计待清理文件并刷新预览。**统计在后台**；``then`` 在结果就绪后调用。

        没有缓存命中时立刻把摘要改成「正在统计…」，不让用户对着旧数字按
        「移到回收站」；同一时刻只跑一次统计，期间再点会在完成后按最新的
        清理方式/保留数重算一次。
        """
        if not self._alive():
            return
        key = (self.mode_var.get(), self._keep_latest())
        if (self.plan is not None and self._plan_key == key
                and not self._plan_job.busy):
            self._show_plan(self.plan)
            if callable(then):
                then()
            return
        if self._plan_job.busy:
            self._plan_pending = (key, then)
            self._plan_gen += 1
            return
        self._plan_pending = None
        gen = self._plan_gen + 1
        self._plan_gen = gen
        mode = key[0]
        keep_latest = key[1]
        root = self.root_dir
        targets = list(self.targets)
        try:
            self.summary.configure(text=i18n.t("正在统计待清理文件…"))
            self.paths.delete("1.0", "end")
        except tk.TclError:
            return

        def work():
            # allow_nested：会话按装置分区后躺在 data/stereo/<mode>/<时间戳>，
            # 不放宽的话数据管理里勾中分区里的会话会报"只能清理直接子目录"。
            return plan_cleanup(root, targets, mode=mode,
                                keep_latest=keep_latest, allow_nested=True)

        def done(plan) -> None:
            if not self._alive():
                return
            if gen == self._plan_gen:
                self.plan = plan
                self._plan_key = key
                self._show_plan(plan)
            if self._plan_pending is not None:
                _pending_key, pending_then = self._plan_pending
                self._plan_pending = None
                self._preview(then=pending_then)

        def failed(exc) -> None:
            if not self._alive():
                return
            if gen == self._plan_gen:
                self.plan = None
                self._plan_key = None
                try:
                    self.summary.configure(
                        text=i18n.tf("预览失败：{exc}", exc=exc))
                    self.paths.delete("1.0", "end")
                except tk.TclError:
                    return
            if self._plan_pending is not None:
                _pending_key, pending_then = self._plan_pending
                self._plan_pending = None
                self._preview(then=pending_then)

        if not self._plan_job.start(work, on_done=done, on_error=failed,
                                    name="cleanup-plan"):
            self._plan_pending = (key, then)

    def _show_plan(self, plan: CleanupPlan) -> None:
        if not self._alive():
            return
        try:
            plan_summary = i18n.tf(
                "{sessions} 个会话 / {files} 个文件 / {size}",
                sessions=len(plan.items), files=plan.total_files,
                size=_fmt_bytes(plan.total_bytes))
            self.summary.configure(
                text=i18n.tf("将移动 {summary}；跳过 {n} 项",
                             summary=plan_summary, n=len(plan.skipped)))
            lines = []
            for item in plan.items:
                lines.append(f"{item.source}  ({item.files} 文件, {item.bytes} B)")
            for note in plan.skipped:
                lines.append(f"[跳过] {note}")
            self.paths.delete("1.0", "end")
            self.paths.insert("end", "\n".join(lines))
        except tk.TclError:
            pass

    def _move(self) -> None:
        self._preview(then=self._confirm_move)

    def _confirm_move(self) -> None:
        if not self._alive():
            return
        if self.plan is None or not self.plan.items:
            messagebox.showinfo("清理", "没有可移动的目录。", parent=self)
            return
        if not messagebox.askyesno(
                "确认移到回收站",
                f"{self.plan.summary()}\n\n只移到回收站，可在『回收站』恢复。继续？",
                parent=self):
            return
        plan = self.plan                 # 固定住：后台跑的时候用户可能又点预览
        started = self._job.start(
            lambda: move_to_trash(self.root_dir, plan, label="manual"),
            on_done=self._moved,
            on_error=lambda exc: self._job_error("清理失败", exc),
            name="cleanup-move")
        if not started:
            messagebox.showinfo("清理", "上一次清理还在进行，请稍候。", parent=self)
            return
        try:
            self.summary.configure(text="正在移到回收站…")
        except tk.TclError:
            pass

    def _moved(self, batch) -> None:
        if not self._alive():
            return
        messagebox.showinfo(
            "已移到回收站",
            f"批次：{batch}\n\n可在数据管理的『回收站』恢复或彻底删除。",
            parent=self)
        if self.on_done:
            self.on_done()
        if self._alive():
            self.destroy()


class TrashDialog(tk.Toplevel):
    """回收站：恢复，或输入 DELETE 后彻底删除。"""

    def __init__(self, parent, sessions_root: str | Path, on_done=None) -> None:
        super().__init__(parent)
        self.title("回收站")
        # 同 CleanupDialog：标准窗口 + 非模态，能最小化/最大化（2026-11-05）。
        self.resizable(True, True)
        self.root_dir = Path(sessions_root).resolve()
        self.on_done = on_done
        self.batches = []
        self._job = Background(self)
        self._build()
        self.refresh()

    def _build(self) -> None:
        top = ttk.Frame(self, padding=12)
        top.pack(fill="both", expand=True)
        ttk.Label(top, text=i18n.tf("回收站：{path}",
                                    path=trash_root(self.root_dir)),
                  wraplength=760).pack(anchor="w", pady=(0, 8))
        cols = ("batch", "created", "mode", "items", "size")
        heads = ("批次", "时间", "方式", "项数", "大小")
        widths = (210, 150, 70, 55, 110)
        self.tree = ttk.Treeview(top, columns=cols, show="headings",
                                 selectmode="browse", height=12)
        for c, h, w in zip(cols, heads, widths):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="w", stretch=(c == "batch"))
        self.tree.pack(fill="both", expand=True, pady=(0, 8))
        bar = ttk.Frame(top)
        bar.pack(fill="x")
        ttk.Button(bar, text="刷新", command=self.refresh).pack(side="left")
        ttk.Button(bar, text="恢复选中", command=self._restore).pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="彻底删除选中", command=self._purge).pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="关闭", command=self.destroy).pack(side="right")

    def _alive(self) -> bool:
        try:
            return bool(self.winfo_exists())
        except tk.TclError:
            return False

    def _job_error(self, title: str, exc: BaseException) -> None:
        if not self._alive():
            return
        try:
            messagebox.showerror(
                title, f"{type(exc).__name__}: {exc}", parent=self)
        except tk.TclError:
            pass

    def refresh(self) -> None:
        try:
            self.batches = list_trash(self.root_dir)
        except OSError:
            self.batches = []
        if not self._alive():
            return
        try:
            self.tree.delete(*self.tree.get_children())
            for b in self.batches:
                self.tree.insert("", "end", iid=b.path.name,
                                 values=(b.path.name, b.created, b.mode,
                                         len(b.items),
                                         f"{b.bytes / 1024 ** 2:.1f} MiB"))
        except tk.TclError:
            pass

    def _selected(self):
        sel = self.tree.selection()
        if not sel:
            return None
        return next((b for b in self.batches if b.path.name == sel[0]), None)

    def _restore(self) -> None:
        b = self._selected()
        if b is None:
            messagebox.showinfo("回收站", "先选一个批次。", parent=self)
            return
        if not messagebox.askyesno("恢复", f"恢复批次？\n{b.path.name}", parent=self):
            return
        started = self._job.start(
            lambda: restore_batch(self.root_dir, b.path),
            on_done=self._restored,
            on_error=lambda exc: self._job_error("恢复失败", exc),
            name="trash-restore")
        if not started:
            messagebox.showinfo("恢复", "上一次操作还在进行，请稍候。", parent=self)

    def _restored(self, n: int) -> None:
        if not self._alive():
            return
        messagebox.showinfo("恢复", f"已恢复 {n} 个目录。", parent=self)
        if self.on_done:
            self.on_done()
        if self._alive():
            self.refresh()

    def _purge(self) -> None:
        b = self._selected()
        if b is None:
            messagebox.showinfo("回收站", "先选一个批次。", parent=self)
            return
        if not messagebox.askyesno(
                "彻底删除", f"这会永久删除：\n{b.path}\n不可恢复。继续？", parent=self):
            return
        word = simpledialog.askstring(
            "彻底删除", "输入 DELETE 确认永久删除：", parent=self)
        if word != "DELETE":
            messagebox.showinfo("已取消", "没有删除。", parent=self)
            return
        started = self._job.start(
            lambda: purge_batch(self.root_dir, b.path),
            on_done=self._purged,
            on_error=lambda exc: self._job_error("删除失败", exc),
            name="trash-purge")
        if not started:
            messagebox.showinfo("彻底删除", "上一次操作还在进行，请稍候。", parent=self)

    def _purged(self, _value=None) -> None:
        if not self._alive():
            return
        messagebox.showinfo("已删除", "批次已永久删除。", parent=self)
        if self.on_done:
            self.on_done()
        if self._alive():
            self.refresh()
