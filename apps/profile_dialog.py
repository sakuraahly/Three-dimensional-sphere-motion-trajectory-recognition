"""装置档案管理：列出、切换、新建当前装置（含它配的标定）。

为什么需要它
------------
同一台机器上要维护多套双目装置（近平行装置、90° 装置）。标定数据只有一份
``config/stereo_calibration.json`` 时，换装置重新标定就会**覆盖**另一套的数据
——于是"90 度装置读到了平行装置的标定"。

底层 ``stereo/profiles.py`` 支持"一套装置 = 一份档案 + 一份标定路径"
（``RigProfile.calibration_path``）。这个对话框补上整套入口：列出、切换、
**新建**档案（此前只有列表+切换，但档案列表初始为空，等于功能没闭环）。
"""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from apps import i18n  # noqa: E402
from apps._gui_param_validation import parse_capture_params  # noqa: E402
from apps._gui_widgets import BG, MUTED, ACCENT  # noqa: E402
from stereo import profiles  # noqa: E402


#: 预置的两条默认装置档案（用户第一次打开时自动建，避免空列表"没用"）。
DEFAULT_PROFILES = (
    ("平行装置", "parallel"),
    ("90度装置", "angled"),
)


def _to_repo_rel_posix(p: Path) -> str:
    """若路径在仓库 ROOT 下，转为仓库相对 POSIX 路径；否则返回 POSIX 路径。"""
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def _default_calib_dir() -> str:
    """默认标定/内参文件浏览目录（优先 config/calib，其次 config）。"""
    calib_dir = ROOT / "config" / "calib"
    if calib_dir.is_dir():
        return str(calib_dir)
    cfg_dir = ROOT / "config"
    if cfg_dir.is_dir():
        return str(cfg_dir)
    return str(ROOT)


def _available_camera_roles() -> list[str]:
    """从 camera_registry 读取已登记的相机角色名（失败则返回空列表）。"""
    try:
        from sphere_tracker import camera_registry
        reg = camera_registry.load_registry()
        return sorted(reg.roles.keys())
    except Exception:
        return []


def ensure_default_profiles() -> int:
    """若档案列表为空，预置「平行装置」「90度装置」两条；返回新建条数。

    只建**不存在的**名字（幂等）：用户已经自己建过的同名档案不会被覆盖。
    标定路径按装置名生成 `config/calib/<名称>`。
    """
    created = 0
    existing = {p.name for p in profiles.list_profiles()}
    for name, mode in DEFAULT_PROFILES:
        if name in existing:
            continue
        profiles.upsert(profiles.RigProfile(
            name=name, stereo_mode=mode,
            calibration_path=f"config/calib/{name}"))
        created += 1
    return created


class ProfileDialog(tk.Toplevel):
    """装置档案管理对话框：列出 / 切换 / 新建。

    2026-11-07 起是标准非模态窗口（AGENTS.md §7.1）：不再 `transient` /
    `grab_set`，能最小化/最大化/关闭。
    """

    def __init__(self, app, on_changed=None) -> None:
        super().__init__(app)
        self.on_changed = on_changed
        self.title("装置档案 · 管理当前装置")
        self.configure(bg=BG)
        # 标准窗口：最小化 / 最大化 / 关闭（AGENTS.md §7.1）。
        # 不用 transient()（Windows 上变工具窗口、只剩 ×）、不锁尺寸、不全局 grab。
        self.resizable(True, True)

        body = ttk.Frame(self, padding=14)
        body.pack(fill="both", expand=True)

        ttk.Label(body, text="每套装置配一份标定。切换后，标定/录制/分析都按新装置走。"
                             "「标定实测」列是这份标定测出来的基线/夹角/极线误差，"
                             "悬停看全部指标。",
                  foreground=MUTED, wraplength=460).pack(anchor="w", pady=(0, 8))

        # 2026-11-07：档案不再存"期望基线 / 工作距离"，列表里那两列一并删掉
        # 2026-11-11（B-189）：加「标定实测」列 —— 用户要求"装置档案要能看到标定后
        # 的具体信息"，不该靠悬停或去翻 json 才知道基线是多少。
        cols = ("name", "mode", "capture", "calib", "specs")
        heads = ("装置", "模式", "采集档", "标定", "标定实测")
        self.tree = ttk.Treeview(body, columns=cols, show="headings", height=8)
        for c, h, w in zip(cols, heads, (120, 54, 100, 96, 164)):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="w", stretch=(c == "specs"))
        self.tree.pack(fill="both", expand=True, pady=(0, 8))
        self.tree.bind("<Double-1>", lambda _e: self._apply())
        # 标定列只放**状态**（旧版还拼了文件名，与本表「装置」列几乎逐字重复，
        # 190px 都在重复自己）；完整路径、四态原因、实测指标全在悬停提示里。
        # 存在性/模式判定只走 profiles.profile_calibration_status()，
        # 数值只走 profiles.calibration_specs()，GUI 不重写任何一条。
        self._calib_tips: dict[str, str] = {}
        self._tip_win = None
        self._tip_lab = None
        self.tree.bind("<Motion>", self._on_calib_motion)
        self.tree.bind("<Leave>", self._hide_calib_tip)
        try:
            self.bind("<Destroy>", self._on_destroy, add="+")
        except (tk.TclError, AttributeError):
            pass

        self.status = ttk.Label(body, text="", foreground=MUTED, wraplength=430)
        self.status.pack(anchor="w", pady=(0, 8))

        bar = ttk.Frame(body)
        bar.pack(fill="x")
        ttk.Button(bar, text="新建装置…", command=self._new_profile).pack(side="left")
        ttk.Button(bar, text="编辑…", command=self._edit_profile).pack(
            side="left", padx=(6, 0))
        ttk.Button(bar, text=i18n.t("删除…"), command=self._delete_profile).pack(
            side="left", padx=(6, 0))
        ttk.Button(bar, text="设为当前", command=self._apply).pack(side="right")
        ttk.Button(bar, text="清除当前", command=self._clear).pack(side="right", padx=(0, 6))

        self._load()

    def _alive(self) -> bool:
        try:
            return bool(self.winfo_exists())
        except tk.TclError:
            return False

    def _load(self) -> None:
        if not self._alive():
            return
        # 首次打开时预置默认档案（平行/90度各一条），否则空列表看起来"没用"。
        try:
            created = ensure_default_profiles()
        except Exception as exc:                            # noqa: BLE001
            created = 0
            try:
                self.status.configure(
                    text=i18n.tf("写档案失败：{err}", err=exc),
                    foreground="#b45309")
            except tk.TclError:
                return
        if created:
            self.status.configure(text="已预置默认档案：平行装置、90度装置")
        try:
            self.tree.delete(*self.tree.get_children())
        except tk.TclError:
            return
        self._calib_tips.clear()
        try:
            active = profiles.active_name()
        except (profiles.ProfileError, OSError, ValueError) as exc:
            active = None
            self.status.configure(
                text=i18n.tf("写档案失败：{err}", err=exc),
                foreground="#b45309")
        try:
            items = profiles.list_profiles()
        except (profiles.ProfileError, OSError, ValueError) as exc:
            items = []
            self.status.configure(
                text=i18n.tf("写档案失败：{err}", err=exc),
                foreground="#b45309")
        for p in items:
            mode = "大角度" if p.stereo_mode == "angled" else "平行"
            # B2：标定列从「只有路径」改成「状态 + 路径」。四态判定与三文件
            # 存在性全部复用 profiles 的纯函数，这里只负责显示。
            # B-189：数值列只调 profiles.calibration_specs()，不自己 json.loads。
            path = p.calibration_path or "（默认 config/stereo_calibration）"
            status = profiles.profile_calibration_status(p)
            label = profiles.CALIBRATION_STATUS_LABELS[status.state]
            specs = profiles.calibration_specs(p)
            # 没配标定路径 = 回退顶层那份，这个区别必须留在行里（否则"已标定"
            # 看不出是哪份）；路径本身放悬停提示，列里只留短标记。
            calib = label if p.calibration_path else f"{label} · 顶层"
            self._calib_tips[p.name] = self._calib_tip_text(
                label, path, status, specs, profile=p)
            if p.width and p.height:
                cap = f"{p.width}x{p.height}" + (f"@{p.fps}" if p.fps else "")
            else:
                cap = "—（按标定）"
            self.tree.insert("", "end", iid=p.name,
                             values=(p.name, mode, cap, calib,
                                     profiles.format_specs_inline(specs)),
                             tags=("active",) if p.name == active else ())
        self.tree.tag_configure("active", background="#dbeafe")
        if active and self.tree.exists(active):
            self.tree.selection_set(active)
            self.status.configure(text=i18n.tf("当前装置：{name}", name=active))
        elif active:
            self.status.configure(
                text=i18n.tf("当前装置档案缺失：{name}", name=active))
        else:
            self.status.configure(
                text=i18n.t("还没有装置档案 —— 点「新建装置…」建一条"
                            "（如「平行装置」「90度装置」），各配一份标定"))

    # ---------- 标定列悬停提示（状态 · 路径 + 实测数值 + 绑定/内参 + 四态原因） ----------
    @staticmethod
    def _calib_tip_text(label: str, path: str,
                        status: profiles.CalibrationStatus,
                        specs: profiles.CalibrationSpecs,
                        profile: profiles.RigProfile | None = None) -> str:
        """悬停提示正文。状态·路径 / 实测数值 / 相机绑定与内参 / 一句原因。

        数值段整体来自 ``profiles.format_specs_tooltip()``（唯一产地，缺的项
        它自己会跳过）；``include_path=False`` 是因为首行已经写了路径，
        别在末尾再贴一遍绝对路径。
        """
        parts = [f"{label} · {path}"]
        specs_txt = profiles.format_specs_tooltip(specs, include_path=False)
        if specs_txt:
            parts.append(specs_txt)
        if profile is not None:
            if profile.left_camera or profile.right_camera:
                parts.append(i18n.tf(
                    "相机绑定：左={left} / 右={right}",
                    left=profile.left_camera or "—",
                    right=profile.right_camera or "—",
                ))
            if profile.left_intrinsics_path:
                parts.append(i18n.tf("左内参：{path}", path=profile.left_intrinsics_path))
            if profile.right_intrinsics_path:
                parts.append(i18n.tf("右内参：{path}", path=profile.right_intrinsics_path))
            if profile.notes:
                parts.append(i18n.tf("备注：{notes}", notes=profile.notes))
        # 原因只在非已标定时有意义（已标定的 reason 就是"已标定"，与首行重复）。
        if status.state != profiles.CALIB_STATUS_CALIBRATED and status.reason:
            parts.append(status.reason)
        return "\n".join(parts)

    def _on_destroy(self, event=None) -> None:
        # 子控件销毁也会冒泡到 Toplevel；只有本窗口真的销毁才清引用。
        if event is not None and getattr(event, "widget", None) is not self:
            return
        self._tip_win = None
        self._tip_lab = None

    def _on_calib_motion(self, event) -> None:
        """悬停列表行时弹详情（标定状态、实测指标、相机绑定与内参）。"""
        try:
            iid = self.tree.identify_row(event.y)
            col = self.tree.identify_column(event.x)
        except tk.TclError:
            return
        text = self._calib_tips.get(iid) if (iid and col) else None
        if not text:
            self._hide_calib_tip()
            return
        if not self._tip_alive():
            try:
                self._tip_win = tk.Toplevel(self)
                self._tip_win.wm_overrideredirect(True)
                self._tip_lab = tk.Label(
                    self._tip_win, text=text, justify="left",
                    background="#ffffe0", relief="solid", borderwidth=1,
                    wraplength=380)
                self._tip_lab.pack()
            except tk.TclError:
                self._tip_win = None
                self._tip_lab = None
                return
        else:
            try:
                self._tip_lab.configure(text=text)
            except tk.TclError:
                return
        try:
            self._tip_win.wm_geometry(f"+{event.x_root + 14}+{event.y_root + 14}")
        except tk.TclError:
            pass

    def _tip_alive(self) -> bool:
        try:
            return self._tip_win is not None and bool(self._tip_win.winfo_exists())
        except tk.TclError:
            return False

    def _hide_calib_tip(self, _event=None) -> None:
        win = self._tip_win
        self._tip_win = None
        self._tip_lab = None
        if win is None:
            return
        try:
            if bool(win.winfo_exists()):
                win.destroy()
        except tk.TclError:
            pass

    def _selected(self) -> str | None:
        sel = self.tree.selection()
        return sel[0] if sel else None

    def _apply(self) -> None:
        name = self._selected()
        if not name:
            self.status.configure(text="先在列表里选一个装置", foreground="#b45309")
            return
        try:
            profiles.set_active(name)
        except (profiles.ProfileError, OSError, ValueError) as exc:
            self.status.configure(text=str(exc), foreground="#b45309")
            return
        self.status.configure(text=f"已切到装置：{name}", foreground=MUTED)
        self._load()
        if self.on_changed:
            self.on_changed()

    def _clear(self) -> None:
        try:
            profiles.set_active(None)
        except (profiles.ProfileError, OSError, ValueError) as exc:
            self.status.configure(
                text=i18n.tf("写档案失败：{err}", err=exc), foreground="#b45309")
            return
        self.status.configure(text="已清除当前装置（回落默认标定路径）", foreground=MUTED)
        self._load()
        if self.on_changed:
            self.on_changed()

    def _new_profile(self) -> None:
        """新建档案。"""
        self._profile_form()

    def _edit_profile(self) -> None:
        """编辑选中的档案（**不能改名**）。

        名称是档案的 key，也是标定路径 ``config/calib/<名称>`` 的一部分 ——
        允许改名会让这台装置**已有的标定突然找不到**（路径变了），而档案看起来
        还在。要换名字就新建一条，标定重新做。
        """
        name = self._selected()
        if not name:
            self.status.configure(text="先在列表里选一个装置", foreground="#b45309")
            return
        self._profile_form(name)

    def _delete_profile(self) -> None:
        """删除选中的档案（二次确认；不删标定文件）。"""
        name = self._selected()
        if not name:
            self.status.configure(
                text=i18n.t("先在列表里选一个装置"), foreground="#b45309")
            return
        if not messagebox.askyesno(
            i18n.t("确认删除"),
            i18n.tf("确定要删除装置档案「{name}」吗？（不会删除标定文件）", name=name),
            parent=self,
        ):
            return
        try:
            was_active = (profiles.active_name() == name)
            profiles.delete(name)
        except (profiles.ProfileError, OSError, ValueError) as exc:
            self.status.configure(
                text=i18n.tf("写档案失败：{err}", err=exc), foreground="#b45309")
            return
        self._load()
        self.status.configure(
            text=i18n.tf("已删除装置：{name}", name=name), foreground=MUTED)
        if self.on_changed and was_active:
            self.on_changed()

    def _profile_form(self, name: str | None = None) -> None:
        """新建 / 编辑表单（``name`` 为空 = 新建）。

        **采集档**（宽×高@fps）在这里填。它是拍标定图与录制**共用的那一档**：
        本机实测双路同时开 2560 会让一路的 MSMF 会话失效（2026-11-05；
        1920x1080 两台 15/15 稳定）。不填宽高时按 `capture_size_from_profile`
        显式回落到 1920x1080 安全档，**不再**从标定 json 读取采集档 ——
        旧写法会让未标定的新装置照 `capture_board.py` 的 2560 默认档去拍图。
        """
        editing = name is not None
        try:
            cur = profiles.get_profile(name) if editing else None
        except (profiles.ProfileError, OSError, ValueError) as exc:
            self.status.configure(
                text=i18n.tf("写档案失败：{err}", err=exc), foreground="#b45309")
            return
        if editing and cur is None:
            self.status.configure(text=f"档案「{name}」读不出来", foreground="#b45309")
            return

        dlg = tk.Toplevel(self)
        dlg.title("编辑装置档案" if editing else "新建装置档案")
        dlg.configure(bg=BG)
        # 标准窗口：最小化 / 最大化 / 关闭（AGENTS.md §7.1）。
        # 不用 transient()（Windows 上变工具窗口、只剩 ×）、不锁尺寸、不全局 grab。
        dlg.resizable(True, True)
        body = ttk.Frame(dlg, padding=14)
        body.pack(fill="both", expand=True)

        name_var = tk.StringVar(value=cur.name if cur else "")
        mode_var = tk.StringVar(
            value="angled（大角度）" if (cur and cur.stereo_mode == "angled")
            else "parallel（平行）")
        w_var = tk.StringVar(value=str(cur.width) if (cur and cur.width) else "")
        h_var = tk.StringVar(value=str(cur.height) if (cur and cur.height) else "")
        fps_var = tk.StringVar(value=str(cur.fps) if (cur and cur.fps) else "")
        calib_var = tk.StringVar(
            value=(cur.calibration_path or "") if editing and cur else "")
        left_cam_var = tk.StringVar(value=cur.left_camera if cur else "")
        right_cam_var = tk.StringVar(value=cur.right_camera if cur else "")
        left_intr_var = tk.StringVar(
            value=(cur.left_intrinsics_path or "") if cur else "")
        right_intr_var = tk.StringVar(
            value=(cur.right_intrinsics_path or "") if cur else "")
        notes_var = tk.StringVar(value=cur.notes if cur else "")

        ttk.Label(body, text="名称（如「平行装置」「90度装置」）").pack(anchor="w")
        name_entry = ttk.Entry(body, textvariable=name_var, width=32)
        name_entry.pack(fill="x", pady=(2, 8))
        if editing:
            # 只读：改名会改掉标定路径，见 _edit_profile 的说明
            name_entry.configure(state="readonly")

        ttk.Label(body, text="模式").pack(anchor="w")
        ttk.Combobox(body, textvariable=mode_var, state="readonly", width=20,
                     values=("parallel（平行）", "angled（大角度）")).pack(
            anchor="w", pady=(2, 8))

        ttk.Label(body, text="采集档 宽 × 高 @ fps（拍标定图与录制共用）").pack(anchor="w")
        cap_row = ttk.Frame(body)
        cap_row.pack(fill="x", pady=(2, 2))
        ttk.Entry(cap_row, textvariable=w_var, width=7).pack(side="left")
        ttk.Label(cap_row, text="×").pack(side="left", padx=3)
        ttk.Entry(cap_row, textvariable=h_var, width=7).pack(side="left")
        ttk.Label(cap_row, text="@").pack(side="left", padx=3)
        ttk.Entry(cap_row, textvariable=fps_var, width=5).pack(side="left")
        ttk.Label(cap_row, text="fps", foreground=MUTED).pack(side="left", padx=(4, 0))
        ttk.Label(body, text=i18n.t(
            "宽高要一起填；都留空 = 按硬件能力自动选共用档"
            "（无能力表时回落安全档；双路避免过高带宽）"),
                  foreground=MUTED, wraplength=430).pack(anchor="w", pady=(0, 8))

        # --- 标定路径（可编辑 + 浏览 + 默认） ---
        ttk.Label(body, text=i18n.t("标定路径（留空则按默认生成或回落顶层）")).pack(anchor="w")
        calib_row = ttk.Frame(body)
        calib_row.pack(fill="x", pady=(2, 8))
        ttk.Entry(calib_row, textvariable=calib_var, width=34).pack(
            side="left", fill="x", expand=True)

        def browse_calib() -> None:
            chosen = filedialog.askopenfilename(
                parent=dlg,
                title=i18n.t("选择标定文件"),
                initialdir=_default_calib_dir(),
                filetypes=[
                    (i18n.t("标定文件"), "*.npz *.json"),
                    (i18n.t("所有文件"), "*.*"),
                ],
            )
            if not chosen:
                return
            p = Path(chosen)
            if p.suffix.lower() in (".npz", ".json"):
                p = p.with_suffix("")
            calib_var.set(_to_repo_rel_posix(p))

        def reset_calib_default() -> None:
            nm_now = name_var.get().strip()
            if not nm_now:
                err.configure(text=i18n.t("请先填写装置名称"))
                return
            calib_var.set(f"config/calib/{nm_now}")

        ttk.Button(calib_row, text=i18n.t("浏览…"), command=browse_calib).pack(
            side="left", padx=(6, 0))
        ttk.Button(calib_row, text=i18n.t("默认"), command=reset_calib_default).pack(
            side="left", padx=(4, 0))

        # --- 相机绑定（左 / 右，可选） ---
        cam_roles = _available_camera_roles()
        ttk.Label(body, text=i18n.t("相机绑定（可选，填角色名或留空沿用默认）")).pack(anchor="w")
        cam_row = ttk.Frame(body)
        cam_row.pack(fill="x", pady=(2, 8))
        ttk.Label(cam_row, text=i18n.t("左相机")).pack(side="left")
        ttk.Combobox(cam_row, textvariable=left_cam_var, values=cam_roles,
                     width=14).pack(side="left", padx=(4, 12))
        ttk.Label(cam_row, text=i18n.t("右相机")).pack(side="left")
        ttk.Combobox(cam_row, textvariable=right_cam_var, values=cam_roles,
                     width=14).pack(side="left", padx=(4, 0))

        # --- 左 / 右单目内参（可选） ---
        def _browse_intrinsics(target_var: tk.StringVar, title_text: str) -> None:
            chosen = filedialog.askopenfilename(
                parent=dlg,
                title=title_text,
                initialdir=_default_calib_dir(),
                filetypes=[
                    (i18n.t("内参文件"), "*.json *.npz"),
                    (i18n.t("所有文件"), "*.*"),
                ],
            )
            if not chosen:
                return
            target_var.set(_to_repo_rel_posix(Path(chosen)))

        ttk.Label(body, text=i18n.t("左相机内参（可选）")).pack(anchor="w")
        l_intr_row = ttk.Frame(body)
        l_intr_row.pack(fill="x", pady=(2, 6))
        ttk.Entry(l_intr_row, textvariable=left_intr_var, width=34).pack(
            side="left", fill="x", expand=True)
        ttk.Button(
            l_intr_row, text=i18n.t("浏览…"),
            command=lambda: _browse_intrinsics(
                left_intr_var, i18n.t("选择左相机内参文件")),
        ).pack(side="left", padx=(6, 0))
        ttk.Button(
            l_intr_row, text=i18n.t("清空"),
            command=lambda: left_intr_var.set(""),
        ).pack(side="left", padx=(4, 0))

        ttk.Label(body, text=i18n.t("右相机内参（可选）")).pack(anchor="w")
        r_intr_row = ttk.Frame(body)
        r_intr_row.pack(fill="x", pady=(2, 8))
        ttk.Entry(r_intr_row, textvariable=right_intr_var, width=34).pack(
            side="left", fill="x", expand=True)
        ttk.Button(
            r_intr_row, text=i18n.t("浏览…"),
            command=lambda: _browse_intrinsics(
                right_intr_var, i18n.t("选择右相机内参文件")),
        ).pack(side="left", padx=(6, 0))
        ttk.Button(
            r_intr_row, text=i18n.t("清空"),
            command=lambda: right_intr_var.set(""),
        ).pack(side="left", padx=(4, 0))

        # --- 备注 ---
        ttk.Label(body, text=i18n.t("备注")).pack(anchor="w")
        ttk.Entry(body, textvariable=notes_var, width=38).pack(fill="x", pady=(2, 8))

        err = ttk.Label(body, text="", foreground="#b45309", wraplength=430)
        err.pack(anchor="w", pady=(0, 8))

        def save() -> None:
            nm = name_var.get().strip()
            if not nm:
                err.configure(text="名称不能为空")
                return
            mode = "angled" if "angled" in mode_var.get() else "parallel"

            # 采集档复用 `_gui_param_validation.parse_capture_params` 这一处口径：
            # 宽高/fps 的 int() / >0 判据不再在这里手写第二遍。
            w_txt, h_txt = w_var.get().strip(), h_var.get().strip()
            params, why = parse_capture_params(w_txt, h_txt, fps_var.get().strip())
            if why:
                err.configure(text=why)
                return
            width, height = params["width"], params["height"]
            # 档案的 fps 存整数（RigProfile 明确拒浮点）：只收解析出的整值，
            # 小数档位仍按原来的口径拦下，不静默截断。
            fp = params["fps"]
            if fp is not None and fp != int(fp):
                err.configure(text=i18n.t("fps 要填整数（或留空）"))
                return
            fps = int(fp) if fp is not None else None

            calib_txt = calib_var.get().strip()
            calib_path = calib_txt if calib_txt else (None if editing else f"config/calib/{nm}")
            left_intr = left_intr_var.get().strip() or None
            right_intr = right_intr_var.get().strip() or None

            kwargs: dict = {}
            if editing and cur is not None:
                if cur.created:
                    kwargs["created"] = cur.created   # 保留创建时间，别把编辑记成新建
                kwargs["fov"] = cur.fov               # 保留视场差记录
                kwargs["fov_apply"] = cur.fov_apply   # 保留视场裁剪开关
            try:
                prof = profiles.RigProfile(
                    name=nm, stereo_mode=mode,
                    width=width, height=height, fps=fps,
                    calibration_path=calib_path,
                    notes=notes_var.get(),
                    left_camera=left_cam_var.get().strip(),
                    right_camera=right_cam_var.get().strip(),
                    left_intrinsics_path=left_intr,
                    right_intrinsics_path=right_intr,
                    **kwargs)
                profiles.upsert(prof, replace_existing=editing)
            except (profiles.ProfileError, OSError, ValueError, TypeError) as exc:
                err.configure(text=str(exc))
                return

            dlg.destroy()
            if not self._alive():
                return
            self._load()
            try:
                if self.tree.exists(nm):
                    self.tree.selection_set(nm)
            except tk.TclError:
                return
            self.status.configure(text=f"已{'更新' if editing else '新建'}装置：{nm}",
                                  foreground=MUTED)
            # 改的若是**当前正在用**的档案，主界面的就绪判定/各窗标题必须重读，
            # 否则它还在按旧的基线/采集档做结论（这正是"切换了没生效"的来源）。
            if self.on_changed and profiles.active_name() == nm:
                self.on_changed()

        bar = ttk.Frame(body)
        bar.pack(fill="x")
        ttk.Button(bar, text="确定", command=save).pack(side="right")
        ttk.Button(bar, text="取消", command=dlg.destroy).pack(side="right", padx=(0, 6))

