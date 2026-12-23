"""双目模式窗（``parallel`` / ``angled`` 共用一份代码，由 ``mode`` 参数化）。

为什么"两个窗口"不是"两套皮肤"（2026-10-27 计划书 §2.1）
--------------------------------------------------------
平行与大角度的区别不在外观，而在**几何前提与标定方法**：

======================  ====================  ==========================
                        parallel               angled
======================  ====================  ==========================
深度来源                 校正后视差            原始像素三角测量
标定方法                 joint（必须共视）      joint+跳过 FOV 或 chain
能否两路看不到同一区域    不能                   能（chain）
``--stereo-mode``        parallel               angled
======================  ====================  ==========================

所以本模块**只有一份实现**：``mode`` 只影响三处 —— 第 2 步能选的方法、
第 2 步的前提文案、第 4 步命令行里的 ``--stereo-mode``。
**窗口里没有模式下拉框**：模式 = 你进的哪个窗口（旧界面那个顶栏下拉框是
``stereo_mode`` 的第三份真相，已删除）。

用户问过的那件事（2026-10-28）：单板链式标定与双目工作台是什么关系？
答案写在 ``angled`` 窗的第 2 步：chain 的产物 meta 记 ``stereo_mode=angled``，
第 4 步直接用 —— 它们本来就是一条链路，只是旧界面把两者摆成了两张互不相干的卡。
"""

from __future__ import annotations

import json
import math
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from apps import _fov_store
from apps import i18n
from apps._bg import Background

from apps._gui_param_validation import (
    format_mode_choices,
    parse_capture_params,
)
from apps._gui_widgets import (BALL_METAL, BALL_PLASTIC, METHOD_METAL,
                               METHOD_PLASTIC, PRESET_NONE, BG, INK, MUTED,
                               WARN, BallSettings, ScrollPage, StatusBar,
                               Surface, fit_to_content, kind_key)
from apps._collapsible import CollapsibleSection
# argv 的唯一产地在 `_actions`（见该模块 docstring）：这里只 import 名字，
# 不再自己拼命令行 —— 否则同一个动作会有两份参数清单，已经因此出过三次缺陷。
from apps._actions import (CHAIN_ROOT, board_args, calibrate_args,
                           calibrate_axial_args, calibrate_device90_args,
                           chain_dirs, check_chain_inputs, check_setup_args,
                           capture_chain_frames, capture_pair_frame,
                           current_chain_dirs, new_chain_session,
                           offline_args, read_device90_stages,
                           record_args, record_device90_stage,
                           update_device90_final_inputs, verify_stereo)
from apps._open_in_explorer import OpenInExplorerError, open_in_explorer
from apps._task_registry import track_action
from apps import _actions
from apps._stereo_layout import (
    MODE_LABELS,
    mode_label,
    session_mode_of,
)
# 会话扫描 / 方法清单 / 参数格式化这些纯逻辑已迁到 `_stereo_session_helpers`
# （Stage 10 高内聚低耦合）。这里**原名重导出**，所有既有
# `from apps._gui_stereo import scan_sessions, METHODS, ...` 的调用方零断裂。
from apps._stereo_session_helpers import (
    METHODS,
    PICKER_METHODS,
    _row_of,
    detector_methods,
    picker_methods_for,
    preset_choices,
    realtime_session_blocker,
    record_out_dir,
    scan_sessions,
    session_name_of,
)
from sphere_tracker.camera_capabilities import CameraCapabilities, NativeMode

PROJECT_ROOT = Path(__file__).resolve().parents[1]

#: 实时任务日志归类失败时，只从**文件末尾**读这么多字节。
#: 长时间运行的实时日志会到几十 MB，整份 ``read_text`` 放在 Tk 主线程会
#: 违反"主线程单次阻塞 ≤ 150 ms"的预算（AGENTS.md）。128 KiB 在常见行宽下
#: 够取最后几百行，远超判定所需的最后 200 行，且与整份文件大小无关。
_REALTIME_LOG_TAIL_BYTES = 128 * 1024


def _cancel_after(widget, attr: str) -> None:
    """取消防护到 ``tk.TclError`` 的 after 回调，并清空属性（幂等）。"""
    aid = getattr(widget, attr, None)
    if aid is None:
        return
    try:
        widget.after_cancel(aid)
    except (tk.TclError, AttributeError):
        pass
    try:
        setattr(widget, attr, None)
    except Exception:                                      # noqa: BLE001
        pass


def _window_alive(win) -> bool:
    """窗口是否仍存活（对未初始化的测试桩保持宽容，避免无 Tk 单测误判）。"""
    if getattr(win, "_closed", False):
        return False
    if isinstance(win, tk.Misc):
        if not hasattr(win, "tk"):
            return True
        try:
            return bool(win.winfo_exists())
        except tk.TclError:
            return False
    exists = getattr(win, "winfo_exists", None)
    if callable(exists):
        try:
            return bool(exists())
        except tk.TclError:
            return False
    return True


def _read_tail_lines(path, max_bytes: int = _REALTIME_LOG_TAIL_BYTES) -> list[str]:
    """只读文件末尾至多 ``max_bytes`` 字节并切行，不把整份日志读进主线程。

    从中间切进来时首行可能是被截断的半行（甚至落在 UTF-8 多字节序列中间），
    所以丢弃首行；``errors="replace"`` 兜住截断处的非法字节，避免解码抛错。
    """
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        start = max(0, size - max_bytes)
        fh.seek(start)
        data = fh.read(max_bytes)
    lines = data.decode("utf-8", errors="replace").splitlines()
    if start > 0 and lines:
        lines = lines[1:]          # 首行可能是被截断的半行
    return lines


def _low_coverage_ratio() -> float:
    """「匹配帧覆盖偏低」的旧格式门槛，与 ``coverage_block`` 同源。

    新产物直接把 ``quality.coverage.status`` 判成 ``low``；只有旧产物缺
    coverage 块时才需要这条比例线做样本占比估算。延迟导入以保持唯一产地，
    也不给窗口启动添依赖。
    """
    from apps._workbench import LOW_COVERAGE_RATIO
    return LOW_COVERAGE_RATIO


#: 第①/②/④步的说明段落。曾写在局部变量 + IfExp / 相邻字符串拼接里，
#: 提取器的变量回溯只接数据结构字面量、不接 IfExp，于是整段漏扫
#: （2026-11-24 截图：英文界面里四段说明全中文）。提成常量 + DATA_CONSTS。
PREMISE_PARALLEL = ("平行双目的前提：两路光轴**近平行**（夹角很小），"
                    "且基线远小于工作距离。校正后左右图的行是对齐的。")
PREMISE_ANGLED = ("大角度双目的前提：两路夹角大（接近直角），不必平行、"
                  "也不必在每个姿态都看到同一块板。深度靠原始像素三角测量。")
HINT_METHOD_PARALLEL = ("这一步决定第 4 步能不能用。平行装置只需要 joint；"
                        "如果两路看不到同一区域，就该去「大角度双目」窗口。")
HINT_METHOD_ANGLED = ("按「两路还能看到多少共同画面」选方法：还能充分共视 → 两路共视；"
                      "只剩一处能同时看到整块板 → 单板链式；完全看不到同一区域 → 双板链式"
                      "（要两块刚性固定的板）。链式产物都直接能在第 4 步用。")
STEP4_HINT = ("离线重建：读两路视频按标定解三维，强制按 {mode} "
              "解算；3D 查看器同屏加载 derived/annotated.mp4，"
              "也能用系统播放器单独打开。")
ADV_CAPTURE_TITLE = "高级：采集门限与相机"
ADV_CAPTURE_SUMMARY = "停稳 / 清晰度 / 放宽 / 相机"
# 动态状态行模板（数据：档案名/模式/基线/夹角/相机名，不翻译）
TPL_RIG_PROFILE = "装置档案：{prof}"
TPL_RIG_MODE = "标定模式：{mode}"
TPL_RIG_BASE = "基线 {base:.0f} mm"
TPL_RIG_ANGLE = "夹角 {angle:.1f}°"
TPL_CALIB_EXISTING = "当前已有标定（{mode}）"
CALIB_NONE = "尚无标定"
TPL_CALIB_LINE = "标定：{existing}。选好方法点「开始标定」即可产出本窗口需要的标定"
TPL_CAM_LINE = "相机：左={left}｜右={right}"
CAM_READ_FAILED = "相机：读取失败（config/cameras.json）"
TPL_RECORD_BLOCKED = "第③步录制会用不了：{why}"
# 高速档与标定档必须一致（2026-12-02，包 3）。两句话都只说**下一步怎么做**，
# 并把预设宽高当数据填进去（数字的唯一产地在 `stereo/pair_source.py`）。
TPL_HS_NEED_RECALIB = (
    "已勾「高速档」，但当前标定是 {w}×{h}：请在②按高速档重新标定一次"
    "（预设的 {hw}×{hh} 会改变 image_size，旧内参直接录会按错深度）")
TPL_HS_CALIB_MISMATCH = (
    "当前标定是高速档 {hw}×{hh}：先勾上「高速档（须按该档重标）」再录制/实时，"
    "或按目标采集档重新标定")
HS_CAPTURE_NOTE = ("高速档：按预设 ROI / 帧率 / 曝光拍图"
                   "（须用同一档重新标定）")
HS_OVERRIDES_FIELDS = "（高速档优先：界面填的宽/高/fps 本次不采用）"

__all__ = ["StereoWindow", "SessionPicker", "scan_sessions", "pick_seeds",
           "board_args", "chain_dirs", "calibrate_args", "record_args",
           "record_out_dir", "check_setup_args", "verify_stereo",
           "session_name_of", "realtime_session_blocker",
           "detector_methods", "preset_choices", "METHODS", "PICKER_METHODS",
           "picker_methods_for"]


def pick_seeds(parent, session_dir: str | Path, *, ball_kind: str = "") -> Path | None:
    """打开点选球心窗口（复用 ``apps.seed_picker.SeedPicker``），返回保存的路径或 None。

    为什么是进程内而不是 ``tasks.start`` 起子进程：``apps/seed_picker.py`` 只有类、
    **没有 ``__main__``**，`python apps/seed_picker.py <会话>` 会立刻以 0 退出、
    什么窗口都不开 —— 这正是"点了没反应"的形状。经典界面也是
    ``SeedPicker(self, ...) + wait_window``，这里沿用同一做法，不重画第二个点选界面。

    ``ball_kind`` 由调用方的「球种类」给（``kind_key`` 转成 ``metal``/``plastic``），
    写进 seeds.json：跑三维时据此决定用 specular 还是 color，**不再靠"有种子
    就是镜面球"去猜**。

    延迟 import：它依赖 numpy/cv2，而第 ①②③④ 步的其它功能不需要。
    """
    from apps.seed_picker import SeedPicker

    picker = SeedPicker(parent, str(session_dir), ball_kind=ball_kind)
    parent.wait_window(picker)
    return picker.result


class SessionPicker(tk.Toplevel):
    """选一段会话：列出**本装置分区**里的会话，按装置模式**三态**标注。

    为什么要有它：旧界面把"会话目录"做成输入框，用户得自己记住并粘贴路径 ——
    那是"该由系统做的事转嫁给用户"。

    为什么是三态而不是两态：老会话没有 ``stereo_mode`` 字段。两态（匹配/不匹配）
    会把它们当成 parallel，于是 90° 装置录的会话在平行窗里看起来"可用" ——
    **比不过滤更糟**。所以第三态叫"未记录"，如实标注、让人自己确认。

    **未记录默认不显示**（2026-11-04 改）：以前它与"匹配"一样默认列出，于是
    43 段会话里的 29 段未记录会话在两个窗口都能看到 —— 用户原话是
    "平行和大角度的会话没有完全隔离开"。未记录不是"可能匹配"，是"不知道"；
    拿不知道的几何去解算会得到系统性错的深度且不报错，所以默认藏起来。

    ``mode=None`` 表示**跨装置**（会话工作台用）：不按几何过滤、也不标不匹配 ——
    工作台要处理磁盘上任意一段会话，"只看本窗模式"在那里是错的过滤。

    「移到回收站」是**软删除**（复用 ``apps/_cleanup`` 的回收站）；
    「改装置模式…」同时改 ``session.json`` 并把目录搬进对应分区 —— 后者存在的
    理由很实际：磁盘上 29/43 段会话没有模式字段，没有这个动作它们永远归不了位。
    """

    COLS = (("id", "目录", 130), ("label", "标签", 140),
            ("created", "创建时间", 145), ("mode", "模式", 105),
            ("frames", "帧数", 60), ("where", "位置", 85))

    def __init__(self, parent, *, mode: str | None, on_pick,
                 current: str = "", on_changed=None) -> None:
        super().__init__(parent)
        self.mode = mode
        self.on_pick = on_pick
        # 删除/改模式之后父窗口要重判"当前会话还在不在" —— 否则它会继续
        # 拿着一个已经被移进回收站的路径去录制/分析。
        self.on_changed = on_changed
        self.title(i18n.tf(
            "选择会话 · {kind}",
            kind=i18n.t({"parallel": "平行双目", "angled": "大角度双目"}
                        .get(str(mode), "任意装置"))))
        # 子窗由按钮触发创建，晚于主窗 after_idle：标题/内部标签在这里
        # 现场翻译，否则英文模式下从工作台点进来全是中文。
        self.geometry("900x580")
        self.minsize(720, 460)
        self.configure(bg=BG)
        self.surface = Surface(self)
        # 跨装置时"显示全部"没有意义：直接置真，也不放那个复选框
        self.var_all = tk.BooleanVar(value=mode is None)
        self._rows: list[dict] = []
        # 磁盘扫描放后台线程（会话多/网络盘时主线程不冻结）；窗口销毁时
        # Background 自己取消轮询并丢弃未交付结果。
        self._scan_job = Background(self)
        self._action_job = Background(self)
        self._scan_gen = 0
        self._scan_pending = False
        self._current_iid = (str(Path(current)) if current else "")
        self._loading_text = i18n.t("正在扫描会话…")

        if mode is None:
            intro = i18n.t("这里列出全部双目会话（新布局 data/stereo/<模式>/<时间戳>、"
                           "旧扁平层 data/stereo/<时间戳>、以及 data/sessions 都认）。"
                           "工作台不管你用哪套装置，所以不做过滤。")
        else:
            intro = i18n.tf("这里只列「{mode}」的会话：新布局在 data/stereo/{slug}/ 下；"
                            "旧扁平层的会话按 session.json 的 stereo_mode 归位。"
                            "未记录的默认不显示 —— 它不是「可能匹配」，是「不知道」，"
                            "用错几何解算会得到系统性错的深度且不报错。",
                            mode=i18n.t(mode_label(mode)), slug=mode)
        box = self.surface.card(self, "会话", intro)
        self.lbl_note = self.surface.hint(box, self._loading_text)   # 统计/过滤提示
        self.lbl_sel = self.surface.hint(box, "")    # 选中那一行的说明
        if mode is not None:
            ttk.Checkbutton(
                box, text="显示不属于本窗口模式的会话（标灰；未记录的也在内，慎用）",
                variable=self.var_all,
                command=self._refresh).grid(
                row=self.surface._next_row(box), column=0, columnspan=9,
                sticky="w", pady=(2, 0))

        frame = ttk.Frame(self)
        frame.pack(fill="both", expand=True, padx=16, pady=(8, 0))
        self.tree = ttk.Treeview(frame, columns=[c[0] for c in self.COLS],
                                 show="headings", selectmode="browse")
        for key, title, width in self.COLS:
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width,
                             anchor="w" if key in ("id", "label", "created") else "center")
        bar = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=bar.set)
        self.tree.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")
        for tag, colour in (("ok", INK), ("mismatch", MUTED), ("unknown", WARN)):
            self.tree.tag_configure(tag, foreground=colour)
        self.tree.bind("<Double-1>", lambda _e: self._accept())
        self.tree.bind("<Return>", lambda _e: self._accept())
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._describe_selected())

        actions = ttk.Frame(self)
        actions.pack(fill="x", padx=16, pady=10)
        self.surface.primary(actions, "用这个会话", self._accept)
        self.surface.secondary(actions, "移到回收站", self._delete)
        self.surface.secondary(actions, "改装置模式…", self._change_mode)
        self.surface.secondary(actions, "整理旧会话…", self._tidy_legacy)
        self.surface.secondary(actions, "刷新", self._rescan)
        self.surface.secondary(actions, "取消", self.destroy)
        notes = ttk.Frame(self)
        notes.pack(fill="x", padx=16, pady=(0, 10))
        self.surface.hint(
            notes,
            "「移到回收站」是软删除：整个会话（含原始视频）进 data/_trash，"
            "之后能在数据管理里恢复。「改装置模式…」会把会话归到对应装置分区"
            "（data/stereo/parallel 或 angled）；「整理旧会话…」一次性把**已记录模式**"
            "的旧会话搬进分区（没记录的那些不会动，需要你逐条判断）。")

        self._start_scan()

    # ---------- 后台扫描 / 三态 ----------
    def _alive(self) -> bool:
        try:
            return bool(self.winfo_exists())
        except tk.TclError:
            return False

    def _start_scan(self) -> None:
        if self._scan_job.busy:
            self._scan_pending = True
            self._scan_gen += 1
            return
        self._scan_pending = False
        self._scan_gen += 1
        gen = self._scan_gen

        def done(rows) -> None:
            self._scan_done(rows, gen)

        if not self._scan_job.start(scan_sessions, on_done=done,
                                    name="stereo-session-scan"):
            self._scan_pending = True

    def _scan_done(self, rows, gen: int) -> None:
        if not self._alive():
            return
        if gen == self._scan_gen:
            self._rows = list(rows or [])
            self._refresh()
            if self._current_iid:
                try:
                    self.tree.selection_set(self._current_iid)
                    self.tree.see(self._current_iid)
                except tk.TclError:
                    pass
            try:
                if str(self.lbl_note.cget("text")) == str(self._loading_text):
                    self.lbl_note.configure(text="", style="Hint.TLabel")
            except tk.TclError:
                pass
        if self._scan_pending:
            self._scan_pending = False
            self._start_scan()
    def _state_of(self, row: dict) -> tuple[str, str]:
        if self.mode is None:
            # 跨装置：不存在"不匹配"这回事，三态退回一态
            return "匹配", ""
        rec = row.get("mode")
        if rec is None or str(rec).strip() == "":
            # 没有字段时看它摆在哪：分区目录里躺着 = 知道是哪套装置录的
            lay = row.get("layout")
            if lay:
                return ("匹配", "") if lay == self.mode else (
                    "不匹配", f"它摆在 {lay}/ 分区里，属于另一种装置")
            return "未记录", "这份会话没记录装置模式，用之前请确认是哪套装置录的"
        if str(rec) == self.mode:
            return "匹配", ""
        return "不匹配", f"这段会话是按 {rec} 几何录的，用本窗解算会得到错的深度"

    def _refresh(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        shown = 0
        hidden = 0
        for row in self._rows:
            state, _why = self._state_of(row)
            # 只有"匹配"默认可见。"不匹配"和"未记录"都要显式勾选才出现 ——
            # 未记录也算"不该默认给你"：不知道几何时用错装置解算不会报错。
            if state != "匹配" and not self.var_all.get():
                hidden += 1
                continue
            tag = {"匹配": "ok", "不匹配": "mismatch", "未记录": "unknown"}[state]
            # 只翻固定文案；row["label"] / row["layout"] 是用户数据原样保留。
            label = row["label"] or i18n.t("（无标签）")
            mode_text = (i18n.t(mode_label(row["mode"]))
                         if row["mode"] else i18n.t("未记录"))
            where = f"{row['layout']}/" if row.get("layout") else i18n.t("旧扁平层")
            self.tree.insert("", "end", iid=str(row["path"]),
                             values=(row["id"], label, row["created"],
                                     mode_text, row["frames"], where),
                             tags=(tag,))
            shown += 1
        if shown == 0:
            self.tree.insert("", "end", iid="__none__",
                             values=(i18n.t("（没有会话）"), "", "", "", "", ""),
                             tags=("mismatch",))
        if self.mode is not None:
            area = i18n.t(mode_label(self.mode))
            if shown == 0:
                # 空列表最容易被误读成"会话丢了"。说清是**本窗只列这套装置**，
                # 并给出下一步（勾显示全部 → 改装置模式归位）。
                if hidden:
                    msg = i18n.tf(
                        "还没有「{area}」的会话。本窗口只列这套装置的会话 —— "
                        "另一种装置录的、或没记录装置模式的会话都不在这里"
                        "（共 {hidden} 段被隐藏：勾上面的复选框就能看到，"
                        "再选中它们点「改装置模式…」归位）",
                        area=area, hidden=hidden)
                else:
                    msg = i18n.tf(
                        "还没有「{area}」的会话。本窗口只列这套装置的会话 —— "
                        "另一种装置录的、或没记录装置模式的会话都不在这里",
                        area=area)
                self.lbl_note.configure(text=msg, style="Hint.TLabel")
            elif hidden:
                self.lbl_note.configure(
                    text=i18n.tf(
                        "另有 {hidden} 段不是本装置的会话被隐藏"
                        "（勾上面的复选框可以看到；它们要么是另一种装置录的，"
                        "要么没记录装置模式）", hidden=hidden),
                    style="Hint.TLabel")
            else:
                self.lbl_note.configure(text="", style="Hint.TLabel")
            # 动态句子：清掉原文记账，下次切语言由 _i18n_refresh 重新生成，
            # 而不是把上一语言的显示值当成原文（同 StatusBar）。
            i18n.forget(self.lbl_note)
        self._describe_selected()

    def _selected(self) -> dict | None:
        sel = self.tree.selection()
        if not sel or sel[0] == "__none__":
            return None
        return next((r for r in self._rows if str(r["path"]) == sel[0]), None)

    def _describe_selected(self) -> None:
        """选中一行时说清"它摆在哪、记录是什么"（位置与记录不符要明说）。"""
        row = self._selected()
        if row is None or self.mode is None:
            return
        rec = row.get("mode")
        lay = row.get("layout")
        if rec and lay and str(rec) != lay:
            note = i18n.tf(
                "记录是 {rec}，却摆在 {lay}/ 分区里 —— "
                "位置与记录不符，点「改装置模式…」可修正",
                rec=i18n.t(mode_label(rec)), lay=lay)
        elif not lay:
            note = i18n.tf(
                "记录是 {rec}，但还在旧扁平目录"
                "（data/stereo/ 下没分区）—— 点「改装置模式…」可搬进分区",
                rec=i18n.t(mode_label(rec)))
        else:
            note = i18n.tf("装置：{rec}　位置：{lay}/",
                           rec=i18n.t(mode_label(rec)), lay=lay)
        self.lbl_sel.configure(text=note, style="Hint.TLabel")
        i18n.forget(self.lbl_sel)

    def _rescan(self) -> None:
        """重扫磁盘（删完/搬完/外部新增会话后用它，不必关窗再开）。"""
        self._start_scan()

    def _i18n_refresh(self) -> None:
        """切语言时重生成统计/选中说明（apply() 的约定钩子）。

        这两句是运行时拼的（段数、装置名、位置），整句不在词典里；必须先按
        当前语言重跑 `_refresh()`，再翻 self 与静态子树 —— 不能调 apply(self)，
        本钩子就是被它触发的，会递归（同 `BenchWindow._i18n_refresh`）。
        """
        try:
            self._refresh()
        finally:
            i18n.apply_self(self)
            i18n.apply_children(self)

    def _accept(self) -> None:
        row = self._selected()
        if row is None:
            return
        _state, why = self._state_of(row)
        self.on_pick(str(row["path"]), why)
        self.destroy()

    def _delete(self) -> None:
        """移到回收站（**不是彻底删除**）：录像是不可再生的。"""
        from tkinter import messagebox

        from apps._stereo_sessions import delete_stereo_session

        row = self._selected()
        if row is None:
            return
        ok = messagebox.askyesno(
            "移到回收站",
            f"把整个会话目录 {row['id']} 移到回收站吗？\n\n"
            f"{row['path']}\n\n"
            "视频和派生结果会一起移走，之后可以从数据管理里的回收站恢复。",
            parent=self)
        if not ok:
            return
        try:
            batch = delete_stereo_session(row["path"])
        except (OSError, ValueError) as exc:
            self.lbl_sel.configure(text=f"没移成：{exc}", style="Warn.TLabel")
            return
        self.lbl_sel.configure(
            text=f"已移到回收站：{batch.parent.name}/{batch.name}"
                 "（要恢复请用数据管理里的回收站）", style="Hint.TLabel")
        self._rescan()
        if self.on_changed is not None:
            self.on_changed()

    def _change_mode(self) -> None:
        """改这段会话的装置几何（同时把目录搬进对应分区）。"""
        from apps._stereo_sessions import set_session_mode

        row = self._selected()
        if row is None:
            return
        target = _ask_stereo_mode(self, row)
        if not target:
            return
        try:
            new_path = set_session_mode(row["path"], target)
        except (OSError, ValueError) as exc:
            self.lbl_sel.configure(text=f"没改成：{exc}", style="Warn.TLabel")
            return
        self.lbl_sel.configure(
            text=f"已改为{mode_label(target)}，目录现在在 "
                 f"{new_path.parent.name}/{new_path.name}", style="Hint.TLabel")
        self._rescan()
        if self.on_changed is not None:
            self.on_changed()


    def _tidy_legacy(self) -> None:
        """把**有装置模式的**旧扁平会话搬进对应分区（一次性整理）。

        为什么需要它（2026-11-04）：改动只影响**新录**的会话，而磁盘上已有
        43 段全在旧扁平层 —— 其中 14 段有 ``stereo_mode``、29 段没有。
        没有这个动作，用户升级完看到的仍是"混在一起"，等于什么都没解决。

        **只搬有字段的**：没有 ``stereo_mode`` 的会话，无法从元数据判断是哪套
        装置录的。猜（比如"没 fov 就是 angled"）会猜错 —— 而猜错的后果是用错
        几何解算得到系统性错的深度且不报错。那些留给用户逐条「改装置模式…」。
        """
        from tkinter import messagebox

        from apps._stereo_sessions import set_session_mode

        # 用后台扫描得到的现有行，不在主线程再扫一遍磁盘。
        rows = list(self._rows)
        todo = [r for r in rows if r.get("mode") and r.get("layout") != r["mode"]]
        unknown = [r for r in rows if not r.get("mode") and not r.get("layout")]
        if not todo:
            self.lbl_sel.configure(
                text="没有需要整理的有模式会话"
                     + (f"；另有 {len(unknown)} 段没记录装置模式，需要逐条「改装置模式…」"
                        if unknown else ""),
                style="Hint.TLabel")
            return
        ok = messagebox.askyesno(
            "整理旧会话",
            f"把 {len(todo)} 段有装置模式的会话搬进对应分区吗？\n\n"
            "只搬 session.json 里**已经写了** stereo_mode 的那些；"
            f"另有 {len(unknown)} 段没记录的不会动（它们要你逐条判断）。\n\n"
            "搬动是移动整个目录，会话不会被删除。",
            parent=self)
        if not ok:
            return
        if self._action_job.busy:
            return

        def work():
            moved_n, failed_list = 0, []
            for r in todo:
                try:
                    set_session_mode(r["path"], str(r["mode"]))
                    moved_n += 1
                except (OSError, ValueError) as exc:
                    failed_list.append(f"{r['id']}（{exc}）")
            return moved_n, failed_list

        def done(payload) -> None:
            if not self._alive():
                return
            moved, failed = payload
            note = f"已整理 {moved} 段到各自分区"
            if unknown:
                note += f"；{len(unknown)} 段没记录模式，仍需逐条「改装置模式…」"
            if failed:
                note += "；失败：" + "；".join(failed[:3])
            try:
                self.lbl_sel.configure(
                    text=note, style="Hint.TLabel" if not failed else "Warn.TLabel")
            except tk.TclError:
                return
            self._rescan()
            if self.on_changed is not None:
                self.on_changed()

        self._action_job.start(work, on_done=done, name="stereo-tidy-legacy")


def _ask_stereo_mode(parent, row: dict) -> str | None:
    """问「归到哪种装置」的小模态框；返回 ``parallel``/``angled`` 或 None。

    为什么不用 ``tk.Menu`` 弹出菜单：菜单要有事件循环才展开，无头测试里驱动不了，
    而且它无法写清"会把目录搬走"这句 —— 那是这个动作最需要先说清的部分。
    """
    dlg = tk.Toplevel(parent)
    dlg.title("改装置模式")
    dlg.configure(bg=BG)
    # 标准窗口：最小化 / 最大化 / 关闭（AGENTS.md §7.1）。
    # 不用 transient()（Windows 上变工具窗口、只剩 ×）、不锁尺寸、不全局 grab。
    dlg.resizable(True, True)
    body = ttk.Frame(dlg, padding=14)
    body.pack(fill="both", expand=True)

    current = str(row.get("mode") or "").strip() or str(row.get("layout") or "").strip()
    ttk.Label(body, text=f"会话 {row['id']}", font=("", 10, "bold")).pack(anchor="w")
    ttk.Label(body, text=f"当前：{mode_label(current)}",
              foreground=MUTED).pack(anchor="w", pady=(2, 8))
    ttk.Label(body, wraplength=380, foreground=MUTED,
              text="改完会把整个目录搬到 data/stereo/<模式>/ 下 —— "
                   "只改字段不改位置，隔离仍然不成立。"
                   "若目录正被别的程序打开，搬动会失败，但记录已经改好；"
                   "关掉占用后再点一次即可。").pack(anchor="w", pady=(0, 8))

    var = tk.StringVar(value=current if current in ("parallel", "angled") else "parallel")
    for value in ("parallel", "angled"):
        ttk.Radiobutton(body, text=MODE_LABELS[value], value=value,
                        variable=var).pack(anchor="w")

    out: dict[str, str | None] = {"value": None}
    bar = ttk.Frame(body)
    bar.pack(fill="x", pady=(10, 0))

    def ok() -> None:
        out["value"] = var.get()
        dlg.destroy()

    ttk.Button(bar, text="确定", command=ok).pack(side="right")
    ttk.Button(bar, text="取消", command=dlg.destroy).pack(side="right", padx=(0, 6))
    parent.wait_window(dlg)
    return out["value"]


class StereoWindow(tk.Toplevel):
    """双目四步窗。``mode`` ∈ {``parallel``, ``angled``}。"""

    #: 内容区宽度。高度**不写死**：建完之后按内容量（见 ``fit_to_content``）。
    WIDTH = 920
    WIDTH_MIN = 800

    def __init__(self, app, *, mode: str = "parallel") -> None:
        super().__init__(app)
        if mode not in ("parallel", "angled"):
            raise ValueError(f"mode 只能是 parallel/angled，收到 {mode!r}")
        self.app = app
        self.mode = mode
        self.configure(bg=BG)
        # 先给一个"先按内容量的意思"的初始尺寸：这只是建窗时的占位，
        # 真正的高度在 __init__ 末尾由 fit_to_content 按内容算出来。
        # **不要**再写死具体高度：写死的高度只代表"上次放得下"，
        # 内容一长（2026-10-31 实测 881/950）就把第 ④ 步裁在窗口下沿。
        self.geometry(f"{self.WIDTH}x600")
        self.minsize(self.WIDTH_MIN, 560)
        self.surface = Surface(self)

        # 记住上次填的值。**方法不存**：它由窗口模式决定（平行=joint、大角度=双板链式），
        # 存下来会让"同一窗口上次改过的方法"和"窗口代表哪种几何"打架。
        #
        # 大角度窗默认双板（chain_dual）而不是单板（chain）：单板链式**仍然需要
        # 一块共视区**（参考图那处两路都要看到整块板），真 90° 装置上没有这样的
        # 位置——光轴垂直时一块平板从侧向只能看到边缘。零共视的只有双板。
        prefs = app.prefs
        default_method = "joint" if mode == "parallel" else "chain_dual"
        self.var_method = tk.StringVar(value=METHODS[default_method][0])
        self.var_target = tk.StringVar(value=prefs.get_str("stereo.target", "40"))
        self.var_cols = tk.StringVar(value=prefs.get_str("board.cols", "8"))
        self.var_rows = tk.StringVar(value=prefs.get_str("board.rows", "5"))
        self.var_square = tk.StringVar(value=prefs.get_str("board.square_mm", "25"))
        # 方法专属板规格：普通标定沿用 board.square_mm（默认 25），中轴 90° 用
        # 独立的 calib.device90.square_mm（首次使用默认 15）。两套值各自存取，
        # 切换方法时恢复各自最近输入，互不覆盖。trace 把用户手输即时写回当前
        # 方法的桶；程序化赋值靠 `_square_suppress` 抑制，不把默认值记成手输。
        self._square_suppress = False
        self._square_values = {
            "normal": prefs.get_str("board.square_mm", "25"),
            "device90": prefs.get_str("calib.device90.square_mm", "15"),
        }
        self._square_method_key = "normal"
        self.var_square.trace_add("write", self._on_square_edited)
        self.var_stationary = tk.StringVar(
            value=prefs.get_str("stereo.stationary_px", "3"))
        self.var_sharpness = tk.StringVar(
            value=prefs.get_str("stereo.min_sharpness", "800"))
        self.var_relaxed = tk.BooleanVar(
            value=prefs.get_bool("stereo.relaxed", False))
        # FOV「应用到当前摄像头」开关（装置级事实，2026-11-15）：
        # 它就是装置档案的 fov_apply，与 FOV 管理器、录制共用同一个开关，
        # 不再读全局 UI 偏好 stereo.use_fov（装置属性不该存在 gui_state 里）。
        # 默认 False：本机四个档案都缺该字段 -> 回落 False -> 标定照旧 --skip-fov、
        # 录制照旧不裁剪，行为与改动前逐字相同。
        # 勾/取消时 _on_toggle_use_fov 立刻写回档案；_refresh_state 会从档案同步。
        self.var_use_fov = tk.BooleanVar(
            value=bool(getattr(self.app.state.profile, "fov_apply", False)))
        # 没有 left/right 绑定时用 `auto`，不要继续把角色名写死：角色为空时
        # `--left left --right right` 只会报“不在线”，任何新相机都进不来。
        # 有绑定时仍优先用户绑的角色（身份比编号稳）。
        try:
            _roles = self.app.state.camera_roles()
        except Exception:                                  # noqa: BLE001
            _roles = {}
        _bound = bool(_roles.get("left")) and bool(_roles.get("right"))
        self.var_left = tk.StringVar(value="left" if _bound else "auto")
        self.var_right = tk.StringVar(value="right" if _bound else "auto")
        # 卷尺量出来的两镜头中心距（mm）。零共视链路**唯一**独立于图像之外
        # 的物理核对锚：填了后端才会把解出的基线和它比，差 >20% 在报告里明说。
        # 留空 = 不核对（不能替用户猜一个数）。2026-11-09 修 §67 A1 老缺陷。
        self.var_baseline = tk.StringVar(
            value=prefs.get_str("stereo.baseline_mm", ""))
        _pair_pref = prefs.get_str("stereo.pair_camera", "left")
        self.var_pair_camera = tk.StringVar(
            value=_pair_pref if _pair_pref in ("left", "right") else "left")
        self.var_rational = tk.BooleanVar(
            value=prefs.get_bool("stereo.rational_model", False))
        self.var_fix_pp = tk.BooleanVar(
            value=prefs.get_bool("stereo.fix_principal_point", False))
        # 两种新标定方式的输入（轴向大板 / 中轴 90°）。都从 prefs 读，关窗写回：
        # 这些是用户的选择，不是磁盘现状；每次开窗重填 5 个字段没人会接受。
        # 预期基线复用 var_baseline（同一个物理锚：卷尺量的两镜头中心距）。
        self.var_axial_root = tk.StringVar(
            value=prefs.get_str("calib.axial.root", ""))
        self.var_axial_parallel = tk.BooleanVar(
            value=prefs.get_bool("calib.axial.assume_parallel", False))
        self.var_d90_left_intr = tk.StringVar(
            value=prefs.get_str("calib.device90.left_intrinsics", ""))
        self.var_d90_right_intr = tk.StringVar(
            value=prefs.get_str("calib.device90.right_intrinsics", ""))
        self.var_d90_intrinsics = tk.StringVar(
            value=prefs.get_str("calib.device90.intrinsics", ""))
        self.var_d90_axis = tk.StringVar(
            value=prefs.get_str("calib.device90.rot_axis", "y"))
        self.var_d90_angle = tk.StringVar(
            value=prefs.get_str("calib.device90.rot_angle", "90"))
        self.var_d90_origin_shift = tk.StringVar(
            value=prefs.get_str("calib.device90.origin_shift_mm", "0"))
        self.var_d90_za = tk.StringVar(value="")
        self.var_d90_zb = tk.StringVar(value="")
        self.var_session = tk.StringVar(value="")
        self._chain_step = 0     # 「采集标定板图」分步流程的游标（双板 4 步 / 单板 3 步）
        #: 关窗旗标。链式采集的 on_done 递归（run_next）会在关窗停任务后仍被
        #: 排到队列里；没有它，用户按 X 之后标定链会自己继续起下一段 ——
        #: 看起来就是"窗口关了又活过来"。
        self._closed = False
        #: 所有本窗排的 after / 后台扫描都要可撤回：窗口销毁后它们再碰控件，
        #: Tk 会报 `invalid command name ...`（或把结果写到已销毁的窗上）。
        self._fit_after_id: str | None = None
        self._sessions_job = Background(self)
        self._sessions_gen = 0
        self._sessions_pending = False
        # 可信半径锚点（默认关）：用一次「点选球心」的左右两点定出"两路半径该差多少"，
        # 据此拒掉半径离谱的假配对。开关放在这里而不是"永远开"：它要求会话里
        # **有人点过**球心，没点过就开只会得到一条报错；默认关才符合"点了才有"。
        self.var_anchor = tk.BooleanVar(value=False)
        # 球种类与检测参数（2026-11-03）：控件摆在 ④，但值是**用户的选择**，
        # 所以关窗时和板参数一起存（不存"当前会话"，那是磁盘现状）。
        self.var_preset = tk.StringVar(
            value=prefs.get_str("stereo.preset", PRESET_NONE) or PRESET_NONE)
        # 高速档（2026-11-30，B-217）：以前只有命令行能传 --high-speed，
        # 界面上的录制/实时**进不去**高速档 —— 用户只能手敲，而那就绕开了
        # 这里的前置检查（绑定/标定档）。默认关：它不是常用档，
        # 且**改变高度后必须用同一档重新标定**，不能替用户默认打开。
        # 存 "1"/"" 沿用本窗口其它 prefs 的口径（不直接存 bool）。
        self.var_high_speed = tk.StringVar(
            value=prefs.get_str("stereo.high_speed", ""))
        self.var_exposure_us = tk.StringVar(
            value=prefs.get_str("stereo.exposure_us", ""))
        # 「本次不保存会话」（2026-12-13 审计卡 1）：后端 `--save-session` **默认开**，
        # 实时跑完会落一个会话。这个开关只表达"这一次不要条目"，所以默认关、也不
        # 存进 prefs —— 存下来会让用户下次启动时忘记它还勾着，以为存了其实没存。
        self.var_no_save_session = tk.BooleanVar(value=False)
        self.var_min_radius = tk.StringVar(
            value=prefs.get_str("stereo.min_radius", ""))
        self.var_max_radius = tk.StringVar(
            value=prefs.get_str("stereo.max_radius", ""))
        # 尺寸门自动阶梯（2026-11-08）：默认开；取消勾选会下传 --no-radius-auto。
        # 存 "" / "0" / "1" 而不是直接存 bool，沿用本窗口其它 prefs 的口径。
        self.var_radius_auto = tk.BooleanVar(
            value=prefs.get_str("stereo.radius_auto", "1") != "0")
        # 物理球直径（mm，2026-11-14）：只喂 --anchor-diameter-mm 给半径锚定门
        # 换算视半径，**不控制尺寸门**。空 = 用后端内置默认 21.6 mm。
        self.var_anchor_diameter = tk.StringVar(
            value=prefs.get_str("stereo.anchor_diameter_mm", ""))
        self.var_label = tk.StringVar(value="")
        self.var_seconds = tk.StringVar(value="10")
        #: 录制容器。老界面有 mkv/avi 下拉，新界面从重做起一直恒录 mkv；
        #: 这里补回同一能力。默认 mkv（avi 有 2 GiB 单文件上限，长录不推荐）。
        self.var_container = tk.StringVar(value="auto")
        # 自由采集档（2026-11-21）：空 = 自动/档案档；填了就以你填的为准。
        # ② 与 ③ **共用同一组 StringVar**，不允许出现两份"当前采集档"。
        self.var_cap_width = tk.StringVar(value=prefs.get_str("stereo.cap_width", ""))
        self.var_cap_height = tk.StringVar(value=prefs.get_str("stereo.cap_height", ""))
        self.var_cap_fps = tk.StringVar(value=prefs.get_str("stereo.cap_fps", ""))

        # 先占底部：pack 从容器边缘往里分配，先 pack 的优先拿到空间。
        # 反过来（先 pack 主内容区、再 pack 状态条）状态条会**盖住内容** ——
        # 2026-10-28 截图里第 4 步卡片就被盖掉了一半。
        self.status = StatusBar(self, on_log=app.open_console,
                                on_stop=self._stop_my_tasks,
                                help_section="calib")
        self.status.pack(fill="x", side="bottom")
        self._page = ScrollPage(self, self.surface)
        self._page.pack(fill="both", expand=True)
        body = self._page.content
        self._cam_text = "相机：读取中…"
        self._build_step1(body)
        self._build_step2(body)
        self._build_step3(body)
        self._build_step4(body)
        # 左/右相机一改，「检查装置」的可用性立刻跟着变：
        # 否则用户清空一边后按钮还是亮的，点下去才被告知"填上再来"。
        for _var in (self.var_left, self.var_right):
            _var.trace_add("write", lambda *_a: self._sync_check_enabled())
        self._refresh_state()
        # 最后一步：按**内容**定高度（上限 = 屏幕可用高度）。必须在
        # `_refresh_state` 之后 —— 那一步会写状态行/原因行，量早了就是量一个
        # 还没写完的界面，算出来的高度会偏小、第 ④ 步照样被裁。
        fit_to_content(self, self._page, self.status, width=self.WIDTH,
                       screen_h=self.app.work_area()[1])
        # 任何销毁路径（on_close→destroy / 父窗销毁）都收干净定时器与后台扫描。
        self.bind("<Destroy>", self._on_destroy, add="+")

    # ------------------------------------------------------------------ #
    # ① 装置检查
    # ------------------------------------------------------------------ #
    def _build_step1(self, parent) -> None:
        premise = (PREMISE_PARALLEL if self.mode == "parallel"
                   else PREMISE_ANGLED)
        # 先翻整句（词典 key 含 **），再去 Markdown 标记；反过来先 replace
        # 会让整句命不中词典，英文界面照旧中文（2026-11-24 截图实测）。
        box = self.surface.card(parent, "① 装置检查",
                                i18n.t(premise).replace("**", ""))
        self.lbl_rig = self.surface.hint(box, "检查中…")
        # 相机身份属于 L1，**不许进折叠区**：它是装置的物理身份，不是高级参数。
        # 旧界面让人手填 left/right，填错就静默用错相机 —— 这里只显示、
        # 只能通过「换相机…」改（读 config/cameras.json）。
        self.lbl_cams = self.surface.hint(box, "读取相机…")
        actions = self.surface.action_row(box)
        actions.grid_configure(pady=(4, 0))
        self.btn_check = self.surface.primary(actions, "检查装置", self._check_setup)
        self.btn_verify = self.surface.secondary(actions, "复检标定", self._verify_calibration)
        self.surface.secondary(actions, "换相机…", self._open_cameras)
        self.surface.secondary(actions, "重新读取标定", self._reload_state)

    # ------------------------------------------------------------------ #
    # ② 标定
    # ------------------------------------------------------------------ #
    def _build_step2(self, parent) -> None:
        hint = (HINT_METHOD_PARALLEL if self.mode == "parallel"
                else HINT_METHOD_ANGLED)
        box = self.surface.card(parent, "② 标定", i18n.t(hint))
        self.lbl_calib = self.surface.hint(box, "检查中…")

        # L1：目标对数 / 分化线 + 板参数（一行）
        #
        # **两个窗口这一格不是同一个东西**（2026-11-07 用户指出"平行窗疑似和
        # 大角度用了一套代码"）：
        #   · 平行（joint）：`calibrate_stereo.py --target` 只是"收够多少对就停"。
        #     2026-11-07 用户第二次纠正：**不许再写"五个角都要拍到 / 5/5 全绿"** ——
        #     既然收够对数就停，再挂一个覆盖约束自相矛盾。后端本来就只有
        #     "这一帧够不够好"的挑帧门限（停稳 / 清晰 / 面积 / 位姿不重复），
        #     没有"五个角集齐才准收工"这一条；界面不该凭空加一个限制。
        #   · 大角度（chain）：`capture_board.py --target` 是**分化线**，拍够后
        #     覆盖标准由 5/5 放宽到 4/5，因为零共视时凑齐五个角确实很难。
        # 2026-11-05 为链式改了标签后把这个词带到了平行窗，于是平行窗写了一句
        # 自己后端根本不做的事。现在按窗口分开：平行恢复原设计，大角度原样保留。
        line = ttk.Frame(box)
        line.grid(row=self.surface._next_row(box), column=0, columnspan=9,
                  sticky="w", pady=(4, 0))
        target_line = ttk.Frame(line)
        target_line.pack(side="left")
        self._target_line = target_line
        if self.mode == "parallel":
            ttk.Label(target_line, text="目标对数 张").pack(side="left")
            ttk.Entry(target_line, textvariable=self.var_target, width=5).pack(
                side="left", padx=(8, 4))
            ttk.Label(target_line, text="（收够就停；板摆稳、清晰就自动收）",
                      style="Hint.TLabel").pack(side="left", padx=(0, 14))
        else:
            ttk.Label(target_line, text="分化线 张").pack(side="left")
            ttk.Entry(target_line, textvariable=self.var_target, width=5).pack(
                side="left", padx=(8, 4))
            ttk.Label(target_line, text="（拍够后 4/5 即可；之前要求 5/5 全绿）",
                      style="Hint.TLabel").pack(side="left", padx=(0, 14))
        board_line = ttk.Frame(line)
        board_line.pack(side="left")
        self._board_line = board_line
        ttk.Label(board_line, text="棋盘内角点").pack(side="left")
        ttk.Entry(board_line, textvariable=self.var_cols, width=4).pack(
            side="left", padx=(8, 3))
        ttk.Label(board_line, text="×").pack(side="left")
        ttk.Entry(board_line, textvariable=self.var_rows, width=4).pack(
            side="left", padx=(3, 12))
        ttk.Label(board_line, text="方格 mm").pack(side="left")
        ttk.Entry(board_line, textvariable=self.var_square, width=5).pack(
            side="left", padx=(8, 0))

        # 方法下拉：两个窗口都给，但候选按模式过滤（轴向大板只进平行窗、
        # 中轴 90° 只进大角度窗）。以前平行窗写死 joint 是因为只有一种方法，
        # 现在多了一个轴向标定，不给选就等于功能不可达。
        line2 = ttk.Frame(box)
        line2.grid(row=self.surface._next_row(box), column=0, columnspan=9,
                   sticky="w", pady=(4, 0))
        ttk.Label(line2, text="标定方法").pack(side="left")
        self._picker_keys = picker_methods_for(self.mode)
        cb = ttk.Combobox(line2, textvariable=self.var_method, width=34,
                          state="readonly",
                          values=[METHODS[k][0] for k in self._picker_keys])
        cb.pack(side="left", padx=(8, 0))
        cb.bind("<<ComboboxSelected>>", lambda _e: self._on_method_changed())
        # 必须走 surface.hint：手工 ttk.Label 既没有 wraplength、也不在
        # 换行登记表里，长说明会被 grid 单元格直接裁掉（2026-10-28 截图里
        # 「…本窗口要的 angled」末尾的 d 就是这么丢的）。
        self.lbl_method = self.surface.hint(box, "")
        self._device90_main = ttk.Frame(box)
        self._device90_main.grid(row=self.surface._next_row(box), column=0,
                                 columnspan=9, sticky="w", pady=(4, 0))
        self._device90_main.grid_remove()
        self._device90_baseline = ttk.Frame(self._device90_main)
        ttk.Label(self._device90_baseline, text="卷尺量两镜头中心距 mm").pack(side="left")
        ttk.Entry(self._device90_baseline, textvariable=self.var_baseline,
                  width=7).pack(side="left", padx=(6, 0))

        # L2：高级（默认收起）
        adv = CollapsibleSection(box, ADV_CAPTURE_TITLE, expanded=False,
                                 summary=ADV_CAPTURE_SUMMARY)
        adv.grid(row=self.surface._next_row(box), column=0, columnspan=9,
                 sticky="we", pady=(4, 0))
        inner = adv.content
        # 留给方法专属控件懒建用（axial / device90）。默认方法下不创建任何
        # 东西，budget 测到的控件树与改动前一致。
        self._adv_content = inner
        self._method_rows = {}
        line3 = ttk.Frame(inner)
        line3.pack(anchor="w", pady=(4, 0))
        ttk.Label(line3, text="停稳上限 px").pack(side="left")
        ttk.Entry(line3, textvariable=self.var_stationary, width=5).pack(
            side="left", padx=(6, 12))
        ttk.Label(line3, text="清晰度下限").pack(side="left")
        ttk.Entry(line3, textvariable=self.var_sharpness, width=6).pack(
            side="left", padx=(6, 0))
        if self.mode == "angled":
            # 接在 line3 同一行：不新增行，折叠区展开高度不变（window_mode
            # 判据对展开增量有断言）。只有大角度窗需要这个锚 —— 平行双目
            # 两路共视，本身就有跨路一致性证据。
            self._advanced_baseline = ttk.Frame(line3)
            ttk.Label(self._advanced_baseline, text="卷尺量两镜头中心距 mm（可留空）").pack(side="left")
            ttk.Entry(self._advanced_baseline, textvariable=self.var_baseline,
                      width=7).pack(side="left", padx=(6, 0))
            self._advanced_baseline.pack(side="left", padx=(12, 0))
        ttk.Checkbutton(inner, text="放宽模式（手持拍摄：只放松面积/边距/亮度四项）",
                        variable=self.var_relaxed).pack(anchor="w", pady=(6, 0))
        # FOV 装置级「应用」开关：与 FOV 管理器同一个开关（都读写档案 fov_apply）。
        # 不新增控件（只是给既有勾选框接了 command），L1 / 展开高度预算不变。
        ttk.Checkbutton(
            inner,
            text="把 FOV 应用到当前装置的左右相机（与 FOV 管理器同一个开关）",
            variable=self.var_use_fov,
            command=self._on_toggle_use_fov).pack(anchor="w", pady=(6, 0))
        self.lbl_fov = ttk.Label(inner, text="", style="Hint.TLabel")
        self.lbl_fov.pack(anchor="w")
        self._sync_fov_hint()
        ttk.Label(inner,
                  text="停稳与清晰度填了就以你填的为准：放宽模式不会覆盖这两个值。",
                  style="Hint.TLabel").pack(anchor="w")
        line4 = ttk.Frame(inner)
        line4.pack(anchor="w", pady=(6, 4))
        ttk.Label(line4, text="左相机").pack(side="left")
        ttk.Entry(line4, textvariable=self.var_left, width=10).pack(
            side="left", padx=(6, 12))
        ttk.Label(line4, text="右相机").pack(side="left")
        ttk.Entry(line4, textvariable=self.var_right, width=10).pack(
            side="left", padx=(6, 0))
        if self.mode == "angled":
            self._pair_camera_row = ttk.Frame(line4)
            ttk.Label(self._pair_camera_row, text="④同框相机").pack(side="left")
            ttk.Combobox(self._pair_camera_row, textvariable=self.var_pair_camera,
                         values=("left", "right"), state="readonly",
                         width=6).pack(side="left", padx=(6, 0))
            self._pair_camera_row.pack(side="left", padx=(12, 0))
        lens_line = ttk.Frame(inner)
        lens_line.pack(anchor="w", pady=(4, 0))
        ttk.Checkbutton(lens_line, text="广角8参数畸变",
                        variable=self.var_rational).pack(side="left")
        ttk.Checkbutton(lens_line, text="固定主点（少姿态防漂）",
                        variable=self.var_fix_pp).pack(side="left", padx=(12, 0))
        # 采集档字段与录制共用，统一放在 ③；这里只放一句不占可点预算的提示。
        ttk.Label(inner,
                  text="采集宽/高/fps 与录制共用：在 ③「采集」卡设置（空 = 自动/标定档）。",
                  style="Hint.TLabel").pack(anchor="w", pady=(4, 0))
        # 强制通过（仅链路测试，2026-11-14）：单独一个 secondary，绝不做成 primary
        # （每一步「主操作 ≤1」由 selftest_gui_budget.py 钉住）。放进「高级」折叠区
        # 而不是 action_row：既不占首屏，也不动 L1 按钮行；默认仍是「开始标定」。
        force_line = ttk.Frame(inner)
        force_line.pack(anchor="w", pady=(6, 0))
        self.surface.secondary(
            force_line, "强制采用标定结果…", self._force_calibrate)
        ttk.Label(force_line,
                  text="质量未达自动门限时默认旁路保存；确认强制采用后写入正式标定路径，可直接用于录制与三维分析（保留原始告警供溯源）。",
                  style="Hint.TLabel").pack(side="left", padx=(8, 0))

        actions = self.surface.action_row(box)
        actions.grid_configure(pady=(4, 0))
        self.surface.primary(actions, "开始标定", self._start_calibrate)
        if self.mode == "angled":
            # 链式标定（chain）的前置步骤：90° 装置缺的就是这两个入口 ——
            # 以前选 chain 只有「开始标定」，但后端要 `outputs/chain_frames/`
            # 下的四段图，GUI 没地方采，点了标定只能看"缺图"报错。
            self.btn_capture_chain = self.surface.secondary(
                actions, "采集标定板图…", self._capture_chain_frames)
            self.btn_reshoot_chain = self.surface.secondary(
                actions, "重拍某一步…", self._reshoot_chain_stage)
            self.btn_check_chain = self.surface.secondary(
                actions, "检查链式输入", self._check_chain_inputs)
            self._sync_chain_buttons(self._method_key())
        self._sync_method_layout(self._method_key())

    def _sync_fov_hint(self) -> None:
        """把档案里 FOV 的状态写清：勾了会发生什么、不勾会发生什么。"""
        lbl = getattr(self, "lbl_fov", None)
        if lbl is None:
            return
        if self.mode == "angled":
            lbl.configure(text=i18n.t(
                "大角度/链式标定不做固有视场裁剪（两路保留完整原始画面）"))
            i18n.forget(lbl)
            return
        fov = getattr(self.app.state.profile, "fov", None)
        if fov:
            side = str(fov.get("crop_side") or "?")
            size = fov.get("target_size") or []
            size_txt = f"→{size[0]}×{size[1]}" if len(size) == 2 else ""
            lbl.configure(text=i18n.tf(
                "档案已记录 FOV（裁 {side}{size_txt}）；不勾 = 按原始画面标定",
                side=side, size_txt=size_txt))
        else:
            lbl.configure(text=i18n.t(
                "档案里还没量过 FOV；勾选 = 本次从启动帧现场估计"
                "（估不出来会降级为不裁剪，并写 fov=null）"))
        i18n.forget(lbl)

    def _on_toggle_use_fov(self) -> None:
        """双目窗的勾选框 = 装置档案里那个装置级「是否应用」的开关。

        两者是**同一个事实**（不是两个流程开关）：写回档案后标定（第②步）
        与录制（record_stereo 自己读档案）都服从它。写失败只在状态栏说清、
        把勾选框回滚，**不抛**。
        """
        prof = self.app.state.profile
        if prof is None or not getattr(prof, "name", ""):
            self.var_use_fov.set(False)
            self.status.set_status("先选一个装置档案，再改「应用到当前摄像头」", "warn")
            return
        want = bool(self.var_use_fov.get())
        try:
            import dataclasses
            from stereo import profiles
            profiles.upsert(dataclasses.replace(prof, fov_apply=want),
                            replace_existing=True)
        except Exception as exc:                    # noqa: BLE001
            self.var_use_fov.set(bool(getattr(prof, "fov_apply", False)))
            self.status.set_status(f"写装置档案失败：{exc}", "warn")
            return
        # 必须 reload：否则 _refresh_state 会从旧 profile 把刚勾的值覆盖回去。
        self.app.state.reload()
        self._sync_fov_hint()

    # ------------------------------------------------------------------ #
    # ③ 采集
    # ------------------------------------------------------------------ #
    def _build_step3(self, parent) -> None:
        box = self.surface.card(
            parent, "③ 采集（录制一段，供第 4 步分析）",
            "录的是两路同步视频。球进入画面那一刻开始，别中途改帧率。"
            "如果实验需要同步信号，用闪光：倒计时里不要闪，听到开始再闪。")
        line = ttk.Frame(box)
        line.grid(row=self.surface._next_row(box), column=0, columnspan=9,
                  sticky="w", pady=(4, 0))
        ttk.Label(line, text="时长 秒").pack(side="left")
        ttk.Entry(line, textvariable=self.var_seconds, width=6).pack(
            side="left", padx=(8, 14))
        ttk.Label(line, text="标签").pack(side="left")
        ttk.Entry(line, textvariable=self.var_label, width=16).pack(
            side="left", padx=(8, 0))
        # 录制格式（2026-11-20）：老界面有 mkv/avi 下拉，新界面此前恒录 mkv。
        # 只给两档，**没有 mp4** —— 无损编码进 mp4 会被 FFmpeg 静默换成
        # 有损 h264（record_stereo.CODECS 的注释里有实测理由）。
        ttk.Label(line, text="格式（自动优先设备；mp4/mkv/avi）").pack(side="left", padx=(14, 0))
        ttk.Combobox(line, textvariable=self.var_container,
                     values=("auto", "mp4", "mkv", "avi"), state="readonly", width=6).pack(
            side="left", padx=(8, 0))
        # 自由采集档 + 高速档 + 曝光拆到第二行，避免单行 15 个控件在 920 px 默认窗宽下横向溢出。
        line2 = ttk.Frame(box)
        line2.grid(row=self.surface._next_row(box), column=0, columnspan=9,
                   sticky="w", pady=(4, 0))
        ttk.Label(line2, text="宽").pack(side="left")
        ttk.Entry(line2, textvariable=self.var_cap_width, width=5).pack(
            side="left", padx=(6, 0))
        ttk.Label(line2, text="高").pack(side="left", padx=(8, 0))
        ttk.Entry(line2, textvariable=self.var_cap_height, width=5).pack(
            side="left", padx=(6, 0))
        ttk.Label(line2, text="fps").pack(side="left", padx=(8, 0))
        ttk.Entry(line2, textvariable=self.var_cap_fps, width=5).pack(
            side="left", padx=(6, 0))
        # 高速档（2026-11-30，B-217）：以前只有命令行能传 --high-speed。
        # 与宽/高/fps 同一族参数（勾了会覆盖它们，见后端预设）。
        # 文案带"须重标"：720x300 会改变 image_size，旧标定立刻作废。
        ttk.Checkbutton(
            line2, text="高速档（须按该档重标）",
            variable=self.var_high_speed,
            onvalue="1", offvalue="").pack(side="left", padx=(14, 0))
        # 曝光 µs（2026-12-02，包 3）：空 = 不改曝光（`--exposure-us` 不拼），与 `0` 语义不同。
        ttk.Label(line2, text="曝光 µs").pack(side="left", padx=(14, 0))
        ttk.Entry(line2, textvariable=self.var_exposure_us, width=6).pack(
            side="left", padx=(6, 0))
        actions = self.surface.action_row(box)
        actions.grid_configure(pady=(4, 0))
        self.btn_record = self.surface.primary(actions, "开始录制", self._start_record)
        # 「实时 3D」放在这里而不是门厅（2026-11-16 用户裁决）：实时与离线是
        # **同一套装置**的两种处理方式 —— 录一段去第④步离线跑，或者直接开相机
        # 出三维。它属于装置，不属于"跨模式工具"。平行窗与大角度窗各有一份，
        # 和单目窗第③步那个「识别来源：实时（相机）/ 录像」是同一个思路。
        self.btn_realtime = self.surface.secondary(
            actions, "实时 3D（默认存会话）", self._start_realtime_3d)
        # 「本次不保存会话」是一次性开关，紧挨着实时按钮：它只影响**实时**这一条路径
        # （录制走第③步「开始录制」，从来就落会话）。用**切换按钮**而不是 Checkbutton，
        # 是因为第③步 L1 输入控件已经 8/8（`selftest_gui_budget` 的硬预算），再多一个
        # TCheckbutton 就是第 9 个；按钮预算 3/5 还有位置，且不新增行高。
        # 文案说"本次"，强调它是**一次性**开关，不是全局设置。
        self.btn_save_session = self.surface.secondary(
            actions, "☐ 本次不保存会话", self._toggle_no_save_session)
        # 「使用相机实际模式」放在动作行：它会起一次后台探测（默认只读硬件
        # 能力，秒级；显式 --probe 才真开相机实测），属于动作而不是输入；
        # 放在 ③ 的输入行会把那一行撑高 7 px（window_mode 实测）。
        self.btn_actual_mode_record = self.surface.secondary(
            actions, "使用相机实际模式…", self._use_actual_mode)

    # ------------------------------------------------------------------ #
    # ④ 分析
    # ------------------------------------------------------------------ #
    def _build_step4(self, parent) -> None:
        box = self.surface.card(
            parent, "④ 分析（对一段已录好的会话跑三维）",
            i18n.tf(STEP4_HINT,
                    mode=i18n.t("平行" if self.mode == "parallel"
                                else "大角度")))
        # 球种类与检测参数（2026-11-03）：以前这一段只有一个会话输入框，
        # 检测参数全靠 `run_stereo_video` 自己的默认值 —— 换了一颗纯色球的人
        # 在界面上**没有任何地方**能说"这是红球"，只能去命令行加 `--preset`。
        # 摆在第④步而不是第②③步：它只影响"解算"，不影响标定与录制。
        self.ball = BallSettings(
            self.surface, box,
            methods=detector_methods(), presets=preset_choices(),
            kind=(BALL_METAL
                  if _actions.has_seeds(self.var_session.get().strip())
                  else BALL_PLASTIC),
            preset_var=self.var_preset,
            radius_vars=(self.var_min_radius, self.var_max_radius),
            radius_auto_var=self.var_radius_auto,
            anchor_diameter_var=self.var_anchor_diameter,
            anchor_var=self.var_anchor,
            on_change=self._refresh_ball_note)
        line = ttk.Frame(box)
        line.grid(row=self.surface._next_row(box), column=0, columnspan=9,
                  sticky="w", pady=(4, 0))
        ttk.Label(line, text="会话目录").pack(side="left")
        # 输入框宽度 46 → 38：给同一行的锚点勾选框腾地方（不新增行，见下）。
        ttk.Entry(line, textvariable=self.var_session, width=38).pack(
            side="left", padx=(8, 8))
        ttk.Button(line, text="选择…", command=self._pick_session).pack(
            side="left")
        # 半径锚点开关（默认关）：勾了才传 --anchor-gate on。
        #
        # 为什么跟会话输入框**同一行**：本窗口高度按"一屏看全"定，单起一行实测会把
        # 「大角度」顶出 5 px（内容 874 > 窗口 869）；再加一行说明则是 53 px。
        # 宁可把输入框收窄，也不裁按钮、不动控件预算。
        ttk.Checkbutton(
            line, text="半径锚点门（勾了才生效）",
            variable=self.var_anchor).pack(side="left", padx=(10, 0))
        actions = self.surface.action_row(box)
        actions.grid_configure(pady=(4, 0))
        self.surface.primary(actions, "跑离线三维", self._start_offline)
        self.surface.secondary(actions, "点选球心", self._start_seed)
        self.surface.secondary(actions, "打开 3D 查看器", self._open_viewer)
        # 「打开标注视频」**不在这里**：第④步已有 4 个动作按钮 + 「选择…」，
        # 再加就超过 L1 按钮预算（≤5）。直达入口放在 **3D 查看器工具栏**
        # （`apps/view_3d.py` 的「用系统播放器打开视频」，不在步骤卡内计数），
        # 会话工作台第④步也保留一个。模式窗点「打开 3D 查看器」即可同屏验收。
        # 第 ④ 步只管"当前会话"；要换一段历史会话从中间接着做，去工作台
        self.surface.secondary(actions, "历史会话…", self._open_bench)
        # 四个按钮**同一行**（2026-10-31，缺陷 #9/#10）：
        # 原先分成两行，多出一整行按钮 + 行距。实测四步内容为 846/915 px
        # （平行/大角度），比当时的窗口 800 高 —— 第 ④ 步的按钮就被裁在
        # 窗口下沿；合并成一行后是 799/868 px。
        # 为什么不是"把次要按钮收进折叠区"：折叠区的标题本身要 28 px，
        # 只省回一小半，却把「历史会话…」藏起来（那是用户从中间接着做的
        # 唯一入口）。合并没有藏任何东西，省得也更多。
        # 一行 4 个动作按钮 + 「选择…」仍在预算内（L1 按钮 ≤5、主操作恰好 1）。

    # ------------------------------------------------------------------ #
    # 状态
    # ------------------------------------------------------------------ #
    def _refresh_state(self) -> None:
        st = self.app.state
        # 首次识别后用户会在「换相机…」里把 left/right 绑定起来；窗口已经开着，
        # 不能继续停在 auto（否则录制/标定仍会走 OpenCV 自动挑，绕过 GenTL）。
        # 只在两边**都还是 auto** 时接管，绝不覆盖用户手填的编号或角色。
        try:
            _roles = st.camera_roles()
            if (self.var_left.get().strip().lower() in ("auto", "自动")
                    and self.var_right.get().strip().lower() in ("auto", "自动")
                    and _roles.get("left") and _roles.get("right")):
                self.var_left.set("left")
                self.var_right.set("right")
        except Exception:                                    # noqa: BLE001
            pass
        # 装置级 FOV 应用开关是单一事实：FOV 管理器里改了、已经开着的双目窗
        # 也要跟着变（broadcast_state_refresh 会遍历调用本方法）。
        self.var_use_fov.set(
            bool(getattr(getattr(st, "profile", None), "fov_apply", False)))
        self._sync_fov_hint()
        # 中轴 90° 双相机单目内参：两侧输入框都为空时，自动从当前装置档案回填。
        if (not self.var_d90_left_intr.get().strip()
                and not self.var_d90_right_intr.get().strip()):
            _prof_obj = getattr(st, "profile", None)
            _lp = str(getattr(_prof_obj, "left_intrinsics_path", None) or "").strip()
            _rp = str(getattr(_prof_obj, "right_intrinsics_path", None) or "").strip()
            if _lp:
                self.var_d90_left_intr.set(_lp)
            if _rp:
                self.var_d90_right_intr.set(_rp)
        prof = getattr(st.profile, "name", None)
        mode = st.stereo_mode() or "未记录"
        base = st.baseline_mm()
        angle = st.angle_deg()
        bits = [i18n.tf(TPL_RIG_PROFILE,
                        prof=prof if prof else i18n.t("未设置")),
                i18n.tf(TPL_RIG_MODE, mode=i18n.t(mode))]
        if base is not None:
            bits.append(i18n.tf(TPL_RIG_BASE, base=base))
        if angle is not None:
            bits.append(i18n.tf(TPL_RIG_ANGLE, angle=angle))
        self.lbl_rig.configure(text="｜".join(bits))
        i18n.forget(self.lbl_rig)

        # 第②步是**标定**（产出动作），不是消费现有标定。三种方法在本窗口都合法
        # （joint/joint_skip_fov/chain 都会产出本窗口要的 stereo_mode），所以这里
        # **不**再用 parallel_status/angled_status 的"现有标定不匹配"来拒绝 ——
        # 那套判定是给第③步录制/第④步分析用的（它们消费现有标定）。以前把
        # angled_status 用在这里，导致大角度窗在"现有标定还是上次的 parallel"时，
        # 状态栏写"请用平行窗口"，用户想选 joint 重新标定却被误判成"不匹配"。
        existing = (i18n.t(CALIB_NONE) if st.rig is None
                    else i18n.tf(TPL_CALIB_EXISTING, mode=i18n.t(mode)))
        self.lbl_calib.configure(
            text=i18n.tf(TPL_CALIB_LINE, existing=existing),
            style="Ok.TLabel")
        i18n.forget(self.lbl_calib)

        # 相机身份：只读 config/cameras.json，改它只能通过「换相机…」
        try:
            # 没有 left/right 绑定时界面实际走 auto；不要再把“未固定”
            # 和“auto 不在角色表里”拼成一行（既误导又可能超宽）。
            _lv = self.var_left.get().strip().lower()
            _rv = self.var_right.get().strip().lower()
            if _lv == "auto" and _rv == "auto":
                self._cam_text = i18n.tf(TPL_CAM_LINE, left="auto", right="auto")
            else:
                # 这一行用**短标签**（位置优先）：完整身份 / PnP 位次 / 采集索引
                # 在「换相机…」对话框里。把完整状态塞进这一行会超过换行边界，
                # 大角度窗内容会高出 16 px（2026-11-20 实测，selftest_window_mode）。
                self._cam_text = i18n.tf(
                    TPL_CAM_LINE,
                    left=st.camera_role_short("left"),
                    right=st.camera_role_short("right"))
        except Exception:                                   # noqa: BLE001
            self._cam_text = i18n.t(CAM_READ_FAILED)
        self._sync_check_enabled()
        self._sync_record_enabled()
        if self.lbl_method is not None:
            self._refresh_method_hint()
        # 第②步本身不再有"就绪"门槛（标定随时可做）；就绪属于第③/④步。
        # 但底部状态条是用户判断"现在能不能录"的唯一依据，不能无条件写"就绪"：
        # 大角度窗配着平行标定时，③「开始录制」点下去必然被拒（"请用平行窗口"），
        # 而底部却写着"就绪"—— 走查里用户原话是"它说就绪，点了又不让录"。
        ready_rec, why_rec = self._record_gate()
        if ready_rec:
            adopted = bool(getattr(st.rig, "quality", {}).get("user_adopted")) if st.rig else False
            self.status.set_status(
                i18n.t("就绪；当前标定由用户强制采用，原始质量告警已保留")
                if adopted else "就绪", "warn" if adopted else "ok")
        else:
            self.status.set_status(
                i18n.tf(TPL_RECORD_BLOCKED,
                        why=i18n.t(why_rec.replace("**", ""))), "warn")

    def _i18n_refresh(self) -> None:
        """切语言时重生成动态状态行（apply() 的约定钩子）。

        装置档案 / 标定状态 / 相机身份 / 录制门槛都是现场拼的，整句不在词典
        里；先按当前语言重跑 _refresh_state()，再翻 self 与静态子树。
        不能调 apply(self)：本钩子就是被 apply() 触发的，会递归。
        """
        try:
            self._refresh_state()
        finally:
            i18n.apply_self(self)
            i18n.apply_children(self)

    def _sync_check_enabled(self) -> None:
        """「检查装置」能不能点：只看左右相机有没有填。

        拿不到左右编号就让按钮**灰着并写出原因** —— 会让用户"点了等一个永远
        不来的结果"的按钮，比灰着的按钮更伤人（2026-10-31 缺陷 #4）。
        单独成一个方法是因为它还要跟着输入框变（见 ``__init__`` 里的 trace）。
        """
        has_roles = bool(self.var_left.get().strip()) and bool(self.var_right.get().strip())
        self.btn_check.configure(state="normal" if has_roles else "disabled")
        text = self._cam_text
        if not has_roles:
            text += "｜左/右有一边没填，「检查装置」不可用：先在「高级」里填上"
        else:
            # B-149：与单目窗复用同一份 role_online 判定（延迟 import 避免顶层
            # 模块循环）。缺相机时给可执行下一步，而不是只写「不在线」。
            from apps._gui_mono import role_online
            offline = [r for r in (self.var_left.get().strip(),
                                   self.var_right.get().strip())
                       if r and not r.startswith("#")
                       and r.lower() not in ("auto", "自动")
                       and role_online(r) is False]
            if offline:
                text += ("｜" + "、".join(offline) + " 没在 config/cameras.json "
                         "绑定：点「换相机…」跑 identify 固定；要用编号请填**实测的"
                         "采集索引**（纯数字），PnP 位次不能直接开相机")
        self.lbl_cams.configure(text=text)

    def _record_gate(self) -> tuple[bool, str]:
        """第③步"能不能录"的唯一判据。

        `_start_record`、底部状态条预警、③ 录制按钮的灰置三处共用这一份，
        不各自再写一份 parallel_status/angled_status 分支 —— 否则「重新读取
        标定」之后按钮和状态条会给出互相矛盾的原因。
        """
        st = self.app.state
        _hs = self._high_speed_on()
        # 曝光非法时（含勾了高速档、下面跳过 _cap_mode_fields 的路径）先拦住：
        # 它会被原样拼进 record_args / stereo_realtime_args，在子进程 argparse 才报错。
        _exp_text, _exp_err = self._exposure_us_arg()
        if _exp_err:
            return False, _exp_err
        # 高速档与**现有标定**必须是同一档（2026-12-02，包 3）。
        # 720×300 会改变 image_size：拿旧标定直接录/实时，深度按比例错且
        # 画面看不出异常。所以两个方向都要拦，并说清下一步（重标 or 勾选）。
        # 预设宽高从 `stereo/pair_source.py` 取（唯一产地），不在这里抄数字。
        try:
            from stereo.pair_source import (HIGH_SPEED_HEIGHT as _hs_h,
                                            HIGH_SPEED_WIDTH as _hs_w)
        except Exception:                                    # noqa: BLE001
            _hs_w = _hs_h = 0
        _size = tuple(getattr(st.rig, "image_size", ()) or ())
        if _hs_w > 0 and _hs_h > 0 and len(_size) == 2:
            _cur = (int(_size[0]), int(_size[1]))
            _want = (int(_hs_w), int(_hs_h))
            if _hs and _cur != _want:
                return False, i18n.tf(TPL_HS_NEED_RECALIB, w=_cur[0],
                                      h=_cur[1], hw=_want[0], hh=_want[1])
            if not _hs and _cur == _want:
                return False, i18n.tf(TPL_HS_CALIB_MISMATCH,
                                      hw=_want[0], hh=_want[1])
        # 自由采集档的本地前置检查：填了就必须与标定同档。后端还会再验一次
        # （`validate_capture_size`），这里只是让用户别等子进程起来才被拒。
        # 勾了高速档时这三格不参与（预设决定采集档），否则"界面上残留的
        # 1920×1080"会把预设顶掉，用户勾了高速却还是按旧档录。
        if _hs:
            _w = _h = _fps = None
            _cap_err = ""
        else:
            _w, _h, _fps, _cap_err = self._cap_mode_fields()
        if not _hs and _cap_err:
            return False, _cap_err
        if _w is not None and st.rig is not None:
            _size = tuple(getattr(st.rig, "image_size", ()) or ())
            if len(_size) == 2 and (_w, _h) != (_size[0], _size[1]):
                return False, (f"采集档 {_w}x{_h} 与标定 {_size[0]}x{_size[1]} "
                               "不一致；录制会被 validate_capture_size 拒，"
                               "请重标或把采集档改成标定值")
        ready, why = (st.parallel_status() if self.mode == "parallel"
                      else st.angled_status())
        # 相机角色必须实测过采集索引；否则按角色名启动会被相机层拒绝
        # （PnP 位次不能开相机）。在**进入录制/实时**之前就说清楚，别等
        # 子进程起来才报错。
        try:
            from sphere_tracker import camera_registry as cr
            reg = cr.load_registry()
            missing = []
            # 看**本窗实际会传给后端的值**，不是死看 left/right：
            # 用户显式填纯数字（或 port:/id:/name:）时，那是他自己的选择，
            # 不该被角色 capture_index 的门禁误拦。
            for role, value in (("left", self.var_left.get()),
                                ("right", self.var_right.get())):
                v = (value or "").strip()
                if not v or v.lower() in ("auto", "自动"):
                    continue
                if v.isdigit() or v.lower().startswith(("port:", "id:", "name:")):
                    continue
                spec = reg.roles.get(v)
                if spec is None:
                    missing.append(i18n.tf("{v} 未绑定", v=v))
                elif spec.backend == "gentl":
                    # GenTL 按 serial 打开；capture_index 是 OpenCV/MSMF 的号，
                    # 对它没有意义，不能拿“未实测”误拦；但在线状态仍要检查。
                    if not str(spec.serial or "").strip():
                        missing.append(i18n.tf("{v}（{label}）缺少 serial",
                                               v=v, label=spec.name or v))
                    else:
                        h = cr.role_health(v, reg=reg)
                        if h.status != "ok":
                            missing.append(i18n.tf(
                                "{v}（{label}）GenTL 不在线", v=v,
                                label=spec.name or v))
                elif spec.capture_index is None:
                    label = spec.name or v
                    missing.append(i18n.tf(
                        "{v}（{label}）采集索引未实测", v=v, label=label))
            if missing:
                cam_why = i18n.tf(
                    "相机：{missing} —— 先跑 python apps/tools/cameras.py identify",
                    missing=i18n.t("；").join(missing))
                return False, (why + i18n.t("；") if why else "") + cam_why
        except Exception:                                    # noqa: BLE001
            pass
        return ready, why

    def _start_realtime_3d(self) -> None:
        """③「实时 3D（默认存会话）」：两路相机直接出三维。

        **默认落会话**：后端 `run_realtime_stereo.py` 的 `--save-session` 默认是
        True，退出时写 `data/stereo/<模式>/<时间戳>/`（三维点 < 30 不落盘）。
        只有用户勾了「本次不保存会话」才追加 `--no-save-session`。
        （2026-12-13 审计卡 1：旧按钮写"不落盘"，实际却会存，文案与行为相反。）

        准入判据**复用现成的那一份**，不另写：
        - 文件在不在 → `current_calibration(need_existing=True)`。⚠️ 不许自己
          `Path(base).exists()`：标定基名是**无扩展名**的，产物是 `<base>.json` /
          `<base>.npz`，只判 `exists()` 恒为假 —— 2026-11-16 我就这么错过一次，
          用户点按钮看到「还没有可用的双目标定（实验性质平行装置1 不存在）」。
        - 这套标定配不配这个窗口 → `_record_gate()`（`parallel_status` /
          `angled_status` 的唯一产地，与「开始录制」同源）。
        """
        from apps._common import current_calibration

        _base, why = current_calibration(need_existing=True)
        if why:
            self.status.set_status(
                "还不能实时三维：" + " ".join(why.split()).replace("**", ""), "warn")
            return
        ready, why_gate = self._record_gate()
        if not ready:
            self.status.set_status(
                "还不能实时三维：" + why_gate.replace("**", ""), "warn")
            return
        # 检测方法与颜色预设**跟着第①步的球种类走**（2026-11-17 用户实测：
        # 塑料球和金属球都检不出来）。原因很具体：按钮原来只传 `--method color`
        # 且不传 `--preset`，于是永远吃 `ColorConfig()` 的默认阈值 —— 那是
        # **白/浅色、低饱和、高亮**（white_ball：S<80, V>175），彩色球必然 0 检出。
        # 单目窗一直是把 `self.ball.method()/preset()` 传下去的，这里对齐。
        method = self.ball.method() or METHOD_PLASTIC
        preset = self.ball.preset()
        if method == METHOD_METAL:
            # 镜面金属球要 `specular`，而 specular 靠 `seeds.json` 里"点选球心"
            # 的种子（只在高光附近找，不会自己初始化）—— 实时没有种子，必然 0 检出。
            # 与其让人对着黑屏猜，不如说清要走哪条路（离线第④步那条，见本文件
            # `_start_offline` 的同一道护栏）。
            self.status.set_status(
                "镜面金属球不能实时：" + "specular 靠『点选球心』的种子找高光，"
                "实时没有种子会 0 检出。请先录一段，点「点选球心」，再用第④步离线跑",
                "warn")
            return
        # run_realtime_stereo.py 的 --method 只有 color / motion（别的检测器
        # 一帧数秒，不是实时）。界面下拉却给全注册表；不在这里拦住的话，
        # 用户选 hough/fusion/specular 后起子进程只会得到 argparse invalid choice。
        if method not in ("color", "motion"):
            self.status.set_status(
                i18n.tf(
                    "实时三维只支持 color / motion 两种检测器（{method} 在实时里跑不到帧率）；"
                    "请改回纯色球 color 或选 motion 后重试（离线三维仍可用其它检测器）",
                    method=method),
                "warn")
            return
        if not self._exposure_gate():
            return
        # 分辨率按**这份标定量的那一档**给：内参是像素量纲的，喂别的档后端会
        # exit 2 并让你加 `--width/--height`（大角度那套 2560x1440，平行 1920x1080）。
        # 与其让人去翻标定文件，不如这里直接给对。拿不到就留空（= 后端自适应）。
        _hs = self._high_speed_on()
        _rig = getattr(self.app.state, "rig", None)
        _size = tuple(getattr(_rig, "image_size", ()) or ())
        _w, _h = ((str(_size[0]), str(_size[1])) if len(_size) == 2 else ("", ""))
        if not _hs:
            # 界面手填优先；没填才用标定 image_size。填了但不等于标定档时，
            # `_record_gate()` 已经拦住（实时也会按错内参，不能放行）。
            # fps 不在这里解析：宽高走界面/标定档，fps 走 `_capture_fps_text`
            # （界面手填 > 装置档案），两者的回落口径不同，别混在一个元组里。
            _cw, _ch, _cfps, _cap_err = self._cap_mode_fields()
            if _cap_err:
                self.status.set_status(
                    f"还不能实时三维：{_cap_err}", "warn")
                return
            if _cw is not None:
                _w, _h = str(_cw), str(_ch)
        # 启动前先把**本次保存策略**说清楚（审计卡 1 验收点）：默认保存会话，
        # 勾了「本次不保存会话」才走 --no-save-session。状态条是用户主视线，
        # 不能等跑完才知道这次到底存不存。
        no_save = bool(self.var_no_save_session.get())
        policy = (i18n.t("本次不保存会话（只看不存，数据管理里不会出现）")
                  if no_save else
                  i18n.t("本次会保存会话（退出时写入 data/stereo；三维点不足 30 不落盘）"))
        self.status.set_status(policy, "info")
        self.app.tasks.start(
            # 相机角色跟录制用同一份输入（右侧默认 left/right，查 config/cameras.json）。
            # 不交给后端的 `--auto-cameras` 兜底：自动挑会按"外接/避开内置"去猜，
            # 而这里已经**确定**是这套装置绑定的两台 —— 送到手上的按钮不该再猜一次。
            _actions.stereo_realtime_args(
                left=self.var_left.get(), right=self.var_right.get(),
                width=("" if _hs else _w),
                height=("" if _hs else _h),
                fps=("" if _hs else self._capture_fps_text()),
                method=method, preset=preset,
                high_speed=_hs,
                exposure_us=self.var_exposure_us.get().strip(),
                no_save_session=no_save),
            "双目实时三维检测", on_done=self._on_realtime_done,
            owner=self.task_owner)
        # 底部状态条只放**一句话**（2026-11-17 用户：长句会被截断，宽度不够）。
        # 按键说明常驻在实时窗口的顶栏第二行（`REALTIME_HINT`），详细解释在「操作说明」。
        # 但仍把保存策略带进这句，否则启动一瞬间的策略会被覆盖掉、用户无从回看。
        self.status.set_status(
            i18n.tf("已启动双目实时三维检测（{policy}）；按键与指标说明在画面顶栏和「操作说明」",
                    policy=policy),
            "info")

    def _realtime_failure_text(self, task) -> str:
        """收集判定实时失败原因用的文本：任务尾巴 + 任务日志末段。

        为什么要读日志而不只看 ``task.tail``：相机打不开时后端先打印多行
        「无法打开摄像头…可能原因…」再 ``return 1``，``tail`` 只留最后 8 行，
        真正那句标题可能已经被挤出去。日志文件是完整输出，末段读一点就够。
        ``_read_tail_lines`` 只读末尾至多 ``_REALTIME_LOG_TAIL_BYTES`` 字节 ——
        **不依赖整份文件大小**，长时间实时会话的几十 MB 日志不会拖慢主线程；
        读不到时退回 ``task.tail``。
        """
        parts = list(getattr(task, "tail", None) or [])
        log_path = getattr(task, "log_path", None)
        if log_path:
            try:
                parts.extend(_read_tail_lines(log_path)[-200:])
            except OSError:
                pass
        return "\n".join(parts)

    def _on_realtime_done(self, task) -> None:
        """实时三维结束：按退出码**与日志证据**回写状态条。

        三种语义必须分开（审计卡 4）：
        - 用户按 ``q`` 正常结束 → ``ok`` 态，别把成功说成警告；
        - 被「中断」→ 说清中断，不报成失败；
        - 非 0 退出 → 只有日志里有明确相机/标定标记才归因，否则中性地说
          「未正常完成，查看任务日志」—— **绝不**用一个非 0 码硬指相机占用。

        启动时写下的保存策略会一直在状态条上，直到这里被最终结果替换。
        """
        if not _window_alive(self):
            return
        code = getattr(task, "exit_code", None)
        stop_reason = getattr(task, "stop_reason", "") or ""
        text = self._realtime_failure_text(task) if (stop_reason or code) else ""
        category = _actions.realtime_exit_category(code, stop_reason, text)
        if category == "stopped":
            self.status.set_status(
                i18n.t("实时三维已被中断，没有正常结束；需要时重新打开相机再试"),
                "warn")
            return
        if category == "ok":
            self.status.set_status(
                i18n.t("实时三维已结束（相机已释放）"), "ok")
            return
        if category == "camera_open":
            self.status.set_status(
                i18n.tf("实时三维没能打开相机（退出码 {code}）：先关闭占用相机的"
                        "其它程序，再点「相机管理」确认两台都能出画面；详情看任务日志",
                        code=code), "warn")
            return
        if category == "camera_busy":
            self.status.set_status(
                i18n.tf("实时三维异常结束：相机掉线或被其它程序占用（退出码 {code}）："
                        "先关闭占用相机的程序，再点「相机管理」确认两台能出画面；"
                        "详情看任务日志", code=code), "warn")
            return
        if category == "calibration":
            self.status.set_status(
                i18n.tf("实时三维没能启动：标定与当前相机分辨率不匹配（退出码 {code}）："
                        "按标定档重开相机或重新标定；详情看任务日志", code=code),
                "warn")
            return
        self.status.set_status(
            i18n.tf("实时三维未正常完成（退出码 {code}）：查看任务日志了解原因；"
                    "若怀疑相机问题，打开相机管理确认设备能出画面", code=code),
            "warn")

    def _sync_record_enabled(self) -> None:
        """③「开始录制」跟着标定状态走（由 `_refresh_state` 调用）。

        不匹配时按钮灰置并在文字里带原因；具体 why 见底部状态条（同源判据）。
        只改这一个按钮的 state/text，不新增任何控件行、不增高窗口。
        """
        btn = getattr(self, "btn_record", None)
        if btn is None:
            return
        ready, why = self._record_gate()
        # 按钮文字要指向**真正的原因**：新契约下"采集索引未实测"也会禁用录制，
        # 一律写"先解决标定"会把用户引到错误的下一步。
        # 三个短句是 i18n 词条；提取器只认 `t()` 的**字面量**位置，所以在这里
        # 逐条登记成表（与 `_stereo_layout.MODE_LABELS` 同思路），再按原因取值。
        _reasons = {"camera": i18n.t("先确认相机"),
                    "calib": i18n.t("先解决标定"),
                    "status": i18n.t("先看状态条")}
        if "采集索引" in why:
            short = _reasons["camera"]
        elif "标定" in why or "不匹配" in why:
            short = _reasons["calib"]
        else:
            short = _reasons["status"]
        # 文案由**当前语言**现场生成，再 `forget()` 清掉原文记账（同
        # `_refresh_method_hint` / `_sync_fov_hint`）。这里直接写中文原文
        # 是 2026-12-02 操作级审计抓到的残留根因：本方法由 `_refresh_state`
        # 调用，而 `_refresh_state` 不只被 `apply()` 触发（点按钮、改输入框
        # 都会调），那一次写入**不会**再走 `apply()` —— 于是英文模式下按钮
        # 停在中文，判据里表现为"73 次操作后骨架残留 52 条"。
        if ready:
            btn.configure(state="normal", text=i18n.t("开始录制"))
        else:
            btn.configure(state="disabled",
                          text=i18n.tf("开始录制（{short}）", short=short))
        i18n.forget(btn)
        # 「实时 3D」用同一条判据灰置：它也要吃这套标定，没有理由一开一关。
        rt = getattr(self, "btn_realtime", None)
        if rt is not None:
            if ready:
                rt.configure(state="normal", text=i18n.t("实时 3D（默认存会话）"))
            else:
                rt.configure(state="disabled",
                             text=i18n.tf("实时 3D（{short}）", short=short))
            i18n.forget(rt)

    def _both_roles_gentl(self) -> bool:
        """左右两个角色是否**都**是 GenTL 工业相机（只看绑定，不开相机）。

        采集档的兜底规则按相机类型分叉：UVC 需要 1920×1080 安全档（双路
        MSMF 会话会失效），GenTL 必须用相机原生最高档。判断只看注册表，
        读不到就按"不是 GenTL"处理 —— 宁可走旧的 UVC 路径，也不拿工业
        相机去赌一个读不到角色的状态。
        """
        from sphere_tracker import camera_registry as cr
        try:
            roles = cr.load_registry().roles
        except Exception:                                    # noqa: BLE001
            return False
        for value in (self.var_left.get(), self.var_right.get()):
            spec = roles.get(str(value or "").strip())
            if spec is None or getattr(spec, "backend", "") != "gentl":
                return False
        return True

    def _cap_mode_fields(self) -> tuple[int | None, int | None, float | None, str]:
        """解析界面上的自由采集档；返回 ``(w,h,fps,错误)``。

        空 = 不指定（自动/标定档）；只填一半 = 明确报错，**不**替用户补另一半。
        曝光也一起校验（parse_capture_params 本来就接这个参数，以前少传了它，
        非法曝光要到子进程 argparse 才变成一句参数错误）。
        """
        params, err = parse_capture_params(
            self.var_cap_width.get(), self.var_cap_height.get(),
            self.var_cap_fps.get(), self.var_exposure_us.get())
        if err:
            return None, None, None, err
        return params["width"], params["height"], params["fps"], ""

    def _capture_fps_text(self) -> str:
        """本次要下传的 ``--fps`` 文本：**高速预设 > 界面手填 > 装置档案 > 空**。

        空 = 不拼进 argv（后端按自己默认走）。档案 fps 以前只写在
        ``stereo/profiles.py`` 的表单里，预览/标定/采集/录制/实时一条都没读 ——
        用户填了 60，实际按后端默认跑，界面还看不出来（2026-12-16 任务 1）。
        ``_actions`` 的 ``_positive`` 会把空串与非法值挡在 argv 之外，
        所以这里只负责"取值"，不负责"合法性兜底"。
        """
        if self._high_speed_on():
            return ""
        text = str(self.var_cap_fps.get() or "").strip()
        if text:
            return text
        from apps._common import profile_fps
        fps = profile_fps(getattr(self.app.state, "profile", None))
        return f"{fps:g}" if fps else ""

    def _capture_tier_kwargs(self) -> dict[str, str]:
        """②③ 共用的采集档关键字：高速档时为空串（由 --high-speed 预设决定），
        否则透传界面三个输入框（空/非法由 ``_actions`` 负责不拼进 argv）；
        **fps 一格为空时回落装置档案**，见 ``_capture_fps_text``。"""
        if self._high_speed_on():
            return {"width": "", "height": "", "fps": ""}
        return dict(width=self.var_cap_width.get(),
                    height=self.var_cap_height.get(),
                    fps=self._capture_fps_text())

    def _exposure_us_arg(self) -> tuple[str, str]:
        """校验曝光输入：返回 ``(规范化文本, 错误句)``；空 = 不传（不放相机）。

        允许 0（``--exposure-us 0`` 是显式设 0 的语义）；nan / inf / 负数 / 非数字
        一律拦住 —— 它们在 argparse 或后端里才炸，或者更糟：静默不生效。
        """
        text = str(self.var_exposure_us.get() or "").strip()
        if not text:
            return "", ""
        _params, err = parse_capture_params("", "", "", text)
        if err:
            return "", err
        try:
            val = float(text)
        except ValueError:
            return "", i18n.t("曝光必须是数字")
        if not math.isfinite(val) or val < 0:
            return "", i18n.t("曝光必须是有限的非负数（微秒）")
        return text, ""

    def _exposure_gate(self) -> bool:
        """spawn 前的曝光闸门；非法就写状态条并返回 False。"""
        _text, err = self._exposure_us_arg()
        if err:
            self.status.set_status(err, "warn")
            return False
        return True

    def _use_actual_mode(self) -> None:
        """「使用相机实际模式」：**默认只读硬件能力**、秒级回填宽高。

        `cameras.py modes` 默认能力直读（不真开流），所以这里不再干等逐档
        开流实测几十秒。两台不一致、有一台查不到能力表，都**不填**并在状态条
        说清。静默按某一台填，等于下一轮录制必被拒。
        要实测帧率：命令行 `python apps/tools/cameras.py modes --probe`
        （或 `_actions.camera_modes(probe=True)`）。
        """
        if self.app.tasks.running():
            self.status.set_status(
                "有任务正在跑（标定/录制/实时/探测）：先等它结束，"
                "避免两路同时抢相机", "warn")
            return
        left = self.var_left.get().strip()
        right = self.var_right.get().strip()
        if not left or not right:
            self.status.set_status("先把左右相机填上（角色名或实测采集编号）", "warn")
            return
        if left.lower() in ("auto", "自动") or right.lower() in ("auto", "自动"):
            self.status.set_status(
                i18n.t("左右是 auto：先固定成角色名或实测采集编号，"
                       "「实际模式」不能替 auto 猜是哪台"), "warn")
            return
        # 只认「角色名」或「纯数字采集编号」：port:/id:/name: 需要先 pin 成角色，
        # 否则 `cameras.py modes` 会把它当角色名查不到，报错离用户的操作很远。
        try:
            from sphere_tracker import camera_registry as _cr
            _reg = _cr.load_registry()
            _roles = set(_reg.roles)
            _gentl = [r for r in (left, right)
                      if (s := _reg.roles.get(r)) is not None
                      and s.backend == "gentl"]
        except Exception:                                    # noqa: BLE001
            _roles = set()
            _gentl = []
        if _gentl:
            self.status.set_status(
                i18n.t("Harvester/GenTL 相机会自动使用自身最高分辨率/帧率，"
                       "不需要「实际模式」再选档"), "info")
            return
        for _value in (left, right):
            if _value.isdigit() or _value in _roles:
                continue
            self.status.set_status(
                i18n.tf("「{value}」不是角色名也不是采集编号：port:/id:/name: 先用"
                        "「换相机…」pin 成 left/right；实际模式只认角色或实测编号",
                        value=_value), "warn")
            return
        indices = ""
        if left.isdigit() or right.isdigit():
            if not (left.isdigit() and right.isdigit()):
                self.status.set_status(
                    "左/右一个是编号、一个是角色名：先统一（都用角色名或都用实测编号）",
                    "warn")
                return
            indices = f"{left},{right}"
            left = right = ""
        self.app.tasks.start(
            _actions.camera_modes(left=left or "left", right=right or "right",
                                  indices=indices),
            "相机实际模式探测", on_done=self._on_modes_probed,
            owner=self.task_owner)
        self.status.set_status(i18n.t(
            "正在读取相机硬件能力（只读，秒级；要实测帧率请用命令行 "
            "cameras.py modes --probe）…"), "info")

    def _on_modes_probed(self, task) -> None:
        """解析 `cameras.py modes --json` 的**最后一行 JSON**，两台一致才填入。

        两种 payload 都吃：

        * 默认能力直读：``mode="capabilities"``，每路给 ``recommended``
          （硬件真实档，秒级；**没有**实测帧率）；
        * 显式 ``--probe``：每路给 ``best``（逐档真开后的实测宽高/帧率）。

        能力直读已拿到全部支持档时直接回填，不必再逐档开流等几十秒。
        """
        if getattr(self, "_closed", False):
            return
        payload = None
        for line in reversed(list(getattr(task, "tail", []) or [])):
            text = str(line).strip()
            if not text.startswith("{"):
                continue
            try:
                payload = json.loads(text)
                break
            except ValueError:
                continue
        if not isinstance(payload, dict):
            self.status.set_status(
                f"实际模式探测没返回 JSON（退出码 {task.exit_code}）："
                f"{task.tail_text(3)[:110]} —— 开日志看完整输出", "warn")
            return
        roles = list(payload.get("roles") or [])
        errors = list(payload.get("errors") or [])
        if len(roles) != 2:
            self.status.set_status(
                "实际模式探测没有拿到两路：" + ("；".join(errors) or "roles 不足 2 条"),
                "warn")
            return
        capability_mode = str(payload.get("mode") or "") == "capabilities"
        bests = []
        for item in roles:
            best = item.get("best") or {}
            if capability_mode:
                # 能力直读：每路给的是 recommended 而不是 best。
                # 它来自硬件原生档表，直接可用；fps 不在能力表里，留空。
                rec = item.get("recommended") or {}
                best = {
                    "ok": bool(rec) and int(rec.get("width") or 0) > 0
                          and int(rec.get("height") or 0) > 0,
                    "width": rec.get("width"), "height": rec.get("height"),
                    "fps": 0.0, "fps_measured": False,
                    "error": "硬件能力查询不可用（可加 --probe 逐档真开实测）",
                }
            if not best.get("ok"):
                self.status.set_status(
                    f"{item.get('role') or '?'} 没有任何一档能出图："
                    + (str(best.get("error") or "见日志")[:80]), "warn")
                return
            bests.append((item.get("role") or "?", best))
        (role_a, a), (role_b, b) = bests
        size_a = (int(a.get("width") or 0), int(a.get("height") or 0))
        size_b = (int(b.get("width") or 0), int(b.get("height") or 0))
        if size_a != size_b:
            self.status.set_status(
                f"两台实际档不一致：{role_a}={size_a[0]}x{size_a[1]}，"
                f"{role_b}={size_b[0]}x{size_b[1]}；双路必须同档，未填入。"
                "请把两台设成同一个模式后再试", "warn")
            return
        if size_a[0] <= 0 or size_a[1] <= 0:
            self.status.set_status("实际模式探测返回了 0x0，未填入", "warn")
            return
        self.var_cap_width.set(str(size_a[0]))
        self.var_cap_height.set(str(size_a[1]))
        fps_a = float(a.get("fps") or 0.0)
        fps_b = float(b.get("fps") or 0.0)
        measured = bool(a.get("fps_measured")) and bool(b.get("fps_measured"))
        if measured and fps_a > 0 and fps_b > 0:
            fps = min(fps_a, fps_b)
            self.var_cap_fps.set(f"{fps:.3g}")
            fps_note = f"@{fps:.1f}fps"
        else:
            self.var_cap_fps.set("")
            fps_note = "（fps 未测到，留空由后端决定）"
        # 能力直读的 payload 带 `modes` 时顺手数一下可选原生档（纯函数、
        # 不增减任何 L1 控件）：用户才知道"自动挑的这一档"旁边还有哪些档。
        native_note = ""
        if capability_mode:
            native_modes: list[NativeMode] = []
            for item in roles:
                for raw_mode in item.get("modes") or []:
                    if not isinstance(raw_mode, dict):
                        continue
                    try:
                        native_modes.append(NativeMode(**raw_mode))
                    except TypeError:                        # noqa: BLE001
                        continue
            choices = format_mode_choices(CameraCapabilities(
                device_id="", name="", backend="MSMF",
                modes=tuple(native_modes), source="mf"))
            if choices:
                native_note = f"；可选原生档 {len(choices)} 个"
        kind = "能力直读" if capability_mode else "实测"
        self.status.set_status(
            f"已填入 {size_a[0]}x{size_a[1]}{fps_note}：两台{kind}一致"
            + native_note
            + (f"；{len(errors)} 条提示见日志" if errors else ""), "ok")

    def _fallback_method(self) -> str:
        """下拉 label 匹配不上时的兜底键：按**本窗口模式**走，不写死。

        两处兜底以前不一致（提示用 chain、取键用 joint）——那意味着同一份
        界面状态在"显示说明"和"拼命令行"两条路上会读到不同的方法。
        """
        return "joint" if self.mode == "parallel" else "chain_dual"

    def _refresh_method_hint(self) -> None:
        if self.lbl_method is None:
            return
        label = self.var_method.get()
        key = next((k for k, v in METHODS.items() if v[0] == label),
                   self._fallback_method())
        # 先翻整句（词典 key 含 **），再去 Markdown 标记，顺序反了就漏翻。
        self.lbl_method.configure(text=i18n.t(METHODS[key][1]).replace("**", ""))
        i18n.forget(self.lbl_method)

    def _on_square_edited(self, *_args) -> None:
        """StringVar trace：把用户手输的「方格 mm」即时存入当前方法的桶。

        程序化赋值（切方法时恢复该方法的已存值）由 `_square_suppress` 抑制，
        否则程序载入的值会被误记成用户输入。
        """
        if not self._square_suppress:
            self._square_values[self._square_method_key] = (
                self.var_square.get().strip())

    def _sync_device90_square_default(self, key: str) -> None:
        """按方法切换「方格 mm」：中轴 90° 与普通标定各用各的已存值。

        普通方法（joint / chain / chain_dual / axial）共用 "normal" 桶，
        中轴 90° 用 "device90" 桶（首次默认 15）。切出前用户的手输已由
        trace 落进旧桶，这里只把目标桶的最近值载入，不丢任何手填值。
        既有 device90 会话的板规格另由采集窗从 session 读取，不受影响。
        """
        bucket = "device90" if key == "device90" else "normal"
        if bucket == self._square_method_key:
            return
        self._square_method_key = bucket
        target = self._square_values[bucket]
        if self.var_square.get().strip() == target:
            return
        self._square_suppress = True
        try:
            self.var_square.set(target)
        finally:
            self._square_suppress = False

    def _board_square_gate(self) -> bool:
        """spawn 前的「方格边长」闸门：空 / 非数字 / ≤0 一律拦住并说清原因。

        为什么要在界面拦：`board_args` / `_board_args_no_target` 对空值会回退
        25，`check_setup_args` / `verify_stereo` 对空值干脆不下传（后端默认又是
        25），`_open_device90_capture_dialog` 对空值回落 15 —— 三处都**静默**。
        用户清空或填错这一栏时，标定几何会按一个没人确认过的边长算，且屏幕上
        看不出异常。这里在起任务前统一判定，返回 ``False`` 时调用方直接 return。

        合法值原样返回（true），**不改写输入、不覆盖已记录会话规格、不硬编码 15**。
        """
        reason = _actions.classify_board_square(self.var_square.get())
        if reason is None:
            return True
        if reason == "empty":
            self.status.set_status(
                i18n.t("「方格边长」不能留空：请填写棋盘每格的实际边长（mm）后再开始"),
                "warn")
        elif reason == "nonnumeric":
            self.status.set_status(
                i18n.t("「方格边长」必须是数字：请填成棋盘每格的实际毫米数"
                       "（例如 15 或 25）后再开始"),
                "warn")
        else:  # nonpositive
            self.status.set_status(
                i18n.t("「方格边长」必须是大于 0 的有限数（mm）：请填正确的实际边长后再开始"),
                "warn")
        return False

    def _on_method_changed(self) -> None:
        """切换标定方法：刷新说明 + 按需展示该方法的专属输入。

        专属控件**第一次选中时才创建**：默认方法（joint / chain_dual）下它们
        根本不存在，所以 `selftest_gui_budget` 量到的窗口结构与改动前逐字相同，
        不用为了新方法抬高那条已被反复放宽的预算上限。
        """
        self._refresh_method_hint()
        key = self._method_key()
        self._sync_device90_square_default(key)
        self._ensure_method_controls(key)
        self._sync_method_layout(key)
        self._show_method_controls(key)
        # device90 的重拍由专用对话框（每段一个「开始」按钮）管理，旧「重拍某一步」
        # 只认 ①②③④ 链式段，对它没有意义，置灰；「采集」「检查链式输入」仍可用。
        self._sync_chain_buttons(key)

    def _sync_chain_buttons(self, key: str) -> None:
        for attr in ("btn_capture_chain", "btn_reshoot_chain", "btn_check_chain"):
            btn = getattr(self, attr, None)
            if btn is not None:
                if key == "joint":
                    btn.configure(state="disabled")
                elif key == "device90" and attr == "btn_reshoot_chain":
                    btn.configure(state="disabled")
                else:
                    btn.configure(state="normal")

    def _sync_method_layout(self, key: str) -> None:
        device = key == "device90"
        if self.mode == "angled":
            if device:
                self._target_line.pack_forget()
            else:
                self._target_line.pack(side="left", before=self._board_line)
            (self._device90_main.grid if device else self._device90_main.grid_remove)()
            for attr in ("_pair_camera_row", "_advanced_baseline"):
                row = getattr(self, attr, None)
                if row is not None:
                    if device:
                        row.pack_forget()
                    elif attr == "_advanced_baseline":
                        row.pack(side="left", padx=(12, 0))
                    else:
                        row.pack(side="left", padx=(12, 0))
            if device:
                self._device90_baseline.pack(anchor="w", pady=(6, 0))
            else:
                self._device90_baseline.pack_forget()
        _cancel_after(self, "_fit_after_id")
        try:
            self._fit_after_id = self.after_idle(self._fit_after_idle)
        except tk.TclError:
            self._fit_after_id = None

    def _fit_after_idle(self) -> None:
        self._fit_after_id = None
        if not _window_alive(self):
            return
        try:
            fit_to_content(
                self, self._page, self.status, width=self.WIDTH,
                screen_h=self.app.work_area()[1])
        except tk.TclError:
            pass

    def _on_destroy(self, event=None) -> None:
        if event is not None and getattr(event, "widget", None) is not self:
            return
        self._closed = True
        _cancel_after(self, "_fit_after_id")
        for job_attr in ("_sessions_job",):
            job = getattr(self, job_attr, None)
            if job is not None:
                try:
                    job.close()
                except Exception:                          # noqa: BLE001
                    pass
        dlg = getattr(self, "_device90_dlg", None)
        if dlg is not None:
            try:
                if dlg.winfo_exists():
                    dlg.destroy()
            except Exception:                              # noqa: BLE001
                pass
            self._device90_dlg = None

    def _ensure_method_controls(self, key: str) -> None:
        """懒建 axial / device90 的专属输入行，放进现有「高级」折叠区。"""
        if key not in ("axial", "device90"):
            return
        if getattr(self, "_method_rows", None) is None:
            self._method_rows = {}
        if key in self._method_rows:
            return
        inner = (self._device90_main if key == "device90"
                 else getattr(self, "_adv_content", None))
        if inner is None:
            return
        from tkinter import filedialog
        row = ttk.Frame(inner)
        if key == "axial":
            ttk.Label(row, text="采集根目录（其下 z000mm/{left,right}/…）").pack(
                side="left")
            ttk.Entry(row, textvariable=self.var_axial_root, width=24).pack(
                side="left", padx=(6, 0))
            ttk.Button(row, text="浏览…", command=lambda: self._pick_dir(
                self.var_axial_root)).pack(side="left", padx=(4, 0))
            ttk.Checkbutton(
                row, text="机械保证两光轴平行（强制 R=I）",
                variable=self.var_axial_parallel).pack(side="left", padx=(12, 0))
        else:
            dual_box = ttk.Frame(inner)
            row_l = ttk.Frame(dual_box)
            row_l.pack(anchor="w")
            ttk.Label(row_l, text=i18n.t("左相机内参")).pack(side="left")
            ttk.Entry(row_l, textvariable=self.var_d90_left_intr, width=26).pack(
                side="left", padx=(6, 0))
            ttk.Button(row_l, text=i18n.t("浏览…"), command=lambda: self._pick_mono_intrinsics_file(
                self.var_d90_left_intr)).pack(side="left", padx=(4, 0))
            ttk.Button(row_l, text=i18n.t("从装置档案载入"),
                       command=self._load_d90_intrinsics_from_profile).pack(
                side="left", padx=(6, 0))
            row_r = ttk.Frame(dual_box)
            row_r.pack(anchor="w", pady=(4, 0))
            ttk.Label(row_r, text=i18n.t("右相机内参")).pack(side="left")
            ttk.Entry(row_r, textvariable=self.var_d90_right_intr, width=26).pack(
                side="left", padx=(6, 0))
            ttk.Button(row_r, text=i18n.t("浏览…"), command=lambda: self._pick_mono_intrinsics_file(
                self.var_d90_right_intr)).pack(side="left", padx=(4, 0))
            self._method_rows["device90_dual"] = dual_box

            ttk.Label(row, text=i18n.t("合并内参/目录")).pack(side="left")
            ttk.Entry(row, textvariable=self.var_d90_intrinsics, width=22).pack(
                side="left", padx=(6, 0))
            ttk.Button(row, text="浏览…", command=lambda: self._pick_file(
                self.var_d90_intrinsics)).pack(side="left", padx=(4, 0))
            ttk.Button(row, text="选目录…", command=lambda: self._pick_dir(
                self.var_d90_intrinsics)).pack(side="left", padx=(4, 0))
            ttk.Button(row, text="拍双路内参…",
                       command=self._capture_d90_intrinsics).pack(
                side="left", padx=(4, 0))
            row2 = ttk.Frame(inner)
            ttk.Label(row2, text="中轴").pack(side="left")
            ttk.Combobox(row2, textvariable=self.var_d90_axis, width=5,
                         state="readonly", values=("x", "y", "z", "-x", "-y", "-z")).pack(
                             side="left", padx=(6, 12))
            ttk.Label(row2, text="旋转角 °").pack(side="left")
            ttk.Entry(row2, textvariable=self.var_d90_angle, width=6).pack(
                side="left", padx=(6, 0))
            ttk.Label(row2, text=i18n.t("底线偏移 mm")).pack(side="left", padx=(12, 0))
            ttk.Entry(row2, textvariable=self.var_d90_origin_shift, width=7).pack(
                side="left", padx=(6, 0))
            self._method_rows["device90_extra"] = row2
        self._method_rows[key] = row

    def _show_method_controls(self, key: str) -> None:
        """只显示当前方法的专属行；其余 pack_forget（不销毁，值保留）。

        `adv.content` 里的既有控件全是 `pack` 管理的，这里必须用同一套
        geometry manager；混用 `grid` 会被 Tk 直接拒绝（TclError）。
        """
        rows = getattr(self, "_method_rows", {})
        for k in ("axial", "device90_dual", "device90", "device90_extra"):
            w = rows.get(k)
            if w is None:
                continue
            if k == key or (key == "device90" and k in ("device90_dual", "device90_extra")):
                if key == "device90":
                    w.pack(anchor="w", pady=(6, 0), before=self._device90_baseline)
                else:
                    w.pack(anchor="w", pady=(6, 0))
            else:
                w.pack_forget()

    @staticmethod
    def _browse_start(value: str, fallback: Path) -> str:
        """文件选择框的起点：当前路径存在就用它，否则回项目内目录。

        不传 ``initialdir`` 时 Windows 会落在“上次用过的文件夹”，可能是
        `文档` / 桌面；用户看到的就是“浏览默认怎么跑到项目外去了”。
        """
        raw = (value or "").strip()
        p = Path(raw).expanduser() if raw else None
        if p is not None:
            if p.is_file():
                return str(p.parent)
            if p.is_dir():
                return str(p)
        return str(fallback if fallback.is_dir() else PROJECT_ROOT)

    def _pick_dir(self, var: tk.StringVar) -> None:
        from tkinter import filedialog
        got = filedialog.askdirectory(
            parent=self,
            initialdir=self._browse_start(var.get(), CHAIN_ROOT))
        if got:
            var.set(got)

    def _pick_file(self, var: tk.StringVar) -> None:
        from tkinter import filedialog
        # 内参文件是 StereoRig 的 .npz；起点固定为项目的 config/calib，
        # 不跟随 Windows 的“上次目录”（否则可能在文档/桌面）。
        # 干净安装包里可能还没有 config/calib（config 只带 .gitkeep），
        # 这时退到项目根；**绝不能**把无效 initialdir 交给 Tk，否则 Windows
        # 会悄悄回退到“上次文件夹”。
        start = PROJECT_ROOT / "config" / "calib"
        if not start.is_dir():
            start = PROJECT_ROOT
        got = filedialog.askopenfilename(
            parent=self, initialdir=str(start),
            filetypes=[("标定文件", "*.npz *.json"), ("全部", "*.*")])
        if got:
            var.set(got)

    def _pick_mono_intrinsics_file(self, var: tk.StringVar) -> None:
        with track_action("加载单目内参文件（双目窗）",
                          owner=self.task_owner, source="stereo"):
            from tkinter import filedialog
            start = PROJECT_ROOT / "config" / "calib"
            if not start.is_dir():
                start = PROJECT_ROOT / "config"
            if not start.is_dir():
                start = PROJECT_ROOT
            got = filedialog.askopenfilename(
                parent=self,
                initialdir=self._browse_start(var.get(), start),
                filetypes=[(i18n.t("内参文件"), "*.json *.npz"),
                           (i18n.t("全部"), "*.*")])
            if got:
                var.set(got)

    def _load_d90_intrinsics_from_profile(self) -> None:
        prof = getattr(self.app.state, "profile", None)
        left_p = str(getattr(prof, "left_intrinsics_path", None) or "").strip()
        right_p = str(getattr(prof, "right_intrinsics_path", None) or "").strip()
        if not left_p and not right_p:
            self.status.set_status(
                i18n.t("当前装置档案未配置左右相机内参路径"), "warn")
            return
        if left_p:
            self.var_d90_left_intr.set(left_p)
        if right_p:
            self.var_d90_right_intr.set(right_p)
        if left_p and right_p:
            self.status.set_status(
                i18n.t("已从当前装置档案载入左右相机内参路径"), "ok")
        else:
            self.status.set_status(
                i18n.t("已从装置档案载入单侧内参路径，请补全另一侧"), "warn")

    def _method_key(self) -> str:
        label = self.var_method.get()
        return next((k for k, v in METHODS.items() if v[0] == label),
                    self._fallback_method())

    def _reload_state(self) -> None:
        with track_action("重新读取标定/装置档案",
                          owner=self.task_owner, source="stereo"):
            self.app.state.reload()
            self._refresh_state()
            # 档案可能换了（换装置/重新标定），FOV 提示要跟着变。
            self._sync_fov_hint()

    # ------------------------------------------------------------------ #
    # 动作
    # ------------------------------------------------------------------ #
    def _open_cameras(self) -> None:
        """打开相机管理对话框（GUI 内，2026-11-07 改）。

        原来这里起控制台子进程 + OpenCV 窗口，用户连着两次报「打不开」。
        现在改成 Tk 对话框：预览在后台线程、绑角色按设备身份直接落盘，
        不起子进程、不按键、不会等 4×30 秒。

        打开对话框本身也是一次用户行动（没有子进程），登记进账本。
        """
        with track_action("相机管理（双目）",
                          owner=self.task_owner, source="stereo"):
            from apps.cameras_dialog import open_cameras

            open_cameras(self, on_changed=self._refresh_state)
            self.status.set_status(
                "相机管理已打开：选一台点「预览这台」看画面；"
                "或直接「设为左 / 设为右」按身份绑定，关掉对话框即生效", "info")

    def _check_setup(self) -> None:
        """① 检查装置：带**本窗口选的**左右相机，并把结论写回状态条。

        为什么不能像上一版那样空手起进程（2026-10-31 缺陷 #4）
        --------------------------------------------------
        上一版 ``tasks.start([python, check_stereo_setup.py], "双目装置检查")``：
        一个参数都没有，``on_done`` 也没有。后果有两条，用户都看得见：

        1. 检查程序去查的相机不一定是第 ② 步要标定的那两台 —— 结论对了也是
           "另一套装置"的结论；
        2. 进程跑完（甚至退出）界面**一个字都不变**：状态条永远停在
           "正在检查装置…"，用户只能猜。

        现在：左右相机（与 ``calibrate_stereo`` 同一份取值）和棋盘参数一起
        下传，``on_done`` 按退出码回写。
        """
        left, right = self.var_left.get().strip(), self.var_right.get().strip()
        if not left or not right:
            # 正常路径下按钮这时已经是灰的（见 `_refresh_state`）；
            # 这里是"填了又清空"的兜底 —— 与其起一个必然白开的进程，不如说清原因
            self.status.set_status(
                "「检查装置」要知道检查哪两台相机：先在「高级：采集门限与相机」"
                "里填上左/右（角色名或索引）", "warn")
            return
        if not self._board_square_gate():
            return
        if not self._exposure_gate():
            return
        _hs = self._high_speed_on()
        cmd = check_setup_args(
            left=left, right=right,
            board={"cols": self.var_cols.get(), "rows": self.var_rows.get(),
                   "square": self.var_square.get()},
            stereo_mode=self.mode,
            high_speed=_hs,
            exposure_us=self.var_exposure_us.get().strip(),
            **self._capture_tier_kwargs())
        self.app.tasks.start(cmd, "双目装置检查", on_done=self._on_checked,
                             owner=self.task_owner)
        if self.mode == "angled":
            self.status.set_status(
                f"正在检查大角度装置 {left} / {right}：先后把棋盘举到左、右相机前"
                f"（不要求两路同时看到），按 q 可提前结束", "info")
        else:
            self.status.set_status(
                f"正在检查装置 {left} / {right}（只报告，不改配置）：会开两路取景窗，"
                f"举着棋盘慢慢移动，按 q 可提前结束。结论会写回这里", "info")

    def _on_checked(self, task) -> None:
        """把「检查装置」的结果写回状态条 —— 成功/失败都要写，不能只有"正在…"。"""
        if not _window_alive(self):
            return
        code = task.exit_code
        if code == 0:
            if self.mode == "angled":
                self.status.set_status(
                    "大角度装置检查通过：两路分辨率一致且都能单独看清棋盘"
                    "（日志里有推荐的标定方法）", "ok")
            else:
                self.status.set_status(
                    "装置检查通过：两路都能稳定看到棋盘，可以做第 ② 步标定"
                    "（逐项数字在运行日志里）", "ok")
        elif code == 1:
            if self.mode == "angled":
                self.status.set_status(
                    "大角度检查未通过：请确保两路分辨率一致，且检查时棋盘轮流"
                    "出现在左、右两路视野内（详情看运行日志）", "warn")
            else:
                self.status.set_status(
                    "装置检查没通过：运行日志里「标定前置检查结果」会写清是哪一路没看到"
                    "棋盘、重叠区多大", "warn")
        elif code is None:
            self.status.set_status("装置检查被中断了，没有结论（可以再点一次）", "warn")
        else:
            self.status.set_status(
                f"装置检查没能跑起来（退出码 {code}）：多数是相机名/索引打不开，"
                f"输出在运行日志里", "warn")

    def _verify_calibration(self) -> None:
        """① 复检标定：起 verify_stereo 并在状态条写回结论。"""
        from apps._common import current_calibration

        calib_base, exists = current_calibration(need_existing=True)
        if not exists:
            self.status.set_status(
                "还没有当前标定文件，请先完成第 ② 步「开始标定」", "warn")
            return
        if not self._board_square_gate():
            return
        if not self._exposure_gate():
            return
        _hs = self._high_speed_on()
        left = self.var_left.get().strip() or "left"
        right = self.var_right.get().strip() or "right"
        cmd = verify_stereo(
            calib=str(calib_base),
            left=left,
            right=right,
            cols=self.var_cols.get(),
            rows=self.var_rows.get(),
            square=self.var_square.get(),
            high_speed=_hs,
            exposure_us=self.var_exposure_us.get().strip(),
            **self._capture_tier_kwargs(),
        )
        self.app.tasks.start(cmd, "复检双目标定", on_done=self._on_verified,
                             owner=self.task_owner)
        self.status.set_status(
            "正在复检当前标定（会打开取景窗，举棋盘采集样本，按 q 可提前结束）…",
            "info")

    def _on_verified(self, task) -> None:
        if not _window_alive(self):
            return
        code = getattr(task, "exit_code", None)
        if code == 0:
            self.status.set_status(
                "标定复检结束（详情见运行日志）", "ok")
        elif code is None:
            self.status.set_status(
                "标定复检被中断了（未完成采样）", "warn")
        else:
            self.status.set_status(
                f"标定复检未通过或装置可能移动（退出码 {code}）：详情看运行日志，建议重标",
                "warn")

    def _start_calibrate(self, force_save: bool = False) -> None:
        method = self._method_key()
        _hs = self._high_speed_on()
        if not self._board_square_gate():
            return
        if not self._exposure_gate():
            return
        # 标定写进「当前装置档案」的 calibration_path（若有），否则走默认
        # config/stereo_calibration。这样平行装置和 90° 装置各存各的标定，
        # 换装置重新标定不会覆盖另一套的数据。
        prof = getattr(self.app.state.profile, "calibration_path", None)
        # 2026-11-07：档案不再存"期望基线"，这里也不再自动下传 --baseline-mm。
        # 它是**这一次**卷尺量的物理核对锚，不是装置属性；需要时由 CLI 显式传。
        # FOV：**由第②步的勾选决定用不用**（2026-11-04 用户："FOV 有点影响
        # 平行双目标定了"）。勾着且档案里量过就复用档案参数；不勾就明确传
        # `--skip-fov`，两路按原始画面标定。
        # **只在档案真的存了 fov 时才给名字**——否则后端会报"档案里还没有
        # FOV 参数"而拒绝标定，等于把可选项变成了必选项。
        prof_obj = self.app.state.profile
        has_fov = bool(getattr(prof_obj, "fov", None))
        fov_prof = (getattr(prof_obj, "name", "") or "") if has_fov else ""

        # ---- 两种新标定方式：走独立 CLI，不碰 joint/chain ----
        # 它们在各自窗口的下拉里，几何前提不同（轴向=平行正对+已知推进，
        # 中轴90°=大角度+每相机各一次），所以 argv 由 _actions 的两个专用
        # 函数拼，绝不塞进 calibrate_args（那里三条分支已很密）。
        board_now = {"cols": self.var_cols.get(), "rows": self.var_rows.get(),
                     "square": self.var_square.get(),
                     "target": self.var_target.get()}
        if method == "axial":
            root = self.var_axial_root.get().strip()
            if not root or not Path(root).is_dir():
                self.status.set_status(
                    "先在「高级」里选采集根目录（其下按 z000mm/z010mm… 分深度）",
                    "warn")
                return
            cmd = calibrate_axial_args(
                root=root, board=board_now, out=(prof or ""),
                assume_parallel=bool(self.var_axial_parallel.get()),
                expected_baseline_mm=self.var_baseline.get(),
                force_save=force_save)
            self.status.set_status("正在按深度目录做轴向标定…", "info")
            self.app.tasks.start(cmd, "双目标定", on_done=self._on_calibrated,
                                 owner=self.task_owner)
            return
        if method == "device90":
            # 采集任务运行中：主窗与对话框两个入口都拒绝标定 —— 相机正被这一段
            # 占用，且 A/B 记录可能处于半拍状态，此时标定会拿半套数据。
            if getattr(self, "_device90_busy", False):
                self.status.set_status(
                    i18n.t("中轴90°采集任务还在运行，等它结束再标定"), "warn")
                return
            d90 = current_chain_dirs()
            if d90 is None:
                self.status.set_status(
                    "还没有标定会话：先点「采集标定板图…」拍 ①②（A 板 / B 板）",
                    "warn")
                return
            _sess_dir = d90["left"].parent
            _session_json = _sess_dir / "session.json"
            # 先分流 schema：独立逐张采集写的是 schema 2（frames 是 dict 列表，
            # 没有 stages.A.status="done"），旧的 status 判据会误报
            # 「A 段尚未完成（status=空）」。schema 2 用 load_device90_session
            # 全量校验；只有旧会话才保留 status 检查。
            _schema2 = False
            _dev = None
            if _session_json.is_file():
                try:
                    _sess_data = json.loads(_session_json.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    self.status.set_status(
                        i18n.tf("中轴90°会话校验失败：{error}", error=str(exc)), "warn")
                    return
                if not isinstance(_sess_data, dict):
                    self.status.set_status(
                        i18n.tf("中轴90°会话校验失败：{error}",
                                error=i18n.t("会话记录不是 JSON 对象")), "warn")
                    return
                _dev = _sess_data.get("device90")
                _schema2 = isinstance(_dev, dict) and _dev.get("capture_schema") == 2
            if _schema2:
                from calib.device90_session import (
                    Device90SessionError, load_device90_session)
                try:
                    _d90_session = load_device90_session(_session_json)
                except Device90SessionError as exc:
                    self.status.set_status(
                        i18n.tf("中轴90°会话校验失败：{error}", error=str(exc)), "warn")
                    return
                _gone = [f.file for _letter in ("A", "B")
                         for f in _d90_session.stages[_letter].frames
                         if not (_sess_dir / f.file).is_file()]
                if _gone:
                    self.status.set_status(
                        i18n.tf("中轴90°会话照片缺失（如 {path}），先重拍该段",
                                path=_gone[0]), "warn")
                    return
            else:
                # 旧 schema 1 会话：两段 status=done + 照片存在才算采完。
                _recs = read_device90_stages(_sess_dir)
                for _letter in ("A", "B"):
                    _st = _recs.get(_letter) or {}
                    if str(_st.get("status") or "").strip() != "done":
                        self.status.set_status(
                            i18n.tf("{letter} 段尚未完成（status={status}）："
                                    "先在「采集标定板图…」里拍完两段",
                                    letter=_letter,
                                    status=_st.get("status") or i18n.t("空")), "warn")
                        return
                    _frames = [f for f in (_st.get("frames") or []) if isinstance(f, str)]
                    if not _frames:
                        self.status.set_status(
                            i18n.tf("{letter} 段没有有效照片记录，先重拍该段",
                                    letter=_letter), "warn")
                        return
                    _gone = [f for f in _frames if not (_sess_dir / f).is_file()]
                    if _gone:
                        self.status.set_status(
                            i18n.tf("{letter} 段记录的照片缺失（如 {path}），先重拍该段",
                                    letter=_letter, path=_gone[0]), "warn")
                        return
            _axis = self.var_d90_axis.get().strip().lower()
            if _axis not in ("x", "y", "z", "-x", "-y", "-z"):
                self.status.set_status(i18n.t("中轴必须是 x/y/z/-x/-y/-z"), "warn")
                return
            try:
                _angle = float(self.var_d90_angle.get().strip())
            except ValueError:
                self.status.set_status(i18n.t("旋转角必须是数字"), "warn")
                return
            if not math.isfinite(_angle) or _angle == 0.0:
                self.status.set_status(
                    i18n.t("旋转角必须是有限非零数（允许 -90）"), "warn")
                return
            _shift_var = getattr(self, "var_d90_origin_shift", None)
            _shift_text = str(
                _shift_var.get() if _shift_var is not None else "0").strip()
            if not _shift_text:
                _shift_ui = 0.0
            else:
                try:
                    _shift_ui = float(_shift_text)
                except ValueError:
                    self.status.set_status(
                        i18n.t("底线原点偏移必须是有限数字（可正/负/0）"), "warn")
                    return
                if not math.isfinite(_shift_ui):
                    self.status.set_status(
                        i18n.t("底线原点偏移必须是有限数字（可正/负/0）"), "warn")
                    return
            _shift_for_cmd = _shift_ui
            _rail_for_cmd = "perpendicular_back"
            _cmd_board = {
                "cols": self.var_cols.get(), "rows": self.var_rows.get(),
                "square": self.var_square.get(),
                "target": self.var_target.get(),
            }
            _axis_for_cmd, _angle_for_cmd = _axis, _angle
            if _schema2:
                _s_axis = str(_d90_session.rotation_axis)
                _s_angle = float(_d90_session.rotation_angle_deg)
                if _axis != _s_axis or not math.isclose(
                        _angle, _s_angle, rel_tol=0.0, abs_tol=1e-6):
                    self.status.set_status(
                        i18n.tf(
                            "当前会话记录的旋转轴/角度是 {axis} / {angle:g}°，"
                            "与界面填写的 {ui_axis} / {ui_angle:g}° 不一致；"
                            "schema 2 会话以采集时记录为准，请改回一致或新建采集序列",
                            axis=_s_axis, angle=_s_angle,
                            ui_axis=_axis, ui_angle=_angle), "warn")
                    return
                _axis_for_cmd, _angle_for_cmd = _s_axis, _s_angle
                _s_shift = float(getattr(_d90_session, "origin_shift_mm", 0.0) or 0.0)
                if not math.isclose(_shift_ui, _s_shift, rel_tol=0.0, abs_tol=1e-3):
                    self.status.set_status(
                        i18n.tf(
                            "当前会话记录的底线原点偏移 origin_shift_mm={shift:g} mm，"
                            "与界面填写的 {ui_shift:g} mm 不一致；schema 2 会话以采集时记录为准，"
                            "请改回一致或新建采集序列",
                            shift=_s_shift, ui_shift=_shift_ui), "warn")
                    return
                _shift_for_cmd = _s_shift
                _rail_for_cmd = str(getattr(
                    _d90_session, "rail_mode", "perpendicular_back"))
                _sb = _dev.get("board") if isinstance(_dev, dict) else None
                if isinstance(_sb, dict) and all(
                        k in _sb for k in ("cols", "rows", "square_mm")):
                    _cmd_board = {"cols": _sb["cols"], "rows": _sb["rows"],
                                  "square": _sb["square_mm"]}
            _base_raw = self.var_baseline.get().strip()
            if _base_raw:
                try:
                    _base = float(_base_raw)
                except ValueError:
                    self.status.set_status(i18n.t("基线必须是数字（或留空）"), "warn")
                    return
                if not math.isfinite(_base) or _base <= 0.0:
                    self.status.set_status(
                        i18n.t("基线必须是正有限数（或留空）"), "warn")
                    return
            left_i = self.var_d90_left_intr.get().strip()
            right_i = self.var_d90_right_intr.get().strip()
            if bool(left_i) != bool(right_i):
                from tkinter import messagebox
                messagebox.showwarning(
                    i18n.t("双目内参不完整"),
                    i18n.t("请同时填写左相机内参和右相机内参（或同时留空以使用下方的合并内参/目录）。"),
                    parent=self)
                self.status.set_status(
                    i18n.t("请同时填写左右相机内参，或同时留空改用合并内参/目录"),
                    "warn")
                return

            def _resolve_d90(raw: str) -> Path:
                p = Path(raw)
                if p.is_absolute() or p.exists():
                    return p
                cand = PROJECT_ROOT / p
                return cand if cand.exists() else p

            if left_i and right_i:
                lp = _resolve_d90(left_i)
                rp = _resolve_d90(right_i)
                if not lp.is_file():
                    self.status.set_status(
                        i18n.tf("找不到左相机内参文件：{path}", path=left_i), "warn")
                    return
                if not rp.is_file():
                    self.status.set_status(
                        i18n.tf("找不到右相机内参文件：{path}", path=right_i), "warn")
                    return
                _intr_kw = {"left_intrinsics": str(lp),
                            "right_intrinsics": str(rp)}
            else:
                intr = self.var_d90_intrinsics.get().strip()
                intr_ok = False
                intr_use = intr
                if intr:
                    if Path(intr).exists() or Path(intr + ".npz").exists():
                        intr_ok = True
                    elif ((PROJECT_ROOT / intr).exists()
                          or (PROJECT_ROOT / (intr + ".npz")).exists()):
                        intr_ok = True
                        intr_use = str(PROJECT_ROOT / intr)
                if not intr_ok:
                    self.status.set_status(
                        i18n.t("先在「高级」里填左右相机内参，或选合并内参文件/目录"),
                        "warn")
                    return
                _intr_kw = {"intrinsics": intr_use}
            if _schema2:
                _src_kw = {"session_json": str(_session_json)}
            else:
                # 旧 schema 1 会话只能用单张 A/B 目录入口；--session 只认 schema 2
                # （load_device90_session 会直接拒收旧格式）。
                _src_kw = {"left_dir": str(d90["left"]),
                           "right_dir": str(d90["board_b"])}
            cmd = calibrate_device90_args(
                **_src_kw, **_intr_kw, board=_cmd_board, out=(prof or ""),
                rot_axis=_axis_for_cmd, rot_angle=_angle_for_cmd,
                origin_shift_mm=_shift_for_cmd, rail_mode=_rail_for_cmd,
                expected_baseline_mm=self.var_baseline.get(),
                force_save=force_save)
            self.status.set_status("正在按中轴 90° 装置做标定…", "info")
            self.app.tasks.start(cmd, "双目标定", on_done=self._on_calibrated,
                                 owner=self.task_owner)
            return

        # 链式标定只认「当前会话」，绝不回落读根层（2026-11-09）。根层以前
        # 堆了好几次采集的图，标定会全读进去，静默用错数据。
        d = current_chain_dirs() if method in ("chain", "chain_dual") else None
        if method in ("chain", "chain_dual") and d is None:
            self.status.set_status(
                "还没有标定会话：先点「采集标定板图…」拍图，每次采集单独存一个文件夹",
                "warn")
            return
        cmd = calibrate_args(
            method,
            {"cols": self.var_cols.get(), "rows": self.var_rows.get(),
             "square": self.var_square.get(), "target": self.var_target.get()},
            self.var_left.get(), self.var_right.get(), self.mode,
            stationary=self.var_stationary.get(),
            sharpness=self.var_sharpness.get(),
            relaxed=bool(self.var_relaxed.get()),
            out=(prof or ""), fov_from_profile=fov_prof,
            use_fov=bool(self.var_use_fov.get()),
            baseline=self.var_baseline.get(), dirs=d,
            force_save=force_save,
            # 勾了高速档时**不传**界面采集档：预设（720×300 / 526fps /
            # 100µs）才决定 image_size，否则界面上残留的 1920×1080 会把
            # 预设顶掉（`pair_source.from_args` 里显式宽高优先），标定
            # 出来的档与"高速档"名不符实。
            width=("" if _hs else self.var_cap_width.get()),
            height=("" if _hs else self.var_cap_height.get()),
            fps=self._capture_fps_text(),
            pair_camera=self.var_pair_camera.get(),
            rational_model=bool(self.var_rational.get()),
            fix_principal_point=bool(self.var_fix_pp.get()),
            # 2026-12-02（包 3）：高速档 / 曝光必须贯穿第②步 —— 以前勾了
            # 高速档，标定仍按旧档跑，之后录制按高速档开相机必然对不上。
            # `calibrate_args` 只在 live joint 分支拼这两个参数；chain /
            # chain_dual 是离线读图，传了也不拼（判据钉在
            # `selftest_gui_highspeed.py` 第 5 节）。
            high_speed=_hs,
            exposure_us=self.var_exposure_us.get().strip())
        if method in ("chain", "chain_dual"):
            # 先查图在不在，缺哪段直接说，别让后端跑一半才报"缺图"。
            if method == "chain_dual":
                # 双板四步（2026-11-09 方案 A）：③ 参考对是必需输入 —— 链两端
                # 位姿必须来自同一支架摆放，缺了会静默给错外参，所以这里拦住。
                need = ("left", "board_b", "ref_pair_left", "ref_pair_right", "pair")
                friendly = {"left": "① A 板", "board_b": "② B 板",
                            "ref_pair_left": "③ 参考对·左",
                            "ref_pair_right": "③ 参考对·右", "pair": "④ 两板同框"}
            else:
                need = ("left", "right", "ref_left", "ref_right")
                friendly = {"left": "① 左内参", "right": "② 右内参",
                            "ref_left": "③ 参考·左", "ref_right": "③ 参考·右"}
            missing = [friendly[k] for k in need if not d[k].is_dir()
                       or not any(d[k].iterdir())]
            if missing:
                self.status.set_status(
                    "还差 " + "、".join(missing)
                    + " 没拍。点「采集标定板图…」按顺序补齐，再「检查链式输入」",
                    "warn")
                return
            self.status.set_status(
                f"正在标定会话 {d['left'].parent.name} 的图…", "info")
            # 拍图规格 vs 当前填写：不一致只提示、不拦（真正拦截在 CLI 侧）。
            # 放在 spawn 前的最后一条状态，免得被"正在标定…"盖掉。
            try:
                _sess = json.loads(
                    (d["left"].parent / "session.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                _sess = {}
            _rec = _sess.get("board_spec")
            if isinstance(_rec, dict):
                try:
                    _fill = (int(str(self.var_cols.get()).strip()),
                             int(str(self.var_rows.get()).strip()),
                             float(str(self.var_square.get()).strip()))
                    _same = (_fill == (int(_rec["cols"]), int(_rec["rows"]),
                                       float(_rec["square_mm"])))
                except (KeyError, TypeError, ValueError):
                    _same = True       # 填了非法值让 CLI 去报，不在这里误报
                if not _same:
                    self.status.set_status(
                        f"本次拍图规格 {_rec['cols']}x{_rec['rows']} / "
                        f"{_rec['square_mm']:g} mm，当前填写 "
                        f"{self.var_cols.get()}x{self.var_rows.get()} / "
                        f"{self.var_square.get()} mm；标定会按会话规格核对，不一致会报错",
                        "warn")
        else:
            self.status.set_status("正在标定：会打开两个取景窗，板停稳自动存图",
                                   "info")
        self.app.tasks.start(cmd, "双目标定", on_done=self._on_calibrated,
                             owner=self.task_owner)

    def _force_calibrate(self) -> None:
        """强制把「质量差」的标定写进正式路径（仅链路测试）。

        后端是子进程（_task_runner 的 Popen），GUI 只负责在 argv 带
        --force-save；旁路/正式路径的切换、forced_unusable 标记都在
        calibrate_stereo.finalize_and_save 里，这里不 import StereoRig、
        也不自己调 finalize_and_save。
        """
        from tkinter import messagebox
        # 标题/正文先落成变量再传：i18n 提取器只收 askyesno("…") 里
        # **字面量**位置的文案，变量不会被当成"新文案"要求登记（同 _start_record）。
        # 路径与判定数字是运行时值，但**标签/说明都留在字面量里**（不在变量里拼整句），
        # 这样提取器仍能从源码拿到可登记的文案片段（见 tests 的 i18n 字面量判据）。
        formal_path = str(self.app.state._stereo_calib_path())
        # 下面会把它们填进 i18n.tf 模板；tf 只翻模板、不翻占位符的实参，
        # 所以默认值本身也得先过 t()（英文模式弹窗里曾出现「未知° / 未知 mm」）。
        rot_txt = trans_txt = i18n.t("未知")
        try:
            _js = _fov_store.calibration_json_path(formal_path)
            _data = json.loads(Path(_js).read_text(encoding="utf-8"))
            _cons = (_data.get("quality") or {}).get("consistency") or {}
            if _cons.get("rot_max_deg") is not None:
                rot_txt = f"{float(_cons['rot_max_deg']):.3f}"
            if _cons.get("trans_max_mm") is not None:
                trans_txt = f"{float(_cons['trans_max_mm']):.3f}"
        except Exception:                                # noqa: BLE001
            pass
        # 标题与正文逐段走 i18n：messagebox 的运行时补丁只做**整句精确/模板**
        # 匹配，而这些段落是 `head + "\n\n" + …` 拼出来的长句，整句永远命不中，
        # 英文模式下弹窗正文全是中文（2026-12-02 操作级审计抓到 2 条）。
        title = i18n.t("强制采用标定结果？")
        head = (i18n.tf(
            "当前正式标定路径：{path}；本次判定 rot_max_deg={rot}° / "
            "trans_max_mm={trans} mm；会先把旧标定备份到同目录"
            "（_before_force_时间戳，.npz/.json 两份）再写入。",
            path=formal_path, rot=rot_txt, trans=trans_txt))
        body = (head + "\n\n"
                + i18n.t("这一路会把标定结果写入上述正式标定路径；"
                         "不加 --force-save 时，质量差的产物只会另存为旁路文件，"
                         "激活装置档案绝不改动。")
                + "\n\n"
                + i18n.t("质量未达自动门限，可能使三维位置和轨迹偏离真实值。"
                         "采用后标定可用于正式录制与三维分析，原始质量告警会保留。")
                + "\n\n"
                + i18n.t("是否确认由你决定采用这份标定结果？"))
        if not messagebox.askyesno(title, body, parent=self):
            cancel = i18n.t("已取消：按默认旁路处理（不加 --force-save，"
                            "质量差时另存旁路、不覆盖正式标定）；"
                            "要普通标定请点「开始标定」")
            self.status.set_status(cancel, "warn")
            return
        self._start_calibrate(force_save=True)

    def _chain_common(self) -> dict:
        """四步采集与「只重拍某一步」共用的参数（唯一产地）。

        抽出来是为了让全量采集与单步重拍**不会各拼一份 argv**：板参数、左右
        相机、采集档、分化线、档案名都只在这里算一次。
        """
        board_base = {"cols": self.var_cols.get(), "rows": self.var_rows.get(),
                      "square": self.var_square.get()}
        left, right = self.var_left.get(), self.var_right.get()

        # 采集档：拍标定图必须与之后录制**同一档**。`capture_board.py` 默认
        # 2560x1440，而本机实测双路同时开 2560 会让一路 MSMF 会话失效
        # （2026-11-05；1920x1080 则两台 15/15 帧稳定）。
        #
        # 优先级（2026-11-10 定稿）：**装置档案的 width/height** → 档案没填
        # 就用 1080 安全档（apps/_common.capture_size_from_profile）。
        # 不再从标定 json 的 capture_size 取：档案配了 calibration_path 但还没
        # 标定时那份 json 不存在，旧写法读不到 → cap_kw 不带宽高 →
        # capture_board 悄悄用 2560 默认档，正好踩上面的硬件坑。
        # 安全档对象取自 video_profiles（1920/1080 数字的唯一来源）。
        # 「装置档案优先」原本就是这里的意图，这次是补齐它、并把最后的兜底
        # 从「不传（等于悄悄用 2560）」改成显式的 1080 安全档。
        from apps._common import capture_size_from_profile

        _hs = self._high_speed_on()
        cap_kw: dict[str, int | float | bool | str] = {}
        if _hs:
            _cap_note = i18n.t(HS_CAPTURE_NOTE)
        else:
            _prof = getattr(self.app.state, "profile", None)
            _fps = getattr(_prof, "fps", None)
            if isinstance(_fps, int) and _fps > 0:
                cap_kw["fps"] = _fps
            _fw, _fh, _ff, _cap_err = self._cap_mode_fields()
            _prof_w = getattr(_prof, "width", None)
            _prof_h = getattr(_prof, "height", None)
            _prof_empty = not (isinstance(_prof_w, int) and _prof_w > 0
                               and isinstance(_prof_h, int) and _prof_h > 0)
            if self._both_roles_gentl() and _prof_empty and not _cap_err and _fw is None:
                # **GenTL 工业相机不吃 1920×1080 安全档**（2026-12-02）：那档是为
                # UVC 双路 MSMF 会话失效设的，而 GenTL 按 serial 身份寻址、由
                # `capture_board.py` 的 `_open_source` 走 `gentl_modes.resolve_request`
                # 自己决定（显式 → 标定档 → 相机最高档）。这里若填 1920×1080，
                # 命令行就成了"显式给的宽高"，把相机的原生最高档顶掉 ——
                # 拍图档与标定档不一致，深度按比例错且看不出来。所以宽高**都不填**。
                cap_kw.pop("width", None)
                cap_kw.pop("height", None)
                if _ff is not None:
                    cap_kw["fps"] = _ff
                _cap_note = i18n.t("GenTL 相机原生最高档") + (
                    f" @ {_ff:g}fps" if _ff is not None else "")
            else:
                _w, _h, _cap_note = capture_size_from_profile(_prof)
                cap_kw["width"], cap_kw["height"] = _w, _h
                # 界面手填优先（②/③ 共用同一组输入框）。只填一半或填错 -> 明确说，
                # 本次仍按档案/安全档拍，不静默用半套值。
                if _cap_err:
                    _cap_note = f"{_cap_note}；**界面采集档没采用：{_cap_err}**"
                elif _fw is not None:
                    cap_kw["width"], cap_kw["height"] = _fw, _fh
                    _cap_note = f"界面手填 {_fw}x{_fh}"
                    if _ff is not None:
                        cap_kw["fps"] = _ff
                        _cap_note += f" @ {_ff:g}fps"
        # 显式提示：来源（含"没填 → 安全档"及其硬件原因）必须让用户看见，
        # 不许静默落档；文案由 helper 生成，不谎称来自标定记录。
        self.status.set_status(f"采集档：{_cap_note}", "info")

        # 档案名只用于写进 session.json，供事后追认是哪套装置拍的。
        _prof_name = getattr(getattr(self.app.state, "profile", None),
                             "name", "") or ""
        # 分化线：② 里填的「目标对数」在采集这一步的含义是——**拍够这么多张后，
        # 覆盖标准从 5/5 放宽到 4/5**。它不是"拍摄总对数"（2026-11-05 用户澄清）。
        # 空/非数字按 40（与输入框默认一致）；≤0 视为"不放宽"。
        try:
            relax_after = int(str(self.var_target.get()).strip() or "40")
        except ValueError:
            relax_after = 40
        if relax_after < 0:
            relax_after = 0
        cap_kw["stationary"] = self.var_stationary.get()
        cap_kw["sharpness"] = self.var_sharpness.get()
        cap_kw["relaxed"] = bool(self.var_relaxed.get())
        cap_kw["high_speed"] = _hs
        cap_kw["exposure_us"] = self.var_exposure_us.get().strip()
        return {"board_base": board_base, "left": left, "right": right,
                "cap_kw": cap_kw, "relax_after": relax_after,
                "prof_name": _prof_name}

    def _chain_steps(self, d, *, left, right, board_base, cap_kw, relax_after):
        """四步 / 三步 / 两步的 **(标签, 目录键元组, argv)** 唯一产地。

        全量采集按它串行跑完所有步；「只重拍某一步」只取其中一条 argv、并用
        同一条里的目录键元组把该步旧图移进回收站。目录键是这段流程对
        ``chain_dirs()`` 的唯一映射，③ 的参考对必须**成对**成两个目录。
        """
        if self._method_key() == "device90":
            # 中轴 90° 已改为独立逐张采集窗（`_open_device90_capture_dialog`）：
            # 不再拼 capture_chain_frames(stationary_stage=True) 那套旧命令。
            # 这里只返回空步表；「重拍某一步」在 device90 下已置灰，走不到。
            steps = []
        elif self._method_key() == "chain_dual":
            _pc = str(getattr(self, "var_pair_camera", None)
                      and self.var_pair_camera.get() or "left").strip()
            _pair_cam = right if _pc == "right" else left
            _pair_who = "右相机" if _pc == "right" else "左相机"
            steps = [
                ("① 拍 A 板：只用左相机，板随便挪", ("left",),
                 capture_chain_frames(stage="left", left=left, right=right,
                                      target="999", min_cover=5,
                                      relax_after=relax_after, per_region=3,
                                      dirs=d, **board_base, **cap_kw)),
                ("② 拍 B 板：只用右相机，板随便挪", ("board_b",),
                 capture_chain_frames(stage="dual_b", left=left, right=right,
                                      target="999", min_cover=5,
                                      relax_after=relax_after, per_region=3,
                                      dirs=d, **board_base, **cap_kw)),
                ("③ 组合装置摆好别动，两路同时各拍 3 张",
                 ("ref_pair_left", "ref_pair_right"),
                 capture_chain_frames(stage="ref_pair", left=left, right=right,
                                      target="3", dirs=d, **board_base, **cap_kw)),
                (f"④ 让一台相机（{_pair_who}）同时看到两块板，按空格拍 5 张（至少 2 张）",
                 ("pair",),
                 capture_pair_frame(camera=_pair_cam, dirs=d, **board_base,
                                    width=cap_kw.get("width") or 0,
                                    height=cap_kw.get("height") or 0,
                                    fps=cap_kw.get("fps") or 0,
                                    high_speed=bool(cap_kw.get("high_speed", False)),
                                    exposure_us=str(cap_kw.get("exposure_us") or ""))),
            ]
        else:
            steps = [
                ("内参段·左（板可移动，多姿态）", ("left",),
                 capture_chain_frames(stage="left", left=left, right=right,
                                      target="999", min_cover=5,
                                      relax_after=relax_after, per_region=3,
                                      dirs=d, **board_base, **cap_kw)),
                ("内参段·右（板可移动，多姿态）", ("right",),
                 capture_chain_frames(stage="right", left=left, right=right,
                                      target="999", min_cover=5,
                                      relax_after=relax_after, per_region=3,
                                      dirs=d, **board_base, **cap_kw)),
                ("参考段（板**固定不动**，左右成对拍）",
                 ("ref_left", "ref_right"),
                 capture_chain_frames(stage="ref", left=left, right=right,
                                      target="3", dirs=d, **board_base, **cap_kw)),
            ]
        return steps

    def _open_device90_capture_dialog(self) -> None:
        """打开独立原始逐张采集窗；不调用 capture_board/capture_chain。"""
        if not self._board_square_gate():
            return
        for raw_val in (self.var_cols.get(), self.var_rows.get()):
            txt = str(raw_val or "").strip()
            try:
                val = int(txt)
            except ValueError:
                self.status.set_status(
                    i18n.t("「棋盘内角点」列数和行数必须是整数（至少为 2）"),
                    "warn")
                return
            if val < 2:
                self.status.set_status(
                    i18n.t("「棋盘内角点」列数和行数必须 ≥ 2"),
                    "warn")
                return
        # schema 2 会话只认 rotation_axis ∈ {x, y} 与有限非零角度；界面控件
        # 同时服务旧单张模式，可能选出 z/-x —— 不拦的话保存草稿后 schema 2
        # 校验会失败，用户只看到一句看不懂的"会话校验失败"。这里提前说清。
        _axis_var = getattr(self, "var_d90_axis", None)
        _angle_var = getattr(self, "var_d90_angle", None)
        _axis = str(_axis_var.get() if _axis_var is not None else "y").strip().lower() or "y"
        if _axis not in ("x", "y"):
            self.status.set_status(
                i18n.tf(
                    "中轴 90° 逐张采集只支持中轴 x 或 y（负向请用旋转角 -90）；"
                    "当前填的是「{axis}」", axis=_axis),
                "warn")
            return
        try:
            _angle = float(str(_angle_var.get() if _angle_var is not None else "90").strip() or "90")
        except ValueError:
            self.status.set_status(i18n.t("旋转角必须是数字"), "warn")
            return
        if not math.isfinite(_angle) or _angle == 0.0:
            self.status.set_status(
                i18n.t("旋转角必须是有限非零数（允许 -90）"), "warn")
            return
        _shift_var = getattr(self, "var_d90_origin_shift", None)
        _shift_text = str(_shift_var.get() if _shift_var is not None else "0").strip()
        if not _shift_text:
            _shift = 0.0
        else:
            try:
                _shift = float(_shift_text)
            except ValueError:
                self.status.set_status(
                    i18n.t("底线原点偏移必须是有限数字（可正/负/0）"), "warn")
                return
            if not math.isfinite(_shift):
                self.status.set_status(
                    i18n.t("底线原点偏移必须是有限数字（可正/负/0）"), "warn")
                return
        with track_action("打开原始逐张采集窗（Device90）",
                          owner=self.task_owner, source="stereo"):
            existing = getattr(self, "_device90_dlg", None)
            if existing is not None:
                try:
                    if existing.winfo_exists():
                        existing.deiconify()
                        existing.lift()
                        return
                except Exception:
                    pass
            c = self._chain_common()
            d = current_chain_dirs()
            _dev: dict = {}
            if d is not None:
                # 当前会话未必是 device90：chain / chain_dual 留下的会话里没有
                # device90.capture_schema，绝不能往里面混写逐张序列。
                _dev, _raw = {}, {}
                try:
                    _raw = json.loads((d["left"].parent / "session.json")
                                      .read_text(encoding="utf-8"))
                    if (isinstance(_raw, dict)
                            and isinstance(_raw.get("device90"), dict)):
                        _dev = _raw["device90"]
                except (OSError, ValueError):
                    _raw = {}
                _dev_dict = isinstance(_dev, dict)
                _raw_dict = isinstance(_raw, dict)
                _is_d90 = ((_dev_dict and _dev.get("capture_schema") == 2)
                           or (_raw_dict
                               and str(_raw.get("method") or "") == "device90"))
                if not _is_d90:
                    d = None
            if d is None:
                d = new_chain_session(profile=c["prof_name"], mode=self.mode,
                                      board=c["board_base"], capture=c["cap_kw"])
            session_dir = d["left"].parent
            session_dir.mkdir(parents=True, exist_ok=True)
            from apps._gui_device90_capture import Device90CaptureDialog
            from calib.board import BoardSpec
            board = c["board_base"]
            # 既有 device90 会话：板规格以会话为准，绝不用当前共享值（可能是
            # 用户刚切成 25 的普通默认）改写已经拍过的序列。
            _sess_board = _dev.get("board") if isinstance(_dev, dict) else None
            if isinstance(_sess_board, dict) and all(
                    k in _sess_board for k in ("cols", "rows", "square_mm")):
                board = {"cols": _sess_board["cols"],
                         "rows": _sess_board["rows"],
                         "square": _sess_board["square_mm"]}
            try:
                spec = BoardSpec(cols=int(board.get("cols") or 8),
                                 rows=int(board.get("rows") or 5),
                                 square_mm=float(board.get("square") or 15.0))
            except ValueError as exc:
                self.status.set_status(
                    i18n.tf("棋盘规格无效：{error}", error=str(exc)),
                    "warn")
                return
            # 把界面上选中的左右相机真正传进对话框：以前它只看 active_stage
            # 拼死字符串 "left"/"right"，用户在下拉里选的 #编号 / auto 全被忽略。
            # 中轴/旋转角也一起传进去并写进 schema 2 会话（以前控制器写死 y/90，
            # 主窗标定侧却把两栏当参数拼进 --rot-axis，schema 2 后端又不读 CLI
            # 的这两个值 —— 用户改了界面等于白改）。
            def _sync_d90_shift(val, _var=_shift_var):
                if _var is None:
                    return
                try:
                    _var.set(f"{float(val):g}")
                except (TypeError, ValueError):
                    pass

            dlg = Device90CaptureDialog(self, session_dir, left=c["left"],
                                        right=c["right"], board=spec,
                                        rotation_axis=_axis,
                                        rotation_angle_deg=_angle,
                                        origin_shift_mm=_shift,
                                        on_origin_shift_changed=_sync_d90_shift)
            dlg.protocol("WM_DELETE_WINDOW", dlg.destroy)
            self._device90_dlg = dlg
            # 恢复已有草稿时草稿里的 origin_shift_mm 可能覆盖了传入值：同步回主窗。
            _dlg_ctrl = getattr(dlg, "controller", None)
            _sync_d90_shift(getattr(_dlg_ctrl, "origin_shift_mm", _shift))

            def _clear_dlg_ref(event=None, _dlg=dlg):
                if event is not None and getattr(event, "widget", None) is not _dlg:
                    return
                if getattr(self, "_device90_dlg", None) is _dlg:
                    self._device90_dlg = None

            try:
                dlg.bind("<Destroy>", _clear_dlg_ref, add="+")
            except tk.TclError:
                pass

    def _capture_chain_frames(self) -> None:
        """采集链式标定的图（按当前方法分流程串行跑）。"""
        if not self._board_square_gate():
            return
        if not self._exposure_gate():
            return
        if self._method_key() == "device90":
            self._open_device90_capture_dialog()
            return
        c = self._chain_common()
        d = new_chain_session(profile=c["prof_name"], mode=self.mode,
                              board=c["board_base"], capture=c["cap_kw"])
        for p in d.values():
            p.mkdir(parents=True, exist_ok=True)
        print(f"[标定会话] {d['left'].parent.name} → {d['left'].parent}",
              flush=True)
        steps = [(lbl, cmd) for lbl, _keys, cmd in self._chain_steps(
            d, left=c["left"], right=c["right"], board_base=c["board_base"],
            cap_kw=c["cap_kw"], relax_after=c["relax_after"])]
        self._chain_step = 0

        def run_next(_task=None):
            if getattr(self, "_closed", False):
                return
            if _task is not None and getattr(_task, "exit_code", None) != 0:
                rc = getattr(_task, "exit_code", None)
                if rc == 3:
                    why = "未收满目标张数就提前退出"
                elif rc is None:
                    why = "采集被手动中止"
                else:
                    why = f"相机/输入异常（退出码 {rc}）"
                self.status.set_status(
                    f"链式采集在第 {self._chain_step}/{len(steps)} 步暂停：{why}。"
                    f"后续步骤未继续，可用「重拍某一步…」补拍第 {self._chain_step} 步",
                    "warn")
                return
            if self._chain_step >= len(steps):
                mk = self._method_key()
                if mk == "device90":
                    self.status.set_status(
                        "两步正对图都拍完了。点「检查链式输入」，再点「开始标定」",
                        "info")
                elif mk == "chain_dual":
                    self.status.set_status(
                        "四步都拍完了。点「检查链式输入」，再点「开始标定」", "info")
                else:
                    self.status.set_status(
                        "三步都拍完了。点「检查链式输入」，再点「开始标定」", "info")
                return
            label, cmd = steps[self._chain_step]
            self._chain_step += 1
            self.status.set_status(f"[{self._chain_step}/{len(steps)}] {label}。"
                                   "取景窗里板停稳会自动存图；拍完关窗回到这里", "info")
            self.app.tasks.start(cmd, label, on_done=run_next,
                                 owner=self.task_owner)

        run_next()

    def _reshoot_chain_stage(self) -> None:
        """只重拍链式标定的某一步、切换当前会话、打开文件夹或恢复上次移走的旧图。"""
        d = current_chain_dirs()
        sessions = _actions.list_chain_sessions()
        if d is None and sessions:
            d = _actions.set_current_chain_session(sessions[0]["name"])
        if d is None:
            self.status.set_status(
                "还没有标定会话：先点「采集标定板图…」拍图，每次采集单独存一个文件夹",
                "warn")
            return
        if not self._board_square_gate():
            return
        if not self._exposure_gate():
            return
        c = self._chain_common()

        state: dict = {
            "d": d,
            "steps": self._chain_steps(
                d, left=c["left"], right=c["right"],
                board_base=c["board_base"], cap_kw=c["cap_kw"],
                relax_after=c["relax_after"]),
            "batches": [],
        }

        def preview(idx: int) -> str:
            cur_d = state["d"]
            cur_steps = state["steps"]
            if not cur_steps:
                return ""
            idx = max(0, min(idx, len(cur_steps) - 1))
            names: list[str] = []
            n = 0
            for k in cur_steps[idx][1]:
                p = cur_d[k]
                n += sum(1 for x in p.iterdir() if x.is_file()) if p.is_dir() else 0
                names.append(f"{cur_d['left'].parent.name}/{k}/")
            return (f"将把 {'、'.join(names)} 共 {n} 个文件移到 outputs/_trash/ "
                    "下的回收批次（数据管理「回收站…」不管理这类批次），"
                    f"然后只重拍第 {idx + 1} 步")

        dlg = tk.Toplevel(self)
        dlg.title("重拍某一步")
        dlg.configure(bg=BG)
        dlg.resizable(True, True)
        body = ttk.Frame(dlg, padding=14)
        body.pack(fill="both", expand=True)
        ttk.Label(body, wraplength=500, foreground=MUTED,
                  text="选一步重拍：该步旧图不删除，会移到 outputs/_trash/ 下的批次。"
                       "下方可直接切换历史会话、在资源管理器中删掉个别糊图，"
                       "或恢复之前被移走的旧图批次。").pack(anchor="w", pady=(0, 8))

        # 1) 会话切换 + 打开文件夹
        sess_row = ttk.Frame(body)
        sess_row.pack(fill="x", pady=(0, 8))
        ttk.Label(sess_row, text="当前会话").pack(side="left")
        sess_labels = [f"{s['name']}（{s['total']} 张）" for s in sessions]
        cur_name = state["d"]["left"].parent.name
        cur_label = next((lb for s, lb in zip(sessions, sess_labels) if s["name"] == cur_name),
                         cur_name)
        var_sess = tk.StringVar(value=cur_label)
        cb_sess = ttk.Combobox(sess_row, textvariable=var_sess,
                               values=sess_labels, state="readonly", width=30)
        cb_sess.pack(side="left", padx=(6, 6))

        msg_lbl = ttk.Label(body, wraplength=500, foreground=MUTED, text="")
        var = tk.IntVar(value=0)
        steps_frame = ttk.Frame(body)
        steps_frame.pack(fill="x")
        preview_lbl = ttk.Label(body, wraplength=500, foreground=WARN)
        preview_lbl.pack(anchor="w", fill="x", pady=(8, 4))

        trash_row = ttk.Frame(body)
        trash_row.pack(fill="x", pady=(4, 4))
        ttk.Label(trash_row, text="恢复旧图").pack(side="left")
        var_trash = tk.StringVar(value="")
        cb_trash = ttk.Combobox(trash_row, textvariable=var_trash,
                                state="readonly", width=34)
        cb_trash.pack(side="left", padx=(6, 6))

        def sync_preview() -> None:
            preview_lbl.configure(text=preview(var.get()))

        def refresh_batches() -> None:
            cur_s = state["d"]["left"].parent.name
            batches = _actions.list_chain_trash_batches(cur_s)
            state["batches"] = batches
            labels = [
                f"{b['name']}（{'/'.join(b['stages'])} · {b['files']}文件）"
                for b in batches
            ]
            cb_trash.configure(values=labels)
            var_trash.set(labels[0] if labels else "")

        def rebuild_step_radios() -> None:
            for w in steps_frame.winfo_children():
                w.destroy()
            cur_d = state["d"]
            for i, (lbl, keys, _cmd) in enumerate(state["steps"]):
                cnt = sum(
                    sum(1 for x in cur_d[k].iterdir() if x.is_file())
                    if cur_d[k].is_dir() else 0
                    for k in keys
                )
                ttk.Radiobutton(
                    steps_frame,
                    text=f"第 {i + 1} 步 · {lbl}（现存 {cnt} 张）",
                    value=i, variable=var, command=sync_preview,
                ).pack(anchor="w")
            if var.get() >= len(state["steps"]):
                var.set(0)
            sync_preview()

        def on_switch_session() -> None:
            with track_action("切换链式标定会话",
                              owner=self.task_owner, source="stereo"):
                picked = var_sess.get().split("（", 1)[0].strip()
                if not picked:
                    return
                try:
                    nd = _actions.set_current_chain_session(picked)
                except (OSError, ValueError) as exc:
                    msg_lbl.configure(text=f"切换会话失败：{exc}", foreground=WARN)
                    return
                state["d"] = nd
                state["steps"] = self._chain_steps(
                    nd, left=c["left"], right=c["right"],
                    board_base=c["board_base"], cap_kw=c["cap_kw"],
                    relax_after=c["relax_after"])
                rebuild_step_radios()
                refresh_batches()
                msg_lbl.configure(text=f"已切换到会话 {picked}", foreground=MUTED)

        def on_open_folder() -> None:
            with track_action("打开链式会话文件夹",
                              owner=self.task_owner, source="stereo"):
                target_dir = state["d"]["left"].parent
                try:
                    open_in_explorer(target_dir)
                    msg_lbl.configure(text=f"已打开文件夹：{target_dir}",
                                      foreground=MUTED)
                except OpenInExplorerError as exc:
                    msg_lbl.configure(text=f"打开文件夹失败：{exc}", foreground=WARN)

        def on_restore_trash() -> None:
            with track_action("恢复链式标定回收批次",
                              owner=self.task_owner, source="stereo"):
                sel = cb_trash.current()
                batches = state["batches"]
                if sel < 0 or sel >= len(batches):
                    msg_lbl.configure(text="当前会话没有可恢复的回收批次",
                                      foreground=WARN)
                    return
                bpath = batches[sel]["batch"]
                try:
                    res = _actions.restore_chain_stage(bpath)
                except (OSError, ValueError) as exc:
                    msg_lbl.configure(text=f"恢复失败：{exc}", foreground=WARN)
                    return
                if res.get("restored"):
                    msg_lbl.configure(
                        text=f"已恢复 {res['restored']} 个目录的旧图，请重新点「检查链式输入」",
                        foreground=MUTED)
                    rebuild_step_radios()
                    refresh_batches()
                else:
                    msg_lbl.configure(text=str(res.get("reason") or "未恢复"),
                                      foreground=WARN)

        ttk.Button(sess_row, text="切换", command=on_switch_session).pack(
            side="left", padx=(0, 6))
        ttk.Button(sess_row, text="打开目录", command=on_open_folder).pack(side="left")
        ttk.Button(trash_row, text="恢复该批", command=on_restore_trash).pack(side="left")
        msg_lbl.pack(anchor="w", fill="x", pady=(2, 4))

        rebuild_step_radios()
        refresh_batches()

        out: dict[str, int | None] = {"idx": None}
        bar = ttk.Frame(body)
        bar.pack(fill="x", pady=(10, 0))

        def ok() -> None:
            out["idx"] = var.get()
            dlg.destroy()

        ttk.Button(bar, text="开始重拍选中步", command=ok).pack(side="right")
        ttk.Button(bar, text="关闭", command=dlg.destroy).pack(side="right", padx=(0, 6))
        self.wait_window(dlg)
        idx = out["idx"]
        if idx is None:
            return
        d_sel = state["d"]
        lbl, keys, cmd = state["steps"][idx]
        step_no = idx + 1
        info = _actions.reshoot_chain_stage(d_sel, keys, label=f"重拍第{step_no}步")
        self.app.tasks.start(cmd, lbl, owner=self.task_owner)
        batch_txt = (str(info["batch"]) if info["batch"] is not None
                     else "（该步目录原本为空，无需移走）")
        self.status.set_status(
            f"只重拍了第 {step_no} 步（会话 {d_sel['left'].parent.name}），其余段保留；"
            f"旧图已移至 {batch_txt}。拍完请点「检查链式输入」和「开始标定」", "info")

    def _check_chain_inputs(self) -> None:
        """拍完先自检：每一步的图齐不齐、板看没看全、装置有没有动。"""
        d = current_chain_dirs()
        if d is None:
            self.status.set_status(
                "还没有标定会话：先点「采集标定板图…」拍图，每次采集单独存一个文件夹",
                "warn")
            return
        if not self._board_square_gate():
            return
        mk = self._method_key()
        mode = ("device90" if mk == "device90"
                else "dual" if mk == "chain_dual"
                else "single")
        cmd = check_chain_inputs(
            cols=self.var_cols.get(), rows=self.var_rows.get(),
            square=self.var_square.get(), mode=mode,
            dirs=d, pair_camera=self.var_pair_camera.get())
        if mode == "dual":
            self.status.set_status(
                "检查四步图（姿态覆盖 / 第 ③ 步参考对是否成对 / "
                "同框图能否检出两板）…", "info")
        elif mode == "device90":
            self.status.set_status(
                "检查中轴 90° 标定图（左 A 板 / 右 B 板检出质量与站位配对）…", "info")
        else:
            self.status.set_status(
                "检查三步图（姿态覆盖 / 参考段板是否移动）…", "info")
        self.app.tasks.start(cmd, "链式输入自检", on_done=self._on_chain_checked,
                             owner=self.task_owner)

    def _on_chain_checked(self, task) -> None:
        if not _window_alive(self):
            return
        code = getattr(task, "exit_code", None)
        tail = "\n".join(getattr(task, "tail", ()) or ())
        if code == 0:
            if "[警告]" in tail or "警告（不阻止" in tail:
                self.status.set_status(
                    "链式输入自检通过，但有警告（请在底部日志查看坏帧/数量提示）",
                    "warn")
            else:
                self.status.set_status(
                    "链式输入自检通过，可以点「开始标定」", "ok")
        elif code is None:
            self.status.set_status("链式输入自检已中止", "warn")
        else:
            self.status.set_status(
                f"链式输入自检未通过（退出码 {code}）：请看底部日志，用「重拍某一步…」补拍",
                "warn")

    def _record_fov_to_profile(self) -> str:
        """把本次标定产物里的 ``meta.fov`` 记进当前装置档案（自动收尾）。

        ## 为什么自动做

        两路焦距差是**装置属性**：量一次就该锁住，之后每次标定复用同一组
        裁剪参数（口径不漂）。靠"记得去点一下保存"迟早会漏，而漏掉不会报错
        —— 只会让下一次标定又现场估一遍，`crop_rect` 悄悄变几像素，内参跟着
        变一点点，谁也不会发现。

        `meta.fov` 为 null（旧流程 / `--skip-fov` / 现场估计降级）时**不写**：
        把"没有"覆盖成"有"、或把"有"覆盖成"没有"，都会让复用逻辑拿到错前提。
        读写细节在 `apps/_fov_store.py`（FOV 管理器用的是同一份）。
        """
        prof = getattr(self.app.state, "profile", None)
        if prof is None or not (getattr(prof, "name", "") or ""):
            return ""
        json_path = _fov_store.calibration_json_path(
            self.app.state._stereo_calib_path())
        note = _fov_store.record_fov_from_calibration(prof, json_path)
        if note and not note.startswith("（"):
            self.app.state.reload()
        return note

    def _on_calibrated(self, task) -> None:
        if not _window_alive(self):
            return
        self.app.state.reload()
        # 质量状态只记录并显示，不阻断：grade / verdict / forced_unusable
        # 都从这次落盘的标定 json 读，读不到就降级为空串。
        quality_note = self._calib_quality_note()
        # 只有真的标定成功才收 FOV：失败时 json 还是上一次的，照抄会把旧参数
        # 记成"这次的"。
        if getattr(task, "exit_code", None) == 0:
            note = self._record_fov_to_profile()
            if note:
                self._refresh_state()
                tail = f"；质量状态：{quality_note}" if quality_note else ""
                self.status.set_status(f"标定完成。{note}{tail}", "ok")
                return
        self._refresh_state()
        if quality_note:
            self.status.set_status(
                f"标定结束（质量状态：{quality_note}）；详情看运行日志", "warn")

    def _calib_quality_note(self) -> str:
        """读标定 json 的 quality.grade / verdict / forced_unusable，写成一句话。

        只是**记录并显示**，不阻断任何流程；文件还没写、旧格式、字段缺失时
        一律降级为空串，绝不抛（_on_calibrated 在每条返回路径都要能跑完）。
        """
        try:
            json_path = _fov_store.calibration_json_path(
                self.app.state._stereo_calib_path())
            data = json.loads(Path(json_path).read_text(encoding="utf-8"))
            quality = data.get("quality") or {}
            bits = []
            grade = str(quality.get("grade") or "").strip()
            if grade:
                bits.append(f"等级 {grade}")
            if bool(quality.get("forced_unusable")):
                bits.append("强制通过·不可用")
            if bool(quality.get("user_adopted")):
                bits.append("用户强制采用（原始告警已保留）")
            verdict = str(quality.get("verdict") or "").strip()
            if verdict:
                bits.append(verdict)
            return " / ".join(bits)
        except Exception:                                    # noqa: BLE001
            return ""

    def _high_speed_on(self) -> bool:
        """用户勾了「高速档」没有（2026-11-30，B-217）。

        为什么不直接在调用点写 `bool(self.var_high_speed.get())`：
        `StringVar` 里存的是 `"1"` / `"0"` / `""`（prefs 口径），
        而 `"0"` 在 Python 里是**真值** —— 直接 bool 会把"关"读成"开"。
        这种错不会报错，只会让人莫名其妙进高速档、然后画面尺寸对不上标定。
        """
        return self.var_high_speed.get().strip() == "1"

    def _toggle_no_save_session(self) -> None:
        """翻转「本次不保存会话」并在按钮上显示当前状态（2026-12-13 审计卡 1）。

        默认关闭 = 保存会话（后端 `--save-session` 默认 True）。按钮文字带
        ☐/☑ 前缀，让"点一下切换"和"当前是开是关"同时看得见；勾上☑ 时
        `_start_realtime_3d` 会传 `--no-save-session`，状态条也会写明本次不保存。
        """
        self.var_no_save_session.set(not bool(self.var_no_save_session.get()))
        self._refresh_save_session_button()

    def _refresh_save_session_button(self) -> None:
        btn = getattr(self, "btn_save_session", None)
        if btn is None:
            return
        # 两个状态各写一条**字面量**的 i18n.t：提取器只认直接实参，
        # 写成 `i18n.t("☑…" if on else "☐…")` 时 ☑ 那条永远不会进资源表。
        if self.var_no_save_session.get():
            btn.configure(text=i18n.t("☑ 本次不保存会话"))
        else:
            btn.configure(text=i18n.t("☐ 本次不保存会话"))
        # 文案由当前语言现场生成，再 forget() 清掉原文记账（同 `_sync_record_enabled`）：
        # 本方法会被按钮点击触发，那一次写入不会再走 `apply()`。
        i18n.forget(btn)

    def _start_record(self) -> None:
        # 录制仍走 `--stereo-mode auto`（= 按标定），所以不会出现"模式选错"
        # 那种必然失败；但**标定本身与本窗模式不匹配**时录出来也是白录
        # （录的是另一套几何，第 4 步必然跑不通）。这里先拦一次，文案与
        # 第 2 步的状态栏同一来源，不另写一份判据。
        ready, why = self._record_gate()
        if not ready:
            self.status.set_status(
                f"先解决标定再录：{why.replace('**', '')}", "warn")
            return
        secs = str(self.var_seconds.get() or "").strip() or "10"
        try:
            secs_val = float(secs)
        except ValueError:
            secs_val = float("nan")
        if not math.isfinite(secs_val) or secs_val < 0:
            self.status.set_status(
                i18n.tf("录制时长「{secs}」无效：请填大于或等于 0 的数字（秒）",
                        secs=secs), "warn")
            return
        if not self._exposure_gate():
            return
        # 2026-11-11：**强制保存的不可用标定**默认不录。它的 verdict 带着
        # 「仅链路测试」，用它录出来的几何与现场不符（15:00 会话 299 帧 0 匹配）。
        # 二次确认后也只当"仅测试录制"，并把标记一路带到 session.json。
        forced = False
        try:
            from calib.params import StereoRig
            from stereo.record_plan import is_forced_unusable
            forced = is_forced_unusable(
                StereoRig.load(self.app.state._stereo_calib_path()))
        except Exception:                                    # noqa: BLE001
            forced = False
        if forced:
            from tkinter import messagebox
            # 标题/正文先落成变量再传：i18n 提取器只收 `askyesno("…")` 里
            # **字面量**位置的文案，变量不会被当成"新文案"要求登记。
            title = "仅测试录制？"
            body = ("当前标定是「强制保存的不可用测试标定」（verdict 标着"
                    "「仅链路测试」）。\n\n"
                    "用它录出来的会话，几何与现场不符：只能做链路测试，"
                    "不得用于数据结论。\n\n仍要继续录制吗？")
            if not messagebox.askyesno(title, body, parent=self):
                cancel_msg = ("已取消：先按现场重新标定再录；"
                              "只做链路测试才选「仅测试录制」")
                self.status.set_status(cancel_msg, "warn")
                return
        out = record_out_dir(self.mode)
        _hs = self._high_speed_on()
        cmd = record_args(left=self.var_left.get(), right=self.var_right.get(),
                          duration=self.var_seconds.get(), out=str(out),
                          mode=self.mode,
                          label=self.var_label.get(),
                          container=self.var_container.get(),
                          width="" if _hs else self.var_cap_width.get(),
                          height="" if _hs else self.var_cap_height.get(),
                          fps=self._capture_fps_text(),
                          high_speed=_hs,
                          exposure_us=self.var_exposure_us.get().strip())
        if forced:
            cmd = [*cmd, "--allow-forced"]
        self.app.tasks.start(cmd, "双目录制",
                             on_done=lambda t: self._on_record_done(t, forced),
                             owner=self.task_owner)
        label = self.var_label.get().strip()
        # 落点写清"哪个分区 + 新时间戳目录"：目录名由录制程序生成（它同时负责
        # 重名去重），这里不猜具体时间，但必须说清"录完在第 ④ 步能选到它" ——
        # 上一版落进 `data/stereo_session`，不在扫描范围，用户录完在列表里找不到。
        self.status.set_status(
            (f"⚠ 仅测试录制（强制保存的不可用标定）：结果不得用于数据结论；"
             if forced else "")
            + f"预览窗口已开：确认两路都有画面后按【空格】开始（再倒计时进行录制）；"
            f"录 {self.var_seconds.get() or '10'} 秒 → {out.name}/ 下的新会话目录"
            f"（标签「{label or '空'}」）",
            "warn" if forced else "info")

    def _on_record_done(self, task, forced: bool = False) -> None:
        """录制结束：放了「强制保存的不可用标定」时，状态栏必须再留一句免责。

        默认姿态仍是拒绝（``record_plan.py`` 的门禁）；只有二次确认后才带
        ``--allow-forced`` 放行。放行后的会话能跑也能出结果，但几何与现场不符，
        只能做链路测试 —— 开头那句警告会被随后的操作刷掉，所以结束时补一次。
        正常录制不改状态条（任务表那一行照旧），失败也不在这里美化。
        """
        if not _window_alive(self):
            return
        if not forced or getattr(task, "exit_code", None) != 0:
            return
        self.status.set_status(
            "录制完成：⚠ 仅测试录制（强制保存的不可用标定），结果不得用于数据结论",
            "warn")

    def _pick_session(self) -> None:
        """打开会话选择器（只列本装置分区的会话 + 回收站/改模式）。"""
        with track_action("打开会话选择器（双目）",
                          owner=self.task_owner, source="stereo"):
            SessionPicker(self, mode=self.mode, on_pick=self._set_session,
                          current=self.var_session.get().strip(),
                          on_changed=self._on_sessions_changed)

    def _on_sessions_changed(self) -> None:
        """会话被删掉或搬走之后：当前选中的那条若已不存在，必须清掉。

        为什么不能只是"刷新一下列表"：录制/分析都是按 ``var_session`` 的路径
        起子进程的，路径已经没了还留着，症状是"点开始才报路径不存在" ——
        而真正的原因（我刚把它移进回收站）早就不在屏幕上了。

        改装置模式会换目录时要按 id 找回来：扫盘放后台，完成后回主线程更新。
        """
        if not _window_alive(self):
            return
        cur = self.var_session.get().strip()
        if cur and not Path(cur).is_dir():
            self.var_session.set("")
            self.status.set_status(
                "当前会话已被移走/移动，已清空选择；用「选择…」重新挑一段", "warn")
            return
        if not cur:
            return
        name = Path(cur).name
        if self._sessions_job.busy:
            self._sessions_pending = True
            self._sessions_gen += 1
            return
        self._sessions_pending = False
        self._sessions_gen += 1
        gen = self._sessions_gen

        def work():
            for row in scan_sessions():
                if row["id"] == name:
                    return str(row["path"])
            return ""

        def done(found: str) -> None:
            if not _window_alive(self) or gen != self._sessions_gen:
                if self._sessions_pending and _window_alive(self):
                    self._sessions_pending = False
                    self._on_sessions_changed()
                return
            if found and self.var_session.get().strip() != found:
                self.var_session.set(found)
            if self._sessions_pending and _window_alive(self):
                self._sessions_pending = False
                self._on_sessions_changed()

        if not self._sessions_job.start(work, on_done=done,
                                        name="stereo-session-lookup"):
            self._sessions_pending = True

    def _set_session(self, path: str, why: str = "") -> None:
        """选中一个会话。``why`` 非空表示"它不属于本窗模式"，必须说出来。"""
        with track_action("切换会话（双目）",
                          owner=self.task_owner, source="stereo"):
            self.var_session.set(path)
            name = Path(path).name
            notes: list[str] = []
            if why:
                notes.append(why)
            # 会话里有人点过球心 → 按 seeds.json 记的 ball_kind 恢复球种类。
            # 旧规则是"有种子 = 镜面球"；那只对金属球成立，纯色球点选后应该留在
            # color（种子取色 + 锚半径），换成 specular 反而丢掉轮廓精度。
            # 旧文件没记 ball_kind → 按 metal 兼容（历史上点选只用于镜面球）。
            if _actions.has_seeds(path):
                kind = _actions.seed_ball_kind(path)
                want = BALL_PLASTIC if kind == "plastic" else BALL_METAL
                if self.ball.kind() != want:
                    self.ball.set_kind(want)
                    how = ("纯色塑料球（color 会用种子取色并锚定半径）"
                           if want == BALL_PLASTIC
                           else "镜面金属球（specular 会读那些点）")
                    notes.append(f"这段会话里有点选球心，球种类已切到「{how}」")
            else:
                # 球种类是"这段会话那颗球"的属性，不是用户偏好：没有 seeds.json
                # 就是新的一段，必须回到默认纯色球。否则沿用上一段金属球，
                # 新录纯色球仍跑 specular —— 症状是静默 0 检出。
                # 说明追加到 notes，由下面唯一那条 set_status 输出（不另写状态行，
                # 免得被 set_kind 触发的 _refresh_ball_note 覆盖成半截话）。
                if self.ball.kind() != BALL_PLASTIC:
                    self.ball.set_kind(BALL_PLASTIC)
                notes.append("这段会话没有点选球心，球种类已复位为纯色塑料球")
            if notes:
                self.status.set_status(
                    f"已选 {name} —— 注意：" + "；".join(notes), "warn")
            else:
                self.status.set_status(f"已选会话：{name}", "ok")

    def _refresh_ball_note(self) -> None:
        """球种/半径改了之后的回写（只往状态条写，不新增任何行）。

        为什么不下放成一行常驻说明：第④步的下沿已经贴着视口（869 px），
        多一行就把「跑离线三维」挤出屏幕 —— 而"按钮看不见"比"少一句解释"严重。
        所以：填错 → 说清哪一项不会被采用；切档 → 说清这一档的前提。
        每档的长解释在卡片说明与 ``BallSettings`` 的 docstring 里。
        """
        problem = self.ball.problem()
        if problem:
            self.status.set_status(problem, "warn")
            return
        hint = self.ball.hint()
        if hint:
            self.status.set_status(hint, "warn")

    def _start_offline(self) -> None:
        session = self.var_session.get().strip()
        if not session:
            self.status.set_status("先选一个会话（点「选择…」）", "warn")
            return
        # 实时采集落的会话没有原始左右录像：`run_stereo_video` 会在
        # `validate_session` 直接退出，用户白等一次进程启动。拦住要说清下一步。
        # 放在**所有** `tasks.start(` 之前 —— 判据按函数体的语句顺序断言这一点。
        why = realtime_session_blocker(session)
        if why:
            self.status.set_status(why, "warn")
            return
        # 填坏了的半径范围不许静默变成"不传"：那会让用户以为限定了范围，
        # 实际是全画面在找（`run_stereo_video` 的默认是 8–200 px）。
        problem = self.ball.problem()
        if problem:
            self.status.set_status(problem, "warn")
            return
        # 勾了锚点却没点选过球心：命令行会拒绝（退出码 2），但那时用户已经等了
        # 一次进程启动。能在这里说清就不要让人等 —— 这也是"按钮看起来什么都做了"
        # 那类抱怨的来源。
        if self.var_anchor.get() and not _actions.has_seeds(session):
            self.status.set_status(
                "这个会话还没有「点选球心」，半径锚点门用不了：先点「点选球心」"
                "（左右各一次），再回来勾它；不想点就把勾去掉", "warn")
            return
        seed = Path(session) / "derived" / "seeds.json"
        method = self.ball.method()
        # 镜面球没有种子 = 必然 0 配对（specular 只在高光附近找，不会自己初始化）。
        # 与其让人等一次进程启动再看到"0 匹配"，不如在这里拦住并说清下一步。
        if self.ball.kind() == BALL_METAL and not seed.is_file():
            self.status.set_status(
                "镜面金属球要先「点选球心」（左右各点一次球心+球边）："
                "specular 靠那些点跟踪，没有它们这一段会得到 0 对匹配", "warn")
            return
        # 镜面球 + 人工种子 → specular（种子初始化 CSRT 跟踪）。以前这里只把
        # seed_json 传给 --method metal，而 metal 检测器根本不接受种子，命令行
        # 里这一项被静默忽略、状态条却写着"用点选球心跟踪"。
        if method == METHOD_METAL and seed.is_file():
            method = "specular"
        use_seed = seed.is_file() and method in ("specular", "color")
        cmd = _actions.offline_stereo(
            session, mode=self.mode, anchor=self.var_anchor.get(),
            method=method, seed_json=(seed if use_seed else ""),
            preset=self.ball.preset(),
            min_radius=self.ball.min_radius(),
            max_radius=self.ball.max_radius(),
            radius_auto=self.ball.radius_auto(),
            anchor_diameter_mm=(self.var_anchor_diameter.get()
                                if self.var_anchor.get() else ""))
        tail = "（半径锚点门已开：先读会话里的点选中心）" if self.var_anchor.get() else ""
        if use_seed:
            tail += "（用会话里的点选球心跟踪）"
        self.status.set_status(
            f"正在按 {self.mode} 解算 {Path(session).name}（检测方法 {method}）{tail}…",
            "info")
        # 质量状态必须显示（2026-11-15）：run_stereo_video 质量差也返回 0、照常写
        # 三样产物，只有 traj3d.json["quality"] 记着"这份结果可不可信"。没有
        # on_done 的话状态条会一直停在"正在解算…"，用户看不到那句"仅供参考"。
        # 会话在**点按钮那一刻**就定死（闭包传 session）：跑的过程中换选中项
        # 不该把结论写到另一段会话头上。argv 一个字不动，只加回调。
        self.app.tasks.start(cmd, "离线三维重建",
                             on_done=lambda t: self._on_offline_done(t, session),
                             owner=self.task_owner)

    def _on_offline_done(self, task, session: str = "") -> None:
        """第④步跑完：把 traj3d.json 的质量结论写回状态条（成功与失败两条路）。

        只看退出码会把"质量差但照常出结果"显示成纯成功。反过来也必须守住：
        **失败时绝不说"仅供参考"** —— 那会把真错误说成"结果差点但能用"。
        2026-12-16 之前失败路径是"一个字都不写"，状态条永远停在"正在解算…"，
        用户分不清"还在跑"还是"已经炸了"（本轮报障：解算后仍显示没跑过）。
        现在失败/缺产物**明确报出来**（返回码 + 去哪看日志），与成功路径的
        质量文案互不冒充。

        判定顺序（A1，2026-12-13）：**几何 verdict 优先于覆盖率** ——
        ``zero_match`` / ``geometry_mismatch`` / ``detection_quality`` 是几何守卫
        给出的硬结论，不能被"覆盖率 adequate"盖过去。``verdict=ok`` 只说明几何
        守卫没报错，**不等于**整段可用；此时再看独立的 ``quality.coverage.status``：
        先挡 ``zero_match``（0 匹配，一帧都没配上）与 ``insufficient_samples``
        （有效帧太少，暂不能判断覆盖）—— 这两种即使 ``verdict=ok`` 也必须是警告态，
        绝不能退化成"重建完成"；``low`` 显式提示"匹配帧覆盖偏低、需复查"并给出
        最终 ``n_matched`` / ``effective_frames``；旧产物缺 coverage 块时只能按
        样本占比估算并点明；其余情形（``adequate`` / 未知）一律只说
        "重建完成、需核对轨迹"，不再宣称"可用于数据结论"。
        """
        if not _window_alive(self):
            return
        code = getattr(task, "exit_code", None)
        if code is None:
            self.status.set_status(
                i18n.t("解算被中断，没有结论（可以再点一次）"), "warn")
            return
        if code != 0:
            self.status.set_status(
                i18n.tf("解算失败（返回码 {code}）：完整输出在运行日志里，"
                        "看日志末尾的报错再改参数重跑",
                        code=code), "warn")
            return
        info = self._offline_quality(session)
        if not info:
            # 退出码 0 但读不到 traj3d.json = 部分产物（CSV/标注视频写了、
            # JSON 没写）。这不是成功，也不能装作没发生。
            self.status.set_status(
                i18n.t("解算结束，但没有读到 traj3d.json：可能只有部分产物，"
                       "看运行日志确认哪一步没写出"), "warn")
            return
        verdict = info["verdict"]
        if verdict and verdict != "ok":
            # 几何守卫的硬结论优先：即便覆盖率标成 adequate 也不翻案。
            self.status.set_status(f"重建完成{info['note']}", "warn")
            return
        coverage_status = info["coverage_status"]
        n_matched = info["n_matched"]
        effective = info["effective_frames"]
        if coverage_status == "zero_match":
            # verdict=ok 只说明几何守卫没报错；coverage 明确 0 匹配时仍须报出来，
            # 不能因为几何判据没拦就显示成普通完成。
            self.status.set_status(
                i18n.t("0匹配，暂不能判断覆盖"), "warn")
            return
        if coverage_status == "insufficient_samples":
            # 有效帧不足 30：样本太少，不足以判断覆盖率高低，显式说清楚。
            self.status.set_status(
                i18n.tf("有效帧样本不足（{n_matched}/{effective_frames}），"
                        "暂不能判断覆盖",
                        n_matched=n_matched if n_matched is not None else 0,
                        effective_frames=effective if effective is not None else 0),
                "warn")
            return
        if coverage_status == "low" and n_matched is not None \
                and effective is not None:
            self.status.set_status(
                i18n.tf("匹配帧覆盖偏低：{n_matched}/{effective_frames}，需复查",
                        n_matched=n_matched, effective_frames=effective), "warn")
            return
        n_samples = info["n_samples"]
        ratio = info["ratio"]
        if (not coverage_status and n_samples is not None and n_samples >= 30
                and ratio is not None and ratio < _low_coverage_ratio()):
            # 旧格式（缺 coverage 块）没有有效帧口径，只能拿 n_matched/n_samples
            # 作**样本占比估算** —— 文案必须点明，绝不冒充有效帧。
            self.status.set_status(
                i18n.tf("匹配覆盖可能偏低（旧格式样本占比估算）："
                        "{n_matched}/{n_samples}（{pct:.1f}%），需复查",
                        n_matched=n_matched if n_matched is not None else 0,
                        n_samples=n_samples, pct=ratio * 100.0), "warn")
            return
        # adequate / insufficient_samples / 未知：重建完成了，但覆盖率证据不足以
        # 宣称"可用于数据结论"，只提醒核对轨迹。
        self.status.set_status(i18n.t("重建完成，需核对轨迹"), "ok")

    def _offline_quality(self, session: str) -> dict | None:
        """读 ``traj3d.json`` 的 ``quality`` → 供状态条判定用的事实字典。

        返回键：``verdict`` / ``note`` / ``coverage_status`` / ``n_matched`` /
        ``effective_frames`` / ``n_samples`` / ``ratio``。读不到或空路径返回
        ``None``，调用方据此保持沉默（不误报）。

        verdict → 人话**只有一份**实现（``apps/run_all._QUALITY_LABELS``）：这里把
        verdict 拼回它认的 ``[质量] verdict=...`` 标记行再交给
        ``run_all.quality_note``，不另写第三份词表。

        旧产物可能没有 ``coverage`` 块：此时 ``coverage_status`` 为空，
        ``n_matched`` 取 ``quality.n_matched``（缺失就从 samples 里数），
        ``n_samples`` 取 samples 长度，供调用方做"样本占比估算"。
        """
        try:
            if not str(session or "").strip():
                return None          # 空路径会变成 cwd，别拿仓库根的旧文件凑结论
            base = Path(session)
            for rel in ("derived/traj3d.json", "traj3d.json"):
                p = base / rel
                if p.is_file():
                    break
            else:
                return None
            data = json.loads(p.read_text(encoding="utf-8"))
            q = data.get("quality") if isinstance(data, dict) else None
            q = q if isinstance(q, dict) else {}
            verdict = str(q.get("verdict") or "").strip()
            cov = q.get("coverage")
            cov = cov if isinstance(cov, dict) else {}
            coverage_status = str(cov.get("status") or "").strip()
            samples = data.get("samples") if isinstance(data, dict) else None
            samples = samples if isinstance(samples, list) else None
            n_samples = len(samples) if samples is not None else None

            def _as_int(value):
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return None

            n_matched = _as_int(cov.get("n_matched"))
            if n_matched is None:
                n_matched = _as_int(q.get("n_matched"))
            if n_matched is None and samples is not None:
                n_matched = sum(
                    1 for s in samples
                    if isinstance(s, dict) and s.get("matched") and s.get("xyz"))
            effective = _as_int(cov.get("effective_frames"))
            if effective is None:
                effective = _as_int(q.get("effective_frames"))
            ratio = (n_matched / n_samples
                     if n_matched is not None and n_samples else None)
            if not verdict and not coverage_status and n_samples is None:
                return None
            note = ""
            if verdict:
                # 延迟导入：只在任务结束时执行一次，不给窗口启动加依赖。
                from apps.run_all import quality_note
                note = quality_note(f"[质量] verdict={verdict}")
            return {
                "verdict": verdict,
                "note": note,
                "coverage_status": coverage_status,
                "n_matched": n_matched,
                "effective_frames": effective,
                "n_samples": n_samples,
                "ratio": ratio,
            }
        except Exception:                                    # noqa: BLE001
            return None

    def _start_seed(self) -> None:
        with track_action("点选球心（双目）",
                          owner=self.task_owner, source="stereo"):
            session = self.var_session.get().strip()
            if not session:
                self.status.set_status("先选一个会话（点「选择…」）", "warn")
                return
            saved = pick_seeds(self, session, ball_kind=kind_key(self.ball.kind()))
            if saved is None:
                self.status.set_status("没有保存球心（窗口被关掉或左右没点完）", "warn")
                return
            self.status.set_status(
                f"球心已保存：{Path(saved).name}；现在跑第 ④ 步会用当前球种类的方法解算"
                "（镜面球 specular / 纯色球 color）。想同时用「半径锚点门」，"
                "把它勾上再跑（不勾就只是普通点选）", "ok")

    def _open_bench(self) -> None:
        """打开会话工作台。带上当前会话，用户接着做 ①–⑤ 而不是再选一遍。"""
        with track_action("打开会话工作台",
                          owner=self.task_owner, source="stereo"):
            self.app.open_bench(self.var_session.get().strip() or None)

    def _open_viewer(self) -> None:
        """打开 3D 查看器 —— 必须带源：优先当前会话，其次最近一个真有结果的门录。

        view_3d 的 source 是必填位置参数，不给就 exit 2（表现为"点了没反应"）。
        """
        session = self.var_session.get().strip()
        if session:
            cand = Path(session)
            src = next((cand / rel for rel in ("derived/visualization.json",
                                               "visualization.json")
                        if (cand / rel).is_file()), None)
            if src is None:
                self.status.set_status(
                    "这个会话还没有 visualization.json：先在上面的"
                    "「跑离线三维」跑一次，再来查看", "warn")
                return
        else:
            src = self.app.recent_visualization()
            if src is None:
                self.status.set_status(
                    "先选一个会话并跑一次「跑离线三维」，才有三维结果可看", "warn")
                return
        self.app.tasks.start(
            _actions.view_3d(src),
            "3D 查看器", owner=self.task_owner)
        # 说**会话名**而不是 `src.parent.name`（那永远是 derived）。
        # 整句走 tf()：以前拆成"template + f\"（后缀）\""，dynamic() 只能匹配
        # 到前缀模板，后缀原样留中文（2026-12-02 审计里的"半翻译"）。
        self.status.set_status(
            i18n.tf("正在打开 3D 查看器：{name}（窗口内「数据源」可换任意会话）",
                    name=session_name_of(src)), "info")

    def _capture_d90_intrinsics(self) -> None:
        """为中轴 90° 模式采集一套双路多姿态内参图，并自动填入「内参文件/目录」。"""
        from datetime import datetime

        if not self._board_square_gate():
            return
        if not self._exposure_gate():
            return
        c = self._chain_common()
        out_root = (PROJECT_ROOT / "outputs" / "d90_intrinsics"
                    / datetime.now().strftime("%Y%m%d-%H%M%S"))
        d_intr = chain_dirs(out_root)
        d_intr["left"].mkdir(parents=True, exist_ok=True)
        d_intr["board_b"].mkdir(parents=True, exist_ok=True)
        steps = [
            ("① 拍左路多姿态内参图（板随便挪，四角+中央各多拍几张）",
             capture_chain_frames(
                 stage="left", left=c["left"], right=c["right"],
                 target="999", min_cover=5, relax_after=c["relax_after"],
                 per_region=3, dirs=d_intr, **c["board_base"], **c["cap_kw"])),
            ("② 拍右路多姿态内参图（板随便挪，四角+中央各多拍几张）",
             capture_chain_frames(
                 stage="dual_b", left=c["left"], right=c["right"],
                 target="999", min_cover=5, relax_after=c["relax_after"],
                 per_region=3, dirs=d_intr, **c["board_base"], **c["cap_kw"])),
        ]
        cursor = {"i": 0}

        def run_intr_step(_task=None) -> None:
            if getattr(self, "_closed", False):
                return
            if _task is not None and getattr(_task, "exit_code", None) != 0:
                self.status.set_status(
                    f"双路内参采集在第 {cursor['i']}/2 步中断（退出码 "
                    f"{getattr(_task, 'exit_code', None)}）", "warn")
                return
            if cursor["i"] >= len(steps):
                self.var_d90_intrinsics.set(str(out_root))
                self.status.set_status(
                    f"双路内参图已采完并填入目录：{out_root.name}。"
                    "请再用「采集标定板图…」拍 ①② 两组正对停稳图后「开始标定」",
                    "ok")
                return
            lbl, cmd = steps[cursor["i"]]
            cursor["i"] += 1
            self.status.set_status(
                f"[内参 {cursor['i']}/2] {lbl}", "info")
            self.app.tasks.start(cmd, lbl, on_done=run_intr_step,
                                 owner=self.task_owner)

        run_intr_step()

    def on_close(self) -> None:
        """关窗时记住输入（会话路径与相机角色不存：前者每次新选，后者从
        ``config/cameras.json`` 读）。"""
        # 先立旗标：关窗停掉的任务其 on_done 仍会到达，链式递归必须就此止步。
        self._closed = True
        _cancel_after(self, "_fit_after_id")
        try:
            self._sessions_job.close()
        except Exception:                                  # noqa: BLE001
            pass
        dlg = getattr(self, "_device90_dlg", None)
        if dlg is not None:
            try:
                if dlg.winfo_exists():
                    dlg.destroy()
            except Exception:                              # noqa: BLE001
                pass
            self._device90_dlg = None
        p = self.app.prefs
        p.set("stereo.target", self.var_target.get().strip())
        p.set("board.cols", self.var_cols.get().strip())
        p.set("board.rows", self.var_rows.get().strip())
        # 板规格按方法分写：当前输入先落进当前方法的桶，再把两套值各自写回
        # 独立偏好键 —— 普通方法 board.square_mm、中轴 90° calib.device90.square_mm。
        cur_val = self.var_square.get().strip()
        self._square_values[self._square_method_key] = cur_val
        p.set("board.square_mm", self._square_values["normal"])
        p.set("calib.device90.square_mm", self._square_values["device90"])
        p.set("stereo.stationary_px", self.var_stationary.get().strip())
        p.set("stereo.min_sharpness", self.var_sharpness.get().strip())
        p.set("stereo.baseline_mm", self.var_baseline.get().strip())
        p.set("stereo.pair_camera", self.var_pair_camera.get().strip() or "left")
        p.set("stereo.rational_model", bool(self.var_rational.get()))
        p.set("stereo.fix_principal_point", bool(self.var_fix_pp.get()))
        # 两种新标定方式的输入一起记住（关窗写回，下次开窗直接带出）。
        p.set("calib.axial.root", self.var_axial_root.get().strip())
        p.set("calib.axial.assume_parallel", bool(self.var_axial_parallel.get()))
        p.set("calib.device90.left_intrinsics", self.var_d90_left_intr.get().strip())
        p.set("calib.device90.right_intrinsics", self.var_d90_right_intr.get().strip())
        p.set("calib.device90.intrinsics", self.var_d90_intrinsics.get().strip())
        p.set("calib.device90.rot_axis", self.var_d90_axis.get().strip() or "y")
        p.set("calib.device90.rot_angle", self.var_d90_angle.get().strip() or "90")
        p.set("calib.device90.origin_shift_mm",
              self.var_d90_origin_shift.get().strip() or "0")
        p.set("stereo.relaxed", bool(self.var_relaxed.get()))
        p.set("stereo.seconds", self.var_seconds.get().strip())
        p.set("stereo.cap_width", self.var_cap_width.get().strip())
        p.set("stereo.cap_height", self.var_cap_height.get().strip())
        p.set("stereo.cap_fps", self.var_cap_fps.get().strip())
        # 球种类与检测参数是**输入**：换了一颗红球的人不该每次开窗重填一遍。
        # （球种类本身不存：它由检测方法反推，存了就是同一件事的两份值。）
        p.set("stereo.preset", self.var_preset.get().strip() or PRESET_NONE)
        p.set("stereo.min_radius", self.var_min_radius.get().strip())
        p.set("stereo.max_radius", self.var_max_radius.get().strip())
        # 高速档也是**用户的选择**：经常拍高速的人不该每次开窗重勾一遍。
        # 同样只在真的变了才写（理由同上：走查器会记"只开窗就改配置"）。
        for key, var in (("stereo.high_speed", self.var_high_speed),
                         ("stereo.exposure_us", self.var_exposure_us)):
            want = var.get().strip()
            if p.get_str(key, "") != want:
                p.set(key, want)
        # 只在值真的变了才落盘：默认开时若也写一遍 `config/gui_state.json`，
        # 走查器会把"只开窗、配置就被改写"记成缺陷（2026-11-08 实测）。
        want = "1" if self.var_radius_auto.get() else "0"
        if p.get_str("stereo.radius_auto", "1") != want:
            p.set("stereo.radius_auto", want)
        p.save()

    def _stop_my_tasks(self) -> None:
        # 按归属停，不再全局 stop_all：本窗的"停止"按钮不该杀掉别的窗口
        # 在后台跑的离线重建/标定。task_owner 由 open_window 打标，
        # 平行/大角度两窗各有各的 owner，互不误停。
        n = self.app.tasks.stop_by_owner(self.task_owner)
        self.status.set_status(
            f"已停掉本窗口的 {n} 个任务" if n else "本窗口没有在跑的任务",
            "ok" if n else "warn")
