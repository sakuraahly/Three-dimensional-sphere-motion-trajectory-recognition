"""中轴 90° 独立原始逐张采集：纯状态机 + Tk 对话框。

此模块不调用 capture_board/capture_chain。保存动作只保存原始帧；棋盘质检异步、且不阻断保存。
"""

from __future__ import annotations

import math
import queue
import shutil
from functools import wraps
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from pathlib import Path

import cv2
from PIL import Image, ImageTk

from apps import i18n
from apps._task_registry import register_action_start, register_action_end, track_action
from apps._actions import new_chain_session
from sphere_tracker.sources import open_camera_arg
from sphere_tracker import camera_registry
from calib.device90_session import (
    Device90Frame, Device90Session, Device90Stage,
    load_device90_draft, write_device90_draft,
)
from calib.board import BoardSpec
from calib.device90_calib import detect_device90_board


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


def _release_source(src) -> None:
    """统一释放帧源：USB `CameraSource` 的释放方法是 `.release()` 而非 `.close()`。

    两种都认（`.release()` 优先），任一种抛异常都不让相机锁死挡住主流程。
    """
    if src is None:
        return
    for name in ("release", "close"):
        fn = getattr(src, name, None)
        if callable(fn):
            try:
                fn()
            except Exception:                       # noqa: BLE001 - 释放失败也不能中断关闭
                pass
            return


def _tracked_action(title):
    def decorate(fn):
        @wraps(fn)
        def run(*args, **kwargs):
            with track_action(title(), owner="stereo_angled", source="device90"):
                return fn(*args, **kwargs)
        return run
    return decorate


class Device90CaptureController:
    """无相机依赖的手动逐张状态机，可直接用于崩溃恢复测试。"""

    def __init__(self, root: str | Path, step_mm: float | None = None,
                 board: dict | None = None, camera_left: str = "left",
                 camera_right: str = "right",
                 rotation_axis: str = "y",
                 rotation_angle_deg: float = 90.0,
                 origin_shift_mm: float = 0.0):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.step_mm = float(step_mm) if step_mm is not None else None
        self.board = board or {"cols": 8, "rows": 5, "square_mm": 15.0}
        self.camera_left = camera_left
        self.camera_right = camera_right
        self.rotation_axis = str(rotation_axis or "y").strip().lower() or "y"
        self.rotation_angle_deg = float(rotation_angle_deg)
        self.origin_shift_mm = self.validate_origin_shift(origin_shift_mm)
        self.active_stage = "A"
        self.current_k = 0
        self.awaiting_move = False
        self.status = "待拍摄"
        self.history: list[dict] = []
        self.frames: dict[str, list[dict]] = {"A": [], "B": []}
        self._stage_resolution: dict[str, tuple[int, int] | None] = {"A": None, "B": None}
        self._draft_path = self.root / "session.json"

    @staticmethod
    def validate_step(step_mm: object) -> float:
        import math
        try:
            value = float(step_mm)
        except (TypeError, ValueError):
            raise ValueError("每次后移距离 Δd 必须是数字")
        if not math.isfinite(value) or value <= 0:
            raise ValueError("每次后移距离 Δd 必须是正有限数")
        return value

    @staticmethod
    def validate_origin_shift(value: object) -> float:
        """校验底线原点偏移（mm）：空串/None 视为 0.0，允许正/负/0 有限数。"""
        if value is None:
            return 0.0
        if isinstance(value, bool):
            raise ValueError("底线原点偏移必须是有限数字（可正/负/0）")
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return 0.0
            raw: object = text
        else:
            raw = value
        try:
            num = float(raw)
        except (TypeError, ValueError):
            raise ValueError("底线原点偏移必须是有限数字（可正/负/0）") from None
        if not math.isfinite(num):
            raise ValueError("底线原点偏移必须是有限数字（可正/负/0）")
        return num

    def set_origin_shift(self, value: object) -> float:
        """更新底线原点偏移并立即写入草稿；校验失败抛 ValueError。"""
        val = self.validate_origin_shift(value)
        self.origin_shift_mm = val
        self.save_draft()
        return val

    def lock_step(self, step_mm: object) -> float:
        if self.step_mm is not None:
            raise RuntimeError("step_mm 已锁定，如需修改请新建采集序列")
        if not (self.frames["A"] or self.frames["B"]):
            raise RuntimeError("请先拍摄第 0 站（offset=0），再锁定 Δd")
        self.step_mm = self.validate_step(step_mm)
        if not self.awaiting_move:
            self.status = "待拍摄"
        self.save_draft()
        return self.step_mm

    def _check_frame_resolution(self, frame) -> tuple[int, int]:
        """校验相机帧分辨率并返回 ``(w, h)``；同段/跨段不一致时在落盘前拒绝。"""
        if (frame is None or not hasattr(frame, "shape")
                or len(frame.shape) < 2 or getattr(frame, "size", 0) <= 0):
            raise ValueError(i18n.t("相机帧为空或格式非法，无法保存"))
        h, w = int(frame.shape[0]), int(frame.shape[1])
        if w <= 0 or h <= 0:
            raise ValueError(i18n.t("相机帧为空或格式非法，无法保存"))
        cur = self._stage_resolution.get(self.active_stage)
        if cur is not None and (int(cur[0]), int(cur[1])) != (w, h):
            raise ValueError(i18n.tf(
                "同一段站位图像分辨率不一致：已拍 {old_w}x{old_h}，当前 {new_w}x{new_h}；请重开采集序列",
                old_w=int(cur[0]), old_h=int(cur[1]), new_w=w, new_h=h))
        other_key = "B" if self.active_stage == "A" else "A"
        other = self._stage_resolution.get(other_key)
        if other is not None and (int(other[0]), int(other[1])) != (w, h):
            raise ValueError(i18n.tf(
                "A/B 两段图像分辨率不一致：另一段 {other_w}x{other_h}，当前 {new_w}x{new_h}；请使用与另一段相同的采集分辨率",
                other_w=int(other[0]), other_h=int(other[1]), new_w=w, new_h=h))
        return (w, h)

    def capture(self, frame, file_name: str | None = None) -> dict:
        """保存一帧；失败不推进 k，成功立即进入待移动。

        首站（k=0）不需要 Δd，offset=0；后续站位必须先锁定正 Δd，
        否则 k×step 无法确定，拒绝拍摄。
        """
        if self.awaiting_move:
            raise RuntimeError("当前已处于待移动，请先确认已后移")
        if self.status != "待拍摄":
            raise RuntimeError("当前状态不允许拍摄")
        if self.step_mm is None and self.current_k != 0:
            raise RuntimeError("请先填写并锁定 Δd 再拍第 1 站之后")
        frame_res = self._check_frame_resolution(frame)
        stage_dir = self.root / ("left" if self.active_stage == "A" else "board_b")
        stage_dir.mkdir(parents=True, exist_ok=True)
        name = file_name or f"shot_{self.current_k}.png"
        path = stage_dir / name
        ok = False
        try:
            ok = bool(cv2.imwrite(str(path), frame))
        except Exception:
            ok = False
        if not ok:
            raise OSError(f"保存原图失败：{path}")
        self._stage_resolution[self.active_stage] = frame_res
        offset_mm = 0.0 if self.step_mm is None else float(self.current_k * self.step_mm)
        rec = {"position_index": self.current_k,
               "offset_mm": offset_mm,
               "file": path.relative_to(self.root).as_posix(),
               "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "status": "pending_check", "detection_mode": "pending",
               "history": []}
        self.frames[self.active_stage].append(rec)
        self.awaiting_move = True
        self.status = "待移动"
        self.save_draft()
        return rec

    def confirm_move(self) -> int:
        if not self.awaiting_move:
            raise RuntimeError("只有拍摄后确认移动才可推进位置")
        self.awaiting_move = False
        self.current_k += 1
        self.status = "待拍摄"
        self.save_draft()
        return self.current_k

    def reshoot(self, frame) -> dict:
        """在同一 k 重拍；旧原图软移备份，k 不变。"""
        self._check_frame_resolution(frame)
        stage_dir = self.root / ("left" if self.active_stage == "A" else "board_b")
        stage_dir.mkdir(parents=True, exist_ok=True)
        backup_dir = self.root / "history" / f"k_{self.current_k}_{self.active_stage}"
        backup_dir.mkdir(parents=True, exist_ok=True)
        old = stage_dir / f"shot_{self.current_k}.png"
        if old.exists():
            dst = backup_dir / f"{int(time.time()*1000)}_{old.name}"
            shutil.move(str(old), str(dst))
            self.history.append({"stage": self.active_stage,
                                 "position_index": self.current_k,
                                 "old_file": dst.relative_to(self.root).as_posix()})
        self.frames[self.active_stage] = [
            r for r in self.frames[self.active_stage]
            if int(r.get("position_index", -1)) != self.current_k]
        self.awaiting_move = False
        self.status = "待拍摄"
        rec = self.capture(frame, f"shot_{self.current_k}.png")
        rec["history"] = list(self.history)
        self.save_draft()
        return rec

    def end_stage(self) -> str:
        self.status = "本段已结束"
        self.awaiting_move = False
        self.save_draft()
        return self.active_stage

    def start_b(self, confirmed_reset_and_rotate: bool = False) -> None:
        if not confirmed_reset_and_rotate:
            raise RuntimeError("请先确认复位 k=0 并绕板中心中轴旋转 90°")
        if self.active_stage != "A":
            raise RuntimeError("B 段只能显式开始一次")
        self.active_stage = "B"
        self.current_k = 0
        self.awaiting_move = False
        self.status = "待拍摄"
        self.save_draft()

    def save_draft(self) -> Path:
        stages = {}
        for name, camera in (("A", self.camera_left), ("B", self.camera_right)):
            stage_frames = []
            for r in self.frames[name]:
                try:
                    corner_count = max(0, int(r.get("corner_count") or 0))
                except (TypeError, ValueError):
                    corner_count = 0
                grid_shape = None
                gs = r.get("grid_shape")
                if isinstance(gs, (list, tuple)) and len(gs) == 2:
                    try:
                        gi, gj = int(gs[0]), int(gs[1])
                        if gi > 0 and gj > 0:
                            grid_shape = (gi, gj)
                    except (TypeError, ValueError):
                        grid_shape = None
                stage_frames.append(Device90Frame(
                    position_index=int(r["position_index"]),
                    offset_mm=float(r["offset_mm"]), file=r["file"],
                    captured_at=r.get("captured_at"), status=r.get("status", "pending_check"),
                    detection_mode=r.get("detection_mode", "pending"),
                    corner_count=corner_count, grid_shape=grid_shape,
                    history=list(r.get("history") or [])))
            stages[name] = Device90Stage(camera=camera, frames=stage_frames,
                                         resolution=self._stage_resolution.get(name))
        session = Device90Session(
            step_mm=(float(self.step_mm) if self.step_mm is not None else None),
            motion_axis_device="perpendicular_back",
            origin_marker="bottom_line_shift",
            rotation_axis=self.rotation_axis,
            rotation_angle_deg=float(self.rotation_angle_deg),
            board=self.board, stages=stages,
            origin_shift_mm=float(self.origin_shift_mm),
            rail_mode="perpendicular_back",
            source_path=self._draft_path,
            active_stage=self.active_stage, current_k=self.current_k,
            awaiting_move=self.awaiting_move, status="draft", history=self.history)
        return write_device90_draft(self._draft_path, session)

    def resume(self) -> bool:
        try:
            session = load_device90_draft(self._draft_path)
        except Exception:
            return False
        self.board = dict(session.board)
        self.rotation_axis = str(session.rotation_axis or "y").strip().lower() or "y"
        self.rotation_angle_deg = float(session.rotation_angle_deg or 90.0)
        self.origin_shift_mm = float(getattr(session, "origin_shift_mm", 0.0))
        self.step_mm = (float(session.step_mm)
                        if session.step_mm is not None and session.step_mm > 0 else None)
        self.active_stage = session.active_stage
        self.current_k = int(session.current_k)
        self.awaiting_move = bool(session.awaiting_move)
        self.status = "待移动" if self.awaiting_move else "待拍摄"
        self.history = list(session.history)
        for name in ("A", "B"):
            st = session.stages[name]
            self._stage_resolution[name] = (
                (int(st.resolution[0]), int(st.resolution[1]))
                if st.resolution is not None else None)
            self.frames[name] = [{
                "position_index": f.position_index, "offset_mm": f.offset_mm,
                "file": f.file, "captured_at": f.captured_at,
                "status": f.status, "detection_mode": f.detection_mode,
                "corner_count": int(f.corner_count),
                "grid_shape": (list(f.grid_shape) if f.grid_shape is not None else None),
                "history": list(f.history)} for f in st.frames]
        return True


class Device90CaptureDialog(tk.Toplevel):
    """Tk 独立原始手动逐张采集窗。"""

    def __init__(self, parent, session_dir: str | Path, left: str | int = "left",
                 right: str | int = "right", board: BoardSpec | None = None,
                 camera_index_left=None, camera_index_right=None,
                 rotation_axis: str = "y",
                 rotation_angle_deg: float = 90.0,
                 origin_shift_mm: float = 0.0,
                 on_origin_shift_changed=None):
        super().__init__(parent)
        self.title(i18n.t("中轴90°独立逐张采集"))
        self.configure(bg="#f6f7fb")
        self.resizable(True, True)
        self.session_dir = Path(session_dir)
        self.board_spec = board or BoardSpec(cols=8, rows=5, square_mm=15.0)
        self.camera_left, self.camera_right = left, right
        self.on_origin_shift_changed = on_origin_shift_changed
        self.controller = Device90CaptureController(
            self.session_dir, board={"cols": self.board_spec.cols,
                                     "rows": self.board_spec.rows,
                                     "square_mm": self.board_spec.square_mm},
            camera_left=str(left), camera_right=str(right),
            rotation_axis=rotation_axis,
            rotation_angle_deg=rotation_angle_deg,
            origin_shift_mm=origin_shift_mm)
        if self.controller.resume():
            self.board_spec = BoardSpec(cols=int(self.controller.board["cols"]),
                                        rows=int(self.controller.board["rows"]),
                                        square_mm=float(self.controller.board["square_mm"]))
        self._sources = {"A": None, "B": None}
        self._reader_lock = threading.Lock()
        self._reader_stop = None
        self._reader_thread = None
        self._latest_frame = None
        self._preview_error = ""
        self._display_error = ""
        # 预览代次：每次 _open_preview() 递增，旧代次线程的帧/错误一律丢弃。
        self._preview_gen = 0
        self._connecting = False
        self._last_preview_error = ""
        self._preview_timer = None
        self._check_queue: queue.Queue = queue.Queue()
        self._check_timer = None
        self._check_pending = 0
        self._closed = False
        self._online_values = None
        self._running = False
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.bind("<Destroy>", self._on_destroy, add="+")
        self._build()
        self._open_preview()

    def _alive(self) -> bool:
        if getattr(self, "_closed", False):
            return False
        try:
            return bool(self.winfo_exists())
        except tk.TclError:
            return False

    def _cleanup(self) -> None:
        self._closed = True
        for attr in ("_preview_timer", "_check_timer"):
            _cancel_after(self, attr)
        try:
            self._stop_reader()
        except Exception:                                  # noqa: BLE001
            pass

    def _on_destroy(self, event=None) -> None:
        if event is not None and getattr(event, "widget", None) is not self:
            return
        self._cleanup()

    def destroy(self):
        """关窗可靠释放两路 USB 相机句柄（默认 Tk destroy 不碰它们）。"""
        self._cleanup()
        try:
            super().destroy()
        except tk.TclError:
            pass

    def _build(self):
        root = ttk.Frame(self, padding=12)
        root.pack(fill="both", expand=True)
        left = ttk.Frame(root)
        left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(root)
        right.pack(side="right", fill="y", padx=(12, 0))

        canvas = tk.Canvas(left, width=560, height=360, bg="#10131a", highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        self.preview = canvas
        self.preview.bind("<Configure>", self._on_preview_configure)
        self.camera_var = tk.StringVar()
        camera_row = ttk.Frame(left)
        camera_row.pack(fill="x")
        ttk.Label(camera_row, text=i18n.t("选择相机")).pack(side="left")
        self.camera_select = ttk.Combobox(camera_row, textvariable=self.camera_var,
                                          state="readonly")
        self.camera_select.pack(side="left", fill="x", expand=True)
        self.camera_select.bind("<<ComboboxSelected>>", self._camera_changed)
        ttk.Button(camera_row, text=i18n.t("重连相机"), command=self._open_preview).pack(side="left")

        ttk.Label(right, text=i18n.t("装置方向示意")).pack(anchor="w")
        fig = tk.Canvas(right, width=280, height=180, bg="white", highlightthickness=1,
                        highlightbackground="#cbd5e1")
        fig.pack(pady=(4, 8))
        # A 板（左，正对 A 相机）与其机械原点 / 中轴
        fig.create_rectangle(18, 58, 86, 116, fill="#e0e7ff", outline="#4f46e5", width=2)
        fig.create_line(52, 50, 52, 124, dash=(3, 2), fill="#6366f1")
        fig.create_oval(48, 112, 56, 120, fill="#b45309", outline="")
        fig.create_text(52, 134, text=i18n.t("A 原点 k=0"), font=("TkDefaultFont", 8))
        # A 原点沿棋盘底线偏移到 B 原点
        fig.create_line(56, 116, 146, 116, arrow="last", width=2, fill="#b45309")
        fig.create_text(104, 104, text=i18n.t("沿底线偏移"), font=("TkDefaultFont", 8))
        # B 板（绕中轴旋转后的竖向板）与 B 原点
        fig.create_rectangle(168, 50, 196, 116, fill="#d1fae5", outline="#047857", width=2)
        fig.create_oval(142, 112, 150, 120, fill="#047857", outline="")
        fig.create_text(190, 134, text=i18n.t("B 原点 k=0"), font=("TkDefaultFont", 8))
        # 绕板中轴旋转 90°
        fig.create_arc(106, 38, 162, 98, start=20, extent=140, style="arc",
                       outline="#7c3aed", width=2)
        fig.create_text(108, 14, text=i18n.t("绕中轴旋转 90°"), anchor="w",
                        font=("TkDefaultFont", 8))
        # A/B 各自沿相机法向 (+Δd) 后移
        fig.create_line(52, 58, 52, 24, arrow="last", width=2, fill="#2563eb")
        fig.create_text(18, 26, text=i18n.t("A 后移 +Δd"), anchor="w",
                        font=("TkDefaultFont", 8))
        fig.create_line(196, 80, 246, 80, arrow="last", width=2, fill="#2563eb")
        fig.create_text(246, 98, text=i18n.t("B 后移 +Δd"), anchor="e",
                        font=("TkDefaultFont", 8))
        fig.create_text(140, 170, text=i18n.t("A/B 各沿各自相机方向后移 +Δd"),
                        font=("TkDefaultFont", 8))

        self.step_var = tk.StringVar(value=str(self.controller.step_mm or ""))
        row = ttk.Frame(right)
        row.pack(fill="x", pady=(4, 4))
        ttk.Label(row, text=i18n.t("每次后移距离 Δd (mm)")).pack(side="left")
        self.step_entry = ttk.Entry(row, textvariable=self.step_var, width=10)
        self.step_entry.pack(side="left", padx=(6, 0))

        self.origin_shift_var = tk.StringVar(
            value=f"{float(self.controller.origin_shift_mm):g}")
        shift_row = ttk.Frame(right)
        shift_row.pack(fill="x", pady=(0, 2))
        ttk.Label(shift_row, text=i18n.t("底线原点偏移 (mm)")).pack(side="left")
        self.origin_shift_entry = ttk.Entry(
            shift_row, textvariable=self.origin_shift_var, width=10)
        self.origin_shift_entry.pack(side="left", padx=(6, 0))
        ttk.Label(right, text=i18n.t("A原点沿底线→B原点（右+/左-）"),
                  foreground="#64748b", wraplength=280).pack(anchor="w", pady=(0, 8))

        self.status_var = tk.StringVar()
        self.current_var = tk.StringVar()
        ttk.Label(right, textvariable=self.current_var, font=("TkDefaultFont", 11, "bold"), wraplength=280).pack(anchor="w")
        ttk.Label(right, textvariable=self.status_var, foreground="#b45309", wraplength=280).pack(anchor="w", pady=(4, 8))

        # 用 command 而不是 <Button-1> 绑定：禁用状态下点按不该触发拍摄。
        self.capture_btn = ttk.Button(right, text=i18n.t("拍摄这一张"),
                                      command=self.capture_one)
        self.capture_btn.pack(fill="x", pady=2)
        self.bind("<space>", self._on_space)
        self.move_btn = ttk.Button(right, text=i18n.t("已后移，继续"), command=self.confirm_move)
        self.move_btn.pack(fill="x", pady=2)
        self.reshoot_btn = ttk.Button(right, text=i18n.t("重拍这一张"), command=self.reshoot_one)
        self.reshoot_btn.pack(fill="x", pady=2)
        self.end_btn = ttk.Button(right, text=i18n.t("结束本段"), command=self.end_stage)
        self.end_btn.pack(fill="x", pady=2)
        self.b_btn = ttk.Button(right, text=i18n.t("开始 B 段（右相机）"), command=self.start_b)
        self.b_btn.pack(fill="x", pady=2)
        self.new_seq_btn = ttk.Button(right, text=i18n.t("新建采集序列"),
                                      command=self.new_sequence)
        self.new_seq_btn.pack(fill="x", pady=2)

        ttk.Label(right, text=i18n.t("站位与质检")).pack(anchor="w", pady=(10, 2))
        self.thumb_list = tk.Listbox(right, height=8, width=38)
        self.thumb_list.pack(fill="x")
        self.summary_var = tk.StringVar()
        ttk.Label(right, textvariable=self.summary_var, wraplength=280).pack(anchor="w", pady=(6, 0))
        self._refresh_ui()
        self._refresh_thumbs()

    def _on_space(self, event=None):
        """空格拍摄；在 Δd / 底线偏移输入框里按空格是编辑文本，必须忽略。"""
        if event is not None and event.widget in (
                self.step_entry, self.origin_shift_entry):
            return
        self.capture_one()

    def _notify_origin_shift(self, shift: float) -> None:
        cb = getattr(self, "on_origin_shift_changed", None)
        if cb is not None:
            try:
                cb(shift)
            except Exception:                              # noqa: BLE001
                pass

    def _clear_preview_error(self, *, connecting_text: str | None = None):
        """清掉上一次预览失败留下的三处痕迹：画布 / 状态条 / 摘要。

        带 ``connecting_text`` 表示重连：无条件回到正常状态条、清空摘要并画
        「正在连接」提示；不带则表示出帧恢复，只恢复仍能匹配旧错误的字段，
        避免覆盖用户在这期间写下的新摘要。
        """
        with self._reader_lock:
            self._preview_error = ""
        self._display_error = ""
        last = self._last_preview_error
        if last:
            if self.status_var.get() == last:
                self.status_var.set(i18n.t(self.controller.status))
            if self.summary_var.get() == last:
                self.summary_var.set("")
            self._last_preview_error = ""
        if connecting_text is not None:
            self.status_var.set(i18n.t(self.controller.status))
            self.summary_var.set("")
            self._last_preview_error = ""
            self._connecting = True
            cw, ch = self._preview_size()
            self.preview.delete("all")
            self.preview.create_text(cw // 2, ch // 2, text=connecting_text,
                                     fill="#cbd5e1", width=max(240, cw - 40))
        else:
            self._connecting = False

    def _open_preview(self):
        if getattr(self, "_closed", False):
            return
        self._preview_gen += 1
        gen = self._preview_gen
        previous = self._reader_thread
        self._stop_reader()
        self._clear_preview_error(connecting_text=i18n.t("正在连接相机…"))
        stage = self.controller.active_stage
        camera = self.camera_left if stage == "A" else self.camera_right
        if stage == "A":
            self.controller.camera_left = str(camera)
        else:
            self.controller.camera_right = str(camera)
        self.camera_var.set(str(camera))
        self.camera_select.configure(values=(str(camera),))
        stop = threading.Event()
        self._reader_stop = stop
        self._reader_thread = threading.Thread(target=self._reader_loop,
                                                args=(camera, stage, stop, previous, gen), daemon=True)
        self._reader_thread.start()
        threading.Thread(target=self._list_online_cameras, daemon=True).start()
        if self._preview_timer is None:
            self._preview_tick()

    def _stop_reader(self):
        stop = getattr(self, "_reader_stop", None)
        if stop is not None:
            stop.set()
        self._reader_stop = None
        with getattr(self, "_reader_lock", threading.Lock()):
            self._latest_frame = None
        # The worker owns release; joining here would freeze Tk if a driver blocks.

    def _list_online_cameras(self):
        try:
            devices = camera_registry.list_devices()
            values = [f"#{d.order} {d.name}" for d in devices if d.present]
            with self._reader_lock:
                self._online_values = list(values)
            try:
                registry = camera_registry.load_registry()
                for role in ("left", "right", "main"):
                    if role in registry.roles and camera_registry.role_health(
                            role, reg=registry, devices=devices).status == "ok":
                        values.insert(0, role)
            except Exception:
                pass
            with self._reader_lock:
                self._online_values = list(values)
            try:
                from sphere_tracker import harvester_camera
                values.extend(f"GenTL · {d.serial}" for d in harvester_camera.list_devices()
                              if d.serial)
            except Exception:
                pass
        except Exception:
            values = []
        with self._reader_lock:
            self._online_values = values

    def _reader_loop(self, camera, stage, stop, previous, gen):
        src = None
        handle = register_action_start(i18n.tf("中轴采集预览：{camera}", camera=camera), owner="stereo_angled",
                                       source="device90", cancel_callback=lambda: (stop.set() or True))
        try:
            if previous is not None and previous.is_alive():
                previous.join()
            if stop.is_set():
                return
            if str(camera).startswith("GenTL · "):
                from sphere_tracker.harvester_camera import HarvesterSource
                src = HarvesterSource(serial=str(camera).split(" · ", 1)[1],
                                      width=0, height=0)
            else:
                src = open_camera_arg(camera, width=0, height=0)
            if stop.is_set():
                return
            self._sources[stage] = src
            while not stop.is_set():
                result = src.read()
                ok, frame = result[:2]
                if not ok or frame is None:
                    raise RuntimeError("相机没有返回画面")
                with self._reader_lock:
                    if not stop.is_set() and gen == self._preview_gen:
                        self._latest_frame = frame
        except Exception as exc:
            if not stop.is_set() and gen == self._preview_gen:
                with self._reader_lock:
                    self._preview_error = str(exc) or type(exc).__name__
        finally:
            _release_source(src)
            if self._sources.get(stage) is src:
                self._sources[stage] = None
            register_action_end(handle, status="完成")

    def _camera_changed(self, _event=None):
        camera = self.camera_var.get()
        if camera.startswith("#"):
            camera = camera[1:].split(" ", 1)[0]
        if self.controller.active_stage == "A":
            self.camera_left = camera
            self.controller.camera_left = camera
        else:
            self.camera_right = camera
            self.controller.camera_right = camera
        self._open_preview()

    def _preview_tick(self):
        self._preview_timer = None
        if not self._alive():
            return
        try:
            with self._reader_lock:
                values = self._online_values
                self._online_values = None
            if values is not None:
                current = self.camera_var.get()
                self.camera_select.configure(
                    values=tuple(dict.fromkeys((*values, current))))
            frame = self._frame()
            if frame is not None:
                try:
                    self._render_preview(frame)
                except Exception as exc:                   # noqa: BLE001
                    with self._reader_lock:
                        self._preview_error = str(exc) or type(exc).__name__
            with self._reader_lock:
                error = self._preview_error
                self._preview_error = ""
            if error:
                self._connecting = False
                self._last_preview_error = error
                self._display_error = error
                self._render_preview_error(error)
                self.status_var.set(error)
                self.summary_var.set(error)
            if self._alive():
                self._preview_timer = self.after(50, self._preview_tick)
        except tk.TclError:
            self._preview_timer = None

    def _preview_size(self):
        cw = max(1, int(self.preview.winfo_width()))
        ch = max(1, int(self.preview.winfo_height()))
        return (cw if cw > 1 else 560, ch if ch > 1 else 360)

    def _render_preview(self, frame):
        h, w = frame.shape[:2]
        cw, ch = self._preview_size()
        scale = min(cw / float(w), ch / float(h))
        shown = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))),
                           interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        self._preview_image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)))
        self.preview.delete("all")
        self.preview.create_image(cw // 2, ch // 2, image=self._preview_image, anchor="center")
        self._connecting = False
        # 真出图了：清掉之前失败写在状态条 / 摘要上的旧错误（画布刚被重画）。
        if self._display_error or self._last_preview_error:
            self._clear_preview_error()

    def _render_preview_error(self, error):
        cw, ch = self._preview_size()
        self.preview.delete("all")
        self.preview.create_text(cw // 2, ch // 2, text=error, fill="white",
                                 width=max(240, cw - 40))

    def _on_preview_configure(self, event=None):
        if self._display_error:
            self._render_preview_error(self._display_error)
            return
        frame = self._frame()
        if frame is not None:
            self._render_preview(frame)
        elif self._connecting:
            cw, ch = self._preview_size()
            self.preview.delete("all")
            self.preview.create_text(cw // 2, ch // 2, text=i18n.t("正在连接相机…"),
                                     fill="#cbd5e1", width=max(240, cw - 40))

    def _frame(self):
        with self._reader_lock:
            return None if self._latest_frame is None else self._latest_frame.copy()

    def _refresh_ui(self):
        if self.controller.status == "pending":
            self.controller.status = "待拍摄"
        stage = i18n.t("A 段" if self.controller.active_stage == "A" else "B 段")
        camera = i18n.t("左相机" if self.controller.active_stage == "A" else "右相机")
        k = self.controller.current_k
        step = self.controller.step_mm or 0.0
        self.current_var.set(i18n.tf("{stage}，{camera}，位置 k={k}，累计后移 {offset:.1f} mm",
                                     stage=stage, camera=camera, k=k, offset=k*step))
        self.status_var.set(i18n.t(self.controller.status))
        if self.controller.step_mm is not None:
            self.step_entry.configure(state="disabled")
        self.capture_btn.configure(state=("disabled" if self.controller.awaiting_move or self.controller.status != "待拍摄" else "!disabled"))
        self.move_btn.configure(state=("!disabled" if self.controller.awaiting_move else "disabled"))

    @_tracked_action(lambda: i18n.t("中轴采集：拍摄"))
    def capture_one(self, event=None):
        if self.controller.awaiting_move or self.controller.status != "待拍摄":
            return
        # 同步当前底线原点偏移到草稿（校验失败不拍摄，k 不变）。
        try:
            _shift = self.controller.set_origin_shift(self.origin_shift_var.get())
        except Exception as exc:
            self.summary_var.set(str(exc))
            return
        self._notify_origin_shift(_shift)
        # 首站（k=0）不需要 Δd，先拍 offset=0；第 1 站起必须在首拍后锁定正 Δd。
        if self.controller.step_mm is None and self.controller.current_k > 0:
            try:
                self.controller.lock_step(self.step_var.get())
            except Exception as exc:
                self.summary_var.set(str(exc))
                return
        frame = self._frame()
        if frame is None:
            self.summary_var.set(i18n.t("保存失败：当前没有可保存的相机原始帧，k 不变"))
            return
        try:
            rec = self.controller.capture(frame)
        except Exception as exc:
            self.summary_var.set(str(exc))
            return
        self._refresh_ui()
        self._start_check(rec)

    @staticmethod
    def _mode_text(rec: dict) -> str:
        mode = rec.get("detection_mode")
        if mode == "full_board":
            return i18n.t("整板可用")
        if mode == "partial_subgrid":
            return i18n.t("部分棋盘可用")
        if mode in (None, "", "pending"):
            return i18n.t("待质检")
        return i18n.t("无效-未检出")

    def _refresh_thumbs(self):
        """按 A/B + position_index 全量重刷：重拍不会在列表里留下重复的旧 k 行。"""
        self.thumb_list.delete(0, "end")
        for stage in ("A", "B"):
            for rec in sorted(self.controller.frames.get(stage, []),
                              key=lambda r: int(r.get("position_index", -1))):
                self.thumb_list.insert(
                    "end", f"{stage} k={rec['position_index']}  "
                           f"{self._mode_text(rec)}  {rec['file']}")

    def _start_check(self, rec: dict) -> None:
        self._check_pending += 1
        ctrl = self.controller
        threading.Thread(target=self._check_one, args=(rec, ctrl), daemon=True).start()
        if getattr(self, "_check_timer", None) is None:
            self._check_timer = self.after(40, self._poll_check_queue)

    def _poll_check_queue(self) -> None:
        self._check_timer = None
        if not self._alive():
            return
        try:
            while True:
                try:
                    ctrl, rec, result, mode = self._check_queue.get_nowait()
                except queue.Empty:
                    break
                self._check_pending = max(0, self._check_pending - 1)
                if ctrl is not None and ctrl is not self.controller:
                    continue
                rec.update(result)
                self._check_done(rec, mode)
                if not self._alive():
                    return
            if self._check_pending > 0 and self._alive():
                self._check_timer = self.after(40, self._poll_check_queue)
        except tk.TclError:
            self._check_timer = None

    def _check_one(self, rec, ctrl=None):
        path = self.session_dir / rec["file"]
        try:
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                result = {
                    "detection_mode": "none",
                    "corner_count": 0,
                    "status": "invalid",
                }
                mode = "无效-未检出"
            else:
                obs = detect_device90_board(gray, self.board_spec)
                result = {
                    "detection_mode": obs.detection_mode,
                    "corner_count": obs.corner_count,
                    "grid_shape": (list(obs.grid_shape)
                                   if obs.grid_shape is not None else None),
                    "status": ("ok" if obs.detection_mode == "full_board"
                               else "partial" if obs.detection_mode == "partial_subgrid"
                               else "invalid"),
                }
                note = str(getattr(obs, "note", "") or "")
                if note:
                    hist = list(rec.get("history") or [])
                    hist.append({"detector_note": note})
                    result["history"] = hist
                mode = {"full_board": "整板可用",
                        "partial_subgrid": "部分棋盘可用"}.get(obs.detection_mode,
                                                            "无效-未检出")
        except Exception:                               # noqa: BLE001
            result = {
                "detection_mode": "none",
                "corner_count": 0,
                "status": "invalid",
            }
            mode = "无效-未检出"
        self._check_queue.put((ctrl, rec, result, mode))

    def _check_done(self, rec, mode):
        if not self._alive():
            return
        # 异步质检结果必须原子写回 session.json，否则标定侧只看到 pending，
        # 用户在列表里看到的"可用"与会话里的记录对不上。
        try:
            self.controller.save_draft()
        except Exception as exc:                       # noqa: BLE001
            try:
                self.summary_var.set(str(exc))
            except tk.TclError:
                pass
            return
        try:
            self._refresh_thumbs()
            if mode == "部分棋盘可用":
                self.summary_var.set(i18n.t("若全为局部棋盘，面内原点有不确定性，不能声称确定板中心；可补拍整板锚定站。"))
            elif mode == "无效-未检出":
                self.summary_var.set(i18n.t("未检出棋盘；原图已保存，可在此同一 k 重拍，不会自动移动。"))
            else:
                self.summary_var.set(i18n.t("质检完成；原图已保存。"))
        except tk.TclError:
            pass

    @_tracked_action(lambda: i18n.t("中轴采集：确认后移"))
    def confirm_move(self):
        try:
            self.controller.confirm_move()
        except Exception as exc:
            self.summary_var.set(str(exc))
            return
        # 首拍后可能尚未锁定 Δd（step_mm=None），此时不能按 {step:g} 格式化；
        # 先提示用户填写 Δd，再拍第 1 站。
        step = self.controller.step_mm
        if step is None:
            self.summary_var.set(i18n.t("每次后移距离 Δd (mm)"))
        else:
            self.summary_var.set(i18n.tf("把板沿箭头后移 {step:g} mm，移动好后点“已后移，继续”",
                                         step=step))
        self._refresh_ui()

    @_tracked_action(lambda: i18n.t("中轴采集：重拍"))
    def reshoot_one(self):
        frame = self._frame()
        if frame is None:
            self.summary_var.set(i18n.t("重拍失败：当前没有可保存的相机原始帧，k 不变"))
            return
        try:
            rec = self.controller.reshoot(frame)
        except Exception as exc:
            self.summary_var.set(str(exc))
            return
        self._refresh_ui()
        self.summary_var.set(i18n.t("已重拍当前 k；旧原图已移入 history，k 未改变。"))
        self._start_check(rec)

    @_tracked_action(lambda: i18n.t("中轴采集：结束本段"))
    def end_stage(self):
        try:
            self.controller.end_stage()
        except Exception as exc:
            self.summary_var.set(str(exc))
            return
        # CameraSource 的释放方法是 .release()，不是 .close()；统一走 helper。
        self._stop_reader()
        self._refresh_ui()

    @_tracked_action(lambda: i18n.t("中轴采集：开始 B 段"))
    def start_b(self):
        try:
            shift = self.controller.set_origin_shift(self.origin_shift_var.get())
        except Exception as exc:
            self.summary_var.set(str(exc))
            return
        self._notify_origin_shift(shift)
        if not messagebox.askyesno(i18n.t("确认复位并旋转"), i18n.tf("已从 A 段机械原点沿棋盘底线移动 {shift:g} mm 到达 B 段机械原点 k=0，并绕中轴旋转 90°？后续 B 段沿右相机方向逐站后移。", shift=shift)):
            return
        # 切到 B 前先释放 A 的 USB 句柄，否则两台相机同时被占。
        self._stop_reader()
        try:
            self.controller.start_b(True)
        except Exception as exc:
            self.summary_var.set(str(exc))
            return
        self._open_preview()
        self._refresh_ui()

    @_tracked_action(lambda: i18n.t("中轴采集：新建序列"))
    def new_sequence(self):
        """清零并换到新目录：先释放旧相机 → 新建会话 → 解锁 Δd。"""
        if not messagebox.askyesno(
                i18n.t("确认新建采集序列"),
                i18n.t("新建后会换到新目录并解锁 Δd；旧序列的原图仍留在原目录。继续？")):
            return
        try:
            _shift = self.controller.validate_origin_shift(
                self.origin_shift_var.get())
        except Exception:                                  # noqa: BLE001
            _shift = float(self.controller.origin_shift_mm)
        self._stop_reader()
        try:
            d = new_chain_session(
                profile="", mode="angled",
                board={"cols": self.board_spec.cols, "rows": self.board_spec.rows,
                       "square": self.board_spec.square_mm},
                capture={})
        except Exception as exc:
            self.summary_var.set(str(exc))
            return
        self.session_dir = d["left"].parent
        self.controller = Device90CaptureController(
            self.session_dir,
            board={"cols": self.board_spec.cols, "rows": self.board_spec.rows,
                   "square_mm": self.board_spec.square_mm},
            camera_left=str(self.camera_left), camera_right=str(self.camera_right),
            rotation_axis=self.controller.rotation_axis,
            rotation_angle_deg=self.controller.rotation_angle_deg,
            origin_shift_mm=_shift)
        self.step_var.set("")
        self.step_entry.configure(state="normal")
        self.origin_shift_var.set(f"{_shift:g}")
        self._notify_origin_shift(_shift)
        self.thumb_list.delete(0, "end")
        self._refresh_ui()
        self.summary_var.set(i18n.tf("采集序列已新建：{name}",
                                     name=self.session_dir.name))
        self._open_preview()
