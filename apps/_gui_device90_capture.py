"""中轴 90° 独立原始逐张采集：纯状态机 + Tk 对话框。

此模块不调用 capture_board/capture_chain。保存动作只保存原始帧；棋盘质检异步、且不阻断保存。
"""

from __future__ import annotations

import base64
import shutil
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from pathlib import Path

import cv2

from apps import i18n
from apps._actions import new_chain_session
from sphere_tracker.sources import open_camera_arg
from calib.device90_session import (
    Device90Frame, Device90Session, Device90Stage,
    load_device90_draft, write_device90_draft,
)
from calib.board import BoardSpec
from calib.device90_calib import detect_device90_board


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


class Device90CaptureController:
    """无相机依赖的手动逐张状态机，可直接用于崩溃恢复测试。"""

    def __init__(self, root: str | Path, step_mm: float | None = None,
                 board: dict | None = None, camera_left: str = "left",
                 camera_right: str = "right"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.step_mm = float(step_mm) if step_mm is not None else None
        self.board = board or {"cols": 8, "rows": 5, "square_mm": 25.0}
        self.camera_left = camera_left
        self.camera_right = camera_right
        self.active_stage = "A"
        self.current_k = 0
        self.awaiting_move = False
        self.status = "pending"
        self.history: list[dict] = []
        self.frames: dict[str, list[dict]] = {"A": [], "B": []}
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

    def lock_step(self, step_mm: object) -> float:
        if self.step_mm is not None:
            raise RuntimeError("step_mm 已锁定，如需修改请新建采集序列")
        self.step_mm = self.validate_step(step_mm)
        self.status = "待拍摄"
        self.save_draft()
        return self.step_mm

    def capture(self, frame, file_name: str | None = None) -> dict:
        """保存一帧；失败不推进 k，成功立即进入待移动。"""
        if self.awaiting_move:
            raise RuntimeError("当前已处于待移动，请先确认已后移")
        if self.status != "待拍摄":
            raise RuntimeError("当前状态不允许拍摄")
        if self.step_mm is None:
            raise RuntimeError("请先填写并锁定 Δd")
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
        rec = {"position_index": self.current_k,
               "offset_mm": float(self.current_k * self.step_mm),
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
                stage_frames.append(Device90Frame(
                    position_index=int(r["position_index"]),
                    offset_mm=float(r["offset_mm"]), file=r["file"],
                    captured_at=r.get("captured_at"), status=r.get("status", "pending_check"),
                    detection_mode=r.get("detection_mode", "pending"),
                    history=list(r.get("history") or [])))
            stages[name] = Device90Stage(camera=camera, frames=stage_frames)
        session = Device90Session(
            step_mm=float(self.step_mm or 0.0), motion_axis_device="+rail_back",
            origin_marker="mechanical_zero", rotation_axis="y", rotation_angle_deg=90.0,
            board=self.board, stages=stages, source_path=self._draft_path,
            active_stage=self.active_stage, current_k=self.current_k,
            awaiting_move=self.awaiting_move, status="draft", history=self.history)
        return write_device90_draft(self._draft_path, session)

    def resume(self) -> bool:
        try:
            session = load_device90_draft(self._draft_path)
        except Exception:
            return False
        self.step_mm = float(session.step_mm) if session.step_mm > 0 else None
        self.active_stage = session.active_stage
        self.current_k = int(session.current_k)
        self.awaiting_move = bool(session.awaiting_move)
        self.status = "待移动" if self.awaiting_move else "待拍摄"
        self.history = list(session.history)
        for name in ("A", "B"):
            self.frames[name] = [{
                "position_index": f.position_index, "offset_mm": f.offset_mm,
                "file": f.file, "captured_at": f.captured_at,
                "status": f.status, "detection_mode": f.detection_mode,
                "history": list(f.history)} for f in session.stages[name].frames]
        return True


class Device90CaptureDialog(tk.Toplevel):
    """Tk 独立原始手动逐张采集窗。"""

    def __init__(self, parent, session_dir: str | Path, left: str | int = "left",
                 right: str | int = "right", board: BoardSpec | None = None,
                 camera_index_left=None, camera_index_right=None):
        super().__init__(parent)
        self.title(i18n.t("中轴90°独立逐张采集"))
        self.configure(bg="#f6f7fb")
        self.resizable(True, True)
        self.session_dir = Path(session_dir)
        self.board_spec = board or BoardSpec(cols=8, rows=5, square_mm=25.0)
        self.camera_left, self.camera_right = left, right
        self.controller = Device90CaptureController(
            self.session_dir, board={"cols": self.board_spec.cols,
                                     "rows": self.board_spec.rows,
                                     "square_mm": self.board_spec.square_mm},
            camera_left=str(left), camera_right=str(right))
        self.controller.resume()
        self._sources = {"A": None, "B": None}
        self._running = False
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self._build()
        self._open_preview()

    def destroy(self):
        """关窗可靠释放两路 USB 相机句柄（默认 Tk destroy 不碰它们）。"""
        for stage in ("A", "B"):
            src = getattr(self, "_sources", {}).pop(stage, None)
            _release_source(src)
        super().destroy()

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

        ttk.Label(right, text=i18n.t("装置方向示意")).pack(anchor="w")
        fig = tk.Canvas(right, width=280, height=180, bg="white", highlightthickness=1,
                        highlightbackground="#cbd5e1")
        fig.pack(pady=(4, 8))
        fig.create_rectangle(110, 60, 170, 120, fill="#818cf8", outline="#4f46e5", width=2)
        fig.create_line(140, 140, 140, 170, arrow="last", width=3)
        fig.create_text(140, 20, text=i18n.t("固定机械起点 k=0"))
        fig.create_text(210, 150, text=i18n.t("+Δd，沿导向轴向后"))
        fig.create_text(140, 175, text=i18n.t("A/B绕板中心中轴旋转90°"), font=("TkDefaultFont", 8))

        self.step_var = tk.StringVar(value=str(self.controller.step_mm or ""))
        row = ttk.Frame(right)
        row.pack(fill="x", pady=(4, 8))
        ttk.Label(row, text=i18n.t("每次后移距离 Δd (mm)")).pack(side="left")
        self.step_entry = ttk.Entry(row, textvariable=self.step_var, width=10)
        self.step_entry.pack(side="left", padx=(6, 0))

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

    def _on_space(self, event=None):
        """空格拍摄；在 Δd 输入框里按空格是编辑文本，必须忽略。"""
        if event is not None and event.widget is self.step_entry:
            return
        self.capture_one()

    def _open_preview(self):
        stage = self.controller.active_stage
        camera = self.camera_left if stage == "A" else self.camera_right
        # 新建序列 / 重开同一段前先释放旧句柄，避免 USB 相机被锁。
        old = self._sources.get(stage)
        if old is not None:
            _release_source(old)
        try:
            self._sources[stage] = open_camera_arg(camera)
        except Exception as exc:
            self._sources[stage] = None
            self.summary_var.set(i18n.tf("相机预览打开失败：{error}", error=type(exc).__name__))
        self.after(50, self._preview_tick)

    def _preview_tick(self):
        if not self.winfo_exists():
            return
        frame = self._frame()
        if frame is not None:
            try:
                h, w = frame.shape[:2]
                max_w, max_h = 560, 360
                scale = min(max_w / w, max_h / h, 1.0)
                shown = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
                ok, enc = cv2.imencode(".jpg", shown)
                if ok:
                    self._preview_image = tk.PhotoImage(data=base64.b64encode(enc.tobytes()).decode("ascii"))
                    self.preview.delete("all")
                    self.preview.create_image(max_w // 2, max_h // 2, image=self._preview_image, anchor="center")
            except Exception:
                pass
        self.after(50, self._preview_tick)

    def _frame(self):
        src = self._sources.get(self.controller.active_stage)
        if src is None:
            return None
        ok, frame = src.read()
        return frame if ok and frame is not None else None

    def _refresh_ui(self):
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

    def capture_one(self, event=None):
        if self.controller.awaiting_move:
            return
        if self.controller.step_mm is None:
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
        threading.Thread(target=self._check_one, args=(rec,), daemon=True).start()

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

    def _check_one(self, rec):
        path = self.session_dir / rec["file"]
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            rec["detection_mode"] = "none"
            rec["corner_count"] = 0
            rec["status"] = "invalid"
            mode = "无效-未检出"
        else:
            obs = detect_device90_board(gray, self.board_spec)
            rec["detection_mode"] = obs.detection_mode
            rec["corner_count"] = obs.corner_count
            rec["status"] = ("ok" if obs.detection_mode == "full_board"
                             else "partial" if obs.detection_mode == "partial_subgrid"
                             else "invalid")
            mode = {"full_board": "整板可用",
                    "partial_subgrid": "部分棋盘可用"}.get(obs.detection_mode,
                                                        "无效-未检出")
        self.after(0, lambda: self._check_done(rec, mode))

    def _check_done(self, rec, mode):
        # 异步质检结果必须原子写回 session.json，否则标定侧只看到 pending，
        # 用户在列表里看到的"可用"与会话里的记录对不上。
        try:
            self.controller.save_draft()
        except Exception as exc:                       # noqa: BLE001
            self.summary_var.set(str(exc))
            return
        self._refresh_thumbs()
        if mode == "部分棋盘可用":
            self.summary_var.set(i18n.t("若全为局部棋盘，面内原点有不确定性，不能声称确定板中心；可补拍整板锚定站。"))
        elif mode == "无效-未检出":
            self.summary_var.set(i18n.t("未检出棋盘；原图已保存，可在此同一 k 重拍，不会自动移动。"))
        else:
            self.summary_var.set(i18n.t("质检完成；原图已保存。"))

    def confirm_move(self):
        try:
            self.controller.confirm_move()
        except Exception as exc:
            self.summary_var.set(str(exc))
            return
        self.summary_var.set(i18n.tf("把板沿箭头后移 {step:g} mm，移动好后点“已后移，继续”",
                                     step=self.controller.step_mm))
        self._refresh_ui()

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
        threading.Thread(target=self._check_one, args=(rec,), daemon=True).start()

    def end_stage(self):
        try:
            self.controller.end_stage()
        except Exception as exc:
            self.summary_var.set(str(exc))
            return
        # CameraSource 的释放方法是 .release()，不是 .close()；统一走 helper。
        _release_source(self._sources.pop(self.controller.active_stage, None))
        self._refresh_ui()

    def start_b(self):
        if not messagebox.askyesno(i18n.t("确认复位并旋转"),
                                      i18n.t("已将装置复位至机械起点 k=0，并绕板中心中轴旋转 90°？")):
            return
        # 切到 B 前先释放 A 的 USB 句柄，否则两台相机同时被占。
        _release_source(self._sources.pop("A", None))
        try:
            self.controller.start_b(True)
        except Exception as exc:
            self.summary_var.set(str(exc))
            return
        self._open_preview()
        self._refresh_ui()

    def new_sequence(self):
        """清零并换到新目录：先释放旧相机 → 新建会话 → 解锁 Δd。"""
        if not messagebox.askyesno(
                i18n.t("确认新建采集序列"),
                i18n.t("新建后会换到新目录并解锁 Δd；旧序列的原图仍留在原目录。继续？")):
            return
        for stage in ("A", "B"):
            _release_source(self._sources.pop(stage, None))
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
            camera_left=str(self.camera_left), camera_right=str(self.camera_right))
        self.step_var.set("")
        self.step_entry.configure(state="normal")
        self.thumb_list.delete(0, "end")
        self._refresh_ui()
        self.summary_var.set(i18n.tf("采集序列已新建：{name}",
                                     name=self.session_dir.name))
        self._open_preview()
