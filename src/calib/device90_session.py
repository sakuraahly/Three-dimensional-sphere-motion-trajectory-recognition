"""中轴 90° 装置标定的 schema 2 会话数据契约（`device90.capture_schema = 2`）。

## 为什么独立成一个模块

schema 2 是「固定步距逐张采集」的新契约（见
`docs/planbooks/2026-12-06_中轴90度固定步距逐张采集_实施规格.md`），与旧的
`apps/_actions.py` 里那套 schema 1（单张 A/B + `z_mm`/`z_source` 绝对深度）**语义不兼容**。
两者并存、各自维护；本模块只认 schema 2，**绝不**把旧 schema 1 的 `z_mm` / `z_source`
自动转成 `step_mm`（那是「把用户输入的绝对深度误当成步距」的静默错误）。

## 数据形状

会话文件是一个 `session.json`，顶层含 ``device90`` 键：

.. code-block:: json

    {
      "device90": {
        "capture_schema": 2,
        "step_mm": 40.0,
        "motion_axis_device": "+rail_back",
        "origin_marker": "mechanical_zero",
        "rotation_axis": "y",
        "rotation_angle_deg": 90.0,
        "board": {"cols": 8, "rows": 5, "square_mm": 25.0},
        "stages": {
          "A": {"camera": "left", "camera_id": "…", "resolution": [1280, 720],
                "frames": [{"position_index": 0, "offset_mm": 0.0, "file": "left/shot_0.png",
                            "captured_at": "…", "status": "ok",
                            "detection_mode": "full_board", "corner_count": 40,
                            "grid_shape": [5, 8], "history": []}]},
          "B": {"camera": "right", "camera_id": "…", "resolution": [1280, 720],
                "frames": [{"position_index": 0, "offset_mm": 0.0, "file": "board_b/shot_0.png",
                            "captured_at": "…", "status": "ok",
                            "detection_mode": "full_board", "corner_count": 40,
                            "grid_shape": [5, 8], "history": []}]}
        }
      }
    }

强制校验（:func:`load_device90_session` 全做，失败抛 :class:`Device90SessionError`）：

- ``capture_schema`` 必须等于 2；
- ``offset_mm`` 必须等于 ``position_index * step_mm``（容差 1e-3 mm）；
- 旧 schema 1 的 ``z_mm`` / ``z_source`` **出现在任何位置一律拒收**（不许自动转换）；
- A/B 两段都必须存在且 `position_index` 集合相等（同 `k` 配对）；
- 帧表非空、无重复 `position_index`；`step_mm` 正数有限；`rotation_axis ∈ {x, y}`、
  `rotation_angle_deg` 有限非零；`board` 规格合法；A/B `resolution` 一致。

写入（:func:`write_device90_session`）原子化：同目录临时文件 + `os.replace`。
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "CAPTURE_SCHEMA",
    "Device90SessionError",
    "Device90Frame",
    "Device90Stage",
    "Device90Session",
    "load_device90_session",
    "write_device90_session",
    "write_device90_draft",
    "load_device90_draft",
]

CAPTURE_SCHEMA = 2

#: ``offset_mm == position_index * step_mm`` 的容差（毫米）。浮点往返误差远小于此。
_OFFSET_TOL_MM = 1e-3

_SCHEMA1_KEYS = ("z_mm", "z_source")


class Device90SessionError(ValueError):
    """schema 2 会话读取 / 校验失败。"""


@dataclass
class Device90Frame:
    """一站位的单帧记录。``file`` 相对会话目录。"""

    position_index: int
    offset_mm: float
    file: str
    captured_at: str | None = None
    status: str = "ok"
    detection_mode: str = "pending"
    corner_count: int = 0
    grid_shape: tuple[int, int] | None = None
    history: list = field(default_factory=list)


@dataclass
class Device90Stage:
    """A / B 其中一段。"""

    camera: str
    camera_id: str | None = None
    resolution: tuple[int, int] | None = None
    frames: list[Device90Frame] = field(default_factory=list)


@dataclass
class Device90Session:
    """一次固定步距采集序列的规范化视图。"""

    step_mm: float
    motion_axis_device: str
    origin_marker: str
    rotation_axis: str
    rotation_angle_deg: float
    board: dict
    stages: dict[str, Device90Stage]
    source_path: Path | None = None
    raw: dict = field(default_factory=dict)
    active_stage: str = "A"
    current_k: int = 0
    awaiting_move: bool = False
    status: str = "draft"
    detection_mode: str = "pending"
    history: list = field(default_factory=list)

    # ---- 便捷访问 ---------------------------------------------------------
    @property
    def board_spec(self):
        """由 ``board`` 段构造 `BoardSpec`（延迟 import，避免循环）。"""
        from .board import BoardSpec

        b = self.board
        return BoardSpec(cols=int(b["cols"]), rows=int(b["rows"]),
                         square_mm=float(b["square_mm"]))

    @property
    def position_indices(self) -> list[int]:
        """A/B 共有的站位编号，升序。"""
        idx = {f.position_index for f in self.stages["A"].frames}
        return sorted(idx)

    def frame_of(self, stage: str, position_index: int) -> Device90Frame:
        """某段某站位的帧；不存在抛 `Device90SessionError`。"""
        for f in self.stages[stage].frames:
            if f.position_index == position_index:
                return f
        raise Device90SessionError(
            f"stage {stage} 缺 position_index={position_index} 的帧")


def _is_finite_nonzero(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value)) and float(value) != 0.0


def _is_positive_finite(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value)) and float(value) > 0.0


def _reject_schema1(node: object, where: str) -> None:
    """递归检查旧 schema 1 的 `z_mm` / `z_source`，出现即拒收。"""
    if isinstance(node, dict):
        for key in _SCHEMA1_KEYS:
            if key in node:
                raise Device90SessionError(
                    f"{where} 含旧 schema 1 字段 {key!r}："
                    f"绝对深度不能自动转成 step_mm，请用 schema 2 重新采集")
        for k, v in node.items():
            _reject_schema1(v, f"{where}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _reject_schema1(v, f"{where}[{i}]")


def _parse_frame(raw: dict, step_mm: float, where: str) -> Device90Frame:
    if not isinstance(raw, dict):
        raise Device90SessionError(f"{where} 帧记录必须是对象")
    try:
        position_index = int(raw["position_index"])
    except (KeyError, TypeError, ValueError):
        raise Device90SessionError(f"{where} 缺合法的 position_index") from None
    try:
        offset_mm = float(raw.get("offset_mm"))
    except (TypeError, ValueError):
        raise Device90SessionError(f"{where} 缺合法的 offset_mm") from None
    file = raw.get("file")
    if not isinstance(file, str) or not file.strip():
        raise Device90SessionError(f"{where} 缺合法的 file（相对会话目录路径）")
    if abs(offset_mm - position_index * step_mm) > _OFFSET_TOL_MM:
        raise Device90SessionError(
            f"{where} offset_mm={offset_mm:g} 与 position_index*step_mm="
            f"{position_index * step_mm:g} 不一致（应严格等于）")
    grid = raw.get("grid_shape")
    grid_shape = None
    if grid is not None:
        try:
            grid_shape = (int(grid[0]), int(grid[1]))
        except (TypeError, ValueError, IndexError):
            raise Device90SessionError(f"{where} grid_shape 非法：{grid!r}") from None
    return Device90Frame(
        position_index=position_index,
        offset_mm=offset_mm,
        file=file,
        captured_at=raw.get("captured_at"),
        status=str(raw.get("status") or "ok"),
        detection_mode=str(raw.get("detection_mode") or "pending"),
        corner_count=int(raw.get("corner_count") or 0),
        grid_shape=grid_shape,
        history=list(raw.get("history") or []),
    )


def _parse_stage(raw: object, step_mm: float, where: str, allow_incomplete: bool = False) -> Device90Stage:
    if not isinstance(raw, dict):
        raise Device90SessionError(f"{where} 段记录必须是对象")
    camera = raw.get("camera")
    if not isinstance(camera, str) or not camera.strip():
        raise Device90SessionError(f"{where} 缺合法的 camera")
    resolution = None
    res = raw.get("resolution")
    if res is not None:
        try:
            resolution = (int(res[0]), int(res[1]))
        except (TypeError, ValueError, IndexError):
            raise Device90SessionError(f"{where} resolution 非法：{res!r}") from None
    frames_raw = raw.get("frames")
    if not isinstance(frames_raw, list):
        raise Device90SessionError(f"{where} 缺 frames 列表")
    if not frames_raw and not allow_incomplete:
        raise Device90SessionError(f"{where} 缺非空 frames 列表")
    frames = [_parse_frame(f, step_mm, f"{where}.frames[{i}]")
              for i, f in enumerate(frames_raw)]
    seen: set[int] = set()
    for f in frames:
        if f.position_index in seen:
            raise Device90SessionError(
                f"{where} position_index={f.position_index} 重复（同站位当不同站）")
        seen.add(f.position_index)
    return Device90Stage(
        camera=camera,
        camera_id=raw.get("camera_id"),
        resolution=resolution,
        frames=frames,
    )


def validate_session(session: Device90Session, allow_incomplete: bool = False) -> None:
    """对已解析的 `Device90Session` 做跨字段校验（A/B 配对、尺寸一致等）。"""
    if not _is_positive_finite(session.step_mm):
        raise Device90SessionError(f"step_mm 必须是正有限数，收到 {session.step_mm!r}")
    if session.rotation_axis not in ("x", "y"):
        raise Device90SessionError(
            f"rotation_axis 只能是 'x' 或 'y'，收到 {session.rotation_axis!r}")
    if not _is_finite_nonzero(session.rotation_angle_deg):
        raise Device90SessionError(
            f"rotation_angle_deg 必须有限非零，收到 {session.rotation_angle_deg!r}")

    if "A" not in session.stages or "B" not in session.stages:
        raise Device90SessionError("schema 2 会话必须同时含 stages.A 与 stages.B")
    stage_a, stage_b = session.stages["A"], session.stages["B"]
    idx_a = {f.position_index for f in stage_a.frames}
    idx_b = {f.position_index for f in stage_b.frames}
    if idx_a != idx_b and not allow_incomplete:
        raise Device90SessionError(
            f"A/B 站位不配对：A 有 {sorted(idx_a)}，B 有 {sorted(idx_b)}；"
            f"同一 k 必须是同一机械站位")
    if not idx_a and not allow_incomplete:
        raise Device90SessionError("A/B 都没有任何站位帧")

    if stage_a.resolution is not None and stage_b.resolution is not None \
            and stage_a.resolution != stage_b.resolution:
        raise Device90SessionError(
            f"A/B resolution 不一致：{stage_a.resolution} vs {stage_b.resolution}")


def load_device90_session(path: str | Path, allow_incomplete: bool = False) -> Device90Session:
    """读取并校验一份 schema 2 会话。任何不一致都抛 `Device90SessionError`。"""
    p = Path(path)
    if not p.is_file():
        raise Device90SessionError(f"找不到会话文件：{p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise Device90SessionError(f"会话 JSON 解析失败（{exc}）：{p}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("device90"), dict):
        raise Device90SessionError(f"会话缺少顶层 device90 对象：{p}")

    dev = data["device90"]
    _reject_schema1(dev, f"{p.name}.device90")
    schema = dev.get("capture_schema")
    if schema != CAPTURE_SCHEMA:
        raise Device90SessionError(
            f"capture_schema 必须是 {CAPTURE_SCHEMA}（收到 {schema!r}）；"
            f"旧 schema 1 会话不能用本入口处理")

    step_mm = dev.get("step_mm")
    if not _is_positive_finite(step_mm):
        raise Device90SessionError(f"step_mm 必须正有限，收到 {step_mm!r}")
    step_mm = float(step_mm)

    board = dev.get("board")
    if not isinstance(board, dict) or not all(k in board for k in ("cols", "rows", "square_mm")):
        raise Device90SessionError("device90.board 缺 cols/rows/square_mm")

    stages_raw = dev.get("stages")
    if not isinstance(stages_raw, dict):
        raise Device90SessionError("device90.stages 必须是对象")
    stages = {name: _parse_stage(stages_raw.get(name), step_mm,
                                  f"device90.stages.{name}", allow_incomplete)
              for name in ("A", "B")}

    session = Device90Session(
        step_mm=step_mm,
        motion_axis_device=str(dev.get("motion_axis_device") or ""),
        origin_marker=str(dev.get("origin_marker") or ""),
        rotation_axis=str(dev.get("rotation_axis") or ""),
        rotation_angle_deg=float(dev.get("rotation_angle_deg") or 0.0),
        board=board,
        stages=stages,
        source_path=p,
        raw=data,
        active_stage=str(dev.get("active_stage") or "A"),
        current_k=int(dev.get("current_k") or 0),
        awaiting_move=bool(dev.get("awaiting_move", False)),
        status=str(dev.get("status") or "draft"),
        detection_mode=str(dev.get("detection_mode") or "pending"),
        history=list(dev.get("history") or []),
    )
    validate_session(session, allow_incomplete=allow_incomplete)
    return session


def _frame_to_dict(f: Device90Frame) -> dict:
    out: dict = {
        "position_index": int(f.position_index),
        "offset_mm": float(f.offset_mm),
        "file": f.file,
        "status": f.status,
        "detection_mode": f.detection_mode,
        "corner_count": int(f.corner_count),
        "history": list(f.history),
    }
    if f.captured_at is not None:
        out["captured_at"] = f.captured_at
    if f.grid_shape is not None:
        out["grid_shape"] = [int(f.grid_shape[0]), int(f.grid_shape[1])]
    return out


def session_to_dict(session: Device90Session) -> dict:
    """把 `Device90Session` 序列化成可落盘的完整 JSON（含顶层 `device90` 键）。"""
    stages = {}
    for name, st in session.stages.items():
        stages[name] = {
            "camera": st.camera,
            "frames": [_frame_to_dict(f) for f in st.frames],
        }
        if st.camera_id is not None:
            stages[name]["camera_id"] = st.camera_id
        if st.resolution is not None:
            stages[name]["resolution"] = [int(st.resolution[0]), int(st.resolution[1])]
    return {
        "device90": {
            "capture_schema": CAPTURE_SCHEMA,
            "step_mm": float(session.step_mm),
            "motion_axis_device": session.motion_axis_device,
            "origin_marker": session.origin_marker,
            "rotation_axis": session.rotation_axis,
            "rotation_angle_deg": float(session.rotation_angle_deg),
            "board": dict(session.board),
            "active_stage": session.active_stage,
            "current_k": int(session.current_k),
            "awaiting_move": bool(session.awaiting_move),
            "status": session.status,
            "detection_mode": session.detection_mode,
            "history": list(session.history),
            "stages": stages,
        }
    }


def write_device90_draft(path: str | Path, session: Device90Session) -> Path:
    """原子写入进行中的 schema 2 草稿；允许空段和未配对段。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    session.status = "draft"
    payload = session_to_dict(session)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return p


def load_device90_draft(path: str | Path) -> Device90Session:
    """读取草稿，允许不完整；不会把草稿当正式会话放行。"""
    return load_device90_session(path, allow_incomplete=True)


def write_device90_session(path: str | Path, session: Device90Session) -> Path:
    """原子写入 schema 2 会话：同目录临时文件 + `os.replace`。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = session_to_dict(session)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return p
