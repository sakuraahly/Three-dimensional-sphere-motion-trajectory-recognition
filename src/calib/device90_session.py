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
        "origin_shift_mm": 0.0,
        "rail_mode": "perpendicular_back",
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
- ``offset_mm`` 必须等于 ``position_index * step_mm``（容差 1e-3 mm）；草稿未锁
  ``step_mm``（``None``）时只允许首站 ``position_index=0``、``offset_mm=0``；
- 旧 schema 1 的 ``z_mm`` / ``z_source`` **出现在任何位置一律拒收**（不许自动转换）；
- A/B 两段都必须存在且 `position_index` 集合相等（同 `k` 配对）；
- 帧表非空、无重复 `position_index`；完整会话要求 ``step_mm`` 正数有限且至少 2 个
  不同站位；草稿（:func:`load_device90_draft`）允许 ``step_mm=None`` 与不完整；
- `rotation_axis ∈ {x, y}`、
  `rotation_angle_deg` 有限非零；`origin_shift_mm` 为有限数字（正/负/0 均可，
  不能是 bool/NaN/Inf）；`rail_mode ∈ {perpendicular_back, shared}`；
  `board` 规格合法；A/B `resolution` 一致。

写入（:func:`write_device90_session`）原子化：同目录临时文件 + `os.replace`。
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from sphere_tracker.config import decode_text_compat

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
    """一次固定步距采集序列的规范化视图。

    ``step_mm`` 在草稿阶段（首拍后、尚未锁定）可以为 ``None``；完整会话必须为正数。
    """

    step_mm: float | None
    motion_axis_device: str
    origin_marker: str
    rotation_axis: str
    rotation_angle_deg: float
    board: dict
    stages: dict[str, Device90Stage]
    origin_shift_mm: float = 0.0
    rail_mode: str = "perpendicular_back"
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
        st = self.stages.get(stage)
        if st is None:
            raise Device90SessionError(f"会话缺少 stage {stage}")
        for f in st.frames:
            if f.position_index == position_index:
                return f
        raise Device90SessionError(
            f"stage {stage} 缺 position_index={position_index} 的帧")


def _is_finite_nonzero(value: float) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)) and float(value) != 0.0)


def _is_finite_number(value: float) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _is_positive_finite(value: float) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)) and float(value) > 0.0)


def _read_text(path: Path) -> str:
    """读会话文本：UTF-8(BOM) → UTF-16(BOM) → Windows ANSI（见 ``decode_text_compat``）。

    为什么不直接用 ``read_text(encoding="utf-8")``：``session.json`` 是**用户
    可以手改**的文本契约，中文 Windows 上另存为 ANSI(GBK) / UTF-16 很常见。
    只认 UTF-8 会让 `UnicodeDecodeError` 漏出 `Device90SessionError`，在 CLI 里
    变成一整屏 traceback（`calibrate_device90.py` 只捕后者）。编码确实认不出时
    也统一包成 `Device90SessionError`，并给出"另存为 UTF-8"这一步。
    """
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise Device90SessionError(f"读不了会话文件 {path}：{exc}") from exc
    text = decode_text_compat(raw)
    if text is None:
        raise Device90SessionError(
            f"会话文件 {path} 不是 UTF-8 / UTF-16 编码（可能是 ANSI/GBK）—— "
            f"请用记事本「另存为」选 UTF-8 后重试")
    return text


def _as_float(raw: object, where: str, default: float = 0.0) -> float:
    """把会话里的数字字段转成**有限** float；``None`` 用 ``default``，非法值明确报错。

    以前这些字段直接 ``float(raw.get(...) or 0.0)``：手改文件写个 ``"90deg"``
    就抛裸 `ValueError`，绕过调用方的 `except Device90SessionError`。契约是
    "任何不一致都抛 Device90SessionError"（见模块文档串），这里按契约收口。
    JSON 标准不认 NaN/Infinity，但 Python 的 ``json.loads`` 默认接受它们，
    所以这里显式拒绝非有限值。
    """
    if raw is None:
        return float(default)
    if isinstance(raw, bool):
        raise Device90SessionError(f"{where} 必须是数字，收到 {raw!r}")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise Device90SessionError(f"{where} 必须是数字，收到 {raw!r}") from None
    if not math.isfinite(value):
        raise Device90SessionError(f"{where} 必须是有限数字，收到 {raw!r}")
    return value


def _as_int(raw: object, where: str, default: int = 0) -> int:
    """同 :func:`_as_float`，用于整数计数字段；非整数浮点 / NaN / Inf / bool 拒收。"""
    if raw is None:
        return int(default)
    if isinstance(raw, bool):
        raise Device90SessionError(f"{where} 必须是整数，收到 {raw!r}")
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            raise Device90SessionError(f"{where} 必须是整数，收到 {raw!r}")
        return int(raw)
    try:
        return int(raw)
    except (TypeError, ValueError, OverflowError):
        raise Device90SessionError(f"{where} 必须是整数，收到 {raw!r}") from None


def _parse_pair_of_ints(raw: object, where: str, name: str) -> tuple[int, int]:
    """解析恰好两个整数的字段（resolution / grid_shape）。"""
    if (not isinstance(raw, (list, tuple)) or len(raw) != 2
            or raw[0] is None or raw[1] is None):
        raise Device90SessionError(f"{where} {name} 非法：{raw!r}")
    try:
        a = _as_int(raw[0], f"{where}.{name}[0]")
        b = _as_int(raw[1], f"{where}.{name}[1]")
    except Device90SessionError:
        raise Device90SessionError(f"{where} {name} 非法：{raw!r}") from None
    return a, b


def _as_list(raw: object, where: str, name: str) -> list:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise Device90SessionError(f"{where} {name} 必须是列表，收到 {type(raw).__name__}")
    return list(raw)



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


def _parse_frame(raw: dict, step_mm: float | None, where: str) -> Device90Frame:
    if not isinstance(raw, dict):
        raise Device90SessionError(f"{where} 帧记录必须是对象")
    if raw.get("position_index") is None:
        raise Device90SessionError(f"{where} 缺合法的 position_index")
    position_index = _as_int(raw.get("position_index"), f"{where}.position_index")
    offset_raw = raw.get("offset_mm")
    if offset_raw is None or isinstance(offset_raw, bool):
        raise Device90SessionError(f"{where} 缺合法的 offset_mm")
    try:
        offset_mm = float(offset_raw)
    except (TypeError, ValueError):
        raise Device90SessionError(f"{where} 缺合法的 offset_mm") from None
    if not math.isfinite(offset_mm):
        # NaN 与任何数比较都为 False —— 不显式挡住会绕过下面的 offset 等式校验。
        raise Device90SessionError(f"{where} offset_mm 必须是有限数，收到 {offset_raw!r}")
    file = raw.get("file")
    if not isinstance(file, str) or not file.strip():
        raise Device90SessionError(f"{where} 缺合法的 file（相对会话目录路径）")
    if "\x00" in file:
        raise Device90SessionError(f"{where} file 含非法空字符")
    if step_mm is None:
        if position_index != 0 or abs(offset_mm) > _OFFSET_TOL_MM:
            raise Device90SessionError(
                f"{where} 未锁定 step_mm 时只允许首站 position_index=0、offset_mm=0，"
                f"收到 position_index={position_index} offset_mm={offset_mm:g}")
    elif abs(offset_mm - position_index * step_mm) > _OFFSET_TOL_MM:
        raise Device90SessionError(
            f"{where} offset_mm={offset_mm:g} 与 position_index*step_mm="
            f"{position_index * step_mm:g} 不一致（应严格等于）")
    grid = raw.get("grid_shape")
    grid_shape = None
    if grid is not None:
        grid_shape = _parse_pair_of_ints(grid, where, "grid_shape")
        if grid_shape[0] <= 0 or grid_shape[1] <= 0:
            raise Device90SessionError(f"{where} grid_shape 必须为正：{grid!r}")
    return Device90Frame(
        position_index=position_index,
        offset_mm=offset_mm,
        file=file,
        captured_at=raw.get("captured_at"),
        status=str(raw.get("status") or "ok"),
        detection_mode=str(raw.get("detection_mode") or "pending"),
        corner_count=_as_int(raw.get("corner_count"), f"{where}.corner_count"),
        grid_shape=grid_shape,
        history=_as_list(raw.get("history"), where, "history"),
    )


def _parse_stage(raw: object, step_mm: float | None, where: str, allow_incomplete: bool = False) -> Device90Stage:
    if not isinstance(raw, dict):
        raise Device90SessionError(f"{where} 段记录必须是对象")
    camera = raw.get("camera")
    if not isinstance(camera, str) or not camera.strip():
        raise Device90SessionError(f"{where} 缺合法的 camera")
    resolution = None
    res = raw.get("resolution")
    if res is not None:
        rw, rh = _parse_pair_of_ints(res, where, "resolution")
        if rw <= 0 or rh <= 0:
            raise Device90SessionError(f"{where} resolution 必须为正：{res!r}")
        resolution = (rw, rh)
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
    """对已解析的 `Device90Session` 做跨字段校验（A/B 配对、尺寸一致等）。

    ``allow_incomplete=True`` 是草稿口径：允许 ``step_mm=None``（首拍后尚未锁定）
    与空/不配对段；完整会话必须正 ``step_mm`` 且至少 2 个不同站位。
    """
    if session.step_mm is None:
        if not allow_incomplete:
            raise Device90SessionError(
                "step_mm 必须是正有限数（完整会话不允许 None）：草稿需先锁定 Δd")
    elif not _is_positive_finite(session.step_mm):
        raise Device90SessionError(f"step_mm 必须是正有限数，收到 {session.step_mm!r}")
    # board 规格合法（cols/rows/square_mm 的**范围**只在 BoardSpec._RANGES 一份）：
    # 加载时就验，别等 `board_spec` 在求解入口才抛一个裸 ValueError。
    try:
        session.board_spec
    except (KeyError, TypeError, ValueError) as exc:
        raise Device90SessionError(f"device90.board 规格非法：{exc}") from None
    if session.rotation_axis not in ("x", "y"):
        raise Device90SessionError(
            f"rotation_axis 只能是 'x' 或 'y'，收到 {session.rotation_axis!r}")
    if not _is_finite_nonzero(session.rotation_angle_deg):
        raise Device90SessionError(
            f"rotation_angle_deg 必须有限非零，收到 {session.rotation_angle_deg!r}")
    if not _is_finite_number(session.origin_shift_mm):
        raise Device90SessionError(
            f"origin_shift_mm 必须是有限数字（可正/负/0），收到 {session.origin_shift_mm!r}")
    if session.rail_mode not in ("perpendicular_back", "shared"):
        raise Device90SessionError(
            f"rail_mode 只能是 'perpendicular_back' 或 'shared'，"
            f"收到 {session.rail_mode!r}")
    if session.active_stage not in ("A", "B"):
        raise Device90SessionError(
            f"active_stage 只能是 'A' 或 'B'，收到 {session.active_stage!r}")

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
    if not allow_incomplete and len(idx_a) < 2:
        raise Device90SessionError(
            f"完整会话至少需要 2 个不同站位（无法用单站验证步距与移动方向），"
            f"收到 {sorted(idx_a)}")

    if stage_a.resolution is not None and stage_b.resolution is not None \
            and stage_a.resolution != stage_b.resolution:
        raise Device90SessionError(
            f"A/B resolution 不一致：{stage_a.resolution} vs {stage_b.resolution}")


def load_device90_session(path: str | Path, allow_incomplete: bool = False) -> Device90Session:
    """读取并校验一份 schema 2 会话。任何不一致都抛 `Device90SessionError`。"""
    p = Path(path)
    if not p.is_file():
        raise Device90SessionError(f"找不到会话文件：{p}")
    text = _read_text(p)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise Device90SessionError(f"会话 JSON 解析失败（{exc}）：{p}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("device90"), dict):
        raise Device90SessionError(f"会话缺少顶层 device90 对象：{p}")

    dev = data["device90"]
    _reject_schema1(dev, f"{p.name}.device90")
    schema = dev.get("capture_schema")
    if isinstance(schema, bool) or not isinstance(schema, int) or schema != CAPTURE_SCHEMA:
        raise Device90SessionError(
            f"capture_schema 必须是 {CAPTURE_SCHEMA}（收到 {schema!r}）；"
            f"旧 schema 1 会话不能用本入口处理")

    step_mm_raw = dev.get("step_mm")
    if step_mm_raw is None and allow_incomplete:
        step_mm = None
    else:
        if not _is_positive_finite(step_mm_raw):
            raise Device90SessionError(f"step_mm 必须正有限，收到 {step_mm_raw!r}")
        step_mm = float(step_mm_raw)

    board = dev.get("board")
    if not isinstance(board, dict) or not all(k in board for k in ("cols", "rows", "square_mm")):
        raise Device90SessionError("device90.board 缺 cols/rows/square_mm")

    stages_raw = dev.get("stages")
    if not isinstance(stages_raw, dict):
        raise Device90SessionError("device90.stages 必须是对象")
    stages = {name: _parse_stage(stages_raw.get(name), step_mm,
                                  f"device90.stages.{name}", allow_incomplete)
              for name in ("A", "B")}

    _motion_axis = str(dev.get("motion_axis_device") or "")
    if "rail_mode" in dev and dev.get("rail_mode") is not None:
        rail_mode = str(dev.get("rail_mode")).strip()
    else:
        # 向后兼容旧 session.json（当时只有 motion_axis_device=+rail_back 的共轨模型）。
        rail_mode = "shared" if _motion_axis == "+rail_back" else "perpendicular_back"

    session = Device90Session(
        step_mm=step_mm,
        motion_axis_device=_motion_axis,
        origin_marker=str(dev.get("origin_marker") or ""),
        rotation_axis=str(dev.get("rotation_axis") or ""),
        rotation_angle_deg=_as_float(dev.get("rotation_angle_deg"),
                                     f"{p.name}.device90.rotation_angle_deg"),
        board=board,
        stages=stages,
        origin_shift_mm=_as_float(dev.get("origin_shift_mm"),
                                  f"{p.name}.device90.origin_shift_mm"),
        rail_mode=rail_mode,
        source_path=p,
        raw=data,
        active_stage=str(dev.get("active_stage") or "A"),
        current_k=_as_int(dev.get("current_k"), f"{p.name}.device90.current_k"),
        awaiting_move=bool(dev.get("awaiting_move", False)),
        status=str(dev.get("status") or "draft"),
        detection_mode=str(dev.get("detection_mode") or "pending"),
        history=_as_list(dev.get("history"), f"{p.name}.device90", "history"),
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
            "step_mm": (float(session.step_mm) if session.step_mm is not None else None),
            "motion_axis_device": session.motion_axis_device,
            "origin_marker": session.origin_marker,
            "origin_shift_mm": float(session.origin_shift_mm),
            "rail_mode": str(session.rail_mode),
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


def _atomic_write_json(p: Path, payload: dict) -> Path:
    """同目录临时文件 + fsync + `os.replace` 原子写；任何失败都清临时文件并关 fd。"""
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.name}.", suffix=".tmp")
    fd_open = True
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd_open = False
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        if fd_open:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return p


def write_device90_draft(path: str | Path, session: Device90Session) -> Path:
    """原子写入进行中的 schema 2 草稿；允许空段和未配对段。"""
    p = Path(path)
    session.status = "draft"
    return _atomic_write_json(p, session_to_dict(session))


def load_device90_draft(path: str | Path) -> Device90Session:
    """读取草稿，允许不完整；不会把草稿当正式会话放行。"""
    return load_device90_session(path, allow_incomplete=True)


def write_device90_session(path: str | Path, session: Device90Session) -> Path:
    """原子写入 schema 2 会话：同目录临时文件 + `os.replace`。"""
    return _atomic_write_json(Path(path), session_to_dict(session))
