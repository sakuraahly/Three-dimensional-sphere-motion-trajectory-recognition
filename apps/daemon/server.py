"""Zero-dependency Python ``asyncio`` daemon implementing ``daemon_v1``.

Endpoints
---------
- ``GET /health``    — liveness probe (no auth required)
- ``GET /schema``    — machine-readable ``daemon_v1`` contract schema
- ``POST /rpc``      — JSON-RPC 2.0 over HTTP (Bearer auth if ``SM_DAEMON_TOKEN`` is set)
- ``GET /ws/rpc``    — RFC 6455 WebSocket JSON-RPC 2.0 (Bearer header or ``?token=``)
- ``GET /ws/media``  — RFC 6455 WebSocket 24-byte framed binary media stream

Startup handshake
-----------------
After binding ``127.0.0.1:<port>`` (default ephemeral port ``0``), prints exactly
one JSON line to stdout and flushes immediately::

    {"ok": true, "protocol": 1, "port": 54321, "pid": 12345}

Orphan prevention
-----------------
Pass ``--watch-stdin`` when spawned by a parent process (e.g. Electron): a
daemon thread watches stdin and triggers clean
``asyncio`` shutdown as soon as the parent closes stdin or exits.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import hmac
import json
import os
import signal
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from apps._stdin_pipe import watch_windows_stdin_pipe  # noqa: E402
from apps.bridge.daemon_v1 import (  # noqa: E402
    CODEC_JPEG,
    MEDIA_HEADER_SIZE,
    PROTOCOL_VERSION,
    export_schema,
    make_rpc_error,
    make_rpc_exception,
    make_rpc_ok,
    pack_media_frame,
    parse_rpc_request,
    unpack_media_frame,
)
from apps.bridge.envelope import ErrorCode  # noqa: E402

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_MAX_HEADER_BYTES = 64 * 1024
_MAX_BODY_BYTES = 16 * 1024 * 1024
_MAX_WS_FRAME_BYTES = 16 * 1024 * 1024
_MEDIA_MAX_PACKET_BYTES = 8 * 1024 * 1024
_MEDIA_SEND_TIMEOUT_S = 2.0

_STATUS_TEXT = {
    101: "Switching Protocols",
    200: "OK",
    204: "No Content",
    400: "Bad Request",
    401: "Unauthorized",
    404: "Not Found",
    405: "Method Not Allowed",
    413: "Payload Too Large",
    500: "Internal Server Error",
}


# ---------------------------------------------------------------------------
# Minimal RFC 6455 WebSocket framing (stdlib only)
# ---------------------------------------------------------------------------
def _ws_accept_key(client_key: str) -> str:
    digest = hashlib.sha1((client_key.strip() + _WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _ws_encode_frame(opcode: int, payload: bytes) -> bytes:
    """Encode a single unmasked server-to-client RFC 6455 frame."""
    first = 0x80 | (opcode & 0x0F)
    length = len(payload)
    if length < 126:
        header = struct.pack("!BB", first, length)
    elif length <= 0xFFFF:
        header = struct.pack("!BBH", first, 126, length)
    else:
        header = struct.pack("!BBQ", first, 127, length)
    return header + payload


async def _ws_send(writer: asyncio.StreamWriter, opcode: int, payload: bytes) -> None:
    writer.write(_ws_encode_frame(opcode, payload))
    await writer.drain()


async def _ws_read_message(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    max_bytes: int = _MAX_WS_FRAME_BYTES,
    send_timeout: float | None = None,
) -> tuple[int, bytes] | None:
    """Read one complete WebSocket message (handling ping/pong/close & fragmentation).

    Returns ``(opcode, payload)`` for text (``0x1``) or binary (``0x2``),
    or ``None`` on clean close / EOF.
    """
    async def send_control(opcode: int, payload: bytes) -> None:
        await asyncio.wait_for(_ws_send(writer, opcode, payload), send_timeout)

    msg_opcode: int | None = None
    chunks: list[bytes] = []
    total_len = 0

    while True:
        try:
            head = await reader.readexactly(2)
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            return None

        b0, b1 = head[0], head[1]
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        masked = bool(b1 & 0x80)
        length = b1 & 0x7F

        if length == 126:
            try:
                (length,) = struct.unpack("!H", await reader.readexactly(2))
            except (asyncio.IncompleteReadError, ConnectionError, OSError):
                return None
        elif length == 127:
            try:
                (length,) = struct.unpack("!Q", await reader.readexactly(8))
            except (asyncio.IncompleteReadError, ConnectionError, OSError):
                return None

        if length > max_bytes:
            await send_control(0x8, struct.pack("!H", 1009))
            return None

        mask_key = b""
        if masked:
            try:
                mask_key = await reader.readexactly(4)
            except (asyncio.IncompleteReadError, ConnectionError, OSError):
                return None

        try:
            data = await reader.readexactly(length) if length else b""
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            return None

        if masked and data:
            buf = bytearray(data)
            for i in range(len(buf)):
                buf[i] ^= mask_key[i & 3]
            data = bytes(buf)

        # Control frames (RFC 6455 §5.5) may be interleaved with fragmented messages
        if opcode == 0x8:  # Close
            try:
                await send_control(0x8, data[:2] if len(data) >= 2 else b"")
            except (ConnectionError, OSError):
                pass
            return None
        if opcode == 0x9:  # Ping
            try:
                await send_control(0xA, data)
            except (ConnectionError, OSError):
                return None
            continue
        if opcode == 0xA:  # Pong
            continue

        if opcode in (0x1, 0x2):
            if msg_opcode is not None:
                # Protocol error: new data frame while fragmented message in progress
                await send_control(0x8, struct.pack("!H", 1002))
                return None
            msg_opcode = opcode
        elif opcode == 0x0:
            if msg_opcode is None:
                await send_control(0x8, struct.pack("!H", 1002))
                return None
        else:
            await send_control(0x8, struct.pack("!H", 1003))
            return None

        total_len += len(data)
        if total_len > max_bytes:
            await send_control(0x8, struct.pack("!H", 1009))
            return None
        chunks.append(data)

        if fin:
            return msg_opcode, b"".join(chunks)


# ---------------------------------------------------------------------------
# RPC method implementations (in-process, zero redundant subprocesses)
# ---------------------------------------------------------------------------
def _build_echo_media_frame(params: dict[str, Any]) -> bytes:
    stream_id = int(params.get("stream_id", 0))
    codec = int(params.get("codec", CODEC_JPEG))
    width = int(params.get("width", 640))
    height = int(params.get("height", 480))
    seq = int(params.get("seq", 1))
    timestamp_us = int(params.get("timestamp_us", int(time.time() * 1_000_000)))
    flags = int(params.get("flags", 0))
    meta = params.get("meta")
    if meta is None and "meta" not in params:
        meta = {"echo": True}
    payload_b64 = params.get("payload_b64")
    if isinstance(payload_b64, str) and payload_b64:
        payload = base64.b64decode(payload_b64.encode("ascii"))
    else:
        # Minimal valid JPEG SOI + EOI markers as a deterministic test payload
        payload = b"\xff\xd8\xff\xd9"
    return pack_media_frame(
        stream_id=stream_id,
        codec=codec,
        width=width,
        height=height,
        seq=seq,
        timestamp_us=timestamp_us,
        payload=payload,
        meta=meta,
        flags=flags,
    )


def _rpc_system_ping(_params: dict[str, Any]) -> dict[str, Any]:
    return {
        "pong": True,
        "protocol": PROTOCOL_VERSION,
        "pid": os.getpid(),
    }


def _rpc_system_status(_params: dict[str, Any]) -> dict[str, Any]:
    from apps.tools import query_app_state

    return query_app_state.COMMANDS["status"]()


def _rpc_system_native_info(_params: dict[str, Any]) -> dict[str, Any]:
    try:
        from sphere_tracker import _native_core

        avail = bool(_native_core.available())
        ver = int(_native_core.version())
        dp = _native_core.dll_path()
        dll_str = str(dp) if dp is not None else ""
    except Exception:  # noqa: BLE001
        avail = False
        ver = 0
        dll_str = ""
    return {
        "rust_core_available": avail,
        "rust_core_version": ver,
        "dll_path": dll_str,
    }


def _float_param(
    params: dict[str, Any],
    field_name: str,
    *,
    required: bool = False,
    default: float | None = None,
    positive: bool = False,
    non_negative: bool = False,
) -> float:
    import math

    raw = params.get(field_name)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if required:
            raise ValueError(f"Missing required parameter {field_name!r}")
        if default is None:
            raise ValueError(f"Missing parameter {field_name!r}")
        val = float(default)
    elif isinstance(raw, bool):
        raise ValueError(f"Parameter {field_name!r} must be a number, got bool")
    else:
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Parameter {field_name!r} must be a number, got {raw!r}") from exc

    if not math.isfinite(val):
        raise ValueError(f"Parameter {field_name!r} must be finite, got {raw!r}")
    if positive and val <= 0.0:
        raise ValueError(f"Parameter {field_name!r} must be > 0, got {val}")
    if non_negative and val < 0.0:
        raise ValueError(f"Parameter {field_name!r} must be >= 0, got {val}")
    return val


def _resolve_repo_path(raw: str) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        p = ROOT / p
    return p.resolve()


def _launch_detached_task(
    argv: list[str],
    title: str,
    *,
    key_prefix: str = "daemon",
) -> dict[str, Any]:
    import subprocess

    from apps.tools import app_command
    from sphere_tracker.paths import log_dir

    key = f"{key_prefix}-{int(time.time() * 1000)}-{os.getpid()}"
    log_path = log_dir("tasks") / f"{key}.log"
    spec_path = ROOT / "logs" / "tasks" / "_specs" / f"{key}.json"
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = time.time()
    spec_path.write_text(
        json.dumps(
            {
                "key": key,
                "title": title,
                "argv": argv,
                "log": str(log_path),
                "cwd": str(ROOT),
                "started_at": started_at,
                "announced": True,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    flags = app_command._no_console()
    if os.name == "nt":
        flags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        flags |= getattr(subprocess, "DETACHED_PROCESS", 0)
    child = subprocess.Popen(
        [sys.executable, "-B", str(app_command.HOST), "--spec", str(spec_path)],
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )
    try:
        registry = app_command._registry()
        registry.parent.mkdir(parents=True, exist_ok=True)
        with registry.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "key": key,
                        "op": "start",
                        "pid": child.pid,
                        "tid": 1,
                        "title": title,
                        "owner": "daemon",
                        "started": started_at,
                        "ended": None,
                        "exit_code": None,
                        "stop_reason": None,
                        "source": "daemon",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            fh.flush()
    except OSError:
        pass

    rel_log = (
        log_path.relative_to(ROOT).as_posix()
        if log_path.is_relative_to(ROOT)
        else str(log_path)
    )
    return {
        "key": key,
        "pid": int(child.pid),
        "log_path": rel_log,
        "argv": argv,
    }


def _rpc_mono_error_budget(params: dict[str, Any]) -> dict[str, Any]:
    import math

    # 规范名是 diameter_mm（electron/src/views/mono_view.js 与
    # electron/src/daemon_types.d.ts::MonoErrorBudgetParams 都用它）。早期桥接
    # 测试与旧客户端用 ball_diameter_mm —— 继续接受为兼容别名，否则界面点
    # 「计算」只会拿到 Missing required parameter 再静默回退到本地估算。
    normalized = dict(params)
    if normalized.get("diameter_mm") is None and "ball_diameter_mm" in normalized:
        normalized["diameter_mm"] = normalized["ball_diameter_mm"]
    d_mm = _float_param(normalized, "diameter_mm", required=True, positive=True)
    fx_px = _float_param(params, "fx_px", required=True, positive=True)
    dist_m = _float_param(params, "distance_m", required=True, positive=True)
    radius_noise_px = _float_param(params, "radius_noise_px", default=0.2, non_negative=True)
    diameter_err_mm = _float_param(params, "diameter_err_mm", default=0.2, non_negative=True)
    focal_err_pct = _float_param(params, "focal_err_pct", default=1.0, non_negative=True)

    z_mm = dist_m * 1000.0
    r_px = fx_px * (d_mm / 2.0) / z_mm
    sigma_z_radius_mm = z_mm * (radius_noise_px / r_px)
    sigma_z_diam_mm = z_mm * (diameter_err_mm / d_mm)
    sigma_z_focal_mm = z_mm * (focal_err_pct / 100.0)
    sigma_z_total_mm = math.sqrt(
        sigma_z_radius_mm * sigma_z_radius_mm
        + sigma_z_diam_mm * sigma_z_diam_mm
        + sigma_z_focal_mm * sigma_z_focal_mm
    )
    rel_error_pct = 100.0 * sigma_z_total_mm / z_mm
    return {
        "diameter_mm": d_mm,
        "ball_diameter_mm": d_mm,  # 旧客户端别名，保留兼容
        "fx_px": fx_px,
        "distance_m": dist_m,
        "distance_mm": z_mm,
        "radius_noise_px": radius_noise_px,
        "diameter_err_mm": diameter_err_mm,
        "focal_err_pct": focal_err_pct,
        "r_px": r_px,
        "sigma_z_radius_mm": sigma_z_radius_mm,
        "sigma_z_diam_mm": sigma_z_diam_mm,
        "sigma_z_focal_mm": sigma_z_focal_mm,
        "sigma_z_total_mm": sigma_z_total_mm,
        "rel_error_pct": rel_error_pct,
    }


def _rpc_calib_device90_start(params: dict[str, Any]) -> dict[str, Any]:
    from apps import _actions

    raw_root = str(params.get("root") or "").strip()
    if not raw_root:
        raise ValueError("Missing required parameter 'root'")
    root_path = _resolve_repo_path(raw_root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"Calibration root directory not found: {raw_root}")

    session_file = root_path / "session.json"
    if session_file.is_file():
        try:
            session_doc = json.loads(session_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid device90 session.json: {exc}")
        dev = session_doc.get("device90") if isinstance(session_doc, dict) else None
        if isinstance(dev, dict) and dev.get("capture_schema") == 2:
            if "z_a_mm" in params or "z_b_mm" in params:
                raise ValueError("schema 2 device90 session rejects z_a_mm/z_b_mm; use --session with step_mm only")
            left_intr = str(params.get("left_intrinsics") or "").strip()
            right_intr = str(params.get("right_intrinsics") or "").strip()
            merged_intr = str(params.get("intrinsics") or "").strip()
            argv = _actions.calibrate_device90_args(
                session_json=str(session_file), intrinsics=merged_intr,
                left_intrinsics=left_intr, right_intrinsics=right_intr,
                board={"cols": str(params.get("board_cols") or 8),
                       "rows": str(params.get("board_rows") or 5),
                       "square": str(params.get("square_mm") or 25)},
                out=str(params.get("out") or ""),
                rot_axis=str(params.get("axis") or dev.get("rotation_axis") or "y"),
                rot_angle=params.get("angle_deg", dev.get("rotation_angle_deg", 90)),
                expected_baseline_mm=params.get("expected_baseline_mm", ""),
                force_save=bool(params.get("force_save", False)),
            )
            return _launch_detached_task(argv, f"calibrate-device90 · {root_path.name}")

    left_dir = next(
        (cand for cand in (root_path / "left", root_path / "a_board") if cand.is_dir()),
        None,
    )
    right_dir = next(
        (
            cand
            for cand in (root_path / "board_b", root_path / "right", root_path / "b_board")
            if cand.is_dir()
        ),
        None,
    )
    if left_dir is None or right_dir is None:
        raise FileNotFoundError(
            f"Missing left/ (or a_board/) and board_b/ (or right/, b_board/) under {root_path}"
        )

    left_intr = str(params.get("left_intrinsics") or "").strip()
    right_intr = str(params.get("right_intrinsics") or "").strip()
    merged_intr = str(params.get("intrinsics") or "").strip()
    if bool(left_intr) != bool(right_intr):
        raise ValueError("Parameters 'left_intrinsics' and 'right_intrinsics' must be provided together")
    if not (left_intr and right_intr) and not merged_intr:
        raise ValueError("Must provide 'intrinsics' or both 'left_intrinsics' and 'right_intrinsics'")

    axis = str(params.get("axis") or "y").strip().lower()
    if axis not in ("x", "y", "z", "-x", "-y", "-z"):
        raise ValueError(f"Invalid rotation axis {axis!r}; expected one of x, y, z, -x, -y, -z")

    angle_deg = _float_param(params, "angle_deg", default=90.0)
    board_cols = _opt_int_param(params.get("board_cols", 8), "board_cols")
    board_rows = _opt_int_param(params.get("board_rows", 5), "board_rows")
    if board_cols is None or board_cols < 2:
        raise ValueError(f"Parameter 'board_cols' must be >= 2, got {board_cols!r}")
    if board_rows is None or board_rows < 2:
        raise ValueError(f"Parameter 'board_rows' must be >= 2, got {board_rows!r}")
    square_mm = _float_param(params, "square_mm", default=25.0, positive=True)

    argv = _actions.calibrate_device90_args(
        left_dir=str(left_dir),
        right_dir=str(right_dir),
        intrinsics=merged_intr,
        left_intrinsics=left_intr,
        right_intrinsics=right_intr,
        board={
            "cols": str(board_cols),
            "rows": str(board_rows),
            "square": f"{square_mm:g}",
        },
        out=str(params.get("out") or "").strip(),
        rot_axis=axis,
        rot_angle=angle_deg,
        z_a_mm=params.get("z_a_mm", ""),
        z_b_mm=params.get("z_b_mm", ""),
        expected_baseline_mm=params.get("expected_baseline_mm", ""),
        force_save=bool(params.get("force_save", False)),
    )
    return _launch_detached_task(argv, f"calibrate-device90 · {root_path.name}")


def _rpc_calib_mono_start(params: dict[str, Any]) -> dict[str, Any]:
    from apps import _actions

    # 字段必须与 electron/src/daemon_types.d.ts 的 CalibMonoStartParams 以及
    # electron/src/views/mono_view.js 发出的一一对应（2026-12-06 审计）：
    # 界面发的是 image_dir / role / output；早期 daemon 只认 dir / camera / out，
    # 于是点"开始标定"必然报 "Missing required parameter 'dir'" —— 字段不一致
    # 不能靠"两边都写了"掩盖，这里以声明的契约为准，旧名仅作兼容别名保留。
    raw_dir = str(params.get("image_dir") or params.get("dir") or "").strip()
    if not raw_dir:
        raise ValueError("Missing required parameter 'image_dir'")
    dir_path = _resolve_repo_path(raw_dir)
    if not dir_path.is_dir():
        raise FileNotFoundError(f"Mono calibration directory not found: {raw_dir}")

    board_cols = _opt_int_param(params.get("cols", params.get("board_cols", 8)), "cols")
    board_rows = _opt_int_param(params.get("rows", params.get("board_rows", 5)), "rows")
    if board_cols is None or board_cols < 2:
        raise ValueError(f"Parameter 'cols' must be >= 2, got {board_cols!r}")
    if board_rows is None or board_rows < 2:
        raise ValueError(f"Parameter 'rows' must be >= 2, got {board_rows!r}")
    square_mm = _float_param(params, "square_mm", default=25.0, positive=True)

    argv = _actions.calibrate_mono(
        frames_dir=str(dir_path),
        cols=str(board_cols),
        rows=str(board_rows),
        square=f"{square_mm:g}",
    )
    out_str = str(params.get("output") or params.get("out") or "").strip()
    if out_str:
        argv = [*argv, "--out", out_str]
    cam_label = str(params.get("role") or params.get("camera") or "").strip()
    title = f"calibrate-mono · {cam_label or dir_path.name}"
    return _launch_detached_task(argv, title)


def _rpc_viewer_trajectory(params: dict[str, Any]) -> dict[str, Any]:
    import math

    import numpy as np

    from stereo.motion import kinematics as compute_kinematics

    raw_dir = str(params.get("session_dir") or "").strip()
    if not raw_dir:
        raise ValueError("Missing required parameter 'session_dir'")
    session_path = _resolve_repo_path(raw_dir)
    if not session_path.is_dir():
        raise FileNotFoundError(f"Session directory not found: {raw_dir}")

    derived_dir = session_path / "derived"
    source_path = next(
        (
            cand
            for cand in (derived_dir / "visualization.json", derived_dir / "traj3d.json")
            if cand.is_file()
        ),
        None,
    )
    if source_path is None:
        raise FileNotFoundError(
            f"No derived/visualization.json or derived/traj3d.json in {session_path}"
        )

    doc = json.loads(source_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"Trajectory JSON must be an object: {source_path}")

    schema = str(doc.get("schema") or "unknown")
    is_mono = schema == "sphere-mono-visualization" or doc.get("mode") == "mono"
    do_smooth = bool(params.get("smooth", False))
    max_points = _opt_int_param(params.get("max_points", 2000), "max_points")
    if max_points is None or max_points < 1:
        raise ValueError(f"Parameter 'max_points' must be >= 1, got {max_points!r}")

    raw_items = doc.get("trajectory")
    if not isinstance(raw_items, list):
        raw_items = doc.get("samples") if isinstance(doc.get("samples"), list) else []

    points_all: list[dict[str, Any]] = []
    t_list: list[float] = []
    xyz_list: list[list[float]] = []

    for idx, rec in enumerate(raw_items):
        if not isinstance(rec, dict):
            continue
        if "matched" in rec and not rec.get("matched"):
            continue
        xyz = rec.get("xyz")
        if not (isinstance(xyz, (list, tuple)) and len(xyz) == 3):
            continue
        try:
            x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue

        frame_val = rec.get("frame")
        try:
            frame_int = int(frame_val) if frame_val is not None else idx
        except (TypeError, ValueError):
            frame_int = idx

        t_raw = rec.get("t")
        if t_raw is None:
            t_raw = rec.get("timestamp")
        if t_raw is None:
            t_raw = rec.get("time")
        try:
            t_val = float(t_raw) if t_raw is not None else (frame_int / 30.0)
        except (TypeError, ValueError):
            t_val = frame_int / 30.0
        if not math.isfinite(t_val):
            t_val = frame_int / 30.0

        confident = bool(rec.get("confident", True))
        t_list.append(t_val)
        xyz_list.append([x, y, z])
        points_all.append(
            {
                "t": t_val,
                "x": x,
                "y": y,
                "z": z,
                "frame": frame_int,
                "confident": confident,
            }
        )

    n_total = len(points_all)
    smoothed_all: list[dict[str, Any]] = []
    speeds_all: list[float | None] = []
    bounds: dict[str, list[float]] | None = None
    any_smoothed = False

    if n_total > 0:
        t_arr = np.asarray(t_list, dtype=np.float64)
        p_arr = np.asarray(xyz_list, dtype=np.float64)
        bounds = {
            "min": [float(v) for v in np.min(p_arr, axis=0)],
            "max": [float(v) for v in np.max(p_arr, axis=0)],
        }
        apply_smooth = do_smooth and n_total >= 4
        kin = compute_kinematics(t_arr, p_arr, smooth=apply_smooth)
        p_used = kin["P"]
        valid_mask = kin["smoothed"]
        speed_arr = kin["speed"]
        any_smoothed = bool(apply_smooth and np.any(valid_mask))

        for i in range(n_total):
            sp = float(speed_arr[i])
            speeds_all.append(sp if math.isfinite(sp) else None)

        if apply_smooth:
            for i in range(n_total):
                smoothed_all.append(
                    {
                        "t": t_list[i],
                        "x": float(p_used[i, 0]),
                        "y": float(p_used[i, 1]),
                        "z": float(p_used[i, 2]),
                        "valid": bool(valid_mask[i]),
                    }
                )

    finite_speeds = [s for s in speeds_all if s is not None]
    duration_s = (t_list[-1] - t_list[0]) if n_total >= 2 else 0.0

    if n_total > max_points:
        stride = max(1, n_total // max_points)
        keep_idx = list(range(0, n_total, stride))
        if keep_idx[-1] != n_total - 1:
            keep_idx.append(n_total - 1)
        points_out = [points_all[i] for i in keep_idx]
        smoothed_out = [smoothed_all[i] for i in keep_idx] if smoothed_all else []
        speeds_out = [speeds_all[i] for i in keep_idx]
    else:
        points_out = points_all
        smoothed_out = smoothed_all
        speeds_out = speeds_all

    video_exts = {".mp4", ".mkv", ".avi", ".mov", ".webm"}
    has_annotated_video = False
    if derived_dir.is_dir():
        for entry in derived_dir.iterdir():
            if (
                entry.is_file()
                and entry.suffix.lower() in video_exts
                and "annotated" in entry.name.lower()
            ):
                has_annotated_video = True
                break

    session_rel = (
        session_path.relative_to(ROOT).as_posix()
        if session_path.is_relative_to(ROOT)
        else str(session_path)
    )
    summary = {
        "n_total": n_total,
        "n_returned": len(points_out),
        "duration_s": float(duration_s),
        "max_speed": max(finite_speeds) if finite_speeds else None,
        "mean_speed": (sum(finite_speeds) / len(finite_speeds)) if finite_speeds else None,
        "smoothed": any_smoothed,
        "is_mono": is_mono,
        "unit": str(doc.get("unit") or "m"),
        "coordinate_system": str(doc.get("coordinate_system") or ""),
    }
    return {
        "schema": schema,
        "points": points_out,
        "smoothed_points": smoothed_out,
        "speeds": speeds_out,
        "bounds": bounds,
        "summary": summary,
        "count": len(points_out),
        "session_dir": session_rel,
        "has_annotated_video": has_annotated_video,
    }


def _specs_to_dict(specs: Any) -> dict[str, Any]:
    return {
        "state": specs.state,
        "path": str(specs.path) if specs.path is not None else None,
        "baseline_mm": specs.baseline_mm,
        "angle_deg": specs.angle_deg,
        "rms_px": specs.rms_px,
        "epipolar_rms_px": specs.epipolar_rms_px,
        "epipolar_max_px": specs.epipolar_max_px,
        "n_pairs_used": specs.n_pairs_used,
        "n_pairs_in": specs.n_pairs_in,
        "grade": specs.grade,
        "created": specs.created,
        "capture_size": list(specs.capture_size) if specs.capture_size is not None else None,
        "depth_sigma_mm_0_6m": specs.depth_sigma_mm_0_6m,
        "bound_profile": specs.bound_profile,
        "board": specs.board,
    }


def _enrich_profile(profile: Any) -> dict[str, Any]:
    from stereo import profiles

    data = profile.to_dict()
    specs = profiles.calibration_specs(profile)
    st = profiles.profile_calibration_status(profile)
    try:
        l_path, r_path = profiles.resolve_intrinsics_paths(profile)
    except profiles.ProfileError:
        l_path, r_path = None, None
    data["specs"] = _specs_to_dict(specs)
    data["specs_inline"] = profiles.format_specs_inline(specs)
    data["status"] = {
        "state": st.state,
        "label": profiles.CALIBRATION_STATUS_LABELS.get(st.state, st.state),
        "detail": st.reason,
    }
    data["intrinsics_resolved"] = {
        "left": str(l_path) if l_path is not None else None,
        "right": str(r_path) if r_path is not None else None,
        "left_exists": bool(l_path is not None and l_path.is_file()),
        "right_exists": bool(r_path is not None and r_path.is_file()),
    }
    return data


def _opt_int_param(value: Any, field_name: str) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"Parameter {field_name!r} must be an integer or null, got bool")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(text)
        except ValueError as exc:
            raise ValueError(f"Parameter {field_name!r} must be an integer, got {value!r}") from exc
    raise ValueError(f"Parameter {field_name!r} must be an integer or null, got {type(value).__name__}")


def _rpc_profile_list(_params: dict[str, Any]) -> dict[str, Any]:
    from stereo import profiles

    items = [_enrich_profile(p) for p in profiles.list_profiles()]
    return {
        "active": profiles.active_name(),
        "items": items,
        "total": len(items),
    }


def _rpc_profile_get_active(_params: dict[str, Any]) -> dict[str, Any] | None:
    from stereo import profiles

    active = profiles.get_active()
    return active.to_dict() if active is not None else None


def _rpc_profile_set_active(params: dict[str, Any]) -> dict[str, Any] | None:
    from stereo import profiles

    if "name" not in params:
        raise ValueError("Missing required parameter 'name'")
    name = params["name"]
    if name is not None and not isinstance(name, str):
        raise ValueError(f"Parameter 'name' must be string or null, got {type(name).__name__}")
    if name is not None:
        if profiles.get_profile(name) is None:
            raise KeyError(f"Profile not found: {name!r}")
    active = profiles.set_active(name)
    return active.to_dict() if active is not None else None


def _rpc_profile_upsert(params: dict[str, Any]) -> dict[str, Any]:
    from stereo import profiles

    name = params.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Missing or invalid required parameter 'name'")
    replace_existing = bool(params.get("replace_existing", False))
    existing = profiles.get_profile(name.strip()) if replace_existing else None

    stereo_mode = params.get(
        "stereo_mode",
        existing.stereo_mode if existing is not None else "parallel",
    )
    fov = (
        params["fov"]
        if "fov" in params
        else (existing.fov if existing is not None else None)
    )
    fov_apply = (
        params["fov_apply"]
        if "fov_apply" in params
        else (existing.fov_apply if existing is not None else False)
    )
    created = (
        existing.created
        if existing is not None
        else str(params.get("created") or "")
    )

    profile = profiles.RigProfile(
        name=name.strip(),
        stereo_mode=stereo_mode,
        width=_opt_int_param(params.get("width"), "width"),
        height=_opt_int_param(params.get("height"), "height"),
        fps=_opt_int_param(params.get("fps"), "fps"),
        calibration_path=params.get("calibration_path"),
        notes="" if params.get("notes") is None else params.get("notes"),
        created=created,
        fov=fov,
        fov_apply=fov_apply,
        left_camera="" if params.get("left_camera") is None else params.get("left_camera"),
        right_camera="" if params.get("right_camera") is None else params.get("right_camera"),
        left_intrinsics_path=params.get("left_intrinsics_path"),
        right_intrinsics_path=params.get("right_intrinsics_path"),
    )
    saved = profiles.upsert(profile, replace_existing=replace_existing)
    return _enrich_profile(saved)


def _rpc_profile_delete(params: dict[str, Any]) -> dict[str, Any]:
    from stereo import profiles

    name = params.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Missing or invalid required parameter 'name'")
    deleted = profiles.delete(name.strip())
    return {
        "deleted": bool(deleted),
        "active": profiles.active_name(),
    }


def _rpc_camera_list(_params: dict[str, Any]) -> dict[str, Any]:
    from dataclasses import asdict

    from sphere_tracker import camera_registry as cr

    reg = cr.load_registry()
    devices = cr.list_devices()
    roles = {k: asdict(v) for k, v in reg.roles.items()}
    ignored = [asdict(s) for s in reg.ignored]

    bound: dict[str, dict[str, Any]] = {}
    for role, info in roles.items():
        is_bound, _key = cr.role_binding(info)
        if not is_bound:
            continue
        bound[role] = {
            "identity": info.get("identity", ""),
            "name": info.get("name", ""),
            "index": info.get("index"),
            "capture_index": info.get("capture_index"),
            "verified": bool(info.get("verified")),
            "backend": str(info.get("backend") or "opencv").strip().lower() or "opencv",
            "serial": info.get("serial", ""),
        }

    try:
        from sphere_tracker.harvester_camera import list_devices as _gentl_list

        found = _gentl_list()
        gentl: dict[str, Any] = {
            "available": True,
            "error": "",
            "devices": [
                {
                    "serial": d.serial,
                    "model": d.model,
                    "display_name": d.display_name,
                    "tl_type": d.tl_type,
                    "cti_path": d.cti_path,
                }
                for d in found
            ],
        }
    except Exception as exc:  # noqa: BLE001
        first = (str(exc).splitlines() or [type(exc).__name__])[0]
        gentl = {"available": False, "error": first, "devices": []}

    return {
        "platform": cr.current_platform(),
        "devices": [asdict(d) for d in devices],
        "roles": roles,
        "bound": bound,
        "ignored": ignored,
        "gentl": gentl,
        "auto_bind_ready": len(bound) >= 2,
    }


def _rpc_camera_pin(params: dict[str, Any]) -> dict[str, Any]:
    from dataclasses import asdict

    from sphere_tracker import camera_registry as cr

    role = str(params.get("role") or "").strip()
    if not role or len(role) > 24 or not all(c.isalnum() or c in "-_" for c in role):
        raise ValueError(f"Invalid camera role: {role!r}")

    backend = str(params.get("backend") or "opencv").strip().lower() or "opencv"
    serial = str(params.get("serial") or "").strip()
    name = str(params.get("name") or "").strip()
    identity = str(params.get("identity") or "").strip()
    port = str(params.get("port") or "").strip()
    index = _opt_int_param(params.get("index"), "index")
    capture_index = _opt_int_param(params.get("capture_index"), "capture_index")

    reg = cr.load_registry()
    if backend == "gentl":
        spec = cr.set_role(
            reg,
            role,
            backend="gentl",
            serial=serial,
            name=name,
            verified=bool(params.get("verified", True)),
        )
    else:
        entry: cr.DeviceEntry | None = None
        if identity or port or name:
            entry = cr.DeviceEntry(
                order=index if index is not None else 0,
                name=name,
                identity=identity,
                port=port,
                present=True,
                source="rpc",
            )
        elif index is not None:
            for dev in cr.list_devices():
                if dev.order == index:
                    entry = dev
                    break
        elif role in reg.roles and capture_index is not None:
            old = reg.roles[role]
            entry = cr.DeviceEntry(
                order=old.index if old.index is not None else 0,
                name=old.name,
                identity=old.identity,
                port=old.port,
                present=True,
                source="rpc",
            )
        else:
            raise ValueError(
                "At least one of 'identity', 'port', 'name', 'index', or 'capture_index' (for existing role) is required"
            )
        verified = bool(params.get("verified", capture_index is not None))
        spec = cr.set_role(
            reg,
            role,
            entry=entry,
            index=index,
            verified=verified,
            capture_index=capture_index,
            serial=serial,
            name=name,
            backend="opencv",
        )
    cr.save_registry(reg)
    return {
        "role": role,
        "spec": asdict(spec),
        "roles": {k: asdict(v) for k, v in reg.roles.items()},
    }


def _rpc_session_list(params: dict[str, Any]) -> dict[str, Any]:
    from apps.tools import query_app_state

    # lite=true 走轻量查询（不解析 traj3d.json，不含 traj_points）；缺参 / false
    # 保持原有完整契约，老调用方逐字不变。
    if params.get("lite") is True:
        return query_app_state.COMMANDS["sessions-light"]()
    return query_app_state.COMMANDS["sessions"]()


def _rpc_task_list(_params: dict[str, Any]) -> dict[str, Any]:
    from apps.tools import query_app_state

    return query_app_state.COMMANDS["tasks"]()


def _rpc_task_log(params: dict[str, Any]) -> dict[str, Any]:
    from apps.tools import app_command

    key = params.get("key")
    if not isinstance(key, str) or not key.strip():
        raise ValueError("Missing or invalid required parameter 'key'")
    raw_tail = params.get("tail_lines", params.get("tail", 200))
    tail_lines = _opt_int_param(raw_tail, "tail_lines")
    return app_command._task_log(key.strip(), 200 if tail_lines is None else tail_lines)


def _rpc_task_stop(params: dict[str, Any]) -> dict[str, Any]:
    from apps.tools import app_command

    key = params.get("key")
    if not isinstance(key, str) or not key.strip():
        raise ValueError("Missing or invalid required parameter 'key'")
    return app_command._stop(key.strip())


def _rpc_i18n_catalog(_params: dict[str, Any]) -> dict[str, Any]:
    from apps import i18n, i18n_data

    en_us = dict(i18n.table("en-US"))
    if not en_us:
        en_us = dict(getattr(i18n_data, "EN_US", {}))
    return {
        "lang": i18n.language(),
        "en_US": en_us,
    }


def _rpc_media_echo_test(params: dict[str, Any]) -> dict[str, Any]:
    frame = _build_echo_media_frame(params)
    return {
        "frame_b64": base64.b64encode(frame).decode("ascii"),
        "byte_length": len(frame),
        "header_size": MEDIA_HEADER_SIZE,
    }


RPC_HANDLERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "system.ping": _rpc_system_ping,
    "system.status": _rpc_system_status,
    "system.native_info": _rpc_system_native_info,
    "mono.error_budget": _rpc_mono_error_budget,
    "calib.device90.start": _rpc_calib_device90_start,
    "calib.mono.start": _rpc_calib_mono_start,
    "viewer.trajectory": _rpc_viewer_trajectory,
    "profile.list": _rpc_profile_list,
    "profile.get_active": _rpc_profile_get_active,
    "profile.set_active": _rpc_profile_set_active,
    "profile.upsert": _rpc_profile_upsert,
    "profile.delete": _rpc_profile_delete,
    "camera.list": _rpc_camera_list,
    "camera.pin": _rpc_camera_pin,
    "session.list": _rpc_session_list,
    "task.list": _rpc_task_list,
    "task.log": _rpc_task_log,
    "task.stop": _rpc_task_stop,
    "i18n.catalog": _rpc_i18n_catalog,
    "media.echo_test": _rpc_media_echo_test,
}


# ---------------------------------------------------------------------------
# Asyncio HTTP + WebSocket Daemon Server
# ---------------------------------------------------------------------------
class DaemonServer:
    """Zero-dependency ``asyncio`` HTTP/1.1 + RFC 6455 WebSocket daemon."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        token: str | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        if token is None:
            token = os.environ.get("SM_DAEMON_TOKEN", "").strip()
        self.token = token
        self._server: asyncio.AbstractServer | None = None
        self._bound_port: int = 0
        self._client_tasks: set[asyncio.Task[Any]] = set()
        self._shutdown_event: asyncio.Event | None = None
        self._media_subscribers: dict[int, set[asyncio.Queue[bytes]]] = {}

    @property
    def bound_port(self) -> int:
        return self._bound_port

    def _is_authorized(
        self,
        headers: dict[str, str],
        query: dict[str, list[str]],
        *,
        allow_query_token: bool = False,
    ) -> bool:
        if not self.token:
            return True
        auth = headers.get("authorization", "").strip()
        if auth.lower().startswith("bearer "):
            cand = auth[7:].strip()
            if hmac.compare_digest(cand, self.token):
                return True
        if allow_query_token:
            q_tokens = query.get("token") or []
            for cand in q_tokens:
                if hmac.compare_digest(cand, self.token):
                    return True
        return False

    async def _send_http(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        body: bytes = b"",
        *,
        content_type: str = "application/json; charset=utf-8",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        reason = _STATUS_TEXT.get(status, "OK")
        lines = [
            f"HTTP/1.1 {status} {reason}",
            f"Content-Type: {content_type}",
            f"Content-Length: {len(body)}",
            "Connection: close",
            "Cache-Control: no-store",
        ]
        if extra_headers:
            for k, v in extra_headers.items():
                lines.append(f"{k}: {v}")
        head = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")
        writer.write(head + body)
        await writer.drain()

    @staticmethod
    def _sanitize_json(obj: Any) -> Any:
        import math
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: DaemonServer._sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [DaemonServer._sanitize_json(v) for v in obj]
        return obj

    @classmethod
    def _strict_json_bytes(cls, payload: Any) -> bytes:
        return json.dumps(
            cls._sanitize_json(payload),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")

    async def _send_json(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        payload: Any,
    ) -> None:
        body = self._strict_json_bytes(payload)
        await self._send_http(writer, status, body)

    async def _dispatch_rpc(self, raw_payload: str | bytes) -> dict[str, Any]:
        req_id: Any = None
        try:
            req_id, method, params = parse_rpc_request(raw_payload)
        except ValueError as exc:
            return make_rpc_error(req_id, ErrorCode.BAD_PARAMS, str(exc))

        handler = RPC_HANDLERS.get(method)
        if handler is None:
            return make_rpc_error(
                req_id,
                ErrorCode.NOT_FOUND,
                f"Unknown RPC method: {method!r}",
                hint="Inspect GET /schema for supported daemon_v1 methods.",
            )

        try:
            result = await asyncio.to_thread(handler, params)
            return make_rpc_ok(req_id, result)
        except Exception as exc:  # noqa: BLE001
            return make_rpc_exception(req_id, exc)

    async def _handle_ws_rpc(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        while True:
            msg = await _ws_read_message(reader, writer)
            if msg is None:
                return
            opcode, payload = msg
            if opcode != 0x1:
                resp = make_rpc_error(
                    None,
                    ErrorCode.BAD_PARAMS,
                    "Expected UTF-8 text JSON-RPC frame on /ws/rpc",
                )
            else:
                resp = await self._dispatch_rpc(payload)
            await _ws_send(
                writer,
                0x1,
                self._strict_json_bytes(resp),
            )

    async def _handle_ws_media(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        while True:
            msg = await _ws_read_message(reader, writer)
            if msg is None:
                return
            opcode, payload = msg
            if opcode == 0x2:
                # Validate incoming 24-byte framed daemon_v1 binary packet and echo back.
                try:
                    frame = unpack_media_frame(payload)
                    echoed = pack_media_frame(
                        stream_id=frame["stream_id"],
                        codec=frame["codec"],
                        width=frame["width"],
                        height=frame["height"],
                        seq=frame["seq"],
                        timestamp_us=frame["timestamp_us"],
                        payload=frame["payload"],
                        meta=frame["meta"],
                        flags=frame["flags"],
                    )
                    await _ws_send(writer, 0x2, echoed)
                except ValueError as exc:
                    err = make_rpc_error(None, ErrorCode.BAD_PARAMS, str(exc))
                    await _ws_send(
                        writer,
                        0x1,
                        self._strict_json_bytes(err),
                    )
            elif opcode == 0x1:
                # Support JSON command {"method": "media.echo_test", "params": {...}}
                try:
                    req_id, method, params = parse_rpc_request(payload)
                except ValueError as exc:
                    err = make_rpc_error(None, ErrorCode.BAD_PARAMS, str(exc))
                    await _ws_send(
                        writer,
                        0x1,
                        self._strict_json_bytes(err),
                    )
                    continue
                if method == "media.echo_test":
                    try:
                        binary = _build_echo_media_frame(params)
                        await _ws_send(writer, 0x2, binary)
                    except Exception as exc:  # noqa: BLE001
                        err = make_rpc_exception(req_id, exc)
                        await _ws_send(
                            writer,
                            0x1,
                            self._strict_json_bytes(err),
                        )
                else:
                    resp = await self._dispatch_rpc(payload)
                    await _ws_send(
                        writer,
                        0x1,
                        self._strict_json_bytes(resp),
                    )

    def publish_media_frame(self, packet: bytes) -> int:
        """Offer a JPEG to matching subscribers from the daemon's event loop."""
        if not isinstance(packet, bytes):
            raise TypeError("media packet must be immutable bytes")
        if len(packet) > _MEDIA_MAX_PACKET_BYTES:
            raise ValueError("media packet is too large")
        frame = unpack_media_frame(packet)
        if frame["codec"] != CODEC_JPEG or not frame["width"] or not frame["height"] or not frame["payload"]:
            raise ValueError("live media requires a nonempty JPEG frame with positive dimensions")
        subscribers = self._media_subscribers.get(frame["stream_id"], ())
        for pending in subscribers:
            if pending.full():
                pending.get_nowait()
            pending.put_nowait(packet)
        return len(subscribers)

    async def _handle_ws_media_live(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, stream_id: int,
    ) -> None:
        pending: asyncio.Queue[bytes] = asyncio.Queue(maxsize=1)
        subscribers = self._media_subscribers.setdefault(stream_id, set())
        subscribers.add(pending)

        async def send_latest() -> None:
            while True:
                packet = await pending.get()
                await asyncio.wait_for(_ws_send(writer, 0x2, packet), _MEDIA_SEND_TIMEOUT_S)

        receive = asyncio.create_task(_ws_read_message(
            reader, writer, max_bytes=125, send_timeout=_MEDIA_SEND_TIMEOUT_S,
        ))
        send = asyncio.create_task(send_latest())
        incoming = None
        try:
            done, _ = await asyncio.wait({receive, send}, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
            if receive in done:
                incoming = receive.result()
        except asyncio.CancelledError:
            writer.transport.abort()
            raise
        except (TimeoutError, ConnectionError, OSError):
            writer.transport.abort()
        finally:
            subscribers.discard(pending)
            if not subscribers:
                self._media_subscribers.pop(stream_id, None)
            receive.cancel()
            send.cancel()
            await asyncio.gather(receive, send, return_exceptions=True)

        if incoming is not None:
            try:
                await asyncio.wait_for(_ws_send(writer, 0x8, struct.pack("!H", 1003)), _MEDIA_SEND_TIMEOUT_S)
            except (TimeoutError, ConnectionError, OSError):
                writer.transport.abort()

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        live_stream: int | None = None
        task = asyncio.current_task()
        if task is not None:
            self._client_tasks.add(task)
        try:
            try:
                raw_head = await asyncio.wait_for(
                    reader.readuntil(b"\r\n\r\n"), timeout=15.0
                )
            except (
                asyncio.IncompleteReadError,
                asyncio.LimitOverrunError,
                asyncio.TimeoutError,
                ConnectionError,
                OSError,
            ):
                return

            if len(raw_head) > _MAX_HEADER_BYTES:
                await self._send_json(
                    writer,
                    400,
                    make_rpc_error(None, ErrorCode.BAD_PARAMS, "HTTP headers too large"),
                )
                return

            header_text = raw_head[:-4].decode("iso-8859-1")
            lines = header_text.split("\r\n")
            if not lines:
                return
            parts = lines[0].split(" ")
            if len(parts) < 2:
                await self._send_json(
                    writer,
                    400,
                    make_rpc_error(None, ErrorCode.BAD_PARAMS, "Malformed HTTP request line"),
                )
                return

            method = parts[0].upper()
            raw_target = parts[1]
            parsed = urlsplit(raw_target)
            path = parsed.path
            query = parse_qs(parsed.query, keep_blank_values=True)

            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            # WebSocket upgrade check
            is_ws = (
                method == "GET"
                and headers.get("upgrade", "").lower() == "websocket"
                and "upgrade" in headers.get("connection", "").lower()
                and bool(headers.get("sec-websocket-key"))
            )
            if is_ws or path in ("/ws/rpc", "/ws/media"):
                if path not in ("/ws/rpc", "/ws/media"):
                    await self._send_json(
                        writer,
                        404,
                        make_rpc_error(None, ErrorCode.NOT_FOUND, f"Unknown WS endpoint: {path}"),
                    )
                    return
                if not self._is_authorized(headers, query, allow_query_token=True):
                    await self._send_json(
                        writer,
                        401,
                        make_rpc_error(
                            None,
                            ErrorCode.PRECONDITION,
                            "Unauthorized: invalid or missing daemon token",
                        ),
                    )
                    return
                if not is_ws:
                    await self._send_json(
                        writer,
                        400,
                        make_rpc_error(
                            None,
                            ErrorCode.BAD_PARAMS,
                            "WebSocket upgrade headers required",
                        ),
                    )
                    return

                if path == "/ws/media" and "stream" in query:
                    values = query["stream"]
                    value = values[0] if len(values) == 1 else ""
                    if not (0 < len(value) <= 3 and value.isascii() and value.isdecimal()
                            and int(value) <= 255):
                        await self._send_json(
                            writer, 400,
                            make_rpc_error(None, ErrorCode.BAD_PARAMS, "stream must be one integer from 0 to 255"),
                        )
                        return
                    live_stream = int(value)

                accept = _ws_accept_key(headers["sec-websocket-key"])
                upgrade_resp = (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n"
                    "\r\n"
                ).encode("ascii")
                writer.write(upgrade_resp)
                await writer.drain()

                if path == "/ws/rpc":
                    await self._handle_ws_rpc(reader, writer)
                elif live_stream is not None:
                    await self._handle_ws_media_live(reader, writer, live_stream)
                else:
                    await self._handle_ws_media(reader, writer)
                return

            # Standard HTTP endpoints
            if method == "OPTIONS":
                await self._send_http(writer, 204, b"")
                return

            if method == "GET" and path == "/health":
                await self._send_json(
                    writer,
                    200,
                    {
                        "ok": True,
                        "protocol": PROTOCOL_VERSION,
                        "pid": os.getpid(),
                    },
                )
                return

            if method == "GET" and path == "/schema":
                await self._send_json(writer, 200, export_schema())
                return

            if method == "POST" and path == "/rpc":
                if not self._is_authorized(headers, query, allow_query_token=False):
                    await self._send_json(
                        writer,
                        401,
                        make_rpc_error(
                            None,
                            ErrorCode.PRECONDITION,
                            "Unauthorized: invalid or missing Bearer token",
                        ),
                    )
                    return

                try:
                    content_length = int(headers.get("content-length", "0"))
                except ValueError:
                    await self._send_json(
                        writer,
                        400,
                        make_rpc_error(None, ErrorCode.BAD_PARAMS, "Invalid Content-Length"),
                    )
                    return
                if content_length < 0 or content_length > _MAX_BODY_BYTES:
                    await self._send_json(
                        writer,
                        413,
                        make_rpc_error(None, ErrorCode.BAD_PARAMS, "Request body too large"),
                    )
                    return

                try:
                    body = (
                        await asyncio.wait_for(
                            reader.readexactly(content_length), timeout=15.0
                        )
                        if content_length
                        else b""
                    )
                except (asyncio.IncompleteReadError, asyncio.TimeoutError, ConnectionError, OSError):
                    return

                resp = await self._dispatch_rpc(body)
                await self._send_json(writer, 200, resp)
                return

            await self._send_json(
                writer,
                404,
                make_rpc_error(
                    None,
                    ErrorCode.NOT_FOUND,
                    f"Endpoint not found: {method} {path}",
                ),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            try:
                await self._send_json(writer, 500, make_rpc_exception(None, exc))
            except Exception:  # noqa: BLE001
                pass
        finally:
            if task is not None:
                self._client_tasks.discard(task)
            try:
                writer.close()
                if live_stream is None:
                    await writer.wait_closed()
                else:
                    try:
                        await asyncio.wait_for(writer.wait_closed(), _MEDIA_SEND_TIMEOUT_S)
                    except TimeoutError:
                        writer.transport.abort()
            except Exception:  # noqa: BLE001
                pass

    async def start(self) -> int:
        self._shutdown_event = asyncio.Event()
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self.host,
            port=self.port,
        )
        sock = self._server.sockets[0]
        self._bound_port = int(sock.getsockname()[1])
        return self._bound_port

    def request_shutdown(self) -> None:
        if self._shutdown_event is not None:
            self._shutdown_event.set()

    async def serve_until_shutdown(self) -> None:
        assert self._shutdown_event is not None
        await self._shutdown_event.wait()
        await self.close()

    async def close(self) -> None:
        for task in list(self._client_tasks):
            task.cancel()
        if self._client_tasks:
            await asyncio.gather(*list(self._client_tasks), return_exceptions=True)
        if self._server is not None:
            self._server.close()
            try:
                await asyncio.wait_for(self._server.wait_closed(), timeout=1.0)
            except asyncio.TimeoutError:
                pass
            self._server = None


def _start_stdin_watchdog(
    loop: asyncio.AbstractEventLoop,
    on_eof: Callable[[], None],
) -> threading.Thread:
    """Stop the daemon when its parent closes stdin."""

    def _watch() -> None:
        try:
            if watch_windows_stdin_pipe():
                return
            stream = getattr(sys.stdin, "buffer", sys.stdin)
            while True:
                chunk = stream.read(1)
                if not chunk:
                    break
        except Exception:  # noqa: BLE001
            pass
        finally:
            try:
                loop.call_soon_threadsafe(on_eof)
            except RuntimeError:
                pass

    t = threading.Thread(target=_watch, name="daemon-stdin-watchdog", daemon=True)
    t.start()
    return t


async def _run_daemon(args: argparse.Namespace) -> int:
    daemon = DaemonServer(host=args.host, port=args.port)
    port = await daemon.start()
    loop = asyncio.get_running_loop()

    # Best-effort signal handling (SIGINT / SIGTERM)
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            loop.add_signal_handler(sig, daemon.request_shutdown)
        except (NotImplementedError, RuntimeError):
            # Windows ProactorEventLoop does not implement add_signal_handler
            signal.signal(sig, lambda *_a: loop.call_soon_threadsafe(daemon.request_shutdown))

    if args.watch_stdin:
        _start_stdin_watchdog(loop, daemon.request_shutdown)

    handshake = {
        "ok": True,
        "protocol": PROTOCOL_VERSION,
        "port": port,
        "pid": os.getpid(),
    }
    print(json.dumps(handshake, ensure_ascii=False), flush=True)

    await daemon.serve_until_shutdown()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SphereMotion daemon_v1 zero-dependency asyncio server"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=0, help="Bind port (default: 0 = ephemeral)")
    parser.add_argument(
        "--watch-stdin",
        action="store_true",
        help="Exit cleanly when stdin reaches EOF (prevents orphan daemons).",
    )
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_run_daemon(args))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
