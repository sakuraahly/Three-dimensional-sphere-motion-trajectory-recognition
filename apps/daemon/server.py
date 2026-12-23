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
from collections import OrderedDict
import hmac
import json
import os
import re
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


def _rpc_system_state(_params: dict[str, Any]) -> dict[str, Any]:
    from dataclasses import asdict
    from apps.tools import query_app_state
    from sphere_tracker import camera_registry
    from stereo import profiles

    status = query_app_state.COMMANDS["status"]()
    reg = camera_registry.load_registry()
    active = profiles.get_active()
    from sphere_tracker.plugins import names
    detectors = list(names("detector")) or ["color", "hough", "metal", "specular"]
    return {
        "mono": status.get("calibration", {}).get("mono", {}),
        "stereo": status.get("calibration", {}).get("stereo", {}),
        "active_profile": active.name if active else None,
        "camera_roles": {role: asdict(reg.roles[role]) if role in reg.roles else None
                         for role in ("left", "right", "main")},
        "detectors": detectors,
        "containers": ["auto", "mp4", "mkv", "avi"],
        "device90": {"available": True, "calibration": status.get("calibration", {}).get("stereo", {})},
        "status": status,
    }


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
    """Resolve an RPC-supplied path without allowing workspace traversal.

    Relative paths are workspace-relative and may not escape ROOT via ``..``.
    Absolute paths are explicit destinations (native file dialog / isolated
    tests / export targets) and are kept, but still normalised via resolve().
    """
    text = str(raw or "").strip()
    if not text:
        raise ValueError("path is required")
    if "\x00" in text:
        raise ValueError("path contains a NUL byte")
    if ".." in (part for part in re.split(r"[\\/]+", text) if part):
        raise ValueError(f"path traversal is not allowed: {text!r}")
    p = Path(text).expanduser()
    if not p.is_absolute():
        p = (ROOT / p).resolve()
        if p != ROOT and not p.is_relative_to(ROOT):
            raise ValueError(f"path escapes the workspace: {text!r}")
        return p
    return p.resolve()


def _number_text(params: dict[str, Any], key: str, *, default: Any = None,
                 positive: bool = True) -> str:
    if params.get(key) in (None, ""):
        return "" if default is None else str(default)
    return f"{_float_param(params, key, positive=positive):g}"


def _container(params: dict[str, Any]) -> str:
    value = str(params.get("container") or "auto").lower()
    if value not in ("auto", "mp4", "mkv", "avi"):
        raise ValueError("container must be auto, mp4, mkv, or avi")
    return value


def _camera(params: dict[str, Any], default: str = "main") -> str:
    value = str(params.get("camera") or default).strip()
    if not value or value.lower() == "auto":
        raise ValueError("camera must identify a role or capture index")
    return value


def _diameter_m(params: dict[str, Any]) -> str:
    return f"{_float_param(params, 'diameter_mm', required=True, positive=True) / 1000:g}"


def _method(params: dict[str, Any], default: str = "color") -> str:
    value = str(params.get("detector") or params.get("method") or default)
    if value not in ("color", "motion", "hough", "specular", "fusion", "auto"):
        raise ValueError("invalid detector/method")
    return value


def _launch_detached_task(
    argv: list[str],
    title: str,
    *,
    key_prefix: str = "daemon",
) -> dict[str, Any]:
    import subprocess

    from apps.tools import app_command
    from sphere_tracker.camera_registry import no_window_kwargs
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

    # DETACHED_PROCESS 与 CREATE_NO_WINDOW 在 Win32 上互斥，不能按位或 ——
    # 独立进程组用 CREATE_NEW_PROCESS_GROUP，窗口隐藏交给 no_window_kwargs。
    spawn_kw = no_window_kwargs(
        extra_flags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    child = subprocess.Popen(
        [sys.executable, "-B", str(app_command.HOST), "--spec", str(spec_path)],
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **spawn_kw,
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
            if dev.get("step_mm") is None:
                # step_mm=None 是首拍后尚未锁定 Δd 的草稿：没有步距就没有 offset 序列，
                # 不能拿来求解（否则 None 会一路传进求解器）。
                raise ValueError(
                    "device90 draft has no locked step_mm; capture k=0 and advance with "
                    "the measured delta_d_mm to lock the step before calibrating")
            if "z_a_mm" in params or "z_b_mm" in params:
                raise ValueError("schema 2 device90 session rejects z_a_mm/z_b_mm; use --session with step_mm only")
            # 板规格/中轴/转角/底线偏移/导轨模式一律以 session.json 记录为权威，
            # 不能拿界面表单的默认值（8x5/25）拼进 --session 命令行——后端会按
            # “显式参数与会话不一致”直接退出 2。
            from calib.device90_session import (
                Device90SessionError, load_device90_session)
            try:
                session = load_device90_session(session_file)
            except Device90SessionError as exc:
                raise ValueError(f"Invalid device90 session.json: {exc}") from exc
            left_intr = str(params.get("left_intrinsics") or "").strip()
            right_intr = str(params.get("right_intrinsics") or "").strip()
            merged_intr = str(params.get("intrinsics") or "").strip()
            board = session.board
            argv = _actions.calibrate_device90_args(
                session_json=str(session_file), intrinsics=merged_intr,
                left_intrinsics=left_intr, right_intrinsics=right_intr,
                board={"cols": str(int(board["cols"])),
                       "rows": str(int(board["rows"])),
                       "square": f"{float(board['square_mm']):g}"},
                out=str(params.get("out") or ""),
                rot_axis=session.rotation_axis,
                rot_angle=session.rotation_angle_deg,
                origin_shift_mm=float(session.origin_shift_mm),
                rail_mode=str(session.rail_mode),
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
        origin_shift_mm=params.get("origin_shift_mm", ""),
        rail_mode=str(params.get("rail_mode") or ""),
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
    raw_dir = str(params.get("frames_dir") or params.get("image_dir") or params.get("dir") or "").strip()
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
    square_mm = _float_param({"square_mm": params.get("square", params.get("square_mm"))},
                             "square_mm", default=25.0, positive=True)

    argv = _actions.calibrate_mono(
        frames_dir=str(dir_path),
        cols=str(board_cols),
        rows=str(board_rows),
        square=f"{square_mm:g}",
        wide_angle=bool(params.get("wide_angle", params.get("rational_model", False))),
        fix_principal_point=bool(params.get("fix_principal_point", False)),
    )
    out_str = str(params.get("output") or params.get("out") or "").strip()
    if out_str:
        argv = [*argv, "--out", out_str]
    cam_label = str(params.get("role") or params.get("camera") or "").strip()
    title = f"calibrate-mono · {cam_label or dir_path.name}"
    return _launch_detached_task(argv, title)


def _rpc_mono_capture_start(params: dict[str, Any]) -> dict[str, Any]:
    _release_previews("mono.capture.start")
    from apps import _actions
    camera = _camera(params)
    board = {k: _number_text(params, k, default=d) for k, d in
             (("cols", 8), ("rows", 5), ("square", 25))}
    target = _number_text(params, "target", default=15)
    extra = ["--camera", camera]
    for key, flag in (("relax_after", "--relax-after"), ("stationary_px", "--stationary-px"),
                      ("min_sharpness", "--min-sharpness"), ("width", "--width"),
                      ("height", "--height"), ("fps", "--fps"),
                      ("exposure_us", "--exposure-us"), ("timeout", "--timeout")):
        value = _number_text(params, key)
        if value:
            extra.extend((flag, value))
    if params.get("relaxed"):
        extra.append("--relaxed")
    if params.get("high_speed"):
        extra.append("--high-speed")
    folder = _actions.new_mono_session(camera=camera, board=board)
    argv = _actions.capture_board(out=folder, cols=board["cols"], rows=board["rows"],
                                  square=board["square"], target=target, extra=extra)
    return {**_launch_detached_task(argv, "mono-capture"), "session": str(folder)}


def _rpc_mono_calib_load(params: dict[str, Any]) -> dict[str, Any]:
    from calib.mono_calib import load_mono
    raw = str(params.get("path") or "").strip()
    if not raw:
        raise ValueError("Missing required parameter 'path'")
    path = _resolve_repo_path(raw)
    data = load_mono(path)
    return {"path": str(path), **{k: data.get(k) for k in
            ("fx", "fy", "rms_px", "image_size", "device_identity")}}


def _rpc_mono_record_start(params: dict[str, Any]) -> dict[str, Any]:
    _release_previews("mono.record.start")
    from apps import _actions
    from apps._mono_sessions import create_mono_session
    camera = _camera(params)
    duration = _number_text(params, "duration", default=10)
    container = _container(params)
    session = create_mono_session(camera=camera)
    ext = "mkv" if container == "auto" else container
    argv = _actions.record_mono(camera, duration, session / f"clip.{ext}",
        width=_number_text(params, "width"), height=_number_text(params, "height"),
        fps=_number_text(params, "fps"), container=container,
        backend=str(params.get("backend") or ""), countdown=_number_text(params, "countdown"),
        codec=str(params.get("codec") or ""), label=str(params.get("label") or ""),
        no_preview=bool(params.get("no_preview", True)))
    return {**_launch_detached_task(argv, "mono-record"), "session": str(session)}


def _rpc_mono_video_analyze(params: dict[str, Any]) -> dict[str, Any]:
    from apps import _actions
    raw = str(params.get("video") or params.get("session") or "").strip()
    if not raw:
        raise ValueError("video or session is required")
    path = _resolve_repo_path(raw)
    if path.is_dir():
        from apps._mono_sessions import find_clip
        clip = find_clip(path)
    else:
        clip = path
    if not clip or not clip.is_file():
        raise FileNotFoundError(f"video not found: {raw}")
    argv = _actions.run_video(clip, diameter_m=_diameter_m(params), method=_method(params),
                              out=clip.parent / "derived" / "annotated.mp4",
                              csv=clip.parent / "derived" / "trajectory.csv",
                              vis_json=clip.parent / "derived" / "visualization.json")
    return _launch_detached_task(argv, "mono-video-analyze")


def _rpc_mono_realtime_start(params: dict[str, Any]) -> dict[str, Any]:
    from apps import _actions
    argv = _actions.run_realtime(diameter_m=_diameter_m(params), method=_method(params),
        preset=str(params.get("preset") or ""), width=_number_text(params, "width"),
        height=_number_text(params, "height"), fps=_number_text(params, "fps"),
        detect_width=_number_text(params, "detect_width"),
        display_width=_number_text(params, "display_width"))
    argv += ["--camera", _camera(params)]
    return _launch_detached_task(argv, "mono-realtime")


def _d90_path(params: dict[str, Any]) -> Path:
    raw = str(params.get("root") or "").strip()
    if not raw:
        raise ValueError("root is required")
    return _resolve_repo_path(raw) / "session.json"


def _d90_load(params: dict[str, Any]):
    from calib.device90_session import load_device90_draft
    return load_device90_draft(_d90_path(params))


def _d90_save(session) -> dict[str, Any]:
    from calib.device90_session import write_device90_draft
    write_device90_draft(session.source_path, session)
    return _d90_status({"root": str(session.source_path.parent)})


def _d90_status(params: dict[str, Any]) -> dict[str, Any]:
    session = _d90_load(params)
    stations = []
    for segment in ("A", "B"):
        for frame in session.stages[segment].frames:
            stations.append({"segment": segment, "k": frame.position_index,
                             "delta_d_mm": frame.offset_mm, "file": frame.file,
                             "qc_status": frame.status, "detection_mode": frame.detection_mode,
                             "detected_corners": frame.corner_count,
                             "sharpness": next((h.get("sharpness") for h in frame.history
                                                if isinstance(h, dict) and "sharpness" in h), None)})
    # step_mm 在首拍后、advance 锁定前是 None；此时只有 k=0，累计位移就是 0，
    # 不能让 None 参与乘法（否则前端拿到 NaN / 后端 TypeError）。
    delta_d_mm = (0.0 if session.step_mm is None
                  else session.current_k * session.step_mm)
    return {"root": str(session.source_path.parent), "capture_schema": 2,
            "active_segment": session.active_stage, "k": session.current_k,
            "delta_d_mm": delta_d_mm,
            "step_mm": session.step_mm, "awaiting_move": session.awaiting_move,
            "status": "本段已结束" if session.history and session.history[-1] == {"finished": session.active_stage} else
                      "待移动" if session.awaiting_move else "待拍摄",
            "board": session.board,
            "cameras": {key: session.stages[key].camera for key in ("A", "B")},
            "stations": stations}


def _d90_create(params: dict[str, Any]) -> dict[str, Any]:
    from calib.device90_session import Device90Session, Device90Stage, write_device90_draft
    path = _d90_path(params)
    if path.exists():
        raise FileExistsError(f"session already exists: {path}")
    # 新建时只锁定板格（默认 8×5×15）；step_mm 允许为 None —— 首拍 k=0 的 offset
    # 与步距无关，用户先拍首站，再在 advance 时用实测 Δd 原子锁定步距。
    step_mm: float | None = None
    if params.get("step_mm") not in (None, ""):
        step_mm = _float_param(params, "step_mm", positive=True)
    cols = int(params.get("cols", 8))
    rows = int(params.get("rows", 5))
    square = _float_param(params, "square", default=15.0, positive=True)
    if cols < 2 or rows < 2:
        raise ValueError("cols and rows must be >= 2")
    left = str(params.get("left_cam") or "left").strip()
    right = str(params.get("right_cam") or "right").strip()
    if not left or not right:
        raise ValueError("left_cam and right_cam are required")
    session = Device90Session(step_mm=step_mm, motion_axis_device="+rail_back",
        origin_marker="mechanical_zero", rotation_axis="y", rotation_angle_deg=90.0,
        board={"cols": cols, "rows": rows, "square_mm": square},
        stages={"A": Device90Stage(camera=left), "B": Device90Stage(camera=right)},
        source_path=path)
    write_device90_draft(path, session)
    return _d90_status({"root": str(path.parent)})


def _d90_advance(params: dict[str, Any]) -> dict[str, Any]:
    session = _d90_load(params)
    if not session.awaiting_move:
        raise ValueError("capture current station before advancing")
    if session.history and session.history[-1] == {"finished": session.active_stage}:
        raise ValueError("segment already finished")
    delta = _float_param(params, "delta_d_mm", required=True, positive=True)
    if session.step_mm is None:
        # 首拍后第一次后移：用实测 Δd 原子锁定步距，并确认实际移动；一次写盘完成，
        # 不会出现"步距已锁、k 未推进"的中间态。
        session.step_mm = delta
    elif abs(delta - session.step_mm) > 1e-6:
        # 后续步距必须与锁定值一致；不一致直接拒绝且不推进 k。
        raise ValueError("delta_d_mm must equal locked step_mm")
    if session.active_stage == "B" and session.current_k + 1 not in {
            f.position_index for f in session.stages["A"].frames}:
        raise ValueError("B cannot advance beyond captured A stations")
    session.current_k += 1
    session.awaiting_move = False
    return _d90_save(session)


def _d90_finish(params: dict[str, Any]) -> dict[str, Any]:
    session = _d90_load(params)
    if not session.stages[session.active_stage].frames:
        raise ValueError("capture at least one station before finishing segment")
    if session.active_stage == "B":
        a = {f.position_index for f in session.stages["A"].frames}
        b = {f.position_index for f in session.stages["B"].frames}
        if a != b:
            raise ValueError(f"A/B station indices must match: A={sorted(a)}, B={sorted(b)}")
    session.history.append({"finished": session.active_stage})
    session.awaiting_move = False
    return _d90_save(session)


def _d90_switch_b(params: dict[str, Any]) -> dict[str, Any]:
    session = _d90_load(params)
    if session.active_stage != "A" or not session.history or session.history[-1] != {"finished": "A"}:
        raise ValueError("finish A before switching to B")
    if params.get("confirmed_reset_and_rotate") is not True:
        raise ValueError("confirm reset to k=0 and 90 degree rotation")
    session.active_stage = "B"
    session.current_k = 0
    session.awaiting_move = False
    session.status = "draft"
    return _d90_save(session)


def _d90_capture(params: dict[str, Any], *, retake: bool = False) -> dict[str, Any]:
    _release_previews("device90.session.capture")
    import cv2
    from calib.device90_calib import detect_device90_board
    from calib.device90_session import Device90Frame
    from sphere_tracker.sources import open_camera_arg
    session = _d90_load(params)
    if (session.history and session.history[-1] == {"finished": session.active_stage}) or (session.awaiting_move and not retake):
        raise ValueError("station is not ready for capture")
    stage = session.stages[session.active_stage]
    if session.step_mm is None and session.current_k != 0:
        # 首拍 k=0 不依赖步距；k>=1 必须先经 advance 锁定正 Δd，否则 offset 无法确定。
        raise ValueError("step_mm not locked; advance with the measured delta_d_mm first")
    if session.active_stage == "B" and session.current_k not in {
            f.position_index for f in session.stages["A"].frames}:
        raise ValueError("B station has no matching A station")
    source = None
    try:
        source = open_camera_arg(stage.camera, width=0, height=0)
        ok, frame = source.read()[:2]
        if not ok or frame is None:
            raise RuntimeError("camera did not return a frame")
    except Exception as exc:
        raise RuntimeError(f"camera_unavailable: {stage.camera}: {exc}") from exc
    finally:
        if source is not None:
            release = getattr(source, "release", None) or getattr(source, "close", None)
            if release:
                try:
                    release()
                except Exception:
                    pass
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    observation = detect_device90_board(gray, session.board_spec)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    folder = session.source_path.parent / ("left" if session.active_stage == "A" else "board_b")
    folder.mkdir(parents=True, exist_ok=True)
    image = folder / f"shot_{session.current_k}.png"
    if retake and image.exists():
        import shutil
        backup = session.source_path.parent / "history" / f"k_{session.current_k}_{session.active_stage}"
        backup.mkdir(parents=True, exist_ok=True)
        shutil.move(str(image), str(backup / f"{int(time.time()*1000)}_{image.name}"))
    if not cv2.imwrite(str(image), frame):
        raise OSError(f"failed to save frame: {image}")
    stage.frames = [f for f in stage.frames if f.position_index != session.current_k]
    stage.resolution = (frame.shape[1], frame.shape[0])
    stage.frames.append(Device90Frame(position_index=session.current_k,
        offset_mm=(0.0 if session.step_mm is None
                   else session.current_k * session.step_mm),
        file=image.relative_to(session.source_path.parent).as_posix(),
        captured_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        status={"full_board": "ok", "partial_subgrid": "partial"}.get(observation.detection_mode, "invalid"),
        detection_mode=observation.detection_mode, corner_count=observation.corner_count,
        grid_shape=observation.grid_shape, history=[{"sharpness": sharpness}]))
    session.awaiting_move = True
    return _d90_save(session)


def _d90_retake(params: dict[str, Any]) -> dict[str, Any]:
    session = _d90_load(params)
    if not any(f.position_index == session.current_k for f in session.stages[session.active_stage].frames):
        raise ValueError("no current station to retake")
    return _d90_capture(params, retake=True)


def _rpc_mono_focal_estimate_start(params: dict[str, Any]) -> dict[str, Any]:
    from apps import _actions
    argv = _actions.calibrate_focal(diameter_m=_diameter_m(params),
        distance_m=f"{_float_param(params, 'distance_mm', required=True, positive=True) / 1000:g}",
        extra=["--camera", _camera(params)])
    return _launch_detached_task(argv, "mono-focal-estimate")


def _rpc_mono_color_calib_start(params: dict[str, Any]) -> dict[str, Any]:
    from apps import _actions
    return _launch_detached_task(_actions.calibrate_color(camera=_camera(params)), "mono-color-calib")


def _rpc_mono_sessions_list(_params: dict[str, Any]) -> dict[str, Any]:
    from apps import _actions
    root = _actions.MONO_ROOT
    items = []
    if root.is_dir():
        for folder in sorted((p for p in root.iterdir() if p.is_dir()), reverse=True):
            meta = folder / "session.json"
            doc = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}
            items.append({"path": str(folder), "board_spec": doc.get("board_spec", doc.get("board")),
                          "frame_count": sum(1 for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))})
    return {"items": items, "total": len(items)}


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


# ---------------------------------------------------------------------------
# FOV Manager & calibration sync RPCs (S5-A)
#
# 唯一数据源仍是 stereo.profiles（装置档案）与 apps._fov_store（字段搬运）：
# 本层只做「解析参数 → 备份 → 调存储层 → 归一化返回」，不重写 FOV 校验。
# 这样 FOV 管理器、双目窗开关、录制链路看到的始终是同一份档案字段
# （``fov`` / ``fov_apply``）。
# ---------------------------------------------------------------------------
_FOV_RECORD_KEYS = (
    "reference_side", "crop_side", "crop_rect", "target_size",
    "scale", "method", "inliers", "quality",
    "left_size", "right_size", "measured_at", "source",
)


def _fov_store_path(params: dict[str, Any]) -> Path:
    """解析装置档案文件路径；``path`` / ``root`` 覆盖仅用于隔离测试。"""
    from stereo import profiles

    raw_path = str(params.get("path") or "").strip()
    raw_root = str(params.get("root") or "").strip()
    if raw_path and raw_root:
        raise ValueError("path 与 root 二选一，不能同时给")
    if raw_path:
        return _resolve_repo_path(raw_path)
    if raw_root:
        return _resolve_repo_path(raw_root) / "config" / "profiles.json"
    return Path(profiles.DEFAULT_PATH)


def _fov_backup_store(path: Path) -> str | None:
    """写档前把旧档案拷进 backup/，返回可展示路径；首次写档无备份。"""
    import shutil
    from datetime import datetime

    if not path.is_file():
        return None
    backup_dir = path.parent / "backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dst = backup_dir / f"{path.stem}_{stamp}{path.suffix}"
    n = 2
    while dst.exists():
        dst = backup_dir / f"{path.stem}_{stamp}_{n}{path.suffix}"
        n += 1
    shutil.copy2(path, dst)
    return dst.relative_to(ROOT).as_posix() if dst.is_relative_to(ROOT) else str(dst)


def _fov_target_profile(params: dict[str, Any], path: Path, *, required: bool = True):
    """显式 ``profile`` 优先，缺省取当前激活档案。"""
    from stereo import profiles

    raw = params.get("profile")
    if raw is not None:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("profile 必须是非空档案名")
        name = raw.strip()
        prof = profiles.get_profile(name, path)
        if prof is None:
            raise KeyError(f"Profile not found: {name!r}")
        return prof
    prof = profiles.get_active(path)
    if prof is None and required:
        raise ValueError("没有激活的装置档案；请先设置当前档案或显式传 profile")
    return prof


def _fov_snapshot(profile: Any, path: Path) -> dict[str, Any]:
    """把档案里的 FOV 记录 + 标定联动状态归一成界面可直接消费的干净结构。"""
    from apps import _fov_store
    from stereo import profiles

    fov = dict(profile.fov) if isinstance(profile.fov, dict) else None
    enabled = bool(profile.fov_apply)
    rect = list(fov["crop_rect"]) if fov and fov.get("crop_rect") else None
    target = list(fov["target_size"]) if fov and fov.get("target_size") else None
    margin = None
    if rect and len(rect) == 4 and target and len(target) == 2:
        # left/top 是裁剪框原点；right/bottom 是相对共同输出尺寸的余量。
        margin = {
            "left": int(rect[0]), "top": int(rect[1]),
            "right": int(target[0]) - int(rect[0]) - int(rect[2]),
            "bottom": int(target[1]) - int(rect[1]) - int(rect[3]),
        }

    specs = profiles.calibration_specs(profile)
    st = profiles.profile_calibration_status(profile)
    calib_path = (
        specs.path.relative_to(ROOT).as_posix()
        if specs.path is not None and specs.path.is_relative_to(ROOT)
        else (str(specs.path) if specs.path is not None else None)
    )
    calib_fov: dict[str, Any] | None = None
    calib_fov_record: dict[str, Any] | None = None
    if specs.path is not None:
        json_path = _fov_store.calibration_json_path(specs.path)
        if json_path.is_file():
            try:
                doc = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                doc = {}
            raw = doc.get("fov") if isinstance(doc, dict) else None
            if isinstance(raw, dict) and raw:
                calib_fov = {k: raw.get(k) for k in
                             ("scale", "crop_rect", "target_size")}
                # 保留完整记录，界面「从标定同步」可直接交给 fov.set 校验写档。
                calib_fov_record = {k: raw[k] for k in _FOV_RECORD_KEYS if k in raw}
    fov_matches: bool | None = None
    if fov and calib_fov:
        fov_matches = all(
            (float(fov[k]) == float(calib_fov[k])) if k == "scale"
            else ([int(v) for v in fov[k]] == [int(v) for v in calib_fov[k]])
            for k in ("scale", "crop_rect", "target_size")
            if fov.get(k) is not None and calib_fov.get(k) is not None
        )

    return {
        "profile": profile.name,
        "stereo_mode": profile.stereo_mode,
        "enabled": enabled,
        "fov_apply": enabled,
        "has_record": bool(fov),
        "fov": fov,
        "scale": fov.get("scale") if fov else None,
        "reference_side": fov.get("reference_side") if fov else None,
        "crop_side": fov.get("crop_side") if fov else None,
        "crop_rect": rect,
        "target_size": target,
        "margin": margin,
        "method": fov.get("method") if fov else None,
        "inliers": fov.get("inliers") if fov else None,
        "quality": fov.get("quality") if fov else None,
        "left_size": fov.get("left_size") if fov else None,
        "right_size": fov.get("right_size") if fov else None,
        "measured_at": fov.get("measured_at") if fov else None,
        "source": fov.get("source") if fov else None,
        "status": (
            "applied" if enabled and fov
            else "stored" if fov else "empty"
        ),
        "calibration": {
            "state": st.state,
            "label": profiles.CALIBRATION_STATUS_LABELS.get(st.state, st.state),
            "detail": st.reason,
            "path": calib_path,
            "specs_inline": profiles.format_specs_inline(specs),
            "has_fov_record": bool(calib_fov),
            "fov": calib_fov,
            "fov_record": calib_fov_record,
            "fov_matches": fov_matches,
        },
        "store": str(path),
    }


def _rpc_fov_get(params: dict[str, Any]) -> dict[str, Any]:
    path = _fov_store_path(params)
    prof = _fov_target_profile(params, path, required=False)
    if prof is None:
        return {
            "profile": None, "enabled": False, "fov_apply": False,
            "has_record": False, "fov": None, "status": "no_active_profile",
            "calibration": None, "store": str(path),
        }
    return _fov_snapshot(prof, path)


def _rpc_fov_set(params: dict[str, Any]) -> dict[str, Any]:
    import dataclasses

    from stereo import profiles

    path = _fov_store_path(params)
    prof = _fov_target_profile(params, path)

    if "enabled" in params:
        enabled = params["enabled"]
        if not isinstance(enabled, bool):
            raise ValueError("enabled 必须是布尔值")
    else:
        enabled = bool(prof.fov_apply)

    # fov_deg 是可选的标注：项目里的 FOV 是「两路固有视场差」，权威几何字段是
    # scale / crop_rect / target_size。角度只作为测量来源写进 source，不伪造裁剪框。
    fov_deg: float | None = None
    if params.get("fov_deg") is not None:
        fov_deg = _float_param(params, "fov_deg", positive=True)
        if fov_deg > 180.0:
            raise ValueError("fov_deg 必须在 (0, 180] 内")

    if "fov" in params:
        raw = params["fov"]
        if raw is None:
            new_fov = None
        elif isinstance(raw, dict):
            new_fov = dict(raw)  # 整份替换；校验交给 profiles._check_fov
        else:
            raise ValueError("fov 必须是对象或 null")
    else:
        fields = {k: params[k] for k in _FOV_RECORD_KEYS if k in params}
        if fields:
            new_fov = dict(prof.fov or {})
            new_fov.update(fields)  # 逐字段更新，未给的保留
        else:
            new_fov = dict(prof.fov) if prof.fov else None

    if new_fov and fov_deg is not None and not new_fov.get("source"):
        new_fov["source"] = f"manual:fov_deg={fov_deg:g}"
    if enabled and not new_fov:
        raise ValueError("没有 FOV 记录，不能启用应用开关；请先提供 fov 记录字段")

    backup = _fov_backup_store(path)
    saved = profiles.upsert(
        dataclasses.replace(prof, fov=new_fov, fov_apply=enabled),
        replace_existing=True, path=path,
    )
    return {**_fov_snapshot(saved, path), "backup": backup, "fov_deg": fov_deg}


def _rpc_fov_reset(params: dict[str, Any]) -> dict[str, Any]:
    import dataclasses

    from stereo import profiles

    path = _fov_store_path(params)
    prof = _fov_target_profile(params, path)
    backup = _fov_backup_store(path)
    saved = profiles.upsert(
        dataclasses.replace(prof, fov=None, fov_apply=False),
        replace_existing=True, path=path,
    )
    return {**_fov_snapshot(saved, path), "backup": backup, "reset": True}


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
    # `camera.pin` 只认界面和 daemon_types.d.ts 约定的三个角色；写进
    # cameras.json 之前先挡掉，别让拼错的角色在配置里长出来。
    if role not in ("left", "right", "main"):
        raise ValueError(f"Invalid camera role: {role!r} (expected left/right/main)")

    value = str(params.get("value") or "").strip()

    # `{ role, value }` 形式：直接委托给 `app_command.py::_pin_camera`，也就是
    # 与 `cameras.py pin <role> <value>` 同一套解析（id:/port:/name:/serial:/
    # capture-index:/数字）。daemon 里不再抄第二份取值语法，避免两边漂移。
    if value:
        from apps.tools import app_command

        # `#0` 是界面常见的写法，cameras.py 认纯数字，归一一下。
        normalized = value[1:].strip() if value.startswith("#") else value
        if normalized.lower() == "auto":
            # `auto`：撤销该角色的手工绑定，剩下的交给自动挑选。
            reg = cr.load_registry()
            reg.roles.pop(role, None)
            cr.save_registry(reg)
            return {
                "role": role, "value": value, "spec": None,
                "roles": {k: asdict(v) for k, v in reg.roles.items()},
            }
        try:
            out = app_command._pin_camera(role, normalized)
        except RuntimeError as exc:
            # 工具非零退出是"取值不合法/设备不匹配"，按坏参数回，别报 internal。
            raise ValueError(str(exc)) from exc
        reg = cr.load_registry()
        spec = reg.roles.get(role)
        return {
            **out,
            "spec": asdict(spec) if spec is not None else None,
            "roles": {k: asdict(v) for k, v in reg.roles.items()},
        }

    # 原来的逐字段形式（identity / serial / index / capture_index / backend …）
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


def _rpc_camera_probe(_params: dict[str, Any]) -> dict[str, Any]:
    _release_previews("camera.probe")
    return _launch_detached_task(
        [sys.executable, "-B", str(ROOT / "apps" / "tools" / "cameras.py"), "doctor"],
        "camera-doctor", key_prefix="camera-doctor")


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


# ---------------------------------------------------------------------------
# S5-B: task-ledger delta (`task.events`) + incremental log tail
#
# 账本极短，(mtime_ns, size) 一旦不变就完全没有新记录 —— 轮询直接走 stamp
# 快路径，不读账本、不拼 DOM，空闲时近乎零开销。只有 stamp 变了才做增量 diff，
# 并把"当前快照"按 stamp 缓存，供下一次请求比对出 changed / dropped。
# ---------------------------------------------------------------------------
_TASK_EVENTS_CACHE_LIMIT = 16
_task_events_lock = threading.Lock()
_task_events_cache: "OrderedDict[str, dict[str, Any]]" = OrderedDict()


def _task_events_stamp_text(stamp: tuple[int, int] | None = None) -> str:
    """把 ``registry_stamp()`` 编成不透明但稳定的字符串，原样回给客户端。"""
    if stamp is None:
        from apps._task_registry import registry_stamp

        stamp = registry_stamp()
    return f"{int(stamp[0])}-{int(stamp[1])}"


def _task_signature(item: dict[str, Any]) -> tuple[Any, ...]:
    """一行任务的可比指纹；elapsed_s 会随时间漂移，故意排除。"""
    return (
        str(item.get("key") or ""),
        str(item.get("title") or ""),
        str(item.get("owner") or ""),
        item.get("exit_code"),
        str(item.get("state") or ""),
        str(item.get("started_at") or ""),
    )


def _rpc_task_events(params: dict[str, Any]) -> dict[str, Any]:
    """返回任务账本增量：stamp 未变则空响应，变了才读账本并 diff。"""
    from apps._task_registry import registry_stamp
    from apps.tools import query_app_state

    stamp = _task_events_stamp_text(registry_stamp())
    since = params.get("since_stamp")
    since_text = since.strip() if isinstance(since, str) else ""

    with _task_events_lock:
        cached = _task_events_cache.get(since_text) if since_text else None
        if cached is not None and since_text == stamp:
            _task_events_cache.move_to_end(since_text)
            return {
                "stamp": stamp,
                "changed": False,
                "running_count": cached["running_count"],
                "tasks": [],
                "dropped": [],
            }

        if os.environ.get("SPHERE_TASK_REGISTRY"):
            from apps._task_registry import REGISTRY_PATH
            rows: dict[str, dict[str, Any]] = {}
            if REGISTRY_PATH.is_file():
                for line in REGISTRY_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(record, dict) and record.get("key"):
                        rows.setdefault(str(record["key"]), {}).update(record)
            raw_items = []
            for row in sorted(rows.values(), key=lambda r: r.get("started") or 0, reverse=True)[:80]:
                started, ended = row.get("started"), row.get("ended")
                code = row.get("exit_code")
                raw_items.append({
                    "key": row["key"], "title": row.get("title") or "(untitled)",
                    "owner": row.get("owner") or "", "exit_code": code,
                    "state": "running" if ended is None else ("done" if code in (0, None) else "failed"),
                    "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(started)))
                    if started else "",
                    "elapsed_s": round(float(ended) - float(started), 1) if started and ended else None,
                })
        else:
            raw_items = query_app_state.COMMANDS["tasks"]().get("items") or []
        items = [dict(it) for it in raw_items if isinstance(it, dict)]
        current = {it["key"]: it for it in items if it.get("key")}
        running_count = sum(1 for it in items if it.get("state") == "running")

        changed_items = items
        dropped: list[str] = []
        if cached is not None:
            previous = cached["current"]
            changed_items = [
                it for it in items
                if it.get("key") not in previous
                or _task_signature(it) != previous[it.get("key")]
            ]
            dropped = sorted(set(previous) - set(current))

        _task_events_cache[stamp] = {"running_count": running_count, "current": current}
        _task_events_cache.move_to_end(stamp)
        while len(_task_events_cache) > _TASK_EVENTS_CACHE_LIMIT:
            _task_events_cache.popitem(last=False)

        return {
            "stamp": stamp,
            "changed": True,
            "running_count": running_count,
            "tasks": changed_items,
            "dropped": dropped,
        }


def _task_log_incremental(base: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """给 ``task.log`` 加字节偏移尾部字段；不传 offset/max_bytes 时调用方契约不变。"""
    offset = _opt_int_param(params.get("offset"), "offset")
    max_bytes = _opt_int_param(params.get("max_bytes"), "max_bytes")
    offset = max(0, offset or 0)
    max_bytes = 64 * 1024 if max_bytes is None else max(1, min(max_bytes, 1024 * 1024))

    rel = str(base.get("log") or "")
    path = _resolve_repo_path(rel) if rel else None
    chunk = b""
    size = 0
    if path is not None and path.is_file():
        try:
            size = path.stat().st_size
            if offset > size:  # 日志轮转/截断后从头再来
                offset = 0
            with path.open("rb") as fh:
                fh.seek(offset)
                chunk = fh.read(max_bytes)
        except OSError:
            chunk = b""
            size = 0
    next_offset = offset + len(chunk)
    if next_offset < size and len(chunk) == max_bytes:
        # 截断处回退到最后一个完整行，下次从行边界继续，避免半行重复。
        nl = chunk.rfind(b"\n")
        if nl >= 0:
            chunk = chunk[:nl + 1]
            next_offset = offset + len(chunk)
    return {
        **base,
        "offset": offset,
        "next_offset": next_offset,
        "lines": chunk.decode("utf-8", errors="replace").splitlines(),
        "truncated": next_offset < size,
    }


def _rpc_help_topics(params: dict[str, Any]) -> dict[str, Any]:
    from apps.help_content import SECTIONS

    words = str(params.get("query") or "").lower().split()
    sections = []
    for sid, title, entries in SECTIONS:
        items = [{"title": name, "body": body} for name, body in entries
                 if all(word in f"{name}\n{body}".lower() for word in words)]
        if items:
            sections.append({"id": sid, "title": title, "items": items})
    return {"sections": sections, "total": sum(len(s["items"]) for s in sections)}


def _rpc_stereo_validate(params: dict[str, Any]) -> dict[str, Any]:
    from apps import _actions

    method = str(params.get("method") or "joint")
    mode = str(params.get("mode") or "parallel")
    if method not in ("joint", "chain", "chain_dual", "axial", "device90"):
        raise ValueError("invalid calibration method")
    if mode not in ("parallel", "angled"):
        raise ValueError("mode must be parallel or angled")
    _container(params)
    for key in ("cols", "rows", "square", "target", "stationary_px", "min_sharpness",
                "expected_baseline_mm", "width", "height", "fps", "exposure_us", "duration"):
        _number_text(params, key)
    if "axis" in params and params["axis"] not in ("x", "y", "z", "-x", "-y", "-z"):
        raise ValueError("invalid rotation axis")
    root = _resolve_repo_path(str(params.get("root") or _actions.chain_dirs()["left"].parent))
    dirs = _actions.chain_dirs(root)
    needed = ({"joint": (), "chain": ("left", "right", "ref_left", "ref_right"),
               "chain_dual": ("left", "board_b", "pair", "ref_pair_left", "ref_pair_right"),
               "axial": ("left", "right"), "device90": ("left", "board_b")})[method]
    missing = [name for name in needed if not dirs[name].is_dir() or not any(dirs[name].iterdir())]
    return {"ok": not missing, "method": method, "mode": mode,
            "root": str(root), "missing": missing,
            "directories": {name: str(dirs[name]) for name in needed}}


def _rpc_stereo_start(params: dict[str, Any]) -> dict[str, Any]:
    _release_previews("stereo.start")
    from apps import _actions

    action = str(params.get("action") or "")
    board = {"cols": str(params.get("cols") or 8), "rows": str(params.get("rows") or 5),
             "square": str(params.get("square") or 25), "target": str(params.get("target") or 20)}
    mode = str(params.get("mode") or "parallel")
    method = str(params.get("method") or "joint")
    _rpc_stereo_validate(params)
    root = _resolve_repo_path(str(params.get("root") or _actions.chain_dirs()["left"].parent))
    if action == "check-chain":
        argv = _actions.check_chain_inputs(cols=board["cols"], rows=board["rows"],
            square=board["square"], dirs=_actions.chain_dirs(root),
            mode={"chain_dual": "dual", "device90": "device90"}.get(method, "single"))
    elif action == "capture":
        stage = str(params.get("stage") or "left")
        if stage not in ("left", "right", "ref", "dual_b", "ref_pair"):
            raise ValueError("invalid capture stage")
        argv = _actions.capture_chain_frames(stage=stage, cols=board["cols"],
            rows=board["rows"], square=board["square"], target=board["target"],
            dirs=_actions.chain_dirs(root), high_speed=bool(params.get("high_speed")))
    elif action == "calibrate":
        checked = _rpc_stereo_validate(params)
        if not checked["ok"]:
            raise ValueError("missing calibration images: " + ", ".join(checked["missing"]))
        if method == "device90":
            return _rpc_calib_device90_start({**params, "root": str(root),
                "board_cols": board["cols"], "board_rows": board["rows"],
                "square_mm": board["square"]})
        if method == "axial":
            argv = _actions.calibrate_axial_args(root=str(root), board=board,
                out=str(params.get("out") or ""),
                expected_baseline_mm=params.get("expected_baseline_mm", ""),
                force_save=bool(params.get("force_save")))
        else:
            argv = _actions.calibrate_args(method, board=board, mode=mode,
                dirs=_actions.chain_dirs(root), force_save=bool(params.get("force_save")),
                stationary=_number_text(params, "stationary_px"),
                sharpness=_number_text(params, "min_sharpness"),
                relaxed=bool(params.get("relaxed")), use_fov=bool(params.get("apply_fov", True)),
                baseline=params.get("expected_baseline_mm"),
                rational_model=bool(params.get("wide_angle")),
                fix_principal_point=bool(params.get("fix_principal_point")),
                pair_camera=str(params.get("co_frame_camera") or "left"),
                width=_number_text(params, "width"), height=_number_text(params, "height"),
                fps=_number_text(params, "fps"), exposure_us=_number_text(params, "exposure_us"),
                high_speed=bool(params.get("high_speed")))
    elif action == "record":
        container = _container(params)
        argv = _actions.record_args(out=str(ROOT / "data" / "stereo"), mode=mode,
            duration=str(params.get("duration") or 10), container=container,
            width=str(params.get("width") or ""), height=str(params.get("height") or ""),
            fps=str(params.get("fps") or ""), high_speed=bool(params.get("high_speed")),
            exposure_us=_number_text(params, "exposure_us"), label=str(params.get("label") or ""))
        argv = [x for x in argv if x not in ("--preview", "--wait-key", "space")]
    elif action == "analyze":
        session = _resolve_repo_path(str(params.get("session") or ""))
        if not (session / "session.json").is_file():
            raise FileNotFoundError(f"session.json missing: {session}")
        argv = _actions.offline_stereo(session, mode=mode,
            method=str(params.get("detector") or ""))
    else:
        raise ValueError("invalid stereo action")
    return _launch_detached_task(argv, f"stereo-{action} · {method}")


def _rpc_stereo_verify_calib(params: dict[str, Any]) -> dict[str, Any]:
    from apps import _actions
    raw = str(params.get("npz") or params.get("calib") or "")
    if raw and not _resolve_repo_path(raw).is_file():
        raise FileNotFoundError(f"calibration not found: {raw}")
    argv = _actions.verify_stereo(calib=raw, no_show=True,
        cols=_number_text(params, "cols"), rows=_number_text(params, "rows"),
        square=_number_text(params, "square"), samples=_number_text(params, "samples"),
        tolerance=_number_text(params, "tolerance"))
    return _launch_detached_task(argv, "stereo-verify-calib")


def _rpc_stereo_check_setup(params: dict[str, Any]) -> dict[str, Any]:
    from apps import _actions
    mode = str(params.get("mode") or "parallel")
    if mode not in ("parallel", "angled"):
        raise ValueError("invalid stereo mode")
    argv = _actions.check_setup_args(stereo_mode=mode,
        board={k: _number_text(params, k) for k in ("cols", "rows", "square")},
        width=_number_text(params, "width"), height=_number_text(params, "height"),
        fps=_number_text(params, "fps"))
    return _launch_detached_task(argv, "stereo-check-setup")


def _rpc_stereo_realtime_start(params: dict[str, Any]) -> dict[str, Any]:
    from apps import _actions
    method = _method(params)
    if method not in ("color", "motion"):
        raise ValueError("stereo realtime method must be color or motion")
    # 先释放**守护进程侧**的预览源。注意 Electron 页内预览是主进程起的
    # preview_host.py 子进程，不在这份 _preview_slots 里 —— 渲染层必须先
    # previewStopAll()，两边都要做，不能靠这一行声称"预览已释放"。
    released = _release_previews("stereo.realtime.start")
    argv = _actions.stereo_realtime_args(
        left=str(params.get("left") or ""),
        right=str(params.get("right") or ""),
        width=_number_text(params, "width"), height=_number_text(params, "height"),
        fps=_number_text(params, "fps"),
        detect_width=_number_text(params, "detect_width", positive=False),
        display_width=_number_text(params, "display_width", positive=False),
        max_skew_ms=_number_text(params, "max_skew_ms"),
        calib=str(params.get("calib") or ""),
        method=method,
        preset=str(params.get("preset") or ""),
        exposure_us=_number_text(params, "exposure_us"),
        high_speed=bool(params.get("high_speed")))
    result = _launch_detached_task(argv, "stereo-realtime")
    result["released_previews"] = released
    return result


def _rpc_stereo_sessions_list(_params: dict[str, Any]) -> dict[str, Any]:
    from apps import _actions
    items = _actions.list_chain_sessions()
    items = [{**row, "path": str(row["path"])} for row in items]
    return {"items": items, "total": len(items)}


def _rpc_task_log(params: dict[str, Any]) -> dict[str, Any]:
    from apps.tools import app_command

    key = params.get("key")
    if not isinstance(key, str) or not key.strip():
        raise ValueError("Missing or invalid required parameter 'key'")
    raw_tail = params.get("tail_lines", params.get("tail", 200))
    tail_lines = _opt_int_param(raw_tail, "tail_lines")
    base = app_command._task_log(key.strip(), 200 if tail_lines is None else tail_lines)
    from apps import _task_registry
    rows = _task_registry._rows_for_key(key.strip())
    start = next((r for r in rows if r.get("op") == "start"), None)
    end = next((r for r in reversed(rows) if r.get("op") == "end"), None)
    if start and (start.get("kind") == "action" or not base.get("log")):
        record = end or start
        started, ended = start.get("started"), (end or {}).get("ended")
        duration = (float(ended) - float(started)) if ended and started else None
        lines = [
            f"任务键: {key.strip()}", f"标题: {start.get('title') or ''}",
            f"模块/来源: {start.get('owner') or ''} / {start.get('source') or ''}",
            f"宿主 PID: {start.get('host_pid') or start.get('pid') or ''}",
            f"状态/退出码: {record.get('status') or ('完成' if end else '运行中')} / {record.get('exit_code')}",
            f"开始时间: {started}", f"结束时间: {ended}",
            f"耗时: {duration if duration is not None else ''}",
            f"摘要/Meta: {json.dumps(record.get('meta') or start.get('meta') or {}, ensure_ascii=False, sort_keys=True)}",
        ]
        if record.get("stop_reason"):
            lines.append(f"停止原因: {record['stop_reason']}")
        content = ("\n".join(lines) + "\n").encode("utf-8")
        offset = _opt_int_param(params.get("offset"), "offset") or 0
        max_bytes = _opt_int_param(params.get("max_bytes"), "max_bytes")
        offset = max(0, min(offset, len(content)))
        chunk = content[offset:offset + max(1, min(max_bytes or 65536, 1048576))]
        return {**base, "synthetic": True, "text": chunk.decode("utf-8", errors="replace"),
                "lines": chunk.decode("utf-8", errors="replace").splitlines(),
                "offset": offset, "next_offset": offset + len(chunk),
                "truncated": offset + len(chunk) < len(content)}
    base["synthetic"] = False
    if "offset" in params or "max_bytes" in params:
        return _task_log_incremental(base, params)
    return base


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


_preview_slots: dict[str, Any] = {}
_preview_releases = 0
_preview_last_release_reason: str | None = None
_preview_last_release_at: float | None = None


def _release_previews(reason: str) -> int:
    global _preview_releases, _preview_last_release_reason, _preview_last_release_at
    slots = list(_preview_slots.items())
    for key, source in slots:
        release = getattr(source, "release", None) or getattr(source, "close", None)
        try:
            if release:
                release()
        finally:
            _preview_slots.pop(key, None)
    if slots:
        _preview_releases += len(slots)
        _preview_last_release_reason = reason
        _preview_last_release_at = time.time()
    return len(slots)


def _rpc_media_preview_status(_params: dict[str, Any]) -> dict[str, Any]:
    return {"active": len(_preview_slots), "active_preview_streams": len(_preview_slots),
            "held_camera_keys": sorted(_preview_slots), "arbitration_releases": _preview_releases,
            "last_release_reason": _preview_last_release_reason,
            "last_release_at": _preview_last_release_at}


def _rpc_media_preview_stop_all(_params: dict[str, Any]) -> dict[str, Any]:
    return {"released": _release_previews("media.preview.stop_all"), "active": 0}


def _rpc_media_snapshot(params: dict[str, Any]) -> dict[str, Any]:
    import cv2
    source = params.get("source") or params.get("camera")
    if not isinstance(source, str) or not source.strip():
        return {"ok": False, "error": "source_unavailable", "message": "camera or source is required"}
    # Image sources go through the same boundary check as every other RPC
    # path: a relative ``..`` may not escape the workspace, while an absolute
    # source (native file dialog / isolated test fixture) stays usable.
    path = _resolve_repo_path(source)
    if path.is_file():
        frame = cv2.imread(str(path))
    elif params.get("camera") and not params.get("source"):
        _release_previews("media.snapshot")
        from sphere_tracker.sources import open_camera_arg
        camera = None
        frame = None
        try:
            # Snapshot needs one prompt frame, not an exhaustive resolution search.
            # open_camera_arg's index backend is MSMF on Windows.
            camera = open_camera_arg(source, width=640, height=480)
            ok, frame = camera.read()[:2]
            if not ok:
                frame = None
        except Exception as exc:
            return {"ok": False, "error": "source_unavailable", "message": str(exc)}
        finally:
            if camera is not None:
                release = getattr(camera, "release", None) or getattr(camera, "close", None)
                if release:
                    try:
                        release()
                    except Exception:
                        # A cleanup failure must never replace the handled
                        # open/read result with an unhandled RPC exception.
                        pass
    else:
        return {"ok": False, "error": "source_unavailable", "message": f"image source unavailable: {source}"}
    if frame is None:
        return {"ok": False, "error": "source_unavailable", "message": f"cannot decode image: {source}"}
    width = _opt_int_param(params.get("width"), "width") or frame.shape[1]
    height = _opt_int_param(params.get("height"), "height") or frame.shape[0]
    if width < 1 or height < 1 or width * height > 16_000_000:
        raise ValueError("invalid snapshot dimensions")
    if (width, height) != (frame.shape[1], frame.shape[0]):
        frame = cv2.resize(frame, (width, height))
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        return {"ok": False, "error": "encode_failed", "message": "JPEG encoding failed"}
    return {"ok": True, "codec": "jpeg", "mime_type": "image/jpeg", "width": width,
            "height": height, "byte_length": len(encoded),
            "jpeg_b64": base64.b64encode(encoded.tobytes()).decode("ascii"), "source": source}


# ---------------------------------------------------------------------------
# Data Manager RPCs (S3-A)
#
# 这里**不重写**数据管理的安全逻辑：会话枚举走 sphere_tracker.discovery，
# 改名/备注走 apps.data_manager.update_session_meta（原子写 + 备份），
# 回收站走 apps._cleanup.plan_cleanup/move_to_trash/restore_batch，
# 导出走 apps._data_export / apps.package_export，标定档案走 calib.params /
# calib.mono_calib。本层只负责：路径边界校验、结果归一化、错误翻译。
# ---------------------------------------------------------------------------
def _data_root(params: dict[str, Any]) -> Path:
    from sphere_tracker.paths import STEREO_ROOT

    raw = str(params.get("root") or "").strip()
    root = Path(raw) if raw else STEREO_ROOT
    if not root.is_absolute():
        root = ROOT / root
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"数据根目录不存在：{root}")
    return root


def _data_resolve(root: Path, raw: Any, *, name: str = "rel_path",
                  must_exist: bool = True) -> Path:
    """把会话相对路径解析成绝对路径；拒绝符号链接与 `..` 越界。"""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Missing required parameter {name!r}")
    p = Path(raw.strip())
    if not p.is_absolute():
        p = root / p
    if p.is_symlink():
        raise ValueError(f"拒绝符号链接：{p}")
    p = p.resolve()
    if p == root or not p.is_relative_to(root):
        raise ValueError(f"{name} 越界：{p} 不在 {root} 下")
    if must_exist and not p.exists():
        raise FileNotFoundError(f"{name} 不存在：{p}")
    return p


def _data_trash_base(root: Path) -> Path:
    from apps._cleanup import trash_root

    return trash_root(root).resolve()


def _data_resolve_trash(root: Path, raw: Any, *,
                        name: str = "trash_rel_path") -> Path:
    """解析 `_trash/<batch>/sessions/<rel>`；只允许落在回收站内。"""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Missing required parameter {name!r}")
    text = raw.strip().replace("\\", "/")
    if text.startswith("_trash/"):
        p = root.parent / text
    else:
        p = Path(text)
        if not p.is_absolute():
            p = _data_trash_base(root) / text
    if p.is_symlink():
        raise ValueError(f"拒绝符号链接：{p}")
    p = p.resolve()
    trash = _data_trash_base(root)
    if p == trash or not p.is_relative_to(trash):
        raise ValueError(f"{name} 越界：{p} 不在回收站 {trash} 下")
    if not p.exists():
        raise FileNotFoundError(f"{name} 不存在：{p}")
    return p


def _data_json(path: str | Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _data_tree_size(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def _data_num(value: Any) -> float | None:
    import math

    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _data_kind(meta: dict[str, Any]) -> str:
    if str(meta.get("source") or "") == "mono" or (
            meta.get("clip") and not meta.get("left")):
        return "mono"
    if meta.get("calibration") and not (meta.get("left") or meta.get("right")):
        return "calib"
    return "stereo"


def _data_active_calib(root: Path, kind: str) -> str:
    """当前激活标定的相对路径（mono JSON / stereo 无扩展名基名）。"""
    config = root / "config"
    if kind == "mono":
        p = config / "mono_calibration.json"
        return p.relative_to(root).as_posix()
    store = _data_json(config / "profiles.json")
    name = str(store.get("active") or "")
    profiles = store.get("profiles")
    prof = profiles.get(name) if isinstance(profiles, dict) and name else None
    if isinstance(prof, dict) and prof.get("calibration_path"):
        raw = str(prof["calibration_path"])
        p = Path(raw) if Path(raw).is_absolute() else root / raw
        return p.with_suffix("").as_posix() if p.suffix else p.as_posix()
    return (config / "stereo_calibration").relative_to(root).as_posix()


def _data_calib_quality(doc: dict[str, Any]) -> dict[str, Any]:
    quality = doc.get("quality") if isinstance(doc.get("quality"), dict) else {}
    verdict = str(quality.get("verdict") or doc.get("verdict") or "")
    usable = bool(quality.get("usable", True) and not quality.get("forced_unusable"))
    if verdict in ("不可用", "unusable", "bad"):
        usable = False
    warnings = [str(x) for x in (quality.get("warnings") or []) if x]
    if quality.get("forced_unusable"):
        warnings.append("该标定被标记为不可用（force-save）")
    image_size = doc.get("image_size")
    return {
        "usable": usable,
        "user_adopted": bool(doc.get("user_adopted") or quality.get("user_adopted")),
        "verdict": verdict,
        "grade": str(quality.get("grade") or doc.get("grade") or ""),
        "warnings": warnings,
        "rms_px": _data_num(quality.get("rms") or quality.get("rms_px") or doc.get("rms_px")),
        "epipolar_rms": _data_num(quality.get("epipolar_rms")),
        "baseline_mm": _data_num(doc.get("baseline_mm")),
        "image_size": [int(v) for v in image_size] if isinstance(image_size, list) else [],
    }


def _data_session_calib_quality(root: Path, session_dir: Path,
                                meta: dict[str, Any]) -> dict[str, Any]:
    cal = meta.get("calibration")
    out = {"present": isinstance(cal, dict), "path": "", "usable": False,
           "user_adopted": False, "warnings": [], "verdict": "", "baseline_mm": None}
    if not isinstance(cal, dict):
        return out
    raw_path = str(cal.get("path") or "")
    out["path"] = raw_path
    out["verdict"] = str(cal.get("verdict") or "")
    out["user_adopted"] = bool(
        cal.get("user_adopted") or (cal.get("quality") or {}).get("user_adopted"))
    if not raw_path:
        return out
    p = Path(raw_path)
    if not p.is_absolute():
        p = session_dir / p
    p = p.resolve()
    allowed = (session_dir.resolve(), (root / "config" / "calib").resolve())
    if not any(p.is_relative_to(a) for a in allowed) or not p.is_file():
        out["warnings"].append("标定文件不在会话目录或标定档案库内，拒绝读取")
        return out
    base = p.with_suffix("") if p.suffix else p
    try:
        from calib.params import StereoRig

        rig = StereoRig.load(base)
        quality = dict(rig.quality or {})
        merged = _data_calib_quality({"quality": quality,
                                      "baseline_mm": rig.baseline_mm})
        out.update({k: merged[k] for k in
                    ("usable", "user_adopted", "verdict", "baseline_mm")})
        out["user_adopted"] = out["user_adopted"] or bool(quality.get("user_adopted"))
        out["warnings"].extend(merged["warnings"])
    except Exception as exc:  # noqa: BLE001 —— 坏标定只降级，不让 inspect 崩
        out["warnings"].append(f"标定读不了：{exc}")
    return out


def _data_session_row(root: Path, session_dir: Path, rel: str, *,
                      trashed: bool = False) -> dict[str, Any]:
    from apps._workbench import summarize_session

    summary = summarize_session(session_dir)
    meta = _data_json(session_dir / "session.json")
    derived = session_dir / "derived"
    has_traj3d = ((derived / "traj3d.json").is_file()
                  or (derived / "visualization.json").is_file())
    return {
        "id": str(meta.get("id") or summary.id or session_dir.name),
        "rel_path": rel,
        "kind": _data_kind(meta),
        "label": str(meta.get("label") or ""),
        "created_at": str(meta.get("created") or summary.created or ""),
        "frame_count": max(int(summary.frames_left), int(summary.frames_right)),
        "has_traj3d": bool(has_traj3d),
        "usable": bool(summary.status in ("recorded", "seeded", "traj")),
        "size_bytes": _data_tree_size(session_dir),
        "is_trashed": bool(trashed),
    }


def _rpc_data_sessions_list(params: dict[str, Any]) -> dict[str, Any]:
    from apps._cleanup import list_trash
    from sphere_tracker.discovery import discover_session_dirs

    root = _data_root(params)
    kind = str(params.get("kind") or "all").strip().lower()
    if kind not in ("all", "mono", "stereo", "calib"):
        raise ValueError(f"kind must be all/mono/stereo/calib, got {kind!r}")
    include_trash = bool(params.get("include_trash", False))

    candidates: list[tuple[Path, str, bool]] = []
    if (root / "session.json").is_file():
        candidates.append((root, root.name, False))
    else:
        for p in discover_session_dirs(root, recursive=True, strict=True):
            try:
                rel = p.relative_to(root).as_posix()
            except ValueError:
                continue
            candidates.append((p, rel, False))
    if include_trash:
        for batch in list_trash(root):
            for item in batch.items:
                rel = str(item.get("path") or "")
                if not rel:
                    continue
                src = (batch.path / "sessions" / rel).resolve()
                if not src.is_dir() or not src.is_relative_to(batch.path.resolve()):
                    continue
                candidates.append(
                    (src, f"_trash/{batch.path.name}/sessions/{rel}", True))

    items: list[dict[str, Any]] = []
    for p, rel, trashed in candidates:
        row = _data_session_row(root, p, rel, trashed=trashed)
        if kind != "all" and row["kind"] != kind:
            continue
        items.append(row)
    items.sort(key=lambda r: (r["is_trashed"], r["created_at"], r["rel_path"]),
               reverse=True)
    return {"items": items, "total": len(items), "root": str(root)}


def _rpc_data_session_inspect(params: dict[str, Any]) -> dict[str, Any]:
    from apps._workbench import summarize_session

    root = _data_root(params)
    raw = params.get("rel_path")
    raw_text = str(raw or "").strip().replace("\\", "/")
    if raw_text.startswith("_trash/"):
        session_dir = _data_resolve_trash(root, raw)
        trashed = True
        rel = raw_text
    else:
        session_dir = _data_resolve(root, raw)
        trashed = False
        rel = session_dir.relative_to(root).as_posix()
    if not (session_dir / "session.json").is_file():
        raise FileNotFoundError(f"session.json 不存在：{session_dir}")

    meta = _data_json(session_dir / "session.json")
    summary = summarize_session(session_dir)
    derived = session_dir / "derived"

    sidecars: list[dict[str, Any]] = []
    if derived.is_dir():
        for p in sorted(derived.glob("*.json")):
            if p.is_file() and not p.is_symlink():
                sidecars.append({
                    "name": p.name,
                    "bytes": p.stat().st_size,
                    "schema": str(_data_json(p).get("schema") or ""),
                })

    trajectory = {
        "status": summary.status,
        "has_traj3d": bool((derived / "traj3d.json").is_file()
                           or (derived / "visualization.json").is_file()),
        "n_samples": int(summary.n_samples),
        "n_matched": int(summary.n_matched),
        "z_min": summary.z_min,
        "z_max": summary.z_max,
        "residual_median": summary.residual_median,
        "verdict": summary.quality_verdict,
        "note": summary.quality_note,
        "problems": list(summary.problems),
    }
    files = []
    for p in sorted(session_dir.rglob("*")):
        if p.is_file() and not p.is_symlink():
            files.append({
                "path": p.relative_to(session_dir).as_posix(),
                "bytes": p.stat().st_size,
            })
    row = _data_session_row(root, session_dir, rel, trashed=trashed)
    return {
        **row,
        "metadata": meta,
        "sidecars": sidecars,
        "trajectory": trajectory,
        "calibration": _data_session_calib_quality(root, session_dir, meta),
        "files": files,
    }


def _rpc_data_session_rename(params: dict[str, Any]) -> dict[str, Any]:
    from apps.data_manager import update_session_meta

    root = _data_root(params)
    session_dir = _data_resolve(root, params.get("rel_path"))
    label = params.get("label")
    notes = params.get("notes")
    if label is None and notes is None:
        raise ValueError("label 或 notes 至少需要给一个")
    data = update_session_meta(session_dir, label=label, notes=notes,
                               sessions_root=root)
    return {
        "rel_path": session_dir.relative_to(root).as_posix(),
        "label": str(data.get("label") or ""),
        "notes": str(data.get("notes") or ""),
    }


def _rpc_data_session_export(params: dict[str, Any]) -> dict[str, Any]:
    from apps._data_export import DEFAULT_CATEGORIES, ExportOptions, export_zip, scan_items
    from apps.package_export import export_package

    root = _data_root(params)
    session_dir = _data_resolve(root, params.get("rel_path"))
    rel = session_dir.relative_to(root).as_posix()
    dest_zip = str(params.get("dest_zip") or "").strip()
    dest_dir = str(params.get("dest_dir") or "").strip()
    if bool(dest_zip) == bool(dest_dir):
        raise ValueError("dest_zip 与 dest_dir 必须二选一")
    dest = Path(dest_zip or dest_dir)
    if not dest.is_absolute():
        dest = ROOT / dest
    if dest.is_symlink():
        raise ValueError(f"拒绝符号链接：{dest}")
    dest = dest.resolve()
    for forbidden in (root.resolve(), _data_trash_base(root)):
        if dest == forbidden or dest.is_relative_to(forbidden):
            raise ValueError(f"导出目标不能落在数据目录或回收站内：{dest}")

    item = next((it for it in scan_items(root) if it.rel_path == rel), None)
    if item is None:
        raise FileNotFoundError(f"扫描不到会话：{rel}")
    opts = ExportOptions(categories=DEFAULT_CATEGORIES)
    if dest_zip:
        result = export_zip([item], opts, dest)
        return {
            "mode": "zip", "output": str(result.output),
            "n_files": int(result.n_files), "bytes_written": int(result.bytes_written),
            "sessions": list(result.sessions),
        }
    result = export_package([item], opts, dest, calibration=(None, None))
    return {
        "mode": "dir", "output": str(getattr(result, "output", dest)),
        "n_files": int(getattr(result, "n_files", 0) or 0),
        "bytes_written": int(getattr(result, "bytes_written", 0) or 0),
        "sessions": list(getattr(result, "sessions", []) or []),
    }


def _rpc_data_session_trash(params: dict[str, Any]) -> dict[str, Any]:
    from apps._cleanup import move_to_trash, plan_cleanup

    root = _data_root(params)
    session_dir = _data_resolve(root, params.get("rel_path"))
    rel = session_dir.relative_to(root).as_posix()
    plan = plan_cleanup(root, [rel], mode="session", allow_nested=True)
    if not plan.items:
        raise ValueError("会话不能移到回收站：" + ("；".join(plan.skipped) or rel))
    batch = move_to_trash(root, plan, label="data-manager")
    return {
        "is_trashed": True,
        "rel_path": f"_trash/{batch.name}/sessions/{rel}",
        "batch": str(batch),
        "size_bytes": int(plan.total_bytes),
    }


def _rpc_data_session_restore(params: dict[str, Any]) -> dict[str, Any]:
    from apps._cleanup import restore_batch

    root = _data_root(params)
    trashed = _data_resolve_trash(root, params.get("trash_rel_path"))
    parts = trashed.relative_to(_data_trash_base(root)).parts
    if not parts:
        raise ValueError("找不到回收站批次")
    batch = parts[0]
    restored = restore_batch(root, batch)
    if restored <= 0:
        raise ValueError("回收站批次里没有可恢复的会话")
    return {"restored": int(restored), "batch": batch}


def _rpc_data_calibs_list(params: dict[str, Any]) -> dict[str, Any]:
    from datetime import datetime

    root = _data_root(params)
    calib_dir = root / "config" / "calib"
    if not calib_dir.is_dir():
        return {"items": [], "total": 0, "root": str(root),
                "calib_dir": str(calib_dir)}
    active_stereo = _data_active_calib(root, "stereo")
    active_mono = _data_active_calib(root, "mono")

    items: list[dict[str, Any]] = []
    for p in sorted(calib_dir.iterdir()):
        if not p.is_file() or p.is_symlink() or p.suffix.lower() not in (".npz", ".json"):
            continue
        stem = p.stem
        kind = "mono" if (stem.lower().endswith("_mono")
                          or (p.suffix.lower() == ".json" and "mono" in stem.lower())) else "stereo"
        doc: dict[str, Any] = {}
        if p.suffix.lower() == ".json":
            doc = _data_json(p)
            if kind == "mono":
                try:
                    from calib.mono_calib import load_mono

                    loaded = load_mono(p)
                    if isinstance(loaded, dict):
                        doc = loaded
                except Exception:  # noqa: BLE001 —— 坏档案只降级，仍列出文件名
                    pass
        else:
            base = p.with_suffix("")
            jf = base.with_suffix(".json")
            if jf.is_file():
                doc = _data_json(jf)
            try:
                from calib.params import StereoRig

                rig = StereoRig.load(base)
                quality = dict(doc.get("quality") or {})
                quality.update(rig.quality or {})
                doc = {**doc, "quality": quality,
                       "baseline_mm": rig.baseline_mm,
                       "image_size": list(rig.image_size or [])}
            except Exception as exc:  # noqa: BLE001
                doc.setdefault("warnings", []).append(f"npz 读不了：{exc}")
        quality = _data_calib_quality(doc)
        rel = p.relative_to(root).as_posix()
        active = active_mono if kind == "mono" else active_stereo
        stamp = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        items.append({
            "path": rel, "name": stem, "kind": kind,
            "active": bool(active == rel), "is_backup": False,
            "size_bytes": int(p.stat().st_size), "modified": stamp,
            **quality,
        })
    items.sort(key=lambda r: (r["kind"] != "mono", r["name"]))
    return {"items": items, "total": len(items), "root": str(root),
            "calib_dir": str(calib_dir)}


def _rpc_data_calib_activate(params: dict[str, Any]) -> dict[str, Any]:
    import shutil
    from datetime import datetime

    root = _data_root(params)
    kind = str(params.get("kind") or "").strip().lower()
    if kind not in ("mono", "stereo"):
        raise ValueError("kind must be 'mono' or 'stereo'")
    p = _data_resolve(root, params.get("calib_path"), name="calib_path")
    calib_dir = (root / "config" / "calib").resolve()
    if not p.is_relative_to(calib_dir):
        raise ValueError(f"calib_path 必须位于 {calib_dir} 内：{p}")
    if kind == "mono" and p.suffix.lower() != ".json":
        raise ValueError("单目标定必须是 .json 文件")
    if kind == "stereo" and p.suffix.lower() not in (".npz", ".json"):
        raise ValueError("双目标定必须是 .npz 或 .json 文件")
    base = p.with_suffix("") if p.suffix else p
    if kind == "mono":
        from calib.mono_calib import load_mono

        if not load_mono(p):
            raise ValueError("单目标定文件格式不合法")
    else:
        from calib.params import StereoRig

        StereoRig.load(base)  # 非法/不可用标定直接抛，绝不激活

    active_rel = _data_active_calib(root, kind)
    active = (root / active_rel).resolve()
    if not active.is_relative_to(root):
        raise ValueError(f"当前激活标定路径越界：{active_rel}")

    backup_dir = calib_dir / "backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backups: list[str] = []
    for ext in ((".json",) if kind == "mono" else (".npz", ".json")):
        src = (active.with_suffix(ext) if active.suffix
               else active.with_name(active.name + ext))
        if src.is_file() and not src.is_symlink():
            dst = backup_dir / f"{active.stem}_{stamp}{ext}"
            n = 2
            while dst.exists():
                dst = backup_dir / f"{active.stem}_{stamp}_{n}{ext}"
                n += 1
            shutil.copy2(src, dst)
            backups.append(dst.relative_to(root).as_posix())

    def atomic_copy(src: Path, dst: Path) -> None:
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)

    activated: list[str] = []
    if kind == "mono":
        dst = active.with_suffix(".json") if active.suffix else active
        dst.parent.mkdir(parents=True, exist_ok=True)
        atomic_copy(p, dst)
        activated.append(dst.relative_to(root).as_posix())
    else:
        for ext in (".npz", ".json"):
            src = base.with_suffix(ext)
            if not src.is_file():
                continue
            dst = (active.with_suffix(ext) if active.suffix
                   else active.with_name(active.name + ext))
            dst.parent.mkdir(parents=True, exist_ok=True)
            atomic_copy(src, dst)
            activated.append(dst.relative_to(root).as_posix())
    if not activated:
        raise ValueError(f"没有找到可激活的标定文件：{p}")
    return {
        "kind": kind, "calib_path": p.relative_to(root).as_posix(),
        "activated": activated, "backups": backups,
        "active": _data_active_calib(root, kind),
    }


# ---------------------------------------------------------------------------
# Shared UI preferences (Tk <-> Electron, S5.5-A)
# ---------------------------------------------------------------------------
# Tk 的 MonoWindow / StereoWindow 通过 ``apps._gui_app.GuiPrefs`` 把用户改过的
# 输入写进 ``config/gui_state.json``。Electron 的 mono/stereo 工作台必须读同一
# 个文件、同一批键，才能"记住棋盘尺寸、门限、容器默认值"——否则两边各存一份，
# 用户改完一边另一边不认。
#
# 这里只接受 UI 输入白名单：`mono.*` / `stereo.*` 两个命名空间，外加 Tk 两个
# 窗口共用的三枚棋盘键 `board.cols` / `board.rows` / `board.square_mm`。
# 派生量（baseline_mm / angle_deg / rms / fx...）和路径类键一律不收，
# 避免这个 RPC 变成任意配置写入口（与 GuiPrefs.FORBIDDEN 同一条线）。

_PREFS_STORE_REL = Path("config") / "gui_state.json"
_PREFS_PREFIXES = ("mono.", "stereo.", "board.")
_PREFS_KEY_RE = re.compile(r"^(?:mono|stereo|board)\.[A-Za-z0-9][A-Za-z0-9_]{0,63}$")
_PREFS_MAX_STR = 4096

#: 已知键的值类型契约。未知前缀直接拒；白名单前缀内的未知键只收标量，
#: 这样新增 UI 输入不必等发版也能持久化，但不能塞对象/数组/路径。
_PREFS_VALUE_KIND: dict[str, str] = {
    # Tk MonoWindow / StereoWindow 共用的棋盘键
    "board.cols": "int", "board.rows": "int", "board.square_mm": "number",
    # 单目工作台
    "mono.target": "int", "mono.wide_angle": "bool", "mono.fix_principal_point": "bool",
    "mono.container": "str",
    # 双目工作台
    "stereo.target": "int", "stereo.container": "str",
    "stereo.stationary_px": "number", "stereo.min_sharpness": "number",
    "stereo.relaxed": "bool", "stereo.expected_baseline_mm": "number",
    "stereo.axis": "str", "stereo.rot_angle_deg": "number",
    "stereo.wide_angle": "bool", "stereo.fix_principal_point": "bool",
}
#: Tk 的 mono.wide_angle / mono.fix_principal_point 用 get_str("0"/"1") 读，
#: 写回时必须保持这个形状；stereo 的开关用 get_bool() 读，保持 bool。
_PREFS_FLAG_AS_TEXT = {"mono.wide_angle", "mono.fix_principal_point"}
#: 白名单前缀内仍不许写的字段：路径 / 相机身份 / 派生几何量。
#: 已知键（含 stereo.expected_baseline_mm / stereo.rot_angle_deg）先放行，
#: 再由类型校验兜底——这两个是用户可改的输入，不是从标定推出来的值。
_PREFS_UNSAFE_FRAGMENTS = (
    "root", "path", "dir", "file", "camera", "session", "baseline",
    "angle", "rms", "coverage", "fx", "token", "secret", "password",
)


def _prefs_store_path(params: dict[str, Any]) -> Path:
    """``root`` 仅用于隔离测试；默认与 Tk GuiPrefs.PATH 同一文件。"""
    raw_root = str(params.get("root") or "").strip()
    base = _resolve_repo_path(raw_root) if raw_root else ROOT
    return base / _PREFS_STORE_REL


def _prefs_read(path: Path) -> dict[str, Any]:
    """坏档/缺档一律回落空字典，与 GuiPrefs.load 的口径一致。"""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return dict(raw) if isinstance(raw, dict) else {}


def _prefs_is_allowed(key: Any) -> bool:
    if not isinstance(key, str) or not _PREFS_KEY_RE.match(key):
        return False
    if key in _PREFS_VALUE_KIND:
        return True
    low = key.lower()
    return not any(frag in low for frag in _PREFS_UNSAFE_FRAGMENTS)


def _prefs_check_key(key: Any) -> str:
    if not _prefs_is_allowed(key):
        raise ValueError(
            f"偏好键不在白名单内：{key!r}；只接受 mono.* / stereo.* / board.* "
            f"中的非路径、非派生键")
    return key


def _prefs_normalize(key: str, value: Any) -> Any:
    """类型校验 + 归一；不合法抛 ValueError（RPC 映射为 bad_params）。"""
    kind = _PREFS_VALUE_KIND.get(key)
    if kind is None:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value
        if isinstance(value, str) and len(value) <= _PREFS_MAX_STR:
            return value
        raise ValueError(f"偏好值必须是标量：{key!r}")
    if kind == "bool":
        if isinstance(value, bool):
            flag = value
        elif isinstance(value, str) and value.strip().lower() in ("0", "1", "true", "false", "yes", "no"):
            flag = value.strip().lower() in ("1", "true", "yes")
        else:
            raise ValueError(f"{key!r} 必须是布尔值")
        return ("1" if flag else "0") if key in _PREFS_FLAG_AS_TEXT else flag
    if kind == "int":
        if isinstance(value, bool):
            raise ValueError(f"{key!r} 必须是整数")
        num = int(value) if isinstance(value, str) else value
        if not isinstance(num, int) or isinstance(num, bool):
            raise ValueError(f"{key!r} 必须是整数")
        return num
    if kind == "number":
        if isinstance(value, bool):
            raise ValueError(f"{key!r} 必须是数字")
        try:
            num = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{key!r} 必须是数字") from None
        if num != num or num in (float("inf"), float("-inf")):
            raise ValueError(f"{key!r} 必须是有限数字")
        return num
    if not isinstance(value, str) or len(value) > _PREFS_MAX_STR:
        raise ValueError(f"{key!r} 必须是字符串（≤{_PREFS_MAX_STR} 字符）")
    return value


def _rpc_prefs_get(params: dict[str, Any]) -> dict[str, Any]:
    path = _prefs_store_path(params)
    prefix = params.get("prefix")
    if prefix is not None and not isinstance(prefix, str):
        raise ValueError("prefix 必须是字符串")
    data = _prefs_read(path)
    if prefix:
        p = prefix.strip()
        if not any(p.startswith(ns) or ns.startswith(p) for ns in _PREFS_PREFIXES):
            raise ValueError(f"prefix 不在白名单命名空间内：{prefix!r}")
        if any(frag in p.lower() for frag in _PREFS_UNSAFE_FRAGMENTS):
            raise ValueError(f"prefix 含不允许的字段：{prefix!r}")
        values = {k: v for k, v in data.items()
                  if k.startswith(p) and _prefs_is_allowed(k)}
    else:
        values = {k: v for k, v in data.items() if _prefs_is_allowed(k)}
    return {"values": values, "prefix": prefix or "", "store": str(path)}


def _rpc_prefs_set(params: dict[str, Any]) -> dict[str, Any]:
    raw = params.get("values")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("values 必须是非空对象")
    path = _prefs_store_path(params)
    data = _prefs_read(path)
    updates: dict[str, Any] = {}
    for key, value in raw.items():
        name = _prefs_check_key(key)
        updates[name] = _prefs_normalize(name, value)
    # 保留 Tk 的其余键（相机 / 会话根等），只更新白名单里给的那些。
    data.update(updates)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp")
    try:
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)          # 原子替换：中途断电不留下半份偏好
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return {"values": updates, "store": str(path), "saved": True,
            "total": len(updates)}


RPC_HANDLERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "device90.session.create": _d90_create,
    "device90.session.load": _d90_status,
    "device90.session.status": _d90_status,
    "device90.session.capture": _d90_capture,
    "device90.session.retake": _d90_retake,
    "device90.session.advance": _d90_advance,
    "device90.session.finish_segment": _d90_finish,
    "device90.session.switch_b": _d90_switch_b,
    "system.ping": _rpc_system_ping,
    "system.status": _rpc_system_status,
    "system.state": _rpc_system_state,
    "system.native_info": _rpc_system_native_info,
    "mono.error_budget": _rpc_mono_error_budget,
    "mono.capture.start": _rpc_mono_capture_start,
    "mono.calib.load": _rpc_mono_calib_load,
    "mono.record.start": _rpc_mono_record_start,
    "mono.video.analyze": _rpc_mono_video_analyze,
    "mono.realtime.start": _rpc_mono_realtime_start,
    "mono.focal_estimate.start": _rpc_mono_focal_estimate_start,
    "mono.color_calib.start": _rpc_mono_color_calib_start,
    "mono.sessions.list": _rpc_mono_sessions_list,
    "calib.device90.start": _rpc_calib_device90_start,
    "calib.mono.start": _rpc_calib_mono_start,
    "viewer.trajectory": _rpc_viewer_trajectory,
    "profile.list": _rpc_profile_list,
    "profile.get_active": _rpc_profile_get_active,
    "profile.set_active": _rpc_profile_set_active,
    "profile.upsert": _rpc_profile_upsert,
    "profile.delete": _rpc_profile_delete,
    "fov.get": _rpc_fov_get,
    "fov.set": _rpc_fov_set,
    "fov.reset": _rpc_fov_reset,
    "prefs.get": _rpc_prefs_get,
    "prefs.set": _rpc_prefs_set,
    "camera.list": _rpc_camera_list,
    "camera.pin": _rpc_camera_pin,
    "camera.probe": _rpc_camera_probe,
    "help.topics": _rpc_help_topics,
    "stereo.validate": _rpc_stereo_validate,
    "stereo.start": _rpc_stereo_start,
    "stereo.verify_calib": _rpc_stereo_verify_calib,
    "stereo.check_setup": _rpc_stereo_check_setup,
    "stereo.realtime.start": _rpc_stereo_realtime_start,
    "stereo.sessions.list": _rpc_stereo_sessions_list,
    "session.list": _rpc_session_list,
    "task.list": _rpc_task_list,
    "task.events": _rpc_task_events,
    "task.log": _rpc_task_log,
    "task.stop": _rpc_task_stop,
    "i18n.catalog": _rpc_i18n_catalog,
    "media.echo_test": _rpc_media_echo_test,
    "media.preview.status": _rpc_media_preview_status,
    "media.preview.stop_all": _rpc_media_preview_stop_all,
    "media.snapshot": _rpc_media_snapshot,
    "data.sessions.list": _rpc_data_sessions_list,
    "data.session.inspect": _rpc_data_session_inspect,
    "data.session.rename": _rpc_data_session_rename,
    "data.session.export": _rpc_data_session_export,
    "data.session.trash": _rpc_data_session_trash,
    "data.session.restore": _rpc_data_session_restore,
    "data.calibs.list": _rpc_data_calibs_list,
    "data.calib.activate": _rpc_data_calib_activate,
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

            if method == "GET" and path == "/media/status":
                if not self._is_authorized(headers, query, allow_query_token=False):
                    await self._send_json(writer, 401, {"ok": False, "error": "unauthorized"})
                    return
                await self._send_json(writer, 200, _rpc_media_preview_status({}))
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
    # 守护进程由 Electron 拉起；进入任何 RPC/子进程路径前先装兜底 hook。
    from sphere_tracker.camera_registry import install_no_window_subprocess_default
    install_no_window_subprocess_default()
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
