"""Language-agnostic ``daemon_v1`` protocol contract.

Defines:
1. The fixed 24-byte binary media frame header (``MEDIA_HEADER_FORMAT``) plus
   ``pack_media_frame`` / ``unpack_media_frame`` helpers for zero-copy-friendly
   binary media streaming over WebSocket (``/ws/media``) with optional UTF-8
   JSON overlay metadata.
2. JSON-RPC 2.0 request / response helpers reusing :class:`apps.bridge.envelope.ErrorCode`
   so every client (Electron, web, CLI, Rust, C++) gets the same stable error
   codes and hint semantics.
3. The canonical ``RPC_METHODS`` registry and ``export_schema()`` for
   machine-readable contract discovery (``GET /schema``).

Zero third-party dependencies — Python standard library only.
"""

from __future__ import annotations

import json
import struct
from enum import IntEnum
from typing import Any, Mapping

from .envelope import Envelope, ErrorCode

__all__ = [
    "DAEMON_SCHEMA",
    "PROTOCOL_VERSION",
    "MEDIA_MAGIC",
    "MEDIA_HEADER_FORMAT",
    "MEDIA_HEADER_SIZE",
    "MediaCodec",
    "CODEC_JPEG",
    "CODEC_H264",
    "CODEC_NV12",
    "CODEC_NAMES",
    "pack_media_frame",
    "unpack_media_frame",
    "make_rpc_request",
    "parse_rpc_request",
    "make_rpc_ok",
    "make_rpc_error",
    "make_rpc_exception",
    "RPC_METHODS",
    "export_schema",
]

DAEMON_SCHEMA = "sphere-daemon-v1"
PROTOCOL_VERSION = 1

#: 2-byte magic prefix for every binary media frame ("SM" = SphereMotion).
MEDIA_MAGIC = b"SM"

#: Little-endian 24-byte media frame header:
#:   magic (2s)        2 B
#:   version (B)       1 B
#:   stream_id (B)     1 B
#:   codec (B)         1 B  (1=JPEG, 2=H264, 3=NV12)
#:   flags (B)         1 B
#:   width (H)         2 B
#:   height (H)        2 B
#:   seq (I)           4 B
#:   timestamp_us (Q)  8 B
#:   meta_len (H)      2 B
#: Total = 24 bytes.
MEDIA_HEADER_FORMAT = "<2sBBBBHHIQH"
MEDIA_HEADER_SIZE = struct.calcsize(MEDIA_HEADER_FORMAT)
assert MEDIA_HEADER_SIZE == 24, f"Expected 24-byte media header, got {MEDIA_HEADER_SIZE}"


class MediaCodec(IntEnum):
    JPEG = 1
    H264 = 2
    NV12 = 3


CODEC_JPEG = int(MediaCodec.JPEG)
CODEC_H264 = int(MediaCodec.H264)
CODEC_NV12 = int(MediaCodec.NV12)

CODEC_NAMES: dict[int, str] = {
    CODEC_JPEG: "jpeg",
    CODEC_H264: "h264",
    CODEC_NV12: "nv12",
}

_VALID_CODES: frozenset[str] = frozenset(c.value for c in ErrorCode)


def pack_media_frame(
    stream_id: int,
    codec: int,
    width: int,
    height: int,
    seq: int,
    timestamp_us: int,
    payload: bytes | bytearray | memoryview,
    meta: Mapping[str, Any] | list[Any] | bytes | bytearray | None = None,
    flags: int = 0,
) -> bytes:
    """Pack a 24-byte ``daemon_v1`` header + optional UTF-8 JSON meta + binary payload."""
    if not (0 <= stream_id <= 0xFF):
        raise ValueError(f"stream_id out of uint8 range: {stream_id}")
    if not (0 <= int(codec) <= 0xFF):
        raise ValueError(f"codec out of uint8 range: {codec}")
    if not (0 <= flags <= 0xFF):
        raise ValueError(f"flags out of uint8 range: {flags}")
    if not (0 <= width <= 0xFFFF) or not (0 <= height <= 0xFFFF):
        raise ValueError(f"width/height out of uint16 range: {width}x{height}")
    if not (0 <= seq <= 0xFFFFFFFF):
        raise ValueError(f"seq out of uint32 range: {seq}")
    if not (0 <= timestamp_us <= 0xFFFFFFFFFFFFFFFF):
        raise ValueError(f"timestamp_us out of uint64 range: {timestamp_us}")

    if meta is None:
        meta_bytes = b""
    elif isinstance(meta, (bytes, bytearray)):
        meta_bytes = bytes(meta)
    else:
        meta_bytes = json.dumps(
            meta, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")

    meta_len = len(meta_bytes)
    if meta_len > 0xFFFF:
        raise ValueError(f"meta payload exceeds uint16 limit (65535): {meta_len}")

    payload_bytes = bytes(payload)
    header = struct.pack(
        MEDIA_HEADER_FORMAT,
        MEDIA_MAGIC,
        PROTOCOL_VERSION,
        int(stream_id),
        int(codec),
        int(flags),
        int(width),
        int(height),
        int(seq),
        int(timestamp_us),
        meta_len,
    )
    return header + meta_bytes + payload_bytes


def unpack_media_frame(raw: bytes | bytearray | memoryview) -> dict[str, Any]:
    """Unpack a ``daemon_v1`` binary media frame into a structured dict."""
    buf = bytes(raw)
    if len(buf) < MEDIA_HEADER_SIZE:
        raise ValueError(
            f"Media frame too short: {len(buf)} < {MEDIA_HEADER_SIZE} bytes"
        )
    (
        magic,
        version,
        stream_id,
        codec,
        flags,
        width,
        height,
        seq,
        timestamp_us,
        meta_len,
    ) = struct.unpack_from(MEDIA_HEADER_FORMAT, buf, 0)

    if magic != MEDIA_MAGIC:
        raise ValueError(f"Invalid media frame magic: {magic!r} != {MEDIA_MAGIC!r}")
    if version != PROTOCOL_VERSION:
        raise ValueError(
            f"Unsupported media frame version: {version} != {PROTOCOL_VERSION}"
        )

    meta_end = MEDIA_HEADER_SIZE + meta_len
    if len(buf) < meta_end:
        raise ValueError(
            f"Truncated media frame meta: need {meta_end} bytes, got {len(buf)}"
        )

    meta: Any = None
    if meta_len > 0:
        meta_raw = buf[MEDIA_HEADER_SIZE:meta_end]
        try:
            meta = json.loads(meta_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid UTF-8 JSON meta in media frame: {exc}") from exc

    payload = buf[meta_end:]
    return {
        "version": version,
        "stream_id": stream_id,
        "codec": codec,
        "flags": flags,
        "width": width,
        "height": height,
        "seq": seq,
        "timestamp_us": timestamp_us,
        "meta_len": meta_len,
        "meta": meta,
        "payload": payload,
    }


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 request / response helpers
# ---------------------------------------------------------------------------
def make_rpc_request(
    method: str,
    params: Mapping[str, Any] | None = None,
    req_id: Any = 1,
) -> dict[str, Any]:
    """Build a canonical JSON-RPC 2.0 request object."""
    if not isinstance(method, str) or not method.strip():
        raise ValueError("RPC method must be a non-empty string")
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": method.strip(),
        "params": dict(params) if params is not None else {},
    }


def parse_rpc_request(
    raw: str | bytes | Mapping[str, Any],
) -> tuple[Any, str, dict[str, Any]]:
    """Parse and validate a JSON-RPC request into ``(req_id, method, params)``."""
    if isinstance(raw, (str, bytes, bytearray)):
        try:
            doc = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON-RPC payload: {exc}") from exc
    elif isinstance(raw, Mapping):
        doc = raw
    else:
        raise ValueError(f"JSON-RPC request must be a JSON object, got {type(raw).__name__}")

    if not isinstance(doc, Mapping):
        raise ValueError("JSON-RPC request must be a JSON object")

    req_id = doc.get("id")
    method = doc.get("method")
    if not isinstance(method, str) or not method.strip():
        raise ValueError("JSON-RPC 'method' must be a non-empty string")

    params = doc.get("params")
    if params is None:
        clean_params: dict[str, Any] = {}
    elif isinstance(params, Mapping):
        clean_params = dict(params)
    else:
        raise ValueError("JSON-RPC 'params' must be an object or null")

    return req_id, method.strip(), clean_params


def make_rpc_ok(req_id: Any, data: Any = None) -> dict[str, Any]:
    """Build a successful daemon_v1 RPC response."""
    return {
        "id": req_id,
        "ok": True,
        "code": ErrorCode.OK.value,
        "data": data,
        "error": "",
        "hint": "",
    }


def make_rpc_error(
    req_id: Any,
    code: ErrorCode | str,
    error: str,
    *,
    hint: str = "",
    data: Any = None,
) -> dict[str, Any]:
    """Build a failed daemon_v1 RPC response with a validated ErrorCode."""
    code_val = code.value if isinstance(code, ErrorCode) else str(code)
    if code_val not in _VALID_CODES:
        raise ValueError(
            f"Invalid daemon_v1 error code {code_val!r}; allowed: {sorted(_VALID_CODES)}"
        )
    return {
        "id": req_id,
        "ok": False,
        "code": code_val,
        "data": data,
        "error": str(error or code_val),
        "hint": str(hint or ""),
    }


def make_rpc_exception(req_id: Any, exc: BaseException) -> dict[str, Any]:
    """Convert any exception to a daemon_v1 RPC error response via Envelope."""
    env = Envelope.from_exception(exc)
    return {
        "id": req_id,
        "ok": False,
        "code": env.code,
        "data": None,
        "error": env.error,
        "hint": env.hint,
    }


# ---------------------------------------------------------------------------
# Canonical RPC method registry & schema export
# ---------------------------------------------------------------------------
RPC_METHODS: dict[str, dict[str, Any]] = {
    "system.ping": {
        "summary": "Liveness and protocol version probe.",
        "params": {},
        "required": [],
        "returns": {"type": "object", "properties": ["pong", "protocol", "pid"]},
    },
    "system.status": {
        "summary": "Current runtime, camera binding, calibration, profile, and privilege status.",
        "params": {},
        "required": [],
        "returns": {"type": "object"},
    },
    "system.native_info": {
        "summary": "Inspect availability, ABI version, and DLL path of the native Rust geometry core.",
        "params": {},
        "required": [],
        "returns": {
            "type": "object",
            "properties": ["rust_core_available", "rust_core_version", "dll_path"],
        },
    },
    "mono.error_budget": {
        "summary": "Compute analytical monocular depth error budget (radius, diameter, focal, and RSS total).",
        "params": {
            # 规范名与 electron/src/daemon_types.d.ts::MonoErrorBudgetParams 一致；
            # ball_diameter_mm 是旧桥接测试/客户端的别名，daemon 仍接受。
            "diameter_mm": {"type": "number", "description": "Physical sphere diameter in mm (> 0)."},
            "ball_diameter_mm": {"type": "number", "description": "Legacy alias of diameter_mm."},
            "fx_px": {"type": "number", "description": "Camera horizontal focal length in pixels (> 0)."},
            "distance_m": {"type": "number", "description": "Target distance in meters (> 0)."},
            "radius_noise_px": {"type": "number", "default": 0.2},
            "diameter_err_mm": {"type": "number", "default": 0.2},
            "focal_err_pct": {"type": "number", "default": 1.0},
        },
        # diameter_mm 与 ball_diameter_mm 二选一（daemon 侧强制），这里只列公共必填。
        "required": ["fx_px", "distance_m"],
        "returns": {
            "type": "object",
            "properties": [
                "ball_diameter_mm",
                "fx_px",
                "distance_m",
                "distance_mm",
                "radius_noise_px",
                "diameter_err_mm",
                "focal_err_pct",
                "r_px",
                "sigma_z_radius_mm",
                "sigma_z_diam_mm",
                "sigma_z_focal_mm",
                "sigma_z_total_mm",
                "rel_error_pct",
            ],
        },
    },
    "calib.device90.start": {
        "summary": "Validate inputs and start a detached axial-90-degree device calibration task.",
        "params": {
            "root": {"type": "string", "description": "Root directory containing left/ (or a_board/) and board_b/ (or right/, b_board/)."},
            "left_intrinsics": {"type": "string", "default": ""},
            "right_intrinsics": {"type": "string", "default": ""},
            "intrinsics": {"type": "string", "default": ""},
            "out": {"type": "string", "default": ""},
            "axis": {"type": "string", "default": "y"},
            "angle_deg": {"type": "number", "default": 90.0},
            "expected_baseline_mm": {"type": ["number", "string"], "default": ""},
            "board_cols": {"type": "integer", "default": 8},
            "board_rows": {"type": "integer", "default": 5},
            "square_mm": {"type": "number", "default": 25.0},
            "z_a_mm": {"type": ["number", "string"], "default": ""},
            "z_b_mm": {"type": ["number", "string"], "default": ""},
            "force_save": {"type": "boolean", "default": False},
        },
        "required": ["root"],
        "returns": {"type": "object", "properties": ["key", "pid", "log_path", "argv"]},
    },
    "calib.mono.start": {
        "summary": "Validate inputs and start a detached monocular intrinsics calibration task.",
        "params": {
            # 规范名必须与 electron/src/daemon_types.d.ts 的
            # CalibMonoStartParams 一致；旧名是客户端兼容别名，仍被 daemon 接受。
            "image_dir": {"type": "string", "description": "Directory containing chessboard calibration images."},
            "dir": {"type": "string", "description": "Legacy alias of image_dir."},
            "role": {"type": "string", "default": ""},
            "camera": {"type": "string", "default": "", "description": "Legacy alias of role."},
            "cols": {"type": "integer", "default": 8},
            "rows": {"type": "integer", "default": 5},
            "board_cols": {"type": "integer", "default": 8, "description": "Legacy alias of cols."},
            "board_rows": {"type": "integer", "default": 5, "description": "Legacy alias of rows."},
            "square_mm": {"type": "number", "default": 25.0},
            "output": {"type": "string", "default": ""},
            "out": {"type": "string", "default": "", "description": "Legacy alias of output."},
        },
        "required": ["image_dir"],
        "returns": {"type": "object", "properties": ["key", "pid", "log_path", "argv"]},
    },
    "viewer.trajectory": {
        "summary": "Load 3D trajectory (stereo or mono) with optional Savitzky-Golay smoothing, speeds, and bounds.",
        "params": {
            "session_dir": {"type": "string", "description": "Session directory path (absolute or relative to repo ROOT)."},
            "smooth": {"type": "boolean", "default": False},
            "max_points": {"type": "integer", "default": 2000},
        },
        "required": ["session_dir"],
        "returns": {
            "type": "object",
            "properties": [
                "schema",
                "points",
                "smoothed_points",
                "speeds",
                "bounds",
                "summary",
                "count",
                "session_dir",
                "has_annotated_video",
            ],
        },
    },
    "profile.list": {
        "summary": "List all valid rig profiles (with calibration specs, status, and resolved intrinsics) and the active profile name.",
        "params": {},
        "required": [],
        "returns": {"type": "object", "properties": ["active", "items", "total"]},
    },
    "profile.get_active": {
        "summary": "Return the active RigProfile dict, or null if none is active.",
        "params": {},
        "required": [],
        "returns": {"type": ["object", "null"]},
    },
    "profile.set_active": {
        "summary": "Validate and switch the active rig profile (or null to clear).",
        "params": {
            "name": {
                "type": ["string", "null"],
                "description": "Profile name to activate, or null to clear active profile.",
            }
        },
        "required": ["name"],
        "returns": {"type": ["object", "null"]},
    },
    "profile.upsert": {
        "summary": "Create or update a rig profile (preserving existing fov, fov_apply, and created on edit) and return the saved profile with specs/status.",
        "params": {
            "name": {"type": "string"},
            "stereo_mode": {"type": "string", "default": "parallel"},
            "width": {"type": ["integer", "null"], "default": None},
            "height": {"type": ["integer", "null"], "default": None},
            "fps": {"type": ["integer", "null"], "default": None},
            "calibration_path": {"type": ["string", "null"], "default": None},
            "left_camera": {"type": "string", "default": ""},
            "right_camera": {"type": "string", "default": ""},
            "left_intrinsics_path": {"type": ["string", "null"], "default": None},
            "right_intrinsics_path": {"type": ["string", "null"], "default": None},
            "notes": {"type": "string", "default": ""},
            "replace_existing": {"type": "boolean", "default": False},
        },
        "required": ["name"],
        "returns": {
            "type": "object",
            "properties": ["name", "stereo_mode", "specs", "specs_inline", "status", "intrinsics_resolved"],
        },
    },
    "profile.delete": {
        "summary": "Delete a rig profile by name and return deletion status plus current active profile.",
        "params": {
            "name": {"type": "string", "description": "Profile name to delete."},
        },
        "required": ["name"],
        "returns": {"type": "object", "properties": ["deleted", "active"]},
    },
    "camera.list": {
        "summary": "Discover connected cameras (PnP and GenTL) and return current role bindings and ignored devices in-process.",
        "params": {},
        "required": [],
        "returns": {
            "type": "object",
            "properties": ["platform", "devices", "roles", "bound", "ignored", "gentl", "auto_bind_ready"],
        },
    },
    "camera.pin": {
        "summary": "Pin a camera role (left/right/main) in config/cameras.json via camera_registry.",
        "params": {
            "role": {"type": "string"},
            "serial": {"type": "string", "default": ""},
            "name": {"type": "string", "default": ""},
            "identity": {"type": "string", "default": ""},
            "port": {"type": "string", "default": ""},
            "index": {"type": ["integer", "null"], "default": None},
            "capture_index": {"type": ["integer", "null"], "default": None},
            "backend": {"type": "string", "default": "opencv"},
        },
        "required": ["role"],
        "returns": {"type": "object", "properties": ["role", "spec", "roles"]},
    },
    "session.list": {
        "summary": "Enumerate recorded mono and stereo sessions on disk; lite=true skips traj3d.json parsing (no traj_points).",
        "params": {
            "lite": {
                "type": "boolean",
                "default": False,
                "description": "When true, return the lightweight list (has_traj3d only, no traj_points).",
            },
        },
        "required": [],
        "returns": {"type": "object", "properties": ["items", "total"]},
    },
    "task.list": {
        "summary": "Return recent background task records from the task registry.",
        "params": {},
        "required": [],
        "returns": {"type": "object", "properties": ["items", "total"]},
    },
    "task.log": {
        "summary": "Read tail lines and status of a task log from the task registry in-process.",
        "params": {
            "key": {"type": "string", "description": "Task registry key."},
            "tail_lines": {"type": "integer", "default": 200},
        },
        "required": ["key"],
        "returns": {
            "type": "object",
            "properties": ["key", "lines", "running", "exit_code", "stop_reason", "title", "log"],
        },
    },
    "task.stop": {
        "summary": "Stop a running background task PID tree by task registry key in-process.",
        "params": {
            "key": {"type": "string", "description": "Task registry key to stop."},
        },
        "required": ["key"],
        "returns": {"type": "object", "properties": ["key", "stopped"]},
    },
    "i18n.catalog": {
        "summary": "Return the active language and single-source en_US translation catalog.",
        "params": {},
        "required": [],
        "returns": {"type": "object", "properties": ["lang", "en_US"]},
    },
    "media.echo_test": {
        "summary": "Pack and return a valid 24-byte framed daemon_v1 binary media packet for contract testing.",
        "params": {
            "stream_id": {"type": "integer", "default": 0},
            "codec": {"type": "integer", "default": CODEC_JPEG},
            "width": {"type": "integer", "default": 640},
            "height": {"type": "integer", "default": 480},
            "seq": {"type": "integer", "default": 1},
            "timestamp_us": {"type": "integer", "default": 0},
            "flags": {"type": "integer", "default": 0},
            "meta": {"type": ["object", "null"], "default": None},
            "payload_b64": {"type": "string", "default": ""},
        },
        "required": [],
        "returns": {"type": "object", "properties": ["frame_b64", "byte_length", "header_size"]},
    },
}


def export_schema() -> dict[str, Any]:
    """Return the complete machine-readable ``daemon_v1`` contract schema."""
    return {
        "schema": DAEMON_SCHEMA,
        "protocol": PROTOCOL_VERSION,
        "error_codes": [c.value for c in ErrorCode],
        "endpoints": {
            "health": {"method": "GET", "path": "/health", "auth": False},
            "schema": {"method": "GET", "path": "/schema", "auth": False},
            "rpc": {"method": "POST", "path": "/rpc", "auth": True},
            "ws_rpc": {"method": "GET", "path": "/ws/rpc", "upgrade": "websocket", "auth": True},
            "ws_media": {"method": "GET", "path": "/ws/media", "upgrade": "websocket", "auth": True},
        },
        "rpc_envelope": {
            "request_keys": ["id", "method", "params"],
            "response_keys": ["id", "ok", "code", "data", "error", "hint"],
        },
        "methods": RPC_METHODS,
        "media_frame": {
            "magic": MEDIA_MAGIC.decode("ascii"),
            "version": PROTOCOL_VERSION,
            "header_format": MEDIA_HEADER_FORMAT,
            "header_size": MEDIA_HEADER_SIZE,
            "codecs": {str(k): v for k, v in CODEC_NAMES.items()},
            "fields": [
                {"name": "magic", "type": "char[2]", "offset": 0, "size": 2},
                {"name": "version", "type": "uint8", "offset": 2, "size": 1},
                {"name": "stream_id", "type": "uint8", "offset": 3, "size": 1},
                {"name": "codec", "type": "uint8", "offset": 4, "size": 1},
                {"name": "flags", "type": "uint8", "offset": 5, "size": 1},
                {"name": "width", "type": "uint16_le", "offset": 6, "size": 2},
                {"name": "height", "type": "uint16_le", "offset": 8, "size": 2},
                {"name": "seq", "type": "uint32_le", "offset": 10, "size": 4},
                {"name": "timestamp_us", "type": "uint64_le", "offset": 14, "size": 8},
                {"name": "meta_len", "type": "uint16_le", "offset": 22, "size": 2},
            ],
        },
    }
