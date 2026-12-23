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
    **{name: {"summary": summary, "params": params, "required": required,
              "returns": {"type": "object"}} for name, summary, params, required in (
        ("device90.session.create", "Create a schema 2 fixed-step capture sequence.",
         {"root": {"type": "string"}, "left_cam": {"type": "string"},
          "right_cam": {"type": "string"}, "cols": {"type": "integer"},
          "rows": {"type": "integer"}, "square": {"type": "number"},
          "step_mm": {"type": "number"}}, ["root", "step_mm", "square"]),
        *[(f"device90.session.{action}", summary, params, ["root"])
          for action, summary, params in (
              ("load", "Load a schema 2 sequence.", {"root": {"type": "string"}}),
              ("status", "Get current segment, station and QC status.", {"root": {"type": "string"}}),
              ("capture", "Capture and inspect one camera frame.", {"root": {"type": "string"}}),
              ("retake", "Replace the current station frame.", {"root": {"type": "string"}}),
              ("advance", "Confirm fixed step and advance station.",
               {"root": {"type": "string"}, "delta_d_mm": {"type": "number"}}),
              ("finish_segment", "Finish the active segment.", {"root": {"type": "string"}}),
              ("switch_b", "Reset to origin and rotate to segment B.",
               {"root": {"type": "string"}, "confirmed_reset_and_rotate": {"type": "boolean"}}))],
    )},
    **{name: {"summary": summary, "params": params, "required": required,
              "returns": {"type": "object"}} for name, summary, params, required in (
        ("mono.capture.start", "Capture monocular board frames in a new session.",
         {k: {"type": "string" if k == "camera" else "number"} for k in
          ("camera", "cols", "rows", "square", "target", "relax_after", "stationary_px",
           "min_sharpness", "width", "height", "fps", "exposure_us", "timeout")}, []),
        ("mono.calib.load", "Validate and inspect monocular intrinsics.",
         {"path": {"type": "string"}}, ["path"]),
        ("mono.record.start", "Record monocular video.",
         {"camera": {"type": "string"}, "duration": {"type": "number"},
          "container": {"type": "string"}, "label": {"type": "string"},
          "width": {"type": "integer"}, "height": {"type": "integer"},
          "fps": {"type": "number"}, "backend": {"type": "string"},
          "countdown": {"type": "number"}, "codec": {"type": "string"},
          "no_preview": {"type": "boolean"}}, []),
        ("mono.video.analyze", "Analyze monocular video.",
         {"session": {"type": "string"}, "video": {"type": "string"},
          "diameter_mm": {"type": "number"}, "method": {"type": "string"}}, ["diameter_mm"]),
        ("mono.realtime.start", "Start monocular realtime tracking.",
         {"camera": {"type": "string"}, "diameter_mm": {"type": "number"},
          "method": {"type": "string"}, "preset": {"type": "string"},
          "width": {"type": "integer"}, "height": {"type": "integer"},
          "fps": {"type": "number"}, "detect_width": {"type": "integer"},
          "display_width": {"type": "integer"}}, ["diameter_mm"]),
        ("mono.focal_estimate.start", "Estimate focal length from known sphere distance.",
         {"camera": {"type": "string"}, "diameter_mm": {"type": "number"},
          "distance_mm": {"type": "number"}}, ["diameter_mm", "distance_mm"]),
        ("mono.color_calib.start", "Open color calibration.",
         {"camera": {"type": "string"}}, []),
        ("mono.sessions.list", "List monocular calibration sessions.", {}, []),
        ("stereo.verify_calib", "Run stereo calibration verification.",
         {"npz": {"type": "string"}}, []),
        ("stereo.check_setup", "Run stereo setup preflight.",
         {"mode": {"type": "string"}}, []),
        ("stereo.realtime.start", "Start stereo realtime 3D tracking.",
         {"method": {"type": "string"}}, []),
        ("stereo.sessions.list", "List stereo calibration sessions.", {}, []),
    )},
    "system.state": {
        "summary": "Full mono, stereo, profile, role, detector, container and Device90 snapshot.",
        "params": {}, "required": [], "returns": {"type": "object"},
    },
    "help.topics": {
        "summary": "Structured operating guide sections, optionally filtered by words.",
        "params": {"query": {"type": "string", "default": ""}},
        "required": [], "returns": {"type": "object", "properties": ["sections", "total"]},
    },
    "stereo.validate": {
        "summary": "Check calibration directory completeness without opening cameras.",
        "params": {"method": {"type": "string"}, "mode": {"type": "string"},
                   "root": {"type": "string"}}, "required": [],
        "returns": {"type": "object", "properties": ["ok", "missing", "directories"]},
    },
    "stereo.start": {
        "summary": "Start capture, chain check, stereo/axial/Device90 calibration, recording or offline analysis.",
        "params": {"action": {"type": "string"}, "method": {"type": "string"},
                   "mode": {"type": "string"}, "root": {"type": "string"},
                   "cols": {"type": "integer"}, "rows": {"type": "integer"},
                   "square": {"type": "number"}, "target": {"type": "integer"},
                   "stage": {"type": "string"}, "force_save": {"type": "boolean"},
                   "container": {"type": "string"}, "duration": {"type": "number"},
                   "width": {"type": "integer"}, "height": {"type": "integer"},
                   "fps": {"type": "number"}, "high_speed": {"type": "boolean"},
                   "session": {"type": "string"}, "detector": {"type": "string"}},
        "required": ["action"], "returns": {"type": "object", "properties": ["key", "pid", "log_path"]},
    },
    "camera.probe": {
        "summary": "Start an explicit real camera doctor probe as a tracked task.",
        "params": {}, "required": [],
        "returns": {"type": "object", "properties": ["key", "pid", "log_path"]},
    },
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
    # ---- FOV Manager & calibration sync (S5-A) ----
    # 权威字段仍是装置档案的 fov / fov_apply（stereo.profiles + apps._fov_store）：
    # path/root 仅用于隔离测试；fov_deg 是可选测量来源标注，不伪造裁剪几何。
    "fov.get": {
        "summary": "Read the active (or named) rig profile's FOV enable/crop/margin settings plus calibration linkage, without mutating anything.",
        "params": {
            "profile": {"type": "string", "default": "", "description": "Profile name; empty = active profile."},
            "path": {"type": "string", "default": "", "description": "profiles.json path override (isolated tests)."},
            "root": {"type": "string", "default": "", "description": "Repo root override; resolves <root>/config/profiles.json."},
        },
        "required": [],
        "returns": {"type": "object", "properties": [
            "profile", "enabled", "fov_apply", "has_record", "fov", "scale",
            "crop_side", "crop_rect", "target_size", "margin", "status", "calibration",
        ]},
    },
    "fov.set": {
        "summary": "Validate and persist FOV fields plus the device-level enable flag to the rig profile (atomic write with backup).",
        "params": {
            "profile": {"type": "string", "default": "", "description": "Profile name; empty = active profile."},
            "enabled": {"type": "boolean", "description": "Device-level apply flag (profile.fov_apply)."},
            "fov": {"type": ["object", "null"], "description": "Full FOV record; replaces the existing record when given."},
            "reference_side": {"type": "string", "enum": ["left", "right"]},
            "crop_side": {"type": "string", "enum": ["left", "right", "none"]},
            "crop_rect": {"type": "array", "items": {"type": "integer"}},
            "target_size": {"type": "array", "items": {"type": "integer"}},
            "scale": {"type": "number"},
            "method": {"type": "string"},
            "inliers": {"type": "integer"},
            "quality": {"type": "number"},
            "left_size": {"type": "array", "items": {"type": "integer"}},
            "right_size": {"type": "array", "items": {"type": "integer"}},
            "measured_at": {"type": "string"},
            "source": {"type": "string"},
            "fov_deg": {"type": "number", "description": "Optional measurement angle annotation stored in fov.source."},
            "path": {"type": "string", "default": ""},
            "root": {"type": "string", "default": ""},
        },
        "required": [],
        "returns": {"type": "object", "properties": [
            "profile", "enabled", "has_record", "fov", "margin", "backup",
        ]},
    },
    "fov.reset": {
        "summary": "Clear the rig profile's FOV record and disable the apply flag cleanly (atomic write with backup).",
        "params": {
            "profile": {"type": "string", "default": "", "description": "Profile name; empty = active profile."},
            "path": {"type": "string", "default": ""},
            "root": {"type": "string", "default": ""},
        },
        "required": [],
        "returns": {"type": "object", "properties": [
            "profile", "enabled", "has_record", "fov", "backup", "reset",
        ]},
    },
    "prefs.get": {
        "summary": (
            "Read shared UI preferences from config/gui_state.json (the same store Tk uses). "
            "Only whitelisted mono.* / stereo.* / shared board.* keys are returned; "
            "'prefix' filters the namespace and 'root' overrides the store for isolated tests."
        ),
        "params": {
            "prefix": {"type": "string", "default": "", "description": "Optional namespace filter, e.g. 'mono.' or 'stereo.'."},
            "root": {"type": "string", "default": "", "description": "Optional repo root override (tests only)."},
        },
        "required": [],
        "returns": {"type": "object", "properties": ["values", "prefix", "store"]},
    },
    "prefs.set": {
        "summary": (
            "Validate and atomically save shared UI preferences into config/gui_state.json. "
            "Unknown prefixes / unsafe keys / wrong value types are rejected with bad_params; "
            "existing Tk keys are preserved."
        ),
        "params": {
            "values": {"type": "object", "description": "Map of whitelisted mono.* / stereo.* / board.* keys to scalar values."},
            "root": {"type": "string", "default": "", "description": "Optional repo root override (tests only)."},
        },
        "required": ["values"],
        "returns": {"type": "object", "properties": ["values", "store", "saved", "total"]},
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
        "summary": (
            "Pin a camera role (left/right/main) in config/cameras.json. "
            "Accepts { role, value } (same grammar as cameras.py pin) or the "
            "explicit { role, identity/serial/index/... } form."
        ),
        "params": {
            "role": {"type": "string", "enum": ["left", "right", "main"]},
            "value": {"type": "string", "default": "",
                      "description": "id:/port:/name:/serial:/capture-index:/N/#N/auto; "
                                     "delegates to cameras.py pin."},
            "serial": {"type": "string", "default": ""},
            "name": {"type": "string", "default": ""},
            "identity": {"type": "string", "default": ""},
            "port": {"type": "string", "default": ""},
            "index": {"type": ["integer", "null"], "default": None},
            "capture_index": {"type": ["integer", "null"], "default": None},
            "backend": {"type": "string", "default": "opencv"},
        },
        "required": ["role"],
        "returns": {"type": "object", "properties": ["role", "value", "spec", "roles"]},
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
    "task.events": {
        "summary": "Task-ledger delta since a stamp; an unchanged stamp is a near-zero-cost no-op.",
        "params": {
            "since_stamp": {
                "type": "string", "default": "",
                "description": "Opaque stamp returned by the previous task.events call.",
            },
        },
        "required": [],
        "returns": {
            "type": "object",
            "properties": ["stamp", "changed", "running_count", "tasks", "dropped"],
        },
    },
    "task.log": {
        "summary": "Read tail lines and status of a task log from the task registry in-process.",
        "params": {
            "key": {"type": "string", "description": "Task registry key."},
            "tail_lines": {"type": "integer", "default": 200},
            "offset": {"type": "integer", "default": 0,
                       "description": "Optional byte offset for incremental tailing."},
            "max_bytes": {"type": "integer", "default": 65536,
                          "description": "Max bytes returned per incremental tail read."},
        },
        "required": ["key"],
        "returns": {
            "type": "object",
            "properties": ["key", "lines", "running", "exit_code", "stop_reason", "title", "log",
                           "offset", "next_offset", "truncated"],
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
    "media.preview.status": {
        "summary": "Report daemon-held preview slots and camera arbitration history.",
        "params": {}, "required": [],
        "returns": {"type": "object", "properties": ["active_preview_streams", "held_camera_keys", "arbitration_releases", "last_release_reason", "last_release_at"]},
    },
    "media.preview.stop_all": {
        "summary": "Release every daemon-held preview camera slot.",
        "params": {}, "required": [],
        "returns": {"type": "object", "properties": ["released", "active"]},
    },
    "media.snapshot": {
        "summary": "Encode one image source frame as base64 JPEG, or return a structured unavailable error.",
        "params": {"camera": {"type": "string"}, "source": {"type": "string"},
                   "width": {"type": "integer"}, "height": {"type": "integer"}},
        "required": [],
        "returns": {"type": "object", "properties": ["ok", "codec", "mime_type", "width", "height", "jpeg_b64", "error"]},
    },
    # ---- Data Manager (S3-A) ----
    "data.sessions.list": {
        "summary": "List normalized sessions (active and optionally trashed) under a data root.",
        "params": {
            "root": {"type": "string", "default": "", "description": "Optional data root override (isolated tests)."},
            "kind": {"type": "string", "default": "all", "description": "all / mono / stereo / calib."},
            "include_trash": {"type": "boolean", "default": False},
        },
        "required": [],
        "returns": {"type": "object", "properties": ["items", "total", "root"]},
    },
    "data.session.inspect": {
        "summary": "Inspect one session: metadata, sidecar JSONs, trajectory summary, calibration quality and file list.",
        "params": {
            "rel_path": {"type": "string", "description": "Session relative path (active or _trash/...)."},
            "root": {"type": "string", "default": ""},
        },
        "required": ["rel_path"],
        "returns": {"type": "object", "properties": ["metadata", "sidecars", "trajectory", "calibration", "files"]},
    },
    "data.session.rename": {
        "summary": "Safely update a session label and/or notes via atomic write with backup.",
        "params": {
            "rel_path": {"type": "string"},
            "label": {"type": "string"},
            "notes": {"type": "string"},
            "root": {"type": "string", "default": ""},
        },
        "required": ["rel_path"],
        "returns": {"type": "object", "properties": ["rel_path", "label", "notes"]},
    },
    "data.session.export": {
        "summary": "Export one session as a clean zip or folder bundle to a path outside the data root.",
        "params": {
            "rel_path": {"type": "string"},
            "dest_zip": {"type": "string", "description": "Zip destination (mutually exclusive with dest_dir)."},
            "dest_dir": {"type": "string", "description": "Folder destination (mutually exclusive with dest_zip)."},
            "root": {"type": "string", "default": ""},
        },
        "required": ["rel_path"],
        "returns": {"type": "object", "properties": ["mode", "output", "n_files", "bytes_written", "sessions"]},
    },
    "data.session.trash": {
        "summary": "Move a session into the _trash/ batch bin instead of permanent deletion.",
        "params": {
            "rel_path": {"type": "string"},
            "root": {"type": "string", "default": ""},
        },
        "required": ["rel_path"],
        "returns": {"type": "object", "properties": ["is_trashed", "rel_path", "batch", "size_bytes"]},
    },
    "data.session.restore": {
        "summary": "Restore a trashed session back to its active folder from a _trash/ batch.",
        "params": {
            "trash_rel_path": {"type": "string", "description": "Trashed session rel_path from data.sessions.list."},
            "root": {"type": "string", "default": ""},
        },
        "required": ["trash_rel_path"],
        "returns": {"type": "object", "properties": ["restored", "batch"]},
    },
    "data.calibs.list": {
        "summary": "List calibration archives (config/calib/*.npz and mono/stereo JSONs) with quality and active flags.",
        "params": {"root": {"type": "string", "default": ""}},
        "required": [],
        "returns": {"type": "object", "properties": ["items", "total", "root", "calib_dir"]},
    },
    "data.calib.activate": {
        "summary": "Back up the current active calibration, then activate a chosen mono/stereo archive atomically.",
        "params": {
            "calib_path": {"type": "string", "description": "Archive path inside config/calib."},
            "kind": {"type": "string", "description": "mono or stereo."},
            "root": {"type": "string", "default": ""},
        },
        "required": ["calib_path", "kind"],
        "returns": {"type": "object", "properties": ["kind", "calib_path", "activated", "backups", "active"]},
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
            "media_status": {"method": "GET", "path": "/media/status", "auth": True},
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
