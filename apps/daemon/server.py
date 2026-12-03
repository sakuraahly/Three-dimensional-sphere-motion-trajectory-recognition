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
daemon thread blocks on ``sys.stdin.buffer.read(1)`` and triggers clean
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
) -> tuple[int, bytes] | None:
    """Read one complete WebSocket message (handling ping/pong/close & fragmentation).

    Returns ``(opcode, payload)`` for text (``0x1``) or binary (``0x2``),
    or ``None`` on clean close / EOF.
    """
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

        if length > _MAX_WS_FRAME_BYTES:
            await _ws_send(writer, 0x8, struct.pack("!H", 1009))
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
                await _ws_send(writer, 0x8, data[:2] if len(data) >= 2 else b"")
            except (ConnectionError, OSError):
                pass
            return None
        if opcode == 0x9:  # Ping
            try:
                await _ws_send(writer, 0xA, data)
            except (ConnectionError, OSError):
                return None
            continue
        if opcode == 0xA:  # Pong
            continue

        if opcode in (0x1, 0x2):
            if msg_opcode is not None:
                # Protocol error: new data frame while fragmented message in progress
                await _ws_send(writer, 0x8, struct.pack("!H", 1002))
                return None
            msg_opcode = opcode
        elif opcode == 0x0:
            if msg_opcode is None:
                await _ws_send(writer, 0x8, struct.pack("!H", 1002))
                return None
        else:
            await _ws_send(writer, 0x8, struct.pack("!H", 1003))
            return None

        total_len += len(data)
        if total_len > _MAX_WS_FRAME_BYTES:
            await _ws_send(writer, 0x8, struct.pack("!H", 1009))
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


def _rpc_profile_list(_params: dict[str, Any]) -> dict[str, Any]:
    from stereo import profiles

    items = [p.to_dict() for p in profiles.list_profiles()]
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


def _rpc_session_list(_params: dict[str, Any]) -> dict[str, Any]:
    from apps.tools import query_app_state

    return query_app_state.COMMANDS["sessions"]()


def _rpc_task_list(_params: dict[str, Any]) -> dict[str, Any]:
    from apps.tools import query_app_state

    return query_app_state.COMMANDS["tasks"]()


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
    "profile.list": _rpc_profile_list,
    "profile.get_active": _rpc_profile_get_active,
    "profile.set_active": _rpc_profile_set_active,
    "session.list": _rpc_session_list,
    "task.list": _rpc_task_list,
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

    async def _send_json(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        payload: Any,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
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
                json.dumps(resp, ensure_ascii=False).encode("utf-8"),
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
                        json.dumps(err, ensure_ascii=False).encode("utf-8"),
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
                        json.dumps(err, ensure_ascii=False).encode("utf-8"),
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
                            json.dumps(err, ensure_ascii=False).encode("utf-8"),
                        )
                else:
                    resp = await self._dispatch_rpc(payload)
                    await _ws_send(
                        writer,
                        0x1,
                        json.dumps(resp, ensure_ascii=False).encode("utf-8"),
                    )

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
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
            query = parse_qs(parsed.query, keep_blank_values=False)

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
                await writer.wait_closed()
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
    """Watch ``sys.stdin`` for EOF in a daemon thread so parent exit stops the daemon.

    Windows note:
    A blocking ``sys.stdin.buffer.read(1)`` / ``os.read(0, 1)`` on a Windows pipe
    holds the UCRT per-fd lock on fd 0 for the entire wait, which deadlocks any
    other thread that inspects fd 0 (e.g. ``cv2``/``numpy`` import or subprocess
    handle setup). On Windows pipes we therefore poll ``kernel32.PeekNamedPipe``
    every 50 ms (bypassing UCRT completely): when the parent closes stdin or
    exits, ``PeekNamedPipe`` returns 0 (``ERROR_BROKEN_PIPE``) immediately.
    """

    def _watch_windows_pipe() -> bool:
        import ctypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetStdHandle.argtypes = [ctypes.c_ulong]
        k32.GetStdHandle.restype = ctypes.c_void_p
        k32.GetFileType.argtypes = [ctypes.c_void_p]
        k32.GetFileType.restype = ctypes.c_ulong
        k32.PeekNamedPipe.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_ulong),
        ]
        k32.PeekNamedPipe.restype = ctypes.c_int
        k32.ReadFile.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.c_void_p,
        ]
        k32.ReadFile.restype = ctypes.c_int

        handle = k32.GetStdHandle(0xFFFFFFF6)  # STD_INPUT_HANDLE (-10)
        if not handle or handle == ctypes.c_void_p(-1).value:
            return False
        file_type = k32.GetFileType(handle)
        if file_type != 3:  # FILE_TYPE_PIPE
            return False

        avail = ctypes.c_ulong(0)
        read_n = ctypes.c_ulong(0)
        buf = ctypes.create_string_buffer(256)
        while True:
            ok = k32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(avail), None)
            if not ok:
                # Pipe closed / parent exited (ERROR_BROKEN_PIPE = 109, etc.)
                return True
            if avail.value > 0:
                to_read = min(avail.value, 256)
                if not k32.ReadFile(handle, buf, to_read, ctypes.byref(read_n), None) or read_n.value == 0:
                    return True
            else:
                time.sleep(0.05)

    def _watch() -> None:
        try:
            if os.name == "nt":
                if _watch_windows_pipe():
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
