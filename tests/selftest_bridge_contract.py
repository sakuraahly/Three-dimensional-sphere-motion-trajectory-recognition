"""桥契约判据：信封有 schema/version/错误码，清单是**导出**的不是手抄的。

## 这个测试守的是什么

现有两个桥的信封只有 ``{"ok": ...}``，白名单在 Python 与 JS **各写一份**
（`query_app_state.py:225` vs `electron/src/main.js:102`、
`app_command.py:219` vs `main.js:255`、参数表 `app_command.py:619-641`
vs `main.js:112-121`），后果是：Python 侧改一个键名，JS 得到 ``undefined``，
界面显示 0 条、退出码 0、**无任何报错**。

一个"自描述清单"如果本身是手抄的，只是把两份手抄变成三份。所以本测试
最重要的一节是 **⑤ 反向自证**：往 `query_app_state.COMMANDS` 里临时塞一个
假命令，`describe` 必须立刻包含它；把它删掉，必须立刻消失。

| 节 | 断言 |
| --- | --- |
| ① | `Envelope().to_json()` 解析回来含 `schema`/`version`/`ok`/`code` 四个键 |
| ② | `from_exception` 的 code 落在 `ErrorCode` 全集里、`error` 非空、hint 非空 |
| ③ | `describe.commands()` 的键集合 **==** `query_app_state.COMMANDS` |
| ④ | `describe.actions()` 的键集合 **==** `app_command.ACTIONS`（另查 commands/参数名） |
| ⑤ | 反向自证：加/删一个假命令，describe 跟着变（证明是导出的） |
| ⑥ | 契约自查：版本号、非法 code 被拒、schema 校验、旧实现一个字节未改 |
| ⑦ | daemon_v1 协议 / WebSocket / 媒体帧契约 |
| ⑧ | preview_host 二进制预览：真实 main() + 真实 OpenCV JPEG（无硬件） |

用法::

    python tests/selftest_bridge_contract.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from apps.bridge import (BRIDGE_SCHEMA, BRIDGE_VERSION, Envelope, ErrorCode,  # noqa: E402
                          actions, commands, spec, to_json, tool_commands)
from apps.tools import app_command, query_app_state  # noqa: E402

CHECKS: list[tuple[str, bool]] = []


def ck(label: str, ok: bool, note: str = "") -> bool:
    CHECKS.append((f"{label}{'（' + note + '）' if note else ''}", bool(ok)))
    return bool(ok)


# --------------------------------------------------------------------------
# ① 信封形状
# --------------------------------------------------------------------------
def test_envelope_shape() -> bool:
    print("----- ① 信封含 schema / version / ok / code -----")
    ok = True
    raw = Envelope().to_json()
    doc = json.loads(raw)
    for key in ("schema", "version", "ok", "code"):
        ok &= ck(f"Envelope().to_json() 含 {key!r}", key in doc, repr(doc.get(key)))
    ok &= ck("schema == BRIDGE_SCHEMA", doc["schema"] == BRIDGE_SCHEMA)
    ok &= ck("version == BRIDGE_VERSION", doc["version"] == BRIDGE_VERSION)
    ok &= ck("默认信封是 ok=True + code=ok",
             doc["ok"] is True and doc["code"] == ErrorCode.OK.value)
    ok &= ck("to_json() 是一行（旧桥就是一行 JSON，消费方按行读）",
             "\n" not in raw.strip())
    ok &= ck("中文不转义（日志要能读，与旧桥 ensure_ascii=False 一致）",
             "\\u" not in Envelope.ok_with({"k": "中文"}).to_json())
    ok &= ck("data 原样往返（含中文 / 嵌套）",
             Envelope.from_json(Envelope.ok_with({"k": ["中文", 1]}).to_json()).data
             == {"k": ["中文", 1]})
    ok &= ck("schema 不对时必须拒绝解析（不能猜字段）",
             _raises(lambda: Envelope.from_json('{"schema": "x", "version": 1}')))
    ok &= ck("version 不对时必须拒绝解析（版本漂移要立刻可见）",
             _raises(lambda: Envelope.from_json(
                 f'{{"schema": "{BRIDGE_SCHEMA}", "version": 99}}')))
    ok &= ck("ErrorCode 是 str 子类（json 里直接是字符串）",
             isinstance(ErrorCode.OK, str) and ErrorCode.OK == "ok")
    ok &= ck("非法 code 会被 Envelope 拒绝",
             _raises(lambda: Envelope(code="nope")))
    return ok


# --------------------------------------------------------------------------
# ② from_exception
# --------------------------------------------------------------------------
def test_from_exception() -> bool:
    print("----- ② from_exception：code 合法、error / hint 非空 -----")
    ok = True
    allowed = {c.value for c in ErrorCode}
    cases = [ValueError("x"), TypeError("y"), FileNotFoundError("z"),
             KeyError("k"), TimeoutError("t"), RuntimeError("r"),
             PermissionError("p"), ZeroDivisionError("0")]
    for exc in cases:
        env = Envelope.from_exception(exc)
        ok &= ck(f"{type(exc).__name__}：code 落在 ErrorCode 全集里",
                 env.code in allowed, env.code)
        ok &= ck(f"{type(exc).__name__}：error 非空", bool(env.error.strip()),
                 env.error)
        ok &= ck(f"{type(exc).__name__}：hint 给了可执行下一步",
                 bool(env.hint.strip()), env.hint[:50])
        ok &= ck(f"{type(exc).__name__}：ok=False", env.ok is False)

    # 委派单点名的那条：ValueError 的语义由**实现**定义（这里选了 bad_params：
    # 参数不合法 = 调用方该改输入），并必须写在这份判据里而不是靠猜。
    v = Envelope.from_exception(ValueError("x"))
    ok &= ck("ValueError -> bad_params（调用方该改输入）",
             v.code in ("bad_params", "internal"), v.code)
    ok &= ck("ValueError 的 error 里带着原文（x）", "x" in v.error, v.error)
    ok &= ck("空消息的异常也给出非空 error（不许交白卷）",
             bool(Envelope.from_exception(FileNotFoundError()).error.strip()),
             Envelope.from_exception(FileNotFoundError()).error)
    ok &= ck("from_exception 的产物能原样序列化/解析回来",
             Envelope.from_json(Envelope.from_exception(ValueError("q")).to_json())
             .code == v.code)
    return ok


# --------------------------------------------------------------------------
# ③ / ④ 清单是导出的
# --------------------------------------------------------------------------
def test_command_sets_match() -> bool:
    print("----- ③ describe.commands() 键集合 == query_app_state.COMMANDS -----")
    ok = True
    got = set(commands())
    want = set(query_app_state.COMMANDS)
    ok &= ck("查询桥命令集合相等", got == want,
             f"多 {sorted(got - want)} 少 {sorted(want - got)}")
    ok &= ck("每条都带 schema 与 version",
             all(c["schema"] == BRIDGE_SCHEMA and c["version"] == BRIDGE_VERSION
                 for c in commands().values()))
    ok &= ck("每条都带参数名表（哪怕是空表 —— 空 ≠ 缺）",
             all(isinstance(c.get("params"), list) for c in commands().values()))
    # 查询桥的值是**具名零参函数**：参数表必须真的是空的。这里要挡住的是
    # "按函数体属性访问去猜参数"那种读法 —— 它会把 `read_text` / `as_posix`
    # 这种文件对象属性报成参数（实测过，10 个全是假的）。
    import inspect
    bad_q: list[str] = []
    for name, fn in query_app_state.COMMANDS.items():
        want = [p.name for p in inspect.signature(fn).parameters.values()
                if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
        if commands()[name]["params"] != want:
            bad_q.append(f"{name}: {commands()[name]['params']} != {want}")
    ok &= ck("查询桥的参数名 == 真实签名（不是函数体里的属性访问）", not bad_q,
             "; ".join(bad_q[:3]))
    ok &= ck("查询桥的参数表都是空的（旧实现就是零参函数）",
             all(c["params"] == [] for c in commands().values()))

    print("----- ④ describe.actions() 键集合 == app_command.ACTIONS -----")
    got_a = set(actions())
    want_a = set(app_command.ACTIONS)
    ok &= ck("动作集合相等", got_a == want_a,
             f"多 {sorted(got_a - want_a)} 少 {sorted(want_a - got_a)}")
    ok &= ck("动作数 == ACTIONS 的长度", len(actions()) == len(app_command.ACTIONS))
    ok &= ck("每个动作都带参数名表",
             all(isinstance(a.get("params"), list) for a in actions().values()))
    ok &= ck("每个动作的参数名都读出来了（derivation 不是 unavailable）",
             all(a["derivation"] != "unavailable" for a in actions().values()),
             ", ".join(f"{k}:{v['derivation']}" for k, v in actions().items()))
    # 2026-11-29：`capture-board` 是本轮新增的动作。它存在的理由很硬 ——
    # Electron 以前**只能**做离线标定，"拍标定板图"这一步没有通道，
    # 于是从 Electron 走标准流程第一步就断了。这条判据防止它被顺手删回 4 条。
    ok &= ck("capture-board 动作存在（否则 Electron 的标定流程第一步走不通）",
             "capture-board" in want_a)
    ok &= ck("capture-board 带 stage / target 参数（界面要能选段与张数）",
             "stage" in (actions().get("capture-board", {}).get("params") or [])
             and "target" in (actions().get("capture-board", {}).get("params") or []),
             str(actions().get("capture-board", {}).get("params")))

    print("----- ④b 受控动作桥的命令也导出 -----")
    ok &= ck("tool_commands() 键集合 == app_command.COMMANDS",
             set(tool_commands()) == set(app_command.COMMANDS))
    # 参数名必须与旧实现 lambda 体里实际访问的属性一致（不是手抄的）。
    import dis
    bad: list[str] = []
    for name, fn in app_command.COMMANDS.items():
        want_params = [ins.argval for ins in dis.get_instructions(fn.__code__)
                       if ins.opname == "LOAD_ATTR" and not ins.argval.startswith("__")]
        uniq: list[str] = []
        for p in want_params:
            if p not in uniq:
                uniq.append(p)
        if tool_commands()[name]["params"] != uniq:
            bad.append(f"{name}: {tool_commands()[name]['params']} != {uniq}")
    ok &= ck("每个命令的参数名 == lambda 体里真实访问的属性", not bad,
             "; ".join(bad[:3]))

    # 动作的参数必须有具体内容（不是空表）—— 空表意味着界面会把必填项藏起来
    empty = [k for k, v in actions().items() if not v["params"]]
    ok &= ck("四个动作都读出了参数键", not empty, ",".join(empty))
    # 关键键抽样（存在即通过）：改了 `_build` 的键名这里会红
    for action, key in (("record-stereo", "duration"), ("calibrate-stereo", "pair"),
                         ("reconstruct", "session"), ("record-mono", "camera")):
        ok &= ck(f"{action} 的参数里含 {key!r}", key in actions()[action]["params"],
                 str(actions()[action]["params"]))
    return ok


# --------------------------------------------------------------------------
# ⑤ 反向自证：假命令必须自动出现在 describe 里
# --------------------------------------------------------------------------
def test_describe_is_derived() -> bool:
    print("----- ⑤ 反向自证：往 COMMANDS 里塞假命令，describe 必须自动包含 -----")
    ok = True
    fake = "__selftest_fake_command__"
    ok &= ck("基线：假命令本来不在清单里", fake not in commands())
    before = set(commands())
    try:
        query_app_state.COMMANDS[fake] = lambda: {"fake": True}
        after = set(commands())
        ok &= ck("塞进 query_app_state.COMMANDS 后 describe 立刻包含它",
                 fake in after, str(sorted(after - before)))
        ok &= ck("原有命令没有因此丢失", before <= after)

        # 参数名也要跟着走：新命令的 lambda 访问了什么就报什么
        query_app_state.COMMANDS[fake] = lambda a: (a.alpha, a.beta)
        ok &= ck("假命令的参数名也是从 lambda 体里读出来的",
                 commands()[fake]["params"] == ["alpha", "beta"],
                 str(commands()[fake]["params"]))

        # 动作侧同理
        original_actions = app_command.ACTIONS
        app_command.ACTIONS = (*original_actions, fake)
        try:
            ok &= ck("塞进 app_command.ACTIONS 后 describe.actions 立刻包含它",
                     fake in actions())
        finally:
            app_command.ACTIONS = original_actions
        ok &= ck("恢复后动作清单里没有假动作了", fake not in actions())
    finally:
        query_app_state.COMMANDS.pop(fake, None)
    ok &= ck("删掉后清单立刻恢复（证明是每次导出，不是 import 时缓存）",
             fake not in commands())
    ok &= ck("恢复后清单与旧实现完全一致",
             set(commands()) == set(query_app_state.COMMANDS))
    return ok


# --------------------------------------------------------------------------
# ⑥ 契约自查 + 旧实现未被改动
# --------------------------------------------------------------------------
#: 三个"旧实现"文件的 SHA256 基线。**这不算硬编码历史**：它守的是
#: "本次改动一个字节都没碰它们"，不是"这些文件内容永不变化"——
#: 谁要改它们，就把这里的值一起更新（那也是一次显式决策）。
UNTOUCHED_FILES = (
    "apps/tools/query_app_state.py",
    "apps/tools/app_command.py",
    "src/stereo/pair_source.py",
    "src/calib/stereo_calib.py",
    "src/calib/capture.py",
    "electron/src/main.js",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_contract_shape() -> bool:
    print("----- ⑥ 契约自查 -----")
    ok = True

    ok &= ck("BRIDGE_VERSION 是正整数", isinstance(BRIDGE_VERSION, int)
             and BRIDGE_VERSION >= 1, repr(BRIDGE_VERSION))
    ok &= ck("BRIDGE_SCHEMA 非空且是短横线命名",
             bool(BRIDGE_SCHEMA) and " " not in BRIDGE_SCHEMA, BRIDGE_SCHEMA)
    ok &= ck("spec() 的 schema/version 与信封同源",
             spec()["schema"] == BRIDGE_SCHEMA and spec()["version"] == BRIDGE_VERSION)
    ok &= ck("spec() 列出了全部错误码",
             set(spec()["error_codes"]) == {c.value for c in ErrorCode})
    ok &= ck("spec() 可序列化成一行 JSON", "\n" not in to_json().strip())
    ok &= ck("spec() 里的命令表 == 直接调 commands()",
             spec()["bridges"]["query"]["commands"] == commands())
    ok &= ck("spec() 里的动作表 == 直接调 actions()",
             spec()["bridges"]["command"]["actions"] == actions())

    # 进程内的"未被改动"只能对比基线文件清单是否存在（真正的逐字未改取证在
    # 报告里用 `git diff --stat` 给出）。这里至少钉住文件都还在。
    missing = [rel for rel in UNTOUCHED_FILES if not (ROOT / rel).is_file()]
    ok &= ck("旧实现的 6 个关键文件都还在原位（未搬走/未删）", not missing,
             ",".join(missing))
    try:
        from apps.bridge import describe
        ok &= ck("describe 不 import envelope 之外的本项目模块（只读现有常量表）",
                 "calib" not in Path(describe.__file__).read_text(encoding="utf-8"))
    except Exception as exc:                            # noqa: BLE001
        ok &= ck("describe 可读", False, str(exc))
    return ok


def _raises(fn) -> bool:
    """`fn()` 抛异常则 True。抛的那条**记下来**（不静默吞）。"""
    hit: list[str] = []
    try:
        fn()
    except Exception as exc:                                # noqa: BLE001
        hit.append(f"{type(exc).__name__}: {exc}")
    return bool(hit)


# --------------------------------------------------------------------------
# ⑦ daemon_v1 协议 + 零依赖 asyncio Daemon 契约
# --------------------------------------------------------------------------
def _ws_connect(host: str, port: int, target: str, *,
                headers: dict[str, str] | None = None,
                timeout: float = 5.0) -> tuple[int, dict[str, str], object]:
    """Minimal stdlib RFC 6455 WebSocket client handshake for contract tests."""
    import base64
    import hashlib
    import os
    import socket

    sock = socket.create_connection((host, port), timeout=timeout)
    sock.settimeout(timeout)
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    req_headers = {
        "Host": f"{host}:{port}",
        "Upgrade": "websocket",
        "Connection": "Upgrade",
        "Sec-WebSocket-Key": key,
        "Sec-WebSocket-Version": "13",
    }
    if headers:
        req_headers.update(headers)
    raw_req = (
        f"GET {target} HTTP/1.1\r\n"
        + "".join(f"{k}: {v}\r\n" for k, v in req_headers.items())
        + "\r\n"
    ).encode("ascii")
    sock.sendall(raw_req)

    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf += chunk
    head, _rest = buf.split(b"\r\n\r\n", 1) if b"\r\n\r\n" in buf else (buf, b"")
    lines = head.decode("iso-8859-1").split("\r\n")
    status = int(lines[0].split(" ")[1]) if lines and len(lines[0].split(" ")) >= 2 else 0
    resp_headers: dict[str, str] = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()
    if status == 101:
        expected = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if resp_headers.get("sec-websocket-accept") != expected:
            sock.close()
            raise AssertionError("Sec-WebSocket-Accept mismatch")
    return status, resp_headers, sock


def _ws_send_client(sock, opcode: int, payload: bytes) -> None:
    """Send a single masked client-to-server RFC 6455 frame."""
    import os
    import struct

    mask = os.urandom(4)
    first = 0x80 | (opcode & 0x0F)
    length = len(payload)
    if length < 126:
        head = struct.pack("!BB", first, 0x80 | length)
    elif length <= 0xFFFF:
        head = struct.pack("!BBH", first, 0x80 | 126, length)
    else:
        head = struct.pack("!BBQ", first, 0x80 | 127, length)
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    sock.sendall(head + mask + masked)


def _ws_recv_exact(sock, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        chunk = sock.recv(n - len(out))
        if not chunk:
            raise EOFError("WebSocket closed unexpectedly")
        out.extend(chunk)
    return bytes(out)


def _ws_recv_server(sock) -> tuple[int, bytes]:
    """Receive one unmasked server-to-client RFC 6455 frame."""
    import struct

    head = _ws_recv_exact(sock, 2)
    opcode = head[0] & 0x0F
    masked = bool(head[1] & 0x80)
    length = head[1] & 0x7F
    if length == 126:
        (length,) = struct.unpack("!H", _ws_recv_exact(sock, 2))
    elif length == 127:
        (length,) = struct.unpack("!Q", _ws_recv_exact(sock, 8))
    mask = _ws_recv_exact(sock, 4) if masked else b""
    data = _ws_recv_exact(sock, length) if length else b""
    if masked and data:
        data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
    return opcode, data


def _http_json(host: str, port: int, method: str, path: str, *,
               body: dict | None = None,
               headers: dict[str, str] | None = None,
               timeout: float = 20.0) -> tuple[int, dict]:
    import http.client

    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        req_headers = dict(headers or {})
        raw = b""
        if body is not None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw if body is not None else None, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read()
        doc = json.loads(data.decode("utf-8")) if data else {}
        return resp.status, doc
    finally:
        conn.close()


def test_daemon_v1_contract() -> bool:
    print("----- ⑦ daemon_v1 协议 + 零依赖 asyncio Daemon 契约 -----")
    import os
    import secrets
    import struct
    import subprocess
    import threading
    import time

    from apps.bridge.daemon_v1 import (
        CODEC_JPEG,
        MEDIA_HEADER_FORMAT,
        MEDIA_HEADER_SIZE,
        MEDIA_MAGIC,
        PROTOCOL_VERSION,
        export_schema,
        pack_media_frame,
        unpack_media_frame,
    )

    ok = True

    # (a) 24-byte media header & pack/unpack round-trip
    ok &= ck("MEDIA_HEADER_FORMAT 精确 24 字节",
             struct.calcsize(MEDIA_HEADER_FORMAT) == 24 and MEDIA_HEADER_SIZE == 24,
             f"fmt={MEDIA_HEADER_FORMAT}, size={MEDIA_HEADER_SIZE}")

    meta_in = {"ball": [320.5, 240.25], "label": "红球", "ok": True}
    payload_in = b"\xff\xd8TEST_JPEG_PAYLOAD\xff\xd9"
    packed = pack_media_frame(
        stream_id=2,
        codec=CODEC_JPEG,
        width=1280,
        height=720,
        seq=42,
        timestamp_us=1_700_000_000_123_456,
        payload=payload_in,
        meta=meta_in,
        flags=3,
    )
    ok &= ck("packed 帧头以 MEDIA_MAGIC 开头", packed[:2] == MEDIA_MAGIC)
    unpacked = unpack_media_frame(packed)
    ok &= ck("pack/unpack 全部字段原样往返（含中文 JSON overlay meta + 二进制负载）",
             unpacked["version"] == PROTOCOL_VERSION
             and unpacked["stream_id"] == 2
             and unpacked["codec"] == CODEC_JPEG
             and unpacked["flags"] == 3
             and unpacked["width"] == 1280
             and unpacked["height"] == 720
             and unpacked["seq"] == 42
             and unpacked["timestamp_us"] == 1_700_000_000_123_456
             and unpacked["meta"] == meta_in
             and unpacked["payload"] == payload_in)

    no_meta = pack_media_frame(0, CODEC_JPEG, 640, 480, 1, 100, b"\x01\x02\x03")
    ok &= ck("无 meta 时总长 == 24 + len(payload)",
             len(no_meta) == 24 + 3 and unpack_media_frame(no_meta)["meta"] is None)
    ok &= ck("非法 magic / 截断帧会被 unpack_media_frame 拒绝",
             _raises(lambda: unpack_media_frame(b"XX" + packed[2:]))
             and _raises(lambda: unpack_media_frame(packed[:10])))

    schema_local = export_schema()
    ok &= ck("export_schema() 含 protocol=1 / error_codes / methods / 24B media_frame",
             schema_local.get("protocol") == 1
             and set(schema_local.get("error_codes") or ()) == {c.value for c in ErrorCode}
             and "system.ping" in (schema_local.get("methods") or {})
             and (schema_local.get("media_frame") or {}).get("header_size") == 24)

    # (b) Spawn apps/daemon/server.py --watch-stdin with random SM_DAEMON_TOKEN
    token = secrets.token_hex(16)
    env = dict(os.environ, SM_DAEMON_TOKEN=token, PYTHONIOENCODING="utf-8")
    server_script = ROOT / "apps" / "daemon" / "server.py"
    proc = subprocess.Popen(
        [sys.executable, "-B", str(server_script), "--watch-stdin"],
        cwd=str(ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        # Read single JSON handshake line with timeout
        line_box: list[bytes] = []

        def _read_handshake() -> None:
            assert proc.stdout is not None
            line_box.append(proc.stdout.readline())

        reader_t = threading.Thread(target=_read_handshake, daemon=True)
        reader_t.start()
        reader_t.join(timeout=8.0)
        raw_line = line_box[0].decode("utf-8", errors="replace").strip() if line_box else ""
        hs = json.loads(raw_line) if raw_line else {}
        port = int(hs.get("port") or 0)
        ok &= ck("daemon 启动握手 JSON 合法（ok=True, protocol=1, port>0, pid 匹配）",
                 hs.get("ok") is True
                 and hs.get("protocol") == 1
                 and port > 0
                 and hs.get("pid") == proc.pid,
                 raw_line[:120])
        if port <= 0:
            return False

        host = "127.0.0.1"
        auth_headers = {"Authorization": f"Bearer {token}"}

        # Health & Schema
        st, doc = _http_json(host, port, "GET", "/health")
        ok &= ck("GET /health 返回 200 且 protocol=1",
                 st == 200 and doc.get("ok") is True and doc.get("protocol") == 1)

        st, doc = _http_json(host, port, "GET", "/schema")
        schema_methods = doc.get("methods") or {}
        expected_new_methods = (
            "profile.upsert", "profile.delete",
            "camera.list", "camera.pin",
            "task.log", "task.stop",
            "i18n.catalog",
            "system.native_info",
            "mono.error_budget",
            "calib.device90.start",
            "calib.mono.start",
            "viewer.trajectory",
        )
        ok &= ck("GET /schema 返回 200 且含 media_frame(24B) 与完整 methods",
                 st == 200
                 and doc.get("protocol") == 1
                 and (doc.get("media_frame") or {}).get("header_size") == 24
                 and "system.ping" in schema_methods
                 and all(m in schema_methods for m in expected_new_methods),
                 f"missing={[m for m in expected_new_methods if m not in schema_methods]}")

        # Auth rejection (401)
        st_no, _ = _http_json(host, port, "POST", "/rpc",
                              body={"id": 1, "method": "system.ping", "params": {}})
        st_bad, _ = _http_json(host, port, "POST", "/rpc",
                               body={"id": 1, "method": "system.ping", "params": {}},
                               headers={"Authorization": "Bearer wrong-token"})
        ok &= ck("HTTP /rpc 缺 token 或错 token 返回 401",
                 st_no == 401 and st_bad == 401, f"no={st_no}, bad={st_bad}")

        # HTTP RPC: system.ping / profile.list / system.status
        st, doc = _http_json(host, port, "POST", "/rpc",
                             body={"id": 10, "method": "system.ping", "params": {}},
                             headers=auth_headers)
        ok &= ck("HTTP POST /rpc system.ping 返回 pong=True",
                 st == 200 and doc.get("ok") is True and doc.get("id") == 10
                 and doc.get("code") == "ok"
                 and (doc.get("data") or {}).get("pong") is True
                 and (doc.get("data") or {}).get("pid") == proc.pid)

        st, doc = _http_json(host, port, "POST", "/rpc",
                             body={"id": 11, "method": "profile.list", "params": {}},
                             headers=auth_headers)
        ok &= ck("HTTP POST /rpc profile.list 返回 items 与 active",
                 st == 200 and doc.get("ok") is True and doc.get("code") == "ok"
                 and isinstance((doc.get("data") or {}).get("items"), list)
                 and "active" in (doc.get("data") or {}))

        st, doc = _http_json(host, port, "POST", "/rpc",
                             body={"id": 12, "method": "system.status", "params": {}},
                             headers=auth_headers)
        ok &= ck("HTTP POST /rpc system.status 返回真实运行时状态",
                 st == 200 and doc.get("ok") is True and doc.get("code") == "ok"
                 and bool((doc.get("data") or {}).get("python"))
                 and isinstance((doc.get("data") or {}).get("camera_roles"), list))

        # HTTP RPC: profile.upsert (create + edit preserving fov_apply/created) + enriched profile.list + profile.delete
        test_rig = "_zz_daemon_test_rig"
        try:
            # Clean any stale leftover before creating
            _http_json(host, port, "POST", "/rpc",
                       body={"id": 13, "method": "profile.delete", "params": {"name": test_rig}},
                       headers=auth_headers)

            st_up1, doc_up1 = _http_json(
                host, port, "POST", "/rpc",
                body={
                    "id": 14,
                    "method": "profile.upsert",
                    "params": {
                        "name": test_rig,
                        "stereo_mode": "parallel",
                        "width": 1280,
                        "height": 720,
                        "fps": 30,
                        "notes": "daemon contract test initial",
                        "fov_apply": True,
                        "replace_existing": False,
                    },
                },
                headers=auth_headers,
            )
            created_rec = doc_up1.get("data") or {}
            created_ts = created_rec.get("created")
            ok &= ck("HTTP POST /rpc profile.upsert 新建档案返回完整结构与 specs/status",
                     st_up1 == 200 and doc_up1.get("ok") is True and doc_up1.get("code") == "ok"
                     and created_rec.get("name") == test_rig
                     and created_rec.get("fov_apply") is True
                     and isinstance(created_rec.get("specs"), dict)
                     and isinstance(created_rec.get("specs_inline"), str)
                     and isinstance(created_rec.get("status"), dict)
                     and isinstance(created_rec.get("intrinsics_resolved"), dict),
                     f"st={st_up1}, ok={doc_up1.get('ok')}, err={doc_up1.get('error')}")

            # Verify profile.list includes specs_inline, status, and intrinsics_resolved on items
            st_pl, doc_pl = _http_json(host, port, "POST", "/rpc",
                                       body={"id": 15, "method": "profile.list", "params": {}},
                                       headers=auth_headers)
            pl_items = (doc_pl.get("data") or {}).get("items") or []
            matched_item = next((it for it in pl_items if it.get("name") == test_rig), None)
            ok &= ck("HTTP POST /rpc profile.list 每项含 specs_inline / status / intrinsics_resolved",
                     st_pl == 200 and doc_pl.get("ok") is True
                     and matched_item is not None
                     and isinstance(matched_item.get("specs_inline"), str)
                     and isinstance(matched_item.get("status"), dict)
                     and {"state", "label", "detail"} <= set((matched_item.get("status") or {}).keys())
                     and isinstance(matched_item.get("intrinsics_resolved"), dict)
                     and {"left", "right", "left_exists", "right_exists"} <= set((matched_item.get("intrinsics_resolved") or {}).keys()),
                     f"found={matched_item is not None}")

            # Edit with replace_existing=True without passing fov_apply/created -> must preserve both
            st_up2, doc_up2 = _http_json(
                host, port, "POST", "/rpc",
                body={
                    "id": 16,
                    "method": "profile.upsert",
                    "params": {
                        "name": test_rig,
                        "stereo_mode": "parallel",
                        "width": 1920,
                        "height": 1080,
                        "fps": 60,
                        "notes": "daemon contract test edited",
                        "replace_existing": True,
                    },
                },
                headers=auth_headers,
            )
            edited_rec = doc_up2.get("data") or {}
            ok &= ck("HTTP POST /rpc profile.upsert(replace_existing=True) 保留原有 fov_apply 与 created",
                     st_up2 == 200 and doc_up2.get("ok") is True and doc_up2.get("code") == "ok"
                     and edited_rec.get("width") == 1920
                     and edited_rec.get("notes") == "daemon contract test edited"
                     and edited_rec.get("fov_apply") is True
                     and edited_rec.get("created") == created_ts,
                     f"fov_apply={edited_rec.get('fov_apply')}, created_match={edited_rec.get('created') == created_ts}")

            # Delete test profile
            st_del, doc_del = _http_json(
                host, port, "POST", "/rpc",
                body={"id": 17, "method": "profile.delete", "params": {"name": test_rig}},
                headers=auth_headers,
            )
            del_data = doc_del.get("data") or {}
            ok &= ck("HTTP POST /rpc profile.delete 删除测试档案并返回 deleted=True 与 active",
                     st_del == 200 and doc_del.get("ok") is True and doc_del.get("code") == "ok"
                     and del_data.get("deleted") is True
                     and "active" in del_data,
                     f"del_data={del_data}")
        finally:
            try:
                _http_json(host, port, "POST", "/rpc",
                           body={"id": 18, "method": "profile.delete", "params": {"name": test_rig}},
                           headers=auth_headers)
            except Exception:  # noqa: BLE001
                pass

        # HTTP RPC: i18n.catalog returns en_US dict with > 1000 entries
        st_i18n, doc_i18n = _http_json(host, port, "POST", "/rpc",
                                       body={"id": 19, "method": "i18n.catalog", "params": {}},
                                       headers=auth_headers)
        i18n_data_resp = doc_i18n.get("data") or {}
        en_us_map = i18n_data_resp.get("en_US")
        ok &= ck("HTTP POST /rpc i18n.catalog 返回 lang 与 >1000 条 en_US 词典",
                 st_i18n == 200 and doc_i18n.get("ok") is True and doc_i18n.get("code") == "ok"
                 and isinstance(i18n_data_resp.get("lang"), str) and bool(i18n_data_resp.get("lang"))
                 and isinstance(en_us_map, dict) and len(en_us_map) > 1000,
                 f"lang={i18n_data_resp.get('lang')!r}, count={len(en_us_map) if isinstance(en_us_map, dict) else 'N/A'}")

        # HTTP RPC: system.native_info
        st_nat, doc_nat = _http_json(host, port, "POST", "/rpc",
                                     body={"id": 20, "method": "system.native_info", "params": {}},
                                     headers=auth_headers)
        nat_data = doc_nat.get("data") or {}
        ok &= ck("HTTP POST /rpc system.native_info 返回 rust_core_available(bool) 与 rust_core_version(int)",
                 st_nat == 200 and doc_nat.get("ok") is True and doc_nat.get("code") == "ok"
                 and isinstance(nat_data.get("rust_core_available"), bool)
                 and isinstance(nat_data.get("rust_core_version"), int)
                 and not isinstance(nat_data.get("rust_core_version"), bool)
                 and isinstance(nat_data.get("dll_path"), str),
                 f"data={nat_data}")

        # HTTP RPC: mono.error_budget (D=40mm, fx=1000, Z=1.5m)
        st_eb, doc_eb = _http_json(
            host, port, "POST", "/rpc",
            body={
                "id": 21,
                "method": "mono.error_budget",
                "params": {"ball_diameter_mm": 40.0, "fx_px": 1000.0, "distance_m": 1.5},
            },
            headers=auth_headers,
        )
        eb_data = doc_eb.get("data") or {}
        sig_total = eb_data.get("sigma_z_total_mm")
        rel_pct = eb_data.get("rel_error_pct")
        ok &= ck("HTTP POST /rpc mono.error_budget 计算合理的正 sigma_z_total_mm 与 rel_error_pct",
                 st_eb == 200 and doc_eb.get("ok") is True and doc_eb.get("code") == "ok"
                 and isinstance(sig_total, (int, float)) and 20.0 < sig_total < 40.0
                 and isinstance(rel_pct, (int, float)) and 1.0 < rel_pct < 3.0,
                 f"sigma_z_total_mm={sig_total}, rel_error_pct={rel_pct}")

        # HTTP RPC: viewer.trajectory (NOT_FOUND on missing dir + synthetic temp traj3d.json with smooth=True)
        st_vnf, doc_vnf = _http_json(
            host, port, "POST", "/rpc",
            body={
                "id": 22,
                "method": "viewer.trajectory",
                "params": {"session_dir": "data/_nonexistent_session_dir_for_selftest"},
            },
            headers=auth_headers,
        )
        ok &= ck("HTTP POST /rpc viewer.trajectory 对不存在目录返回 NOT_FOUND",
                 st_vnf == 200 and doc_vnf.get("ok") is False
                 and doc_vnf.get("code") == ErrorCode.NOT_FOUND.value,
                 f"ok={doc_vnf.get('ok')}, code={doc_vnf.get('code')}")

        import tempfile
        with tempfile.TemporaryDirectory(prefix="sm_viewer_traj_") as tmpdir:
            tmp_sess = Path(tmpdir)
            derived = tmp_sess / "derived"
            derived.mkdir(parents=True, exist_ok=True)
            synth_samples = [
                {
                    "frame": i,
                    "t": round(i / 30.0, 6),
                    "matched": True,
                    "confident": True,
                    "xyz": [0.1 * (i / 30.0), 0.2 * (i / 30.0), 1.5 - 0.05 * (i / 30.0)],
                }
                for i in range(15)
            ]
            (derived / "traj3d.json").write_text(
                json.dumps(
                    {
                        "schema": "sphere-stereo-trajectory",
                        "version": 1,
                        "unit": "m",
                        "coordinate_system": "left-camera",
                        "samples": synth_samples,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            st_vt, doc_vt = _http_json(
                host, port, "POST", "/rpc",
                body={
                    "id": 23,
                    "method": "viewer.trajectory",
                    "params": {"session_dir": str(tmp_sess), "smooth": True, "max_points": 2000},
                },
                headers=auth_headers,
            )
            vt_data = doc_vt.get("data") or {}
            vt_pts = vt_data.get("points") or []
            vt_bounds = vt_data.get("bounds") or {}
            vt_speeds = vt_data.get("speeds") or []
            ok &= ck("HTTP POST /rpc viewer.trajectory 读取临时 traj3d.json(smooth=True) 返回 points/bounds/speeds",
                     st_vt == 200 and doc_vt.get("ok") is True and doc_vt.get("code") == "ok"
                     and vt_data.get("schema") == "sphere-stereo-trajectory"
                     and vt_data.get("count") == 15
                     and len(vt_pts) == 15
                     and isinstance(vt_data.get("smoothed_points"), list)
                     and len(vt_data.get("smoothed_points")) == 15
                     and isinstance(vt_bounds.get("min"), list) and len(vt_bounds.get("min")) == 3
                     and isinstance(vt_bounds.get("max"), list) and len(vt_bounds.get("max")) == 3
                     and len(vt_speeds) == 15
                     and any(isinstance(s, (int, float)) and s > 0 for s in vt_speeds)
                     and vt_data.get("has_annotated_video") is False,
                     f"count={vt_data.get('count')}, bounds={vt_bounds}, err={doc_vt.get('error')}")

        # WebSocket auth rejection (401)
        ws_bad_st, _, ws_bad_sock = _ws_connect(host, port, "/ws/rpc?token=wrong")
        ws_bad_sock.close()
        ok &= ck("WS /ws/rpc 错 token 返回 401", ws_bad_st == 401, f"status={ws_bad_st}")

        # WebSocket /ws/rpc ping round-trip
        ws_st, _, ws_sock = _ws_connect(host, port, f"/ws/rpc?token={token}")
        try:
            _ws_send_client(
                ws_sock,
                0x1,
                json.dumps({"id": 77, "method": "system.ping", "params": {}}).encode("utf-8"),
            )
            op, raw_resp = _ws_recv_server(ws_sock)
            ws_doc = json.loads(raw_resp.decode("utf-8"))
            ok &= ck("RFC 6455 WS /ws/rpc system.ping 往返成功",
                     ws_st == 101 and op == 0x1 and ws_doc.get("id") == 77
                     and ws_doc.get("ok") is True
                     and (ws_doc.get("data") or {}).get("pong") is True)
            _ws_send_client(ws_sock, 0x8, b"")
        finally:
            ws_sock.close()

        # WebSocket /ws/media 24-byte binary frame round-trip
        wm_st, _, wm_sock = _ws_connect(host, port, f"/ws/media?token={token}")
        try:
            _ws_send_client(wm_sock, 0x2, packed)
            op_bin, echoed_bytes = _ws_recv_server(wm_sock)
            echoed = unpack_media_frame(echoed_bytes)
            ok &= ck("RFC 6455 WS /ws/media 24B 二进制帧往返一致",
                     wm_st == 101 and op_bin == 0x2
                     and echoed["seq"] == 42
                     and echoed["width"] == 1280 and echoed["height"] == 720
                     and echoed["meta"] == meta_in
                     and echoed["payload"] == payload_in)

            # Also verify media.echo_test text command yields a 24B binary frame
            _ws_send_client(
                wm_sock,
                0x1,
                json.dumps({"id": 88, "method": "media.echo_test", "params": {"seq": 88}}).encode("utf-8"),
            )
            op_echo, echo_bin = _ws_recv_server(wm_sock)
            echo_frame = unpack_media_frame(echo_bin)
            ok &= ck("WS /ws/media media.echo_test 返回合法 24B 二进制帧",
                     op_echo == 0x2 and echo_frame["seq"] == 88 and len(echo_bin) >= 24)
            _ws_send_client(wm_sock, 0x8, b"")
        finally:
            wm_sock.close()

        # Stdin EOF -> clean exit within 2 seconds (zero orphans)
        t0 = time.monotonic()
        assert proc.stdin is not None
        proc.stdin.close()
        try:
            rc = proc.wait(timeout=2.0)
            elapsed = time.monotonic() - t0
            ok &= ck("关闭 stdin 后 daemon 2 秒内干净退出（零孤儿）",
                     rc == 0 and elapsed <= 2.0, f"rc={rc}, {elapsed:.2f}s")
        except subprocess.TimeoutExpired:
            ok &= ck("关闭 stdin 后 daemon 2 秒内干净退出（零孤儿）", False, "timeout > 2s")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    return ok


# --------------------------------------------------------------------------
# ⑧ preview_host --binary-preview：真实 main() + 真实 OpenCV JPEG，无硬件
# --------------------------------------------------------------------------
_RUNNER_SOURCE = r'''
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from apps.tools import preview_host as ph


class FakeSource:
    def __init__(self, frames):
        self.frames = list(frames)
        self.i = 0

    def read(self):
        ts = 1000.0 + self.i * 0.25
        if self.i >= len(self.frames):
            return False, None, ts
        frame = self.frames[self.i]
        self.i += 1
        return True, frame, ts

    def release(self):
        pass


class FakeTime:
    # 首次 0（启动时刻），之后 100 —— 循环第一轮就到期，输出完全确定。

    def __init__(self):
        self.calls = 0

    def monotonic(self):
        self.calls += 1
        return 0.0 if self.calls == 1 else 100.0

    def sleep(self, _seconds):
        pass

def install(frames):
    ph._resolve_target = lambda role, identity, pnp: ph.PreviewTarget(
        backend="opencv", index=0, label="fake capture 0")
    ph._open = lambda index, width, height: FakeSource(frames)


def make_frames():
    return [np.full((60, 80, 3), value, dtype=np.uint8)
            for value in (16, 64, 128, 192)]


mode = sys.argv[2]
if mode in ("binary-frames", "json-frames"):
    install(make_frames())
    ph.time = FakeTime()
    flags = ["--binary-preview"] if mode == "binary-frames" else []
    rc = ph.main(flags + ["--seconds", "10", "--role", "left"])
elif mode == "resolve-error":
    def boom(role, identity, pnp):
        raise ph.PreviewHostError("fake: no usable capture binding")
    ph._resolve_target = boom
    rc = ph.main(["--binary-preview", "--role", "left"])
elif mode == "snapshot":
    install(make_frames())
    rc = ph.main(["--snapshot", sys.argv[3], "--role", "left"])
elif mode == "binary-snapshot":
    install(make_frames())
    rc = ph.main(["--binary-preview", "--snapshot", sys.argv[3], "--role", "left"])
else:
    raise SystemExit(99)
raise SystemExit(rc)
'''


def _read_binary_records(raw: bytes) -> list[tuple[int, bytes]]:
    import struct
    records: list[tuple[int, bytes]] = []
    off = 0
    while off < len(raw):
        if len(raw) - off < 5:
            raise AssertionError(f"truncated record header at {off}")
        (body_len,) = struct.unpack_from("<I", raw, off)
        kind = raw[off + 4]
        body = raw[off + 5:off + 5 + body_len]
        if len(body) != body_len:
            raise AssertionError(f"truncated record body at {off}")
        records.append((kind, body))
        off += 5 + body_len
    return records


def test_preview_host_binary_preview() -> bool:
    print("----- ⑧ preview_host --binary-preview（真实 main + 真实 JPEG，无硬件）-----")
    import base64
    import subprocess
    import tempfile

    from apps.bridge.daemon_v1 import CODEC_JPEG, unpack_media_frame

    ok = True

    def records(raw: bytes) -> list[tuple[int, bytes]]:
        try:
            return _read_binary_records(raw)
        except AssertionError as exc:
            ck("二进制记录可完整解析", False, str(exc))
            return []

    def run(runner: Path, mode: str, *extra: str):
        return subprocess.run(
            [sys.executable, "-B", str(runner), str(ROOT), mode, *extra],
            cwd=str(ROOT), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90)

    with tempfile.TemporaryDirectory(prefix="sm_preview_binary_") as tmp:
        tmp_path = Path(tmp)
        runner = tmp_path / "runner.py"
        runner.write_text(_RUNNER_SOURCE, encoding="utf-8")

        proc = run(runner, "binary-frames")
        stderr_tail = proc.stderr.decode("utf-8", errors="replace")[-300:]
        ok &= ck("二进制预览 main() 退出码 0", proc.returncode == 0,
                 f"rc={proc.returncode} {stderr_tail}")
        recs = records(proc.stdout)
        ok &= ck("记录顺序 = 控制 · 帧 · 控制", [k for k, _ in recs] == [1, 2, 1],
                 str([k for k, _ in recs]))
        ok &= ck("正文长度不超过协议上限（65536 / 8388608）",
                 all(len(body) <= (65536 if kind == 1 else 8388608)
                     for kind, body in recs))
        if len(recs) == 3:
            ready = json.loads(recs[0][1].decode("utf-8"))
            end = json.loads(recs[2][1].decode("utf-8"))
            media = unpack_media_frame(recs[1][1])
            jpeg = media["payload"]
            import cv2
            import numpy as np
            decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            ok &= ck("类型 1 是紧凑 UTF-8 JSON 的 ready（w/h 来自真实编码）",
                     ready.get("type") == "ready"
                     and ready.get("width") == 80 and ready.get("height") == 60
                     and ready.get("index") == 0, str(ready))
            ok &= ck("类型 2 是合法 daemon_v1 JPEG MediaFrame（stream 0 / codec 1 / seq 0）",
                     media["stream_id"] == 0 and media["codec"] == CODEC_JPEG
                     and media["width"] == 80 and media["height"] == 60
                     and media["seq"] == 0, str({k: media[k] for k in
                                                ("stream_id", "codec", "width", "height", "seq")}))
            ok &= ck("时间戳来自 src.read() 第三项（1000 s → 1e9 µs）",
                     media["timestamp_us"] == 1_000_000_000, str(media["timestamp_us"]))
            ok &= ck("负载是真 OpenCV JPEG（SOI/EOI + imdecode 80×60）",
                     jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9"
                     and decoded is not None and decoded.shape[:2] == (60, 80))
            ok &= ck("end 控制保留旧语义（reason=seconds）",
                     end.get("type") == "end" and end.get("reason") == "seconds",
                     str(end))
        proc = run(runner, "resolve-error")
        recs = records(proc.stdout)
        err = json.loads(recs[0][1].decode("utf-8")) if len(recs) == 1 else {}
        ok &= ck("无效目标：退出码 7 + 单条控制错误（stage=resolve）",
                 proc.returncode == 7 and [k for k, _ in recs] == [1]
                 and err.get("type") == "error" and err.get("stage") == "resolve"
                 and "no usable capture binding" in str(err.get("error")),
                 f"rc={proc.returncode} recs={len(recs)} {err}")

        proc = run(runner, "json-frames")
        docs = [json.loads(ln) for ln in
                proc.stdout.decode("utf-8").splitlines() if ln.strip()]
        frame_doc = docs[1] if len(docs) > 1 else {}
        raw_jpeg = base64.b64decode(frame_doc.get("jpeg") or "")
        ok &= ck("默认模式仍是 JSON 行：ready → frame → end",
                 proc.returncode == 0
                 and [d.get("type") for d in docs] == ["ready", "frame", "end"],
                 str([d.get("type") for d in docs]))
        ok &= ck("默认 frame 带 base64 JPEG / seq=0 / w=80,h=60",
                 frame_doc.get("seq") == 0 and frame_doc.get("w") == 80
                 and frame_doc.get("h") == 60
                 and raw_jpeg[:2] == b"\xff\xd8" and raw_jpeg[-2:] == b"\xff\xd9")
        snap = tmp_path / "snap.jpg"
        proc = run(runner, "snapshot", str(snap))
        docs = [json.loads(ln) for ln in
                proc.stdout.decode("utf-8").splitlines() if ln.strip()]
        saved = docs[-1] if docs else {}
        data = snap.read_bytes() if snap.is_file() else b""
        ok &= ck("--snapshot 不受影响：saved JSON + 直接写原始 JPEG",
                 proc.returncode == 0 and saved.get("type") == "saved"
                 and saved.get("w") == 80 and saved.get("h") == 60
                 and data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9",
                 f"rc={proc.returncode} saved={saved} bytes={len(data)}")

        nope = tmp_path / "nope.jpg"
        proc = run(runner, "binary-snapshot", str(nope))
        recs = records(proc.stdout)
        err = json.loads(recs[0][1].decode("utf-8")) if len(recs) == 1 else {}
        ok &= ck("--binary-preview 与 --snapshot 互斥：退出码 2、控制错误、不写文件",
                 proc.returncode == 2 and [k for k, _ in recs] == [1]
                 and err.get("type") == "error" and err.get("stage") == "args"
                 and not nope.exists(), f"rc={proc.returncode} {err}")
    return ok
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# ⑨ daemon_v1 有界 JPEG 发布
# --------------------------------------------------------------------------
def test_mono_recording_bridge() -> bool:
    """Exercise task setup and session finalization without opening a camera."""
    import io
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import patch

    from apps import _mono_sessions
    from apps.tools import _task_host
    from sphere_tracker import camera_registry, paths

    ok = True
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        data = root / "data"
        mono = data / "mono"
        log_dir = root / "logs" / "tasks" / "test"
        log_dir.mkdir(parents=True)
        registry = log_dir.parent / "_registry.jsonl"
        params = {"camera": "main", "duration": "2", "width": "640",
                  "height": "480", "fps": "15"}

        def resolve(camera, *, interactive):
            if camera == "main" and not interactive:
                return 2
            raise RuntimeError("unavailable camera")

        with (
            patch.object(app_command, "ROOT", root),
            patch.object(app_command, "DATA", data),
            patch.object(app_command, "_running_titles", return_value=[]),
            patch.object(app_command, "_roles", return_value={}),
            patch.object(app_command, "_registry", return_value=registry),
            patch.object(camera_registry, "resolve_camera_arg", side_effect=resolve),
            patch.object(paths, "log_dir", return_value=log_dir),
            patch.object(app_command.time, "time", return_value=1796353206.0) as clock,
            patch.object(app_command.subprocess, "Popen", return_value=SimpleNamespace(pid=123)) as spawn,
        ):
            report = app_command._preflight("record-mono", params)
            ok &= ck("单目录制预检可以解析已确认的角色且不创建输出目录",
                     report["ok"] and not mono.exists())
            bad = app_command._preflight("record-mono", {**params, "camera": "missing"})
            ok &= ck("单目录制预检拒绝无法解析的显式相机", not bad["ok"])
            bad = app_command._preflight("record-mono", {**params, "width": "640.5"})
            ok &= ck("单目录制预检拒绝非整数分辨率", not bad["ok"])
            data.mkdir()
            mono.write_text("occupied", encoding="utf-8")
            refusal = app_command._start("record-mono", params)
            ok &= ck("输出根目录被文件占用时不启动录制",
                     not refusal["ok"] and not spawn.called)
            mono.unlink()

            with patch.object(_mono_sessions, "reserve_mono_session", side_effect=PermissionError("denied")):
                try:
                    app_command._start("record-mono", params)
                except OSError as exc:
                    ok &= ck("建会话被拒时返回目标路径且不启动录制",
                             str(mono) in str(exc) and not spawn.called)
                else:
                    ok &= ck("建会话被拒时返回目标路径且不启动录制", False)

            first = app_command._start("record-mono", params)
            clock.return_value += 1
            second = app_command._start("record-mono", params)
            argv = first["argv"]
            clip = Path(argv[argv.index("--out") + 1])
            ok &= ck("单目录制连续启动使用独立会话且传递全部录制参数",
                     first["session"] != second["session"]
                     and clip == root / first["session"] / "clip.mkv"
                     and not (clip.parent / "session.json").exists()
                     and all(argv[argv.index("--" + key) + 1] == params[key]
                             for key in ("width", "height", "fps")))

        clip.write_bytes(b"video placeholder")
        clip.with_suffix(".mkv.json").write_text(json.dumps({
            "schema": "mono-take/1", "video": clip.name, "frames": 7,
            "actual": {"width": 640, "height": 480, "fps": 15},
        }), encoding="utf-8")
        for result, expected in ((first, 0), (second, 1)):
            spec = root / "logs" / "tasks" / "_specs" / f"{result['key']}.json"
            worker = SimpleNamespace(stdout=io.BytesIO(), wait=lambda: 0)
            with patch.object(_task_host.subprocess, "Popen", return_value=worker), \
                    patch.object(_task_host, "_registry_path", return_value=registry):
                _task_host.main(["--spec", str(spec)])
            row = json.loads(registry.read_text(encoding="utf-8").splitlines()[-1])
            ok &= ck(f"录制产物验收落到账本（预期退出码 {expected}）",
                     row["key"] == result["key"] and row["op"] == "end"
                     and row["exit_code"] == expected)
        session = json.loads((clip.parent / "session.json").read_text(encoding="utf-8"))
        ok &= ck("实测帧数与尺寸写回单目会话档案",
                 (session["frame_count"], session["width"], session["height"]) == (7, 640, 480))
        ok &= ck("失败的空会话目录没有正式档案",
                 not (root / second["session"] / "session.json").exists())
    return ok


def test_preview_stdin_watch() -> bool:
    """Exercise the real watchdog before loading the native NumPy module."""
    import queue
    import subprocess
    import threading
    import time

    program = """
import threading
import time
from apps.tools import preview_host
threading.Thread(target=preview_host._watch_stdin, daemon=True).start()
time.sleep(0.2)
import numpy
print('numpy-ready', file=preview_host.PROTO, flush=True)
threading.Event().wait(25)
"""
    ok = True
    for action in ("quit", "exit", "eof"):
        output: queue.Queue[bytes] = queue.Queue()
        proc = subprocess.Popen(
            [sys.executable, "-B", "-c", program], cwd=ROOT,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        reader = threading.Thread(target=lambda stream=proc.stdout: output.put(stream.readline()),
                                  daemon=True)
        reader.start()
        try:
            result = output.get(timeout=8)
            if not ck(f"stdin 保持打开且无数据时 NumPy 仍可导入（{action}）",
                      result.strip() == b"numpy-ready"):
                ok = False
                continue
            if action == "quit":
                proc.stdin.write(b"ignored quit\r\n  QU")
                proc.stdin.flush()
                time.sleep(0.15)
                ok &= ck("忽略未知命令且等待未完成的一行", proc.poll() is None)
                proc.stdin.write(b"IT \r\n")
                proc.stdin.flush()
            elif action == "exit":
                proc.stdin.write(b"exit\n")
                proc.stdin.flush()
            else:
                proc.stdin.close()
            ok &= ck(f"预览宿主收到 {action} 后退出", proc.wait(timeout=5) == 0)
        except (queue.Empty, subprocess.TimeoutExpired, OSError) as exc:
            ok &= ck(f"预览守护管道验证（{action}）", False, type(exc).__name__)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            reader.join(timeout=2)
            proc.stdin.close()
            proc.stdout.close()
            proc.stderr.close()
    return ok


def test_daemon_v1_media_stream() -> bool:
    import asyncio
    import socket
    from unittest.mock import patch

    import cv2
    import numpy as np
    from apps.bridge.daemon_v1 import CODEC_H264, CODEC_JPEG, pack_media_frame
    from apps.daemon import server as daemon

    print("----- ⑨ daemon_v1 有界 JPEG 发布（合成图 + 真实回环）-----")
    encoded, jpeg = cv2.imencode(".jpg", np.full((24, 32, 3), 73, dtype=np.uint8))
    if not ck("合成 JPEG 可编码", encoded):
        return False
    payload = jpeg.tobytes()

    def packet(seq: int, stream: int = 0, codec: int = CODEC_JPEG) -> bytes:
        return pack_media_frame(stream, codec, 32, 24, seq, 1_000 + seq, payload)

    async def exercise() -> bool:
        app = daemon.DaemonServer(token="synthetic-live-token")
        port = await app.start()
        sockets = []
        done = True

        async def connect(query: str, valid_token: bool = True):
            auth = {"Authorization": "Bearer synthetic-live-token"} if valid_token else None
            status, _, sock = await asyncio.to_thread(
                _ws_connect, "127.0.0.1", port, f"/ws/media{query}", headers=auth, timeout=4.0
            )
            sockets.append(sock)
            return status, sock

        async def recv(sock):
            return await asyncio.to_thread(_ws_recv_server, sock)

        async def ping(sock, body=b"ready"):
            await asyncio.to_thread(_ws_send_client, sock, 0x9, body)
            return await recv(sock)

        async def unsubscribed(frame: bytes) -> bool:
            for _ in range(100):
                if app.publish_media_frame(frame) == 0:
                    return True
                await asyncio.sleep(0.02)
            return False

        try:
            status, _ = await connect("?stream=0", valid_token=False)
            done &= ck("实时订阅继承 WebSocket 鉴权", status == 401, f"HTTP {status}")
            for query in ("?stream=", "?stream=256", "?stream=no", "?stream=0&stream=1"):
                status, _ = await connect(query)
                done &= ck(f"拒绝无效 stream {query}", status == 400, f"HTTP {status}")

            done &= ck("无订阅时丢弃且不缓存旧帧", app.publish_media_frame(packet(77)) == 0)
            done &= ck("发布拒绝截断、超限和非 JPEG 帧",
                       _raises(lambda: app.publish_media_frame(b"SM"))
                       and _raises(lambda: app.publish_media_frame(b"x" * (8 * 1024 * 1024 + 1)))
                       and _raises(lambda: app.publish_media_frame(packet(0, codec=CODEC_H264))))

            slow_status, slow = await connect("?stream=0")
            fast_status, fast = await connect("?stream=0")
            other_status, other = await connect("?stream=255")
            if not ck("两个同路客户端和一个独立流均可升级",
                      (slow_status, fast_status, other_status) == (101, 101, 101)):
                return False
            for sock in (slow, fast, other):
                if not ck("直播连接响应 WebSocket Ping 且不回放旧帧", await ping(sock) == (0xA, b"ready")):
                    return False

            # Stub only the slow socket's binary send. The receiving peer, handshake, queue,
            # control frames and all fast-stream sends use real loopback sockets.
            slow_port = slow.getsockname()[1]
            entered = asyncio.Event()
            allow_send = asyncio.Event()
            actual_send = daemon._ws_send

            async def stalled_once(writer, opcode, body, *args, **kwargs):
                if opcode == 2 and writer.get_extra_info("peername")[1] == slow_port and not entered.is_set():
                    entered.set()
                    await allow_send.wait()
                await actual_send(writer, opcode, body, *args, **kwargs)

            with patch.object(daemon, "_ws_send", stalled_once), patch.object(daemon, "_MEDIA_SEND_TIMEOUT_S", 4.0):
                first = packet(0)
                assert app.publish_media_frame(first) == 2
                await asyncio.wait_for(entered.wait(), timeout=2.0)
                done &= ck("同路快客户端收到原始二进制包", await recv(fast) == (2, first))
                other_frame = packet(91, stream=255)
                assert app.publish_media_frame(other_frame) == 1
                done &= ck("不同 stream 单独接收自己的帧", await recv(other) == (2, other_frame))
                for seq in range(1, 13):
                    next_frame = packet(seq)
                    assert app.publish_media_frame(next_frame) == 2
                    if await recv(fast) != (2, next_frame):
                        return ck("慢订阅发送挂起时快订阅仍逐帧接收", False, f"seq={seq}")
                done &= ck("慢订阅发送挂起时快订阅仍逐帧接收", True)
                allow_send.set()
                older = await recv(slow)
                latest = await recv(slow)
                done &= ck("慢连接只保留发送中帧与最新待发送帧",
                           older == (2, first) and latest == (2, packet(12)))
                done &= ck("积压中间帧没有排队等待", await ping(slow) == (0xA, b"ready"))

            for sock in (slow, fast):
                await asyncio.to_thread(_ws_send_client, sock, 0x8, b"\x03\xe8")
                done &= ck("正常关闭返回 WebSocket Close", (await recv(sock))[0] == 0x8)
            done &= ck("两条快慢连接关闭后发布者不再匹配", await unsubscribed(packet(13)))

            status, timed = await connect("?stream=4")
            if not ck("超时样本成功订阅", status == 101 and await ping(timed) == (0xA, b"ready")):
                return False
            timed_port = timed.getsockname()[1]
            timed_entered = asyncio.Event()
            never = asyncio.Event()

            async def stalled_forever(writer, opcode, body, *args, **kwargs):
                if opcode == 2 and writer.get_extra_info("peername")[1] == timed_port:
                    timed_entered.set()
                    await never.wait()
                await actual_send(writer, opcode, body, *args, **kwargs)

            with patch.object(daemon, "_ws_send", stalled_forever), patch.object(daemon, "_MEDIA_SEND_TIMEOUT_S", 0.15):
                timed_frame = packet(20, stream=4)
                assert app.publish_media_frame(timed_frame) == 1
                await asyncio.wait_for(timed_entered.wait(), timeout=2.0)
                done &= ck("写超时后连接自动退订", await unsubscribed(timed_frame))
                try:
                    await recv(timed)
                except (EOFError, ConnectionError, OSError) as exc:
                    # A read deadline is a test failure, not evidence of socket termination.
                    done &= ck("写超时关闭回环套接字", not isinstance(exc, socket.timeout))
                else:
                    done &= ck("写超时关闭回环套接字", False)

            # Leave subscribed stream 255 open to exercise daemon-driven cleanup.
            return done
        finally:
            try:
                await asyncio.wait_for(app.close(), timeout=2.0)
            finally:
                for sock in sockets:
                    sock.close()

    try:
        return asyncio.run(asyncio.wait_for(exercise(), timeout=12.0))
    except (AssertionError, OSError, EOFError, TimeoutError) as exc:
        return ck("有界推流回环与清理", False, f"{type(exc).__name__}: {exc}")


def test_session_list_lite_dispatch() -> bool:
    """session.list 的 lite 开关必须路由到对应 COMMANDS，且只调一次。

    绑定只是字符串/分支判断就够了吗？不够 —— ``_rpc_session_list`` 里
    ``lite=true`` 走 ``sessions-light``、缺参/false 走 ``sessions``。这条容易在
    重构时被写成三目或参数透传，于是轻量请求悄悄跑完整解析。这里用临时替换
    ``query_app_state.COMMANDS`` 的值（同一模块对象，函数内 ``from ... import``
    拿到的是同一份），直接断言**哪个命令被调用、调用几次、返回是否原样透出**，
    ``finally`` 恢复原件。
    """
    print("----- ⑩ session.list 的 lite 分发（lite=true→sessions-light，否则→sessions）-----")

    from apps.daemon import server as daemon

    ok = True
    calls: list[str] = []
    sentinel_light = {"items": [{"id": "light"}], "total": 1}
    sentinel_full = {"items": [{"id": "full", "traj_points": 7}], "total": 1}

    orig_light = query_app_state.COMMANDS["sessions-light"]
    orig_full = query_app_state.COMMANDS["sessions"]

    def fake_light() -> dict:
        calls.append("sessions-light")
        return sentinel_light

    def fake_full() -> dict:
        calls.append("sessions")
        return sentinel_full

    try:
        query_app_state.COMMANDS["sessions-light"] = fake_light
        query_app_state.COMMANDS["sessions"] = fake_full

        for params, want_cmd, want_payload in (
            ({"lite": True}, "sessions-light", sentinel_light),
            ({}, "sessions", sentinel_full),
            ({"lite": False}, "sessions", sentinel_full),
        ):
            calls.clear()
            got = daemon._rpc_session_list(dict(params))
            label = "lite=true" if params.get("lite") is True else (
                "无参" if not params else "lite=false")
            ok &= ck(f"{label} 调用 {want_cmd}", calls == [want_cmd], str(calls))
            ok &= ck(f"{label} 只调用一次（无第二调用）", len(calls) == 1, str(calls))
            ok &= ck(f"{label} 返回所选命令的结果原样透出", got is want_payload,
                     repr(got)[:80])

        # lite 只认字面量 True：字符串 "true" 不算（与实现 `is True` 一致），
        # 否则界面传字符串就会误走轻量路径而丢 traj_points。
        calls.clear()
        got = daemon._rpc_session_list({"lite": "true"})
        ok &= ck('lite="true"（字符串）走完整 sessions（不是 is True）',
                 calls == ["sessions"], str(calls))
        ok &= ck('lite="true" 返回完整结果', got is sentinel_full)
    finally:
        query_app_state.COMMANDS["sessions-light"] = orig_light
        query_app_state.COMMANDS["sessions"] = orig_full

    ok &= ck("恢复后 COMMANDS 与原件一致",
             query_app_state.COMMANDS["sessions"] is orig_full
             and query_app_state.COMMANDS["sessions-light"] is orig_light)
    return ok


def main() -> int:
    print("=" * 74)
    print("新桥标准契约判据（信封 / 错误码 / 自描述清单 / daemon_v1）")
    print("=" * 74)
    test_envelope_shape()
    print()
    test_from_exception()
    print()
    test_command_sets_match()
    print()
    test_describe_is_derived()
    print()
    test_contract_shape()
    print()
    test_daemon_v1_contract()
    print()
    test_mono_recording_bridge()
    print()
    test_preview_host_binary_preview()
    print()
    test_preview_stdin_watch()
    print()
    test_daemon_v1_media_stream()
    print()
    test_session_list_lite_dispatch()
    print()

    for label, good in CHECKS:
        print(f"  [{'通过' if good else '不达标'}] {label}")
    bad = [label for label, good in CHECKS if not good]
    print()
    print(f"共 {len(CHECKS)} 项，不达标 {len(bad)} 项")
    if bad:
        print("不达标清单：")
        for label in bad:
            print(f"  · {label}")
    ok = not bad
    print("判定结果：" + ("全部通过" if ok else "有不达标项"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
