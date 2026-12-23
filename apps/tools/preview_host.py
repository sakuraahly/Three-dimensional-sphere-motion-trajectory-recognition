"""单路相机预览宿主：把画面以 JPEG 帧推给 Electron（stdout 行协议）。

为什么必须单独一个进程
----------------------
* **可整进程杀掉**：Electron 停止预览就是 ``kill``，相机立刻归还。OpenCV 的
  MSMF 后端在同一进程里反复开关同一台设备，很容易把它打成
  ``DEVICE_INVALIDATED``（项目在 Tk 侧踩过两轮），独立进程最省心。
* **不占端口、不常驻**：一行一个 JSON，父进程读不懂就跳过；Electron 崩了
  也不会留下服务。

协议（UTF-8，一行一个 JSON，``ensure_ascii``）
----------------------------------------------
    {"type":"ready","index":0,"width":960,"height":540}
    {"type":"frame","w":960,"h":540,"jpeg":"<base64>","seq":12}
    {"type":"error","error":"...","stage":"resolve|open|read"}
    {"type":"end","reason":"..."}

``--binary-preview``（可由 Electron 选择的二进制直传；默认仍是上面的 JSON）
--------------------------------------------------------------------------
每条记录是 ``4 字节小端正文长度 + 1 字节类型 + 正文``（长度**只算正文**）：

* 类型 1 = 紧凑 UTF-8 JSON 控制，字段与上面的 ready / error / end / saved
  相同，正文上限 65536 字节；
* 类型 2 = ``apps.bridge.daemon_v1.pack_media_frame`` 产出的 JPEG MediaFrame
  （24 字节头 + JPEG 负载；``stream_id=0``、``codec=1``、时间戳为微秒），
  正文上限 8388608 字节。该模式**不再 base64**：同一份 JPEG 只编码一次。

``--snapshot`` 只回报 JSON 控制行，因此与 ``--binary-preview`` 互斥
（同时给会以退出码 2 拒绝，不写文件、不开相机）。

GenTL（Hikrobot / USB3 Vision）那一路把 ``index`` 换成
``serial`` + ``backend="gentl"`` —— 它**没有** cv2 编号，所以不编造一个。

``error`` 的正文是给**用户**看的：一行"为什么"，后面跟"下一步做什么"。
Electron 把它放进相机页的常驻错误条（不自动消失），所以正文不许只写
``invalid argument``。

用哪个编号开相机（``--role`` / ``--identity`` / ``--index``）
--------------------------------------------------------------
**只有** ``config/cameras.json`` 里实测过的 ``capture_index`` 能开相机。
``--role``（优先）与 ``--identity`` 都交给
``camera_registry.resolve_camera_arg()`` 解析成采集索引；``--index`` **只是**
PnP 枚举位次，仅用于报错正文，**绝不**传给 ``cv2.VideoCapture``。
没实测过就直接报错（``CaptureIndexNotVerified`` 的正文），绝不猜 ——
猜的后果是"悄悄开到另一台相机而画面看起来一切正常"。

GenTL 相机走**另一条路**（2026-11-29）
--------------------------------------
``backend="gentl"`` 的角色 / ``gentl:<serial>`` 形式的身份**不经过** OpenCV
索引解析：``resolve_role`` 对 gentl 角色直接抛 RuntimeError（"不能解析成
OpenCV/MSMF 采集索引"），照原样转给用户就变成"没找到匹配 id:gentl:XXX 的相机
+ 确认插好/没被占用"——**原因和下一步都指错**。所以这里先判身份，是 GenTL
就用 ``HarvesterSource(serial)`` 打开，失败正文也换成 GenTL 的排查顺序
（USB3 线/供电 → MVS 驱动 → ``cameras.py check``）。

停止方式
--------
父进程关掉 stdin（或发 ``quit``）→ 立即退出并释放相机。这是**孤儿保护**：
Electron 被杀掉时管道自动关闭，本进程不会一直占着摄像头。

只读约束
--------
本脚本不写任何配置、不改标定、不建目录（除 ``--snapshot`` 指定的那个文件）。
预览就是预览。
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from apps._stdin_pipe import watch_windows_stdin_pipe  # noqa: E402
from apps._common import ensure_utf8_stdio  # noqa: E402

# 让 stdout/stderr 在无控制台 GBK 码页下也不因 ✔/✘/中文 崩溃（2026-12-14）。
# 必须在「把 print 转到 stderr」之前调用：ensure_utf8_stdio 只 reconfigure 现有
# 流对象（不换引用），PROTO 捕获的仍是原始 stdout 对象；二进制协议走 PROTO.buffer
# （不受编码 reconfigure 影响），JSON 协议走 ensure_ascii=True（纯 ASCII），都安全。
ensure_utf8_stdio()

#: 协议通道。任何库的 print 都必须去 stderr，否则一行日志就能把 JSON 流打断。
PROTO = sys.stdout
sys.stdout = sys.stderr


#: `--binary-preview` 的记录：``4 字节小端正文长度 + 1 字节类型 + 正文``。
#: 长度**只算正文**（不含类型字节与长度前缀）；类型 1 = JSON 控制，
#: 类型 2 = daemon_v1 JPEG MediaFrame。
BINARY_RECORD_LENGTH = struct.Struct("<I")
BINARY_TYPE_CONTROL = 1
BINARY_TYPE_MEDIA_FRAME = 2
MAX_CONTROL_BODY = 65536
MAX_MEDIA_FRAME_BODY = 8388608


def _timestamp_us(timestamp: object) -> int:
    """``src.read()`` 的第三项（秒）→ MediaFrame 的 uint64 微秒。"""
    try:
        value = float(timestamp)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    return max(0, int(round(value * 1_000_000)))


def _write_record(kind: int, body: bytes) -> None:
    """写一条二进制记录并 flush；父进程关管道时与旧 `emit` 一样干净退出。"""
    try:
        PROTO.flush()
        stream = PROTO.buffer
        stream.write(BINARY_RECORD_LENGTH.pack(len(body)))
        stream.write(bytes((kind,)))
        stream.write(body)
        stream.flush()
    except (BrokenPipeError, ValueError):
        raise SystemExit(0) from None


class _JsonLineWriter:
    """旧协议（默认 / ``--snapshot``）：一行一个 JSON。"""

    def control(self, **payload: object) -> None:
        try:
            PROTO.write(json.dumps(payload, ensure_ascii=True) + "\n")
            PROTO.flush()
        except (BrokenPipeError, ValueError):
            raise SystemExit(0) from None

    def frame(self, jpeg: bytes, width: int, height: int, seq: int,
              timestamp_us: int) -> None:
        # base64 只属于旧协议；二进制模式直接发 JPEG 字节，不再编码一次。
        self.control(type="frame", w=width, h=height,
                     jpeg=base64.b64encode(jpeg).decode("ascii"), seq=seq)


class _BinaryWriter:
    """``--binary-preview``：控制走紧凑 JSON，帧走 pack_media_frame。"""

    @staticmethod
    def _control_body(payload: dict[str, object]) -> bytes:
        body = json.dumps(payload, ensure_ascii=False,
                          separators=(",", ":")).encode("utf-8")
        if len(body) <= MAX_CONTROL_BODY:
            return body
        # 正文超限时不能让协议断掉：换一条固定短错误（ASCII，必然装得下）。
        fallback = {"type": "error", "stage": "protocol",
                    "error": "control message exceeds the 65536-byte cap"}
        return json.dumps(fallback, ensure_ascii=True,
                          separators=(",", ":")).encode("ascii")

    def control(self, **payload: object) -> None:
        _write_record(BINARY_TYPE_CONTROL, self._control_body(dict(payload)))

    def frame(self, jpeg: bytes, width: int, height: int, seq: int,
              timestamp_us: int) -> None:
        from apps.bridge.daemon_v1 import CODEC_JPEG, pack_media_frame

        body = pack_media_frame(0, CODEC_JPEG, width, height, seq,
                                timestamp_us, jpeg)
        if len(body) > MAX_MEDIA_FRAME_BODY:
            raise RuntimeError(
                f"编码后的帧 {len(body)} 字节超过二进制预览上限 "
                f"{MAX_MEDIA_FRAME_BODY} 字节；"
                f"请降低 --out-width 或 --quality 后重试。")
        _write_record(BINARY_TYPE_MEDIA_FRAME, body)


class PreviewHostError(RuntimeError):
    """预览宿主的**可读失败**：正文同时含"为什么打不开"与"下一步做什么"。

    Electron 会把正文原样放进相机页的常驻错误条（不自动消失），所以这里
    **不许**只写一句 ``invalid argument`` —— 用户看到的必须是能照着做的那一步。
    """


@dataclass(frozen=True)
class PreviewTarget:
    """要开的那一路：**后端 + 钥匙**。钥匙是 cv2 编号或 GenTL serial，二选一。

    为什么单独立一个类型（而不是让 `_capture_index_for` 返回 `int | str`）：
    `0` 与 `"0"` 在 `cv2.VideoCapture` 眼里是同一个东西，但对 GenTL 来说
    "编号"根本不存在 —— 拿一个联合类型到处传，早晚有人把它喂给错的构造函数。
    类型里写明 `backend`，`_open()` 就只能按它分支。
    """

    backend: str                  # "opencv" | "gentl"
    label: str                    # 给错误正文/日志用的人类可读标识
    index: int | None = None      # opencv：实测过的 capture_index
    serial: str = ""              # gentl：producer 报的序列号
    model: str = ""


def _gentl_target_for(role: str, identity: str) -> PreviewTarget | None:
    """这一路是不是 GenTL 相机？是就返回目标，否则 None（交给 OpenCV 那条路）。

    ## 判据只有两个来源，都不猜

    * **角色**：`config/cameras.json` 里 `spec.backend == "gentl"`。这是配置里的
      事实（`set_role(backend="gentl", serial=...)` 写的），不是推断。
    * **身份**：形如 `gentl:<serial>`。GUI 的设备表就是这么造 GenTL 设备的
      身份（`apps/cameras_dialog.py` 的 `_list_all_devices`），所以 Electron
      原样传下来时能直接认出来。

    ⚠️ 曾经这里一律走 `resolve_camera_arg()`，而它对 gentl 角色**直接抛**
    RuntimeError（"不能解析成 OpenCV/MSMF 采集索引"，见
    `camera_registry.py:2503`），外层再把那句包成"确认这台相机插好、没被别的
    程序占着" —— 用户拿到的是 OpenCV 的排查话术，而他手上的是一台 GenTL 相机。
    """
    from sphere_tracker import camera_registry as cr

    role = (role or "").strip()
    identity = (identity or "").strip()

    if role:
        spec = None
        try:
            spec = cr.load_registry().roles.get(role)
        except Exception:                                 # noqa: BLE001
            spec = None
        if spec is not None and str(spec.backend or "opencv") == "gentl":
            serial = str(spec.serial or "").strip()
            if not serial:
                # 配置坏了（gentl 角色必须有 serial）：说清楚怎么修，
                # 绝不去猜一台序列号未知的相机。
                raise PreviewHostError(
                    f"角色「{role}」是 GenTL 角色，但配置里**没有 serial**"
                    f"（config/cameras.json 的 backend=gentl 必须配 serial）。\n"
                    f"  GenTL 相机按序列号打开，没有序列号就无法确定是哪一台 ——"
                    f"拿枚举序号去猜会开到另一台。\n"
                    f"下一步：重新绑定一次，让 tools 写入 serial：\n"
                    f"  python apps/tools/cameras.py pin {role} serial:<序列号>\n"
                    f"  序列号在 python apps/tools/cameras.py list 的 GenTL 段。")
            return PreviewTarget(backend="gentl", serial=serial,
                                 label=f"GenTL serial={serial}",
                                 model=str(spec.name or ""))

    if identity.lower().startswith("gentl:"):
        serial = identity.split(":", 1)[1].strip()
        if serial:
            return PreviewTarget(backend="gentl", serial=serial,
                                 label=f"GenTL serial={serial}")
    return None


def _capture_index_for(role: str, identity: str, pnp_index: int) -> int:
    """把「角色名」或「设备身份」解析成**实测过的采集索引**（``capture_index``）。

    🚨 绝不回退到 PnP 枚举位次
    --------------------------
    ``DeviceEntry.order`` / ``RoleSpec.index`` 只是**系统枚举顺序**，不是
    ``cv2.VideoCapture(index)`` 的编号（见 ``sphere_tracker/camera_registry.py``
    模块 docstring 的语义表）。本项目唯一能拿来开相机的是 ``capture_index``。

    上一版这里回退成 ``DeviceEntry.order``（PnP 枚举位次）：于是 Electron 传下来的
    位次被原样喂给 ``cv2.VideoCapture`` —— 实测表现就是相机页点「开始预览」
    后报 ``无法打开摄像头 2`` / ``DSHOW/MSMF 都 can't be used to capture by index``，
    而更坏的情形是**悄悄开到另一台相机**（内置 / 红外 / 虚拟），画面看起来一切正常。

    解析本身**不重写一遍**：直接走 ``camera_registry.resolve_camera_arg()``，
    它是全项目唯一一条"角色/身份 → 采集索引"的路（含 ``CaptureIndexNotVerified``
    与 ``capture_index_error_text()`` 的正文）。这里只把它的正文包成
    ``PreviewHostError``，让 Electron 能把它放进常驻错误条。

    ⚠️ **只处理 OpenCV 那一路**（GenTL 在 `_gentl_target_for` 里提前分流）。
    万一还有 gentl 角色漏进来，`resolve_camera_arg` 会抛 RuntimeError，本函数
    会把那句原样带出去 —— 但那种情况现在应当不可达（`_resolve_target` 先判）。
    """
    from sphere_tracker import camera_registry as cr

    role = (role or "").strip()
    identity = (identity or "").strip()
    if role:
        want = role
    elif identity:
        want = f"id:{identity}"
    else:
        raise PreviewHostError(
            "预览请求里没有相机身份（这台设备没枚举出 InstanceId，"
            "或调用方只传了 PnP 位次）。\n"
            f"  PnP 位次 #{pnp_index} 只是系统枚举顺序，不是 cv2 的采集索引 —— "
            "拿它开相机正是「显示的相机 ≠ 真实相机」的成因，所以拒绝执行。\n"
            "下一步：在「相机」页选一台**已绑定角色**的相机再点「开始预览」；"
            "没绑定就先跑 python apps/tools/cameras.py identify / autobind。"
        )

    try:
        index = cr.resolve_camera_arg(want, interactive=False)
    except cr.CaptureIndexNotVerified as exc:
        # 这是"采集索引未实测"，不是"相机坏了"：正文里已经带着 identify 命令。
        raise PreviewHostError(
            f"{exc}\n"
            f"下一步：跑 python apps/tools/cameras.py identify 目视确认一次"
            f"（或 pin <role> capture-index:N 写入已确认的编号），"
            f"然后回界面点「开始预览」重试。") from None
    except RuntimeError as exc:
        # 设备不在线 / 角色不存在：把原始正文（含设备表、换口提醒）留着。
        raise PreviewHostError(
            f"{exc}\n"
            f"下一步：到「相机」页点刷新重新枚举；确认这台相机插好、"
            f"没被别的程序（Tk 预览 / 录制任务）占着。") from None
    if index is None:
        raise PreviewHostError(
            f"没能把 {want!r} 解析成相机索引。\n"
            "下一步：先跑 python apps/tools/cameras.py list 看当前设备。"
        )
    return int(index)


def _resolve_target(role: str, identity: str, pnp_index: int) -> PreviewTarget:
    """预览请求 → 要开的那一路。**先判 GenTL，再走 OpenCV 索引解析。**

    顺序不能反：`resolve_camera_arg()` 对 gentl 角色会抛一句"不能解析成
    OpenCV/MSMF 采集索引"，把它包成 OpenCV 的排查话术就是本次要修的那个误导。
    """
    gentl = _gentl_target_for(role, identity)
    if gentl is not None:
        return gentl
    index = _capture_index_for(role, identity, pnp_index)
    return PreviewTarget(backend="opencv", index=index,
                         label=f"采集索引 {index}")


def _open(index: int, width: int, height: int, fps: float = 0.0):
    """按**采集索引**打开相机。

    ## 为什么必须显式给 backend（2026-11-26）

    `CameraSource` 默认 `backend=None`，它自己会挨个试 DSHOW/MSMF/ANY。
    但本项目的编号来自 PnP 枚举，**只有在 `INDEX_BACKEND`（MSMF）内才与
    标签一致**（AGENTS.md §9）：换后端 = 标签贴到另一台相机上。所以这里
    和全项目其它调用点同口径，显式传 `INDEX_BACKEND`。

    `selftest_config_wiring` 有 AST 闸门：用编号开相机却不给 backend 就判红。

    ## fps（2026-12-16 任务 1）

    装置档案的 fps 要一路下到预览：`CameraSource(fps=...)` 是**请求档**，
    0 = 不请求（走后端默认）。这里不拿 `--fps` 的默认 12.0 顶上 ——
    那个 12 是**预览回放节奏**（见 `period = 1.0 / args.fps`），不是相机档。
    """
    from sphere_tracker.sources import INDEX_BACKEND, CameraSource
    kwargs: dict = dict(index=index, width=width, height=height,
                        backend=INDEX_BACKEND,
                        optimize=False, search_budget_s=14.0,
                        first_frame_timeout_s=7.0)
    if fps and fps > 0:
        kwargs["fps"] = float(fps)
        kwargs["target_fps"] = float(fps)
    return CameraSource(**kwargs)


def _open_gentl(serial: str, width: int, height: int, fps: float):
    """按 **serial** 打开一台 GenTL / USB3 Vision 相机（Harvesters + MVS）。

    这里**故意**没有 `index` 参数：GenTL 相机在 cv2 的编号空间里不存在，
    传一个进去只会让人误以为"可以按号打开"。`HarvesterSource` 内部按 serial
    精确匹配（0 台 / 多台都抛错，不猜）。
    """
    from sphere_tracker.harvester_camera import HarvesterSource
    return HarvesterSource(serial, width=width, height=height, fps=fps)


def _gentl_open_error(serial: str, exc: BaseException) -> str:
    """GenTL 打不开时的正文：**这是 GenTL 相机**，排查顺序也是 GenTL 的。"""
    return (
        f"这台是 **GenTL / USB3 Vision 相机**（Hikrobot 等），按 serial={serial} "
        f"由 Harvesters + MVS producer 打开 —— 它不属于 OpenCV 的设备编号体系，"
        f"所以「被别的程序占着摄像头」那套排查不适用。\n"
        f"  实际错误：{type(exc).__name__}: {exc}\n"
        f"下一步（按顺序）：\n"
        f"  ① 换 **USB3** 线 / 换到机身 USB3 口（别经 HUB / 扩展坞），"
        f"确认相机供电与指示灯；\n"
        f"  ② 确认 **Hikrobot MVS** 已安装（它提供 USB3 Vision 驱动与 "
        f"MvProducerU3V.cti）；MVS 客户端里应当能看到 serial={serial}；\n"
        f"  ③ 跑 python apps/tools/cameras.py check —— 它会按 serial 核对在线状态；\n"
        f"  ④ 仍失败就跑 python apps/tools/cameras.py list，看 GenTL 段是否列出"
        f"这台（列出=驱动 OK，查线；列不出=驱动/producer 没就绪）。")


def _encode(frame, out_width: int, quality: int):
    import cv2
    h, w = frame.shape[:2]
    if out_width and w > out_width:
        scale = out_width / float(w)
        frame = cv2.resize(frame, (out_width, max(1, int(round(h * scale)))),
                           interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame,
                           [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    fh, fw = frame.shape[:2]
    return fw, fh, buf.tobytes()


def _watch_stdin() -> None:
    """父进程一关管道就退出，避免 Electron 崩了还占着相机。"""
    pending: bytes | None = b""

    def should_stop(chunk: bytes) -> bool:
        nonlocal pending
        lines = chunk.split(b"\n")
        for part in lines[:-1]:
            if pending is not None and (pending + part).strip().lower() in (b"quit", b"exit"):
                return True
            pending = b""
        if pending is not None:
            pending += lines[-1]
            if len(pending) > 1024:
                pending = None  # Ignore an oversized command until the next newline.
        return False

    try:
        if not watch_windows_stdin_pipe(should_stop):
            for line in sys.stdin:
                if line.strip().lower() in ("quit", "exit"):
                    break
    except Exception:                                     # noqa: BLE001
        pass
    os._exit(0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="camera preview host (JPEG lines)")
    ap.add_argument("--role", default="",
                    help="角色名（left/right/main…）；与 --identity 二选一，优先角色")
    ap.add_argument("--identity", default="", help="设备身份（InstanceId），解析成 capture_index")
    ap.add_argument("--index", type=int, default=-1,
                    help="PnP 位次，仅用于报错正文；**绝不用来开相机**")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--out-width", type=int, default=960)
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--quality", type=int, default=70)
    ap.add_argument("--binary-preview", action="store_true",
                    help="stdout 改发二进制记录（类型 1=JSON 控制，类型 2=JPEG 帧）")
    ap.add_argument("--snapshot", default="", help="只抓一帧写到该路径后退出")
    ap.add_argument("--seconds", type=float, default=0.0, help="最多运行多少秒")
    ap.add_argument("--watch-stdin", action="store_true")
    args = ap.parse_args(argv)
    out: _JsonLineWriter | _BinaryWriter = (
        _BinaryWriter() if args.binary_preview else _JsonLineWriter())
    if args.binary_preview and args.snapshot:
        out.control(
            type="error", stage="args",
            error="--binary-preview 与 --snapshot 互斥：快照只在旧 JSON 控制行"
                  "（saved/error）回报；请去掉 --binary-preview 后重试。")
        return 2

    if args.watch_stdin:
        threading.Thread(target=_watch_stdin, name="stdin-watch",
                         daemon=True).start()

    # 解析要开哪一路，放在**打开相机之前**，且失败也要走协议发 error：
    # 否则 Electron 只看到进程退出、拿不到一句可读原因。
    # 这里先判 GenTL（见 `_gentl_target_for`）：gentl 角色走 `resolve_role`
    # 会得到一句"不能解析成 OpenCV 采集索引"，包成 OpenCV 的话术就是误导。
    try:
        target = _resolve_target(args.role, args.identity, args.index)
    except PreviewHostError as exc:
        out.control(type="error", error=str(exc), stage="resolve",
                    role=args.role, identity=args.identity, pnp_index=args.index)
        return 7
    except BaseException as exc:                          # noqa: BLE001
        out.control(type="error", error=f"{type(exc).__name__}: {exc}",
                    stage="resolve")
        return 7

    #: 协议里带的"这是哪一路"。OpenCV 照旧报 `index`；GenTL **不编造编号**，
    #: 改报 `serial` + `backend` —— 两个字段都是增量，既有消费方（只读
    #: ready/frame/error 的 width/height/jpeg/error）不受影响。
    ident = ({"index": target.index, "backend": "opencv"}
             if target.backend == "opencv"
             else {"serial": target.serial, "backend": "gentl",
                   "model": target.model})
    # stderr 一行"这次开了哪一路"：stdout 只走协议，所以只能写这里。
    # 不加它的话 `PreviewTarget.label` 是个没人读的字段，出问题时日志里
    # 除了错误正文就再没有别的线索。
    print(f"[preview_host] 打开 {target.label}", file=sys.stderr, flush=True)

    src = None
    try:
        if target.backend == "gentl":
            src = _open_gentl(target.serial, args.width, args.height, args.fps)
        else:
            src = _open(int(target.index), args.width, args.height)
    except BaseException as exc:                          # noqa: BLE001
        if target.backend == "gentl":
            out.control(type="error", stage="open", **ident,
                        error=_gentl_open_error(target.serial, exc))
        else:
            out.control(type="error", stage="open", **ident,
                        error=(f"按采集索引 {target.index} 打不开相机："
                        f"{type(exc).__name__}: {exc}\n"
                        "  （这个号是配置里**实测过的** capture_index，所以"
                        "更可能是设备被占用 / 被别的程序（Tk 预览、录制任务）"
                        "打开着，或相机刚拔掉。）\n"
                        "下一步：先停掉其它预览与录制任务再重试；"
                        "仍然失败就跑 python apps/tools/cameras.py identify 重新实测。"))
        return 3

    def _no_frame_error(stage_text: str) -> str:
        """读不到画面时的正文 —— **按后端**给排查顺序，不混用两套话术。"""
        if target.backend == "gentl":
            return (f"这台 GenTL 相机（serial={target.serial}）{stage_text}，"
                    f"但读不到画面。\n"
                    f"  常见原因：USB3 链路带宽/供电不足、线材劣质、"
                    f"相机在 MVS 里被别的客户端独占，或 PixelFormat 不是 "
                    f"Bayer/Mono8。\n"
                    f"下一步：① 换 USB3 线、换到机身 USB3 口（别经 HUB/扩展坞）；"
                    f"② 关掉 MVS 客户端等可能独占相机的程序；"
                    f"③ 跑 python apps/tools/cameras.py check 核对 serial 是否在线。")
        return (f"相机（采集索引 {target.index}）{stage_text}，但读不到画面。\n"
                "  常见原因：被别的程序独占（另一个预览 / 录制任务），"
                "或这台相机只支持特定分辨率 / 后端。\n"
                "下一步：停掉其它占相机的任务再重试；"
                "仍然不行跑 python apps/tools/cameras.py probe 看哪台真能出图。")

    started = time.monotonic()
    try:
        if args.snapshot:
            ok, frame, _ = src.read()
            if not ok or frame is None:
                out.control(type="error", stage="read", **ident, error="no frame")
                return 4
            w, h, jpeg = _encode(frame, args.out_width, args.quality)
            target_path = Path(args.snapshot)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(jpeg)
            out.control(type="saved", path=str(target_path), w=w, h=h, **ident)
            return 0

        ok, frame, ts = src.read()
        if not ok or frame is None:
            out.control(type="error", stage="read", **ident,
                        error=_no_frame_error("已打开"))
            return 4
        w, h, jpeg = _encode(frame, args.out_width, args.quality)
        out.control(type="ready", width=w, height=h, **ident)
        out.frame(jpeg, w, h, 0, _timestamp_us(ts))

        period = 1.0 / max(float(args.fps), 1.0)
        seq = 0
        deadline = started + args.seconds if args.seconds > 0 else None
        while True:
            if deadline is not None and time.monotonic() > deadline:
                out.control(type="end", reason="seconds")
                return 0
            t0 = time.monotonic()
            ok, frame, ts = src.read()
            if not ok or frame is None:
                if target.backend == "gentl":
                    extra = (f"相机（serial={target.serial}）中途读不到画面："
                             "USB3 被拔 / 供电掉了 / 相机被 MVS 等客户端抢走。\n"
                             "下一步：检查 USB3 线与供电、关掉 MVS 客户端，"
                             "再点「开始预览」重试；"
                             "经常发生就跑 python apps/tools/cameras.py check。")
                else:
                    extra = (f"相机（采集索引 {target.index}）中途读不到画面："
                             "设备被占用 / USB 被拔 / 供电掉了。\n"
                             "下一步：检查线缆与端口，再点「开始预览」重试；"
                             "经常发生就跑 python apps/tools/cameras.py check。")
                out.control(type="error", stage="read", **ident, error=extra)
                return 5
            w, h, jpeg = _encode(frame, args.out_width, args.quality)
            seq += 1
            out.frame(jpeg, w, h, seq, _timestamp_us(ts))
            rest = period - (time.monotonic() - t0)
            if rest > 0:
                time.sleep(min(rest, 0.05))
    except SystemExit:
        # 管道已断时 writer 以 SystemExit(0) 退出；别把它改写成 6。
        raise
    except (BrokenPipeError, KeyboardInterrupt):
        return 0
    except BaseException as exc:                          # noqa: BLE001
        out.control(type="error", stage="read", **ident,
                    error=f"{type(exc).__name__}: {exc}")
        return 6
    finally:
        try:
            if src is not None:
                src.release()
        except Exception:                                 # noqa: BLE001
            pass


if __name__ == "__main__":
    raise SystemExit(main())
