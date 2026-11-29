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
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: 协议通道。任何库的 print 都必须去 stderr，否则一行日志就能把 JSON 流打断。
PROTO = sys.stdout
sys.stdout = sys.stderr


def emit(**payload) -> None:
    try:
        PROTO.write(json.dumps(payload, ensure_ascii=True) + "\n")
        PROTO.flush()
    except (BrokenPipeError, ValueError):
        raise SystemExit(0) from None


class PreviewHostError(RuntimeError):
    """预览宿主的**可读失败**：正文同时含"为什么打不开"与"下一步做什么"。

    Electron 会把正文原样放进相机页的常驻错误条（不自动消失），所以这里
    **不许**只写一句 ``invalid argument`` —— 用户看到的必须是能照着做的那一步。
    """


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

    if not role:
        # 只为让日志/错误正文认得是哪一路；解析失败不影响预览。
        try:
            for name, spec in cr.load_registry().roles.items():
                if spec.identity and spec.identity == identity:
                    role = str(name)
                    break
        except Exception:                                 # noqa: BLE001
            pass

    return int(index)


def _open(index: int, width: int, height: int):
    """按**采集索引**打开相机。

    ## 为什么必须显式给 backend（2026-11-26）

    `CameraSource` 默认 `backend=None`，它自己会挨个试 DSHOW/MSMF/ANY。
    但本项目的编号来自 PnP 枚举，**只有在 `INDEX_BACKEND`（MSMF）内才与
    标签一致**（AGENTS.md §9）：换后端 = 标签贴到另一台相机上。所以这里
    和全项目其它调用点同口径，显式传 `INDEX_BACKEND`。

    `selftest_config_wiring` 有 AST 闸门：用编号开相机却不给 backend 就判红。
    """
    from sphere_tracker.sources import INDEX_BACKEND, CameraSource
    return CameraSource(
        index=index, width=width, height=height, backend=INDEX_BACKEND,
        optimize=False, search_budget_s=14.0, first_frame_timeout_s=7.0)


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
    return fw, fh, base64.b64encode(buf.tobytes()).decode("ascii")


def _watch_stdin() -> None:
    """父进程一关管道就退出，避免 Electron 崩了还占着相机。"""
    try:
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
    ap.add_argument("--snapshot", default="", help="只抓一帧写到该路径后退出")
    ap.add_argument("--seconds", type=float, default=0.0, help="最多运行多少秒")
    ap.add_argument("--watch-stdin", action="store_true")
    args = ap.parse_args(argv)

    if args.watch_stdin:
        threading.Thread(target=_watch_stdin, name="stdin-watch",
                         daemon=True).start()

    # 解析采集索引放在**打开相机之前**，且失败也要走协议发 error：
    # 否则 Electron 只看到进程退出、拿不到一句可读原因。
    try:
        index = _capture_index_for(args.role, args.identity, args.index)
    except PreviewHostError as exc:
        emit(type="error", error=str(exc), stage="resolve",
             role=args.role, identity=args.identity, pnp_index=args.index)
        return 7
    except BaseException as exc:                          # noqa: BLE001
        emit(type="error", error=f"{type(exc).__name__}: {exc}", stage="resolve")
        return 7

    src = None
    try:
        src = _open(index, args.width, args.height)
    except BaseException as exc:                          # noqa: BLE001
        emit(type="error", index=index,
             error=(f"按采集索引 {index} 打不开相机：{type(exc).__name__}: {exc}\n"
                    "  （这个号是配置里**实测过的** capture_index，所以"
                    "更可能是设备被占用 / 被别的程序（Tk 预览、录制任务）"
                    "打开着，或相机刚拔掉。）\n"
                    "下一步：先停掉其它预览与录制任务再重试；"
                    "仍然失败就跑 python apps/tools/cameras.py identify 重新实测。"))
        return 3

    started = time.monotonic()
    try:
        if args.snapshot:
            ok, frame, _ = src.read()
            if not ok or frame is None:
                emit(type="error", error="no frame", index=index)
                return 4
            w, h, b64 = _encode(frame, args.out_width, args.quality)
            target = Path(args.snapshot)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(base64.b64decode(b64))
            emit(type="saved", path=str(target), w=w, h=h, index=index)
            return 0

        ok, frame, _ = src.read()
        if not ok or frame is None:
            emit(type="error", index=index,
                 error=(f"相机（采集索引 {index}）已打开，但读不到画面。\n"
                        "  常见原因：被别的程序独占（另一个预览 / 录制任务），"
                        "或这台相机只支持特定分辨率 / 后端。\n"
                        "下一步：停掉其它占相机的任务再重试；"
                        "仍然不行跑 python apps/tools/cameras.py probe 看哪台真能出图。"))
            return 4
        w, h, b64 = _encode(frame, args.out_width, args.quality)
        emit(type="ready", index=index, width=w, height=h)
        emit(type="frame", w=w, h=h, jpeg=b64, seq=0)

        period = 1.0 / max(float(args.fps), 1.0)
        seq = 0
        deadline = started + args.seconds if args.seconds > 0 else None
        while True:
            if deadline is not None and time.monotonic() > deadline:
                emit(type="end", reason="seconds")
                return 0
            t0 = time.monotonic()
            ok, frame, _ = src.read()
            if not ok or frame is None:
                emit(type="error", index=index,
                     error=(f"相机（采集索引 {index}）中途读不到画面："
                            "设备被占用 / USB 被拔 / 供电掉了。\n"
                            "下一步：检查线缆与端口，再点「开始预览」重试；"
                            "经常发生就跑 python apps/tools/cameras.py check。"))
                return 5
            w, h, b64 = _encode(frame, args.out_width, args.quality)
            seq += 1
            emit(type="frame", w=w, h=h, jpeg=b64, seq=seq)
            rest = period - (time.monotonic() - t0)
            if rest > 0:
                time.sleep(min(rest, 0.05))
    except (BrokenPipeError, KeyboardInterrupt):
        return 0
    except BaseException as exc:                          # noqa: BLE001
        emit(type="error", error=f"{type(exc).__name__}: {exc}")
        return 6
    finally:
        try:
            if src is not None:
                src.release()
        except Exception:                                 # noqa: BLE001
            pass


if __name__ == "__main__":
    raise SystemExit(main())
