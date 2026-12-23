"""单目录制：一台相机 → 一个视频文件 + 一份能自证的元数据。

为什么需要它（2026-10-28 用户需求）
----------------------------------
双目有 ``record_stereo.py``，单目一直没有"**纯录制**"入口。唯一能录音频的是
``run_realtime.py --record``，但它录的是**标注后的画面**——上面画了检测圆、
轨迹和 HUD。拿这种视频回去再跑检测，叠加层会干扰分割与圆拟合。

所以"先拍、后调参数再检测"这条路是断的。本入口补的就是这一段：**只写相机原图，
不画任何东西**。

产出两个文件（与 ``capture_board`` 的 ``_capture.json`` 同一思路——这批数据要能
自证是怎么拍的）：

- ``<out>``：视频（默认 ``auto``：按设备原生格式协商容器/编码器，未压缩设备
  落 ``.mkv`` + HuffYUV 无损；也可显式 ``--container mp4/mkv/avi``）
- ``<out>.json``：分辨率 / 实测 fps / 帧数 / 相机身份 / 编码器 / 时长

用法::

    python apps/record_mono.py                          # 默认 10 秒到 data/mono/<时间>/clip.mkv
    python apps/record_mono.py --duration 30 --label 白球_1m
    python apps/record_mono.py --camera main --width 1920 --height 1080 --fps 30
    python apps/record_mono.py --no-preview             # 不看预览（更省 CPU）

退出码：0 = 录完；1 = 开相机/编码器失败；2 = 参数错。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent                      # 按标记上溯（不写死 parents[N]）
sys.path.insert(0, str(ROOT))
# myenv 里可能以 editable 方式装着**旧工作区**的 calib/sphere_tracker。
# 直接 `python apps/record_mono.py` 时若只插 ROOT，导入的会是 site-packages 里
# 那份旧代码 —— 行为看起来正常，实际跑的根本不是本仓库（2026-12-06 实测）。
# 源码目录必须排在 sys.path 最前，且在 import calib/sphere_tracker 之前完成。
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from apps._common import atomic_write_json, ensure_utf8_stdio     # noqa: E402
from apps._window import WindowManager                            # noqa: E402
# 格式协商的唯一实现在 record_stereo（一个事实只写一处）；这里只复用，
# 不另行维护第二套设备格式表 / writer 探针。
from apps.record_stereo import (                                  # noqa: E402
    LOSSLESS_CODECS,
    SUPPORTED_CONTAINERS,
    _AsyncVideoWriter,
    _explicit_codec_set,
    device_format_of,
    format_negotiation_line,
    negotiate_recording_format,
)
from sphere_tracker import camera_registry as cr                  # noqa: E402
from sphere_tracker.sources import open_source                    # noqa: E402

#: 编码器：四字符码 / 扩展名 / 说明。默认无损 —— 采集一次就别再想"能不能重拍"。
CODECS = {
    "hfyuv": ("HFYU", ".mkv", "HuffYUV（无损，默认）"),
    "mp4v": ("mp4v", ".mp4", "MP4（有损，体积小、随处可播）"),
}
WINDOW = "record_mono"
#: 预览节流到 30 Hz：相机可以给 500 fps，但 `imshow` / `waitKey` / 全尺寸
#: `putText` 是同步 GDI 开销，每帧都做会把录制循环拖到 ~30 fps 并丢相机帧。
#: 写文件的 `frame` 永远是原始分辨率、原封不动。
PREVIEW_EVERY_S = 1.0 / 30.0
PREVIEW_MAX_WIDTH = 960


def _preview_frame(frame, text: str, color):
    """从原始帧生成**独立**的缩略预览图：缩放先于 putText，绝不改 `frame`。"""
    h, w = frame.shape[:2]
    if w > PREVIEW_MAX_WIDTH:
        scale = PREVIEW_MAX_WIDTH / float(w)
        shown = cv2.resize(frame, (PREVIEW_MAX_WIDTH,
                                   max(1, int(round(h * scale)))),
                           interpolation=cv2.INTER_AREA)
    else:
        shown = frame.copy()
    cv2.putText(shown, text, (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    return shown
# 与 `apps/_gui_mono.py` 的落点**必须一致**：GUI 传的是
# `data/mono/<时间戳>/clip.mkv`，CLI 不给 --out 时也生成同样形态的目录。
# 以前这里叫 `data/mono_takes/` 且是平铺文件，于是"CLI 直录"与"GUI 录"
# 落在两个地方，`data/mono/` 下看不到 CLI 录的东西（2026-10-29 统一）。
DEFAULT_OUT_DIR = ROOT / "data" / "mono"


def _backend_const(name: str) -> int:
    return {"auto": cv2.CAP_ANY, "msmf": cv2.CAP_MSMF,
            "dshow": cv2.CAP_DSHOW}[name]


def _resolve_camera(want: str | None) -> int | None:
    """角色名/索引 → 相机索引。``None`` 表示让 open_source 自动挑最优相机。

    显式指定却解析不出来时**必须抛错**，绝不静默回退到"自动选一台" —— 那会让
    ``--camera left`` 离线时悄悄录到笔记本内置摄像头，元数据还写着 requested=left，
    事后无从归因（2026-12-06 实测 Bug）。只有**没传** ``--camera`` 才允许自动选。

    GenTL 工业相机角色没有 OpenCV 采集索引，交给 :func:`open_camera_arg` 按 serial
    打开；这里不拦，否则会把能用的工业相机误判成"找不到"。
    """
    if not want:
        return None
    raw = str(want).strip()
    try:
        reg = cr.load_registry()
    except Exception:                                       # noqa: BLE001
        reg = None                         # 注册表读不动时仍让 resolve 自己报错
    role = reg.roles.get(raw) if reg is not None else None
    if role is not None and getattr(role, "backend", "opencv") == "gentl":
        return None
    # 不吞异常：让 main 明确报错、退出非 0
    return cr.resolve_camera_arg(raw, interactive=False)


class _CliParser(argparse.ArgumentParser):
    """命令行参数错误统一给中文前缀，退出码仍为 2。"""

    def error(self, message):
        self.print_usage(sys.stderr)
        print(f"[参数错误] {message}", file=sys.stderr)
        raise SystemExit(2)


def build_parser() -> argparse.ArgumentParser:
    """录制参数解析器（单独抽出，便于用真实 argv 做集成测试）。"""
    ap = _CliParser(
        description="单目录制（只写相机原图，不叠标注）")
    ap.add_argument("--camera", default=None,
                    help="相机：角色名（left/right/main）或索引；默认自动挑最优")
    ap.add_argument("--width", type=int, default=2560, help="采集宽度（默认 2560）")
    ap.add_argument("--height", type=int, default=1440, help="采集高度（默认 1440）")
    ap.add_argument("--fps", type=float, default=24.0, help="请求帧率（默认 24）")
    ap.add_argument("--backend", choices=("auto", "msmf", "dshow"),
                    default="auto", help="相机后端（默认 auto）")
    ap.add_argument("--duration", type=float, default=10.0,
                    help="录制秒数；0 = 一直录到按 q（默认 10）")
    ap.add_argument("--countdown", type=float, default=3.0,
                    help="开始前倒计时秒数（默认 3）")
    ap.add_argument("--codec", choices=sorted(CODECS), default="hfyuv",
                    help="显式编码器：hfyuv（无损）/ mp4v（有损）。不传则按设备原生"
                         "格式协商（未压缩优先 HFYU/FFV1，MJPG 优先直通）")
    ap.add_argument("--container", choices=SUPPORTED_CONTAINERS, default="auto",
                    help="录制容器：auto（默认，优先设备支持的格式）/ mp4 / mkv / avi。"
                         "用户选的容器先试设备兼容编码器；本机打不开时回落设备支持的容器")
    ap.add_argument("--out", default=None,
                    help=f"输出路径（默认 {DEFAULT_OUT_DIR.relative_to(ROOT)}/<时间>/clip.<扩展名>）")
    ap.add_argument("--label", default="", help="给这段视频起个名字（写进元数据）")
    ap.add_argument("--no-preview", action="store_true", help="不显示预览窗口")
    return ap


def main(argv: list[str] | None = None) -> int:
    ensure_utf8_stdio()
    args = build_parser().parse_args(argv)
    requested_container = args.container

    if args.width <= 0 or args.height <= 0 or not math.isfinite(args.fps) \
            or args.fps <= 0:
        print("[参数错误] width/height 必须是正整数，fps 必须是有限正数")
        return 2
    if not math.isfinite(args.duration) or args.duration < 0:
        print("[参数错误] duration 必须是有限非负数（0 = 按 q 停止）")
        return 2
    if not math.isfinite(args.countdown) or args.countdown < 0:
        print("[参数错误] countdown 必须是有限非负数（秒）")
        return 2

    # ---- 打开相机 ----
    # 显式 --camera 先做一次硬预检：角色离线/拼错就在这里明确退出非 0，
    # 不进 open_camera_arg 的自动选择分支（绝不静默切到别的相机）。
    try:
        _resolve_camera(args.camera)
    except Exception as exc:                                # noqa: BLE001
        print(f"[错误] 指定的相机 {args.camera!r} 不可用：{exc}")
        print("       先跑 python apps/tools/cameras.py list 看哪台能出图")
        return 1

    from sphere_tracker.sources import open_camera_arg
    try:
        src = open_camera_arg(
            args.camera, width=args.width, height=args.height,
            fps=args.fps, backend=_backend_const(args.backend),
        )
    except Exception as exc:                                # noqa: BLE001
        print(f"[错误] 打不开相机：{exc}")
        print("       先跑 python apps/tools/cameras.py probe 看哪台能出图")
        return 1
    index = getattr(src, "index", None)

    # 实际分辨率/帧率可能与请求不同（相机只支持特定档位），writer 必须按**实际**建
    w, h = int(src.info.width), int(src.info.height)
    fps = float(src.info.fps or args.fps)
    print(f"[相机] {src.info.backend}  {w}x{h} @ {fps:.1f} fps")

    # ---- 格式协商：设备支持优先，用户 --container 其次 ----
    neg = negotiate_recording_format(
        device_format_of(src), requested_container,
        preferred_codec=(CODECS[args.codec][0] if _explicit_codec_set(argv) else None))
    line = format_negotiation_line(neg)
    print(line)
    tag = neg.codec
    container = neg.actual_container
    ext = f".{container}"
    codec_desc = next((desc for _tag, _ext, desc in CODECS.values()
                       if _tag.upper() == tag.upper()), f"{tag}（按设备协商）")
    print(f"[编码] {codec_desc}")
    if container != requested_container:
        print(f"[格式协商] 用户选择 {requested_container} 在本机不可用，已自动回落；"
              "文件扩展名按实际容器写。")

    # 默认落成"会话目录"形态（与 GUI 一致）：data/mono/<YYYYMMDD-HHMMSS>/clip.<ext>
    out = Path(args.out) if args.out else (
        DEFAULT_OUT_DIR / time.strftime("%Y%m%d-%H%M%S") / f"clip{ext}")
    if out.suffix.lower() != ext:
        out = out.with_suffix(ext)                          # 扩展名与实际容器对齐
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        # 相机已打开：先释放再退出，否则设备被本进程占着（MSMF 下尤其难恢复）。
        print(f"[错误] 输出目录不可用：{out.parent}（{exc}）")
        src.release()
        return 2

    fourcc = cv2.VideoWriter_fourcc(*tag)
    raw_writer = cv2.VideoWriter(str(out), fourcc, fps, (w, h))
    if not raw_writer.isOpened():
        print(f"[错误] 编码器 {tag}/{container.upper()} 打不开；"
              "换个 --container mkv 或 --codec mp4v 试试")
        raw_writer.release()
        src.release()
        return 1
    # 严格 1:1：队列满时 write() 阻塞（背压）而不丢帧 —— 元数据 `frames`
    # 与实际写入视频的帧数必须逐一对应（与 record_stereo 同一口径）。
    writer = _AsyncVideoWriter(raw_writer, maxsize=64, drop=False,
                               name="record-mono-writer")

    preview = not args.no_preview
    wins = WindowManager() if preview else None
    print(f"[输出] {out}")
    if args.duration > 0:
        print(f"[录制] {args.duration:g} 秒；倒计时 {args.countdown:g} 秒后开始")
    else:
        print(f"[录制] 按 q 停止；倒计时 {args.countdown:g} 秒后开始")

    # ---- 倒计时 + 正式录制：共用同一个 finally 保证任何退出路径都 release ----
    # 倒计时里相机 read 抛错 / 窗口回调出错以前会绕过 writer/src 的 release()，
    # 把设备占住并留下半截视频（2026-12-06 全链路审计）。
    frames = 0
    size_mismatch = False
    read_lost = False
    write_failed = False
    t_end = time.monotonic() + args.countdown
    last_preview = 0.0
    try:
        while time.monotonic() < t_end:
            ok, frame, _ts = src.read()
            if not ok or frame is None:
                time.sleep(0.002)           # 倒计时里没帧也别空转吃 CPU
                continue
            if preview and wins is not None:
                now = time.monotonic()
                if now - last_preview >= PREVIEW_EVERY_S:
                    last_preview = now
                    shown = _preview_frame(
                        frame, f"starting in {max(0.0, t_end - now):.1f}s",
                        (0, 200, 255))
                    wins.show(WINDOW, shown)
                    key = cv2.waitKey(1) & 0xFF
                    if wins.handle_key(WINDOW, key, shown):
                        continue
                    if key in (ord("q"), 27):
                        print("[取消] 倒计时里退出")
                        return 1

        # ---- 正式录制 ----
        t0 = time.monotonic()
        stop_at = t0 + args.duration if args.duration > 0 else None
        print("[录制] 开始")
        consecutive_fail = 0
        first_fail_t: float | None = None
        while True:
            ok, frame, ts = src.read()
            if not ok or frame is None:
                # 掉帧不致命，但一直读不到就是相机掉线/被占用：记清失败次数与
                # 持续时长，说人话后停下（以前 `duration=0` 时会无声死等）。
                now = time.monotonic()
                if now - t0 > 3.0 and frames == 0:
                    print("[错误] 3 秒内一帧都没拿到：相机可能被占用或后端不对")
                    read_lost = True
                    break
                consecutive_fail += 1
                if first_fail_t is None:
                    first_fail_t = now
                if (consecutive_fail >= 30
                        or now - first_fail_t >= 3.0):
                    print(f"[错误] 相机连续 {consecutive_fail} 次读不到帧"
                          f"（约 {now - first_fail_t:.1f} 秒）——可能掉线/被占用；"
                          f"已停止录制，保留已写的 {frames} 帧。")
                    read_lost = True
                    break
                time.sleep(0.002)
                continue
            consecutive_fail = 0
            first_fail_t = None
            # VideoWriter 对**尺寸不符的帧只丢弃 + 警告**，写出来是空视频而
            # `frames` 照样递增（run_realtime_stereo 里记着同一个坑）。相机
            # 改了 ROI/驱动回了别的档时，必须当场停，不能报“录完了”。
            fh, fw = frame.shape[:2]
            if (int(fw), int(fh)) != (w, h):
                print(f"[错误] 相机实际帧 {fw}x{fh} 与写入尺寸 {w}x{h} 不一致；"
                      "VideoWriter 会静默丢帧。请重开相机/把 --width/--height 设成实际档。")
                size_mismatch = True
                break
            try:
                writer.write(frame)
            except Exception as exc:                    # noqa: BLE001
                print(f"[错误] 写入视频失败：{exc}")
                write_failed = True
                break
            frames += 1
            if preview and wins is not None:
                now = time.monotonic()
                if now - last_preview >= PREVIEW_EVERY_S:
                    last_preview = now
                    el = now - t0
                    shown = _preview_frame(
                        frame, f"REC  {frames} f  {el:.1f}s", (0, 0, 255))
                    wins.show(WINDOW, shown)
                    key = cv2.waitKey(1) & 0xFF
                    if wins.handle_key(WINDOW, key, shown):
                        continue
                    if key in (ord("q"), 27):
                        print("[录制] 用户停止")
                        break
            if stop_at is not None and time.monotonic() >= stop_at:
                break
    finally:
        try:
            writer.close()          # 排空队列 -> 逐帧写完 -> 释放底层 writer
        finally:
            try:
                src.release()
            finally:
                if preview:
                    cv2.destroyAllWindows()

    # 后台写线程捕获的异常（写帧/释放失败）不能静默：明确报错并非 0 退出。
    if writer.error is not None and not write_failed:
        print(f"[错误] 写入视频失败：{writer.error}"
              f"（已写 {frames} 帧；视频不完整）")
        write_failed = True
    if write_failed:
        return 1

    elapsed = max(1e-6, time.monotonic() - t0)
    print(f"[完成] {frames} 帧，{elapsed:.1f} 秒，实测 {frames / elapsed:.1f} fps")
    try:
        exists = out.exists() and out.stat().st_size > 0
    except OSError:
        exists = False
    if exists:
        print(f"[完成] {out}（{out.stat().st_size / 1e6:.0f} MB）")
    else:
        print("[错误] 视频没写出来（文件不存在或为 0 字节）")
    if size_mismatch:
        print("[错误] 帧尺寸与写盘尺寸不一致：本次视频不完整，请勿用于分析；"
              "按上面的错误改 --width/--height 后重录。")
        return 1
    if frames == 0 or not exists:
        return 1

    # ---- 元数据：让这段视频能自证怎么拍的 ----
    meta = {
        "schema": "mono-take/1",
        "label": args.label,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "video": out.name,
        "codec": tag,
        "codec_desc": codec_desc,
        "requested_container": requested_container,
        "actual_container": container,
        "lossless": tag.upper() in LOSSLESS_CODECS,
        # 五个协商字段原样落盘：事后能复现"为什么录成了这个容器/编码器"。
        "format_negotiation": neg.as_dict(),
        "requested": {"width": args.width, "height": args.height, "fps": args.fps},
        "actual": {"width": w, "height": h, "fps": round(fps, 3),
                   "measured_fps": round(frames / elapsed, 3)},
        "frames": frames,
        "seconds": round(elapsed, 2),
        "camera": {"requested": args.camera, "index": index,
                   "backend": src.info.backend},
        # 设备**身份**（不只是角色名）。为什么非要有（2026-10-30）：单目深度
        # Z = f·D/(2r) 里的 f 来自另一次标定，而那份标定只能证明"当时叫 left"。
        # 如果中间换过相机（或 USB 重插后索引漂了），fx 就是错的，Z 会按同比例错，
        # 事后却查不出原因 —— 只写 {"requested":"left","index":0} 正是这个漏洞。
        # 取不到设备名时是空串，不抛（元数据不全不该让一趟采集白跑）。
        **cr.describe_identity(args.camera),
        "note": "只写相机原图，不含任何检测叠加层；可直接喂 apps/run_video.py",
    }
    if read_lost:
        meta["incomplete_reason"] = "录制中途相机连续读不到帧（掉线/被占用）"
    meta_path = out.with_suffix(out.suffix + ".json")
    try:
        # 原子写 + 允许 NaN：相机上报的 fps 偶尔是 NaN，写成半截 JSON 会让
        # 整段视频“无出身”。原语义（含 NaN）保持不变，只换落盘方式。
        atomic_write_json(meta_path, meta)
        print(f"[元数据] {meta_path}")
    except (OSError, TypeError, ValueError) as exc:
        print(f"[警告] 元数据写不进：{exc}（视频本身已录完，仍可用）")

    if read_lost:
        print("[警告] 本次录制因相机读不到帧而提前结束（保留已写帧）；"
              "请检查相机连接/占用后重录，不要把它当作完整素材。")
        return 1
    print()
    print("下一步：")
    # 0.0216 m（21.6 mm）是**有效直径**（名义 25 mm，检测器半径偏小 13.6%，run_video 按米收），别改成 25 或 21.6 —— 见交接文档 §35.2
    print(f"  python apps/run_video.py {out} --ball-diameter 0.0216")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
