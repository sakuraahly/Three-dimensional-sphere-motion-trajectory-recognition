"""实时摄像头：检测球体 -> 标记轨迹 -> 预测未来轨迹。

用法示例::

    conda activate myenv
    python apps/run_realtime.py                     # 默认摄像头，融合检测
    python apps/run_realtime.py --method color --preset orange_ball
    python apps/run_realtime.py --camera 1 --width 2560 --height 1440 --fps 24
    python apps/run_realtime.py --record outputs/videos/session.mp4

快捷键：
    q / ESC  退出
    r        重置轨迹（球飞出去以后按一下重新开始）
    s        保存当前标注帧 + 当前配置
    p        开/关轨迹预测
    m        开/关掩膜小窗（调阈值时看这个）
    3        开/关三维视图小面板
    c        在 color / hough / motion / fusion 之间切换检测方法
    v        开始/停止录制
    空格     暂停/继续
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path

# 允许直接 python apps/xxx.py 运行（把项目根目录加进搜索路径）
# --- 让脚本在任意目录深度都能找到项目根 ---
ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import time

import cv2
import numpy as np

from sphere_tracker import camera_registry as cr
from sphere_tracker import video_profiles
from sphere_tracker.config import AppConfig, ColorConfig, load_config, save_config
from sphere_tracker.detectors import build_detector
from sphere_tracker.plugins import names as method_names   # 按键轮换检测方法要用
from sphere_tracker.pipeline import SpherePipeline
from sphere_tracker.sources import (
    INDEX_BACKEND,
    CameraSource,
    LatestFrameCamera,
    quiet_repeated_grab_warnings,
)
from sphere_tracker.stats import FramePump, Health
from apps._common import (add_mono_pipeline_args, apply_mono_calibration,
                          ensure_utf8_stdio, log_environment, setup_logging)
from apps._window import WindowManager

_log = logging.getLogger("realtime")


def _describe(info) -> str:
    """把 `SourceInfo` 说成一行。

    **为什么不用 `stereo.pair_source.describe_info`**：那是双目模块的函数，
    而实时检测是**单目** app。为了打一行日志去 import 双目模块，
    会造出 `apps → stereo` 的依赖（分层上 stereo 在 apps 下面，
    但单目这条链本来就与双目无关）。几个字段直接格式化更干净。
    """
    bits = [f"{info.width}x{info.height}"]
    if info.fps and info.fps > 0:
        bits.append(f"{info.fps:.1f} fps")
    if info.backend:
        bits.append(f"后端 {info.backend}")
    if info.kind:
        bits.append(info.kind)
    return "，".join(bits)

WINDOW = "sphere tracker (real-time)"
#: 显示节流到 ~30 Hz。`pipe.process()` 仍**每帧**跑（500+ FPS 的处理能力不受影响），
#: 但 `pipe.render` / WindowManager.show / `cv2.waitKey` 是同步 GDI 开销，每帧都做
#: 会把主循环拖到 ~30 fps。按键轮询在节流点做，30 Hz 对人工反应足够快。
PREVIEW_EVERY_S = 1.0 / 30.0
# 按 'c' 轮换检测方法：**顺序与可选项都取自注册表**（R7）。
# 这里原来是手写 6 项（漏了 specular），于是"能按 c 切到的"与"--method 能写的"不一致。
METHOD_CYCLE = method_names("detector")


def __getattr__(name: str):
    """按需暴露共享的 `_AsyncVideoWriter`（延迟 import，保持启动轻量）。"""
    if name == "_AsyncVideoWriter":
        from apps.record_stereo import _AsyncVideoWriter
        return _AsyncVideoWriter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _finish_recording_writer(writer) -> tuple[BaseException | None, int]:
    """关闭录制用的 `_AsyncVideoWriter`，返回 `(error, dropped_frames)`；绝不抛。

    后台写线程必须排空并等内层 writer.release()（moov atom 落盘）完成，
    否则停止录制后视频可能打不开。错误 / 丢帧由调用方决定怎么呈现。
    """
    if writer is None:
        return None, 0
    close_exc: BaseException | None = None
    try:
        writer.close()
    except BaseException as exc:                        # noqa: BLE001
        close_exc = exc
    err = getattr(writer, "error", None) or close_exc
    try:
        dropped = int(getattr(writer, "dropped_frames", 0) or 0)
    except (TypeError, ValueError):
        dropped = 0
    return err, dropped


def _close_recording_writer(writer) -> None:
    """去初始化 + 报告实时录制的写入错误与丢帧（drop=True 时可能发生）。"""
    err, dropped = _finish_recording_writer(writer)
    if err is not None:
        print(f"[警告] 录制写入/关闭失败：{err}")
        _log.warning("录制写入/关闭失败：%s", err)
    if dropped > 0:
        print(f"[提示] 录制期间因写盘跟不上丢弃 {dropped} 帧（实时跟踪不阻塞）")
        _log.warning("录制丢帧 %d 帧（drop=True）", dropped)


class _CliParser(argparse.ArgumentParser):
    """命令行参数错误统一给中文前缀，退出码仍为 2。"""

    def error(self, message):
        self.print_usage(sys.stderr)
        print(f"[参数错误] {message}", file=sys.stderr)
        raise SystemExit(2)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = _CliParser(description="实时球体轨迹识别与预测")
    p.add_argument("--camera", default=None,
                   help="摄像头：索引(0) / 角色名(main，查 config/cameras.json)；"
                        "默认自动挑最优（优先外接、避开内置/红外、非全黑）")
    p.add_argument("--width", type=int, default=video_profiles.DEFAULT.width,
                   help=f"采集宽度（默认档 {video_profiles.DEFAULT.label}）")
    p.add_argument("--height", type=int, default=video_profiles.DEFAULT.height,
                   help=f"采集高度（默认档 {video_profiles.DEFAULT.label}）")
    p.add_argument("--fps", type=video_profiles.fps_type,
                   default=video_profiles.DEFAULT_FPS,
                   help=f"相机采集帧率（默认 {video_profiles.DEFAULT_FPS}，"
                        "可填小数，如 29.97）。"
                        "1440p 全尺寸写盘约 24fps；"
                        "FOV 对齐后写盘 1718x972 时 30fps 实测稳定")
    # 八个流水线参数与 `run_video.py` **同源**（`apps/_common.py`）：
    # --config / --method / --preset / --ball-diameter / --focal /
    # --predict / --horizon / --gravity-fit。原来这边是"全的"、离线那边是"残的"，
    # 两边说明对不上；见该函数的 docstring。
    add_mono_pipeline_args(p)
    p.add_argument(
        "--save-config", default="config/sphere_config.json", help="配置保存路径"
    )
    p.add_argument("--no-3d", action="store_true", help="关闭三维估计")
    p.add_argument("--record", default=None, help="把标注后的画面录制成 mp4")
    p.add_argument("--scale", type=float, default=1.0, help="显示缩放（放大整张图，>1 才用）")
    # ---- 显示分辨率：流畅度的**最大单项**（2026-10-14 实测）----
    #
    # `cv2.imshow` 把 1920x1080 的图缩进窗口显示，实测要 **17.74 ms**；
    # 而先把图 resize 到 960x540 再 imshow 只要 **1.84 ms**（便宜 9.6 倍）。
    # 也就是说每秒最多 56 帧是**花在缩放上**的，而这件事我们自己做只要 0.55 ms。
    #
    # 默认 960：1280 也顺（11.7ms），但 960 在"看得清"和"顺"之间更稳。
    # 想看原生细节就用 `--display-width 0`（= 不缩，回到旧行为）。
    p.add_argument("--display-width", type=int, default=960,
                   help="显示图宽度（像素）。默认 960，明显更顺；0 = 不缩放（原生分辨率）")
    p.add_argument("--log-every", type=float, default=5.0,
                   help="每隔几秒往日志写一行健康度（0 = 不写）")
    # ---- 检测分辨率：真实纹理下这是**唯一有效**的提速杠杆 ----
    #
    # 实测（1080p，书架那种真实纹理）：color 17.8ms、hough **4384.9ms**、
    # fusion **3740.5ms**。而同样的画面若是纯色合成图，hough 只要 132ms ——
    # HoughCircles 的 Canny 边缘一多，累加器搜索就是指数级的。
    #
    # 默认 0 = 不缩（保持既有精度，不悄悄改变行为）。
    # 想跑 fusion/hough 就**必须**开这个，否则 3.7 秒一帧。
    p.add_argument("--detect-width", type=int, default=0,
                   help="检测跑在多宽的图上（0=原始分辨率）。fusion/hough 在真实"
                        "纹理下要几秒一帧，给 960 会快一个量级")
    p.add_argument("--no-roi", action="store_true",
                   help="关闭自适应 ROI 跟踪（默认开：跟踪稳定后只在球附近检测，"
                        "0 检出自动回退整帧）")
    args = p.parse_args(argv)
    # 数值参数先于开相机校验：nan/inf/0/负数会让采集、缩放、预测或日志节流
    # 静默失效或中途抛异常；参数错应当是干净的退出码 2（不是 traceback）。
    if args.width <= 0 or args.height <= 0:
        p.error(f"--width/--height 必须是正整数（收到 {args.width}x{args.height}）")
    if not math.isfinite(args.fps) or args.fps <= 0:
        p.error(f"--fps 必须是有限正数（收到 {args.fps!r}）")
    if args.ball_diameter is not None and (
            not math.isfinite(args.ball_diameter) or args.ball_diameter <= 0):
        p.error(f"--ball-diameter 必须是有限正数（米），收到 {args.ball_diameter!r}")
    if args.horizon is not None and (
            not math.isfinite(args.horizon) or args.horizon <= 0):
        p.error(f"--horizon 必须是有限正数（秒），收到 {args.horizon!r}")
    if not math.isfinite(args.scale) or args.scale <= 0:
        p.error(f"--scale 必须是有限正数，收到 {args.scale!r}")
    if args.display_width < 0:
        p.error(f"--display-width 不能是负数（0=不缩放），收到 {args.display_width}")
    if args.detect_width < 0:
        p.error(f"--detect-width 不能是负数（0=原始分辨率），收到 {args.detect_width}")
    if not math.isfinite(args.log_every) or args.log_every < 0:
        p.error(f"--log-every 必须是有限非负数（0=不写），收到 {args.log_every!r}")
    return args


def build_config(args: argparse.Namespace) -> AppConfig:
    cfg = load_config(args.config) if args.config else AppConfig()
    if args.method:
        cfg.detector.method = args.method
    if args.preset:
        cfg.detector.color = ColorConfig.preset(args.preset)
    if args.ball_diameter is not None:
        cfg.camera.ball_diameter_m = args.ball_diameter
    # 内参：标定文件（含畸变）优先，--focal 再覆盖；**来源每次都打印**
    print(f"[{apply_mono_calibration(cfg, args)}]")
    if args.horizon is not None:
        cfg.predict.horizon_s = args.horizon
    if args.predict:
        cfg.predict.method = args.predict
    if args.gravity_fit:
        cfg.predict.use_gravity = True
    if args.no_3d:
        cfg.camera.enable_3d = False
    cfg.viz.scale = args.scale
    return cfg


def main(argv: list[str] | None = None) -> int:
    ensure_utf8_stdio()
    quiet_repeated_grab_warnings()
    args = parse_args(argv)
    try:
        cfg = build_config(args)
    except (OSError, ValueError) as exc:
        print(f"[错误] 配置文件不可用：{args.config}")
        print(f"       原因：{exc}")
        return 2

    # ---- 日志：实时检测过去**一份都不落盘**（2026-10-14 升级）----
    #
    # 其它 app 都调了 `setup_logging`，只有实时检测没有 —— 只有终端输出，
    # 进程一退就全没了。而"卡顿 / 丢帧 / 相机掉线"这类问题恰恰是**过后才想查**的：
    # 用户看到的是"卡"，真正的数字（cap / loop / detect / drop / age / skew）
    # 必须留下来才能定位，否则只能靠重跑一次复现。
    #
    # 级别分工沿用 `_common.setup_logging`：文件收 DEBUG（每帧都留），终端只 INFO。
    log_path = setup_logging("realtime")
    log_environment(_log)
    print(f"日志：{log_path}")

    from sphere_tracker.sources import open_camera_arg

    arg = args.camera
    try:
        # 统一走 open_camera_arg：同时支持索引 / OpenCV 角色 / GenTL 工业相机角色 / auto。
        # OpenCV 路径仍固定 INDEX_BACKEND（MSMF），防止编号漂移。
        src = open_camera_arg(
            arg, width=args.width, height=args.height, fps=args.fps,
            backend=INDEX_BACKEND,
        )
    except RuntimeError as exc:
        print(f"[错误] {exc}")
        return 1
    index = getattr(src, "index", arg or "auto")

    info = src.info
    # 窗口管理器**要在打印提示之前就建好** —— 提示语里要用它的按键说明。
    # （第一版把它建在下面 `pipe = ...` 旁边，于是这行提示引用了还没赋值的
    #  `wins`，`UnboundLocalError`。冒烟跑一遍才发现，静态检查看不出来。）
    # 全链路审计：src 已打开但主 try 还在下面。这段窗口里 WindowManager /
    # SpherePipeline 构造失败会绕过 finally、把相机占住（2026-12-06）。
    try:
        wins = WindowManager()
    except BaseException:                                   # noqa: BLE001
        src.release()
        raise
    print(
        f"摄像头 {index} 已打开：{info.width}x{info.height} @ {info.fps:.1f} fps（后端 {info.backend}）"
    )
    print(
        f"检测方法：{cfg.detector.method}    预测：{cfg.predict.method}  视野 {cfg.predict.horizon_s}s"
    )
    print("提示：按 c 切换检测方法，按 m 看掩膜，按 s 存快照，"
          f"{wins.fullscreen_hint()}，按 q 退出。")

    try:
        # 与离线 `run_video` 同一套算法：亚像素半径细化 + 帧层半径门在
        # `SpherePipeline.process()` 内部用同一张 gray 完成，HUD 显示过门
        # 半径，不再拿粗糙检测框半径误算深度（2026-12-06 实时/离线统一）。
        pipe = SpherePipeline(cfg, enable_subpixel_refine=True)
    except BaseException:                                   # noqa: BLE001
        src.release()
        cv2.destroyAllWindows()
        raise
    if args.detect_width:
        pipe.set_detect_width(args.detect_width)
        print(f"检测跑在 {args.detect_width}px 宽的图上（坐标会自动换算回原图）。"
              f"\\n  代价：小目标的定位精度会下降；换来的是 hough/fusion 从几秒一帧"
              f"降到可用的量级。")
    pipe.set_roi_tracking(not args.no_roi)
    if not args.no_roi:
        print("自适应 ROI 跟踪：开（跟踪稳定后只在球附近检测，0 检出自动回退整帧；"
              "--no-roi 可关）")
    # 实际类型是 apps.record_stereo._AsyncVideoWriter（drop=True：实时录制优先
    # 保跟踪循环不被磁盘拖住）；writer 在第一帧真正要写时懒开。
    writer = None
    recording = False
    paused = False
    last_frame: np.ndarray | None = None
    last_vis: np.ndarray | None = None
    frame_times: list[float] = []

    # ── 采集侧：改成后台线程 + 记健康度 ────────────────────────────────────
    #
    # **为什么不再在主循环里直接 `src.read()`**：
    # 直接读的话，"相机只给了 15 fps" 与 "我们处理得慢所以只跑 15 fps"
    # 在画面上完全一样，优化方向只能靠猜；而且相机掉线时 `read()` 返回空，
    # 主循环只是 `continue` —— **画面冻住但程序照跑**。
    #
    # `LatestFrameCamera` 把采集挪到自己的线程，于是能分别回答：
    #   采集给了多少帧（cap）、我们处理了多少帧（loop）、
    #   有没有帧被覆盖掉（dropped）、当前这帧是多久以前抓的（age）、
    #   以及**采集是不是已经停住**（stalled）。
    try:
        cam_thread = LatestFrameCamera(src)
        health = Health()
        pump = FramePump(cam_thread, health, stalled_after_s=1.0)
        t_start = time.perf_counter()
    except BaseException:                                   # noqa: BLE001
        # 采集线程都还没起来：先释放相机，别把设备占住。
        try:
            src.release()
        except Exception:                                   # noqa: BLE001
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:                                   # noqa: BLE001
            pass
        raise
    _log.info("相机 %s 已打开：%s", index, _describe(info))
    _log.info("检测方法 %s；显示宽度 %s；预测 %s",
              cfg.detector.method,
              args.display_width or f"{info.width}（不缩放）", cfg.predict.method)
    print("采集已在后台线程运行（HUD 会分别显示 cap / loop / detect）")
    if args.display_width:
        print(f"显示按 {args.display_width}px 宽输出 —— 实测这一步把显示耗时"
              f"从 ~17.7ms 降到 ~1.8ms（这是流畅度最大的一项）")

    # ---- 周期性健康度进日志（本次升级的重点）----
    #
    # 原来实时检测**一份日志都不落盘**（其它 app 都调 setup_logging，只有它没有）：
    # 进程一退，"当时到底多少帧、丢了多少帧、检测多慢"就全没了。
    # 而"卡顿"恰恰是**过后才想查**的问题 —— 用户看到的只是"卡"，
    # 真正的数字（cap / loop / detect / drop / age）必须留下来才能定位。
    next_report = time.perf_counter() + max(args.log_every, 0.0)

    def _report_health(force: bool = False) -> None:
        """写一行健康度到日志（`--log-every 0` 可关，force 用于收尾）。"""
        nonlocal next_report
        if args.log_every <= 0 and not force:
            return
        now = time.perf_counter()
        if not force and now < next_report:
            return
        next_report = now + args.log_every
        _log.info("健康度 %s", health.summary_line())
        # 掉帧比例明显时**顺带说一句人话**：光看 drop 3 不知道严重不严重
        if health.drop_rate > 0.25 and health.processed_frames > 30:
            _log.warning(
                "丢帧 %.0f%%（采集 %.1f fps，主循环只有 %.1f fps）——"
                "画面会顿。可调小窗口或 --display-width，或换更快的方法（color）",
                health.drop_rate * 100, health.capture_fps, health.loop_fps)

    last_ui = 0.0
    last_result = None
    # 录制路径 / 帧率：writer 在**第一帧真正要写**时按 `rec_vis` 的实际尺寸懒开
    # （以前用 960 显示小图尺寸开 writer、却写全分辨率 rec_vis，VideoWriter
    # 对尺寸不符只静默丢弃 → 录出来是空视频）。
    rec_path: str | None = None
    rec_fps = 30.0
    stalled_since = 0.0
    stall_reported = False
    try:
        while True:
            if not paused:
                got = pump.next()
                if got.frame is None or not got.is_new:
                    # 相机停住要说清（不是静默冻结）：连续 3 秒没有新帧就报一次，
                    # 有新帧后明确说恢复；`health.frame_age_ms` 也会继续增长。
                    now_st = time.perf_counter()
                    if got.stalled:
                        if stalled_since <= 0.0:
                            stalled_since = now_st
                        if (not stall_reported) and now_st - stalled_since >= 3.0:
                            stall_reported = True
                            _log.warning("相机 %.0f 秒没有新帧（stalled）：检查 USB / 占用 / 曝光",
                                         now_st - stalled_since)
                            print(f"[警告] 相机 {now_st - stalled_since:.0f} 秒没有新帧"
                                  "（采集停住）—— 检查 USB 连接/设备占用")
                    else:
                        stalled_since = 0.0
                    # 没有新帧：睡一下让出 CPU。"等多久"是这里的策略，
                    # `FramePump` 刻意不管（带上时序就难测了）。
                    time.sleep(0.002)
                else:
                    frame = got.frame
                    if stall_reported:
                        stall_reported = False
                        stalled_since = 0.0
                        _log.info("相机恢复出帧（此前停住已上报）")
                        print("[提示] 相机恢复出帧")
                    t0 = time.perf_counter()
                    # 时间轴用**这一帧被采到的时刻**，不是"我开始处理它的时刻"（2026-10-27）。
                    # 两者差 = 处理延迟：用它当 t 会让整条轴随负载后移且抖动，
                    # 而预测器吃的就是这条轴（交接文档 §P0-1：滞后 1 帧 → 三维误差 440 mm）。
                    # `got.frame_t` 由采集线程在 `read()` 返回时就记下；源没给（=0）才退回旧口径。
                    t_frame = (got.frame_t - t_start) if got.frame_t > 0 \
                        else (time.perf_counter() - t_start)
                    result = pipe.process(frame, t_frame)
                    result.stalled = got.stalled
                    # ---- 逐帧 DEBUG 记录（**只有文件收**，终端不受影响）----
                    #
                    # 为什么值得每帧写一行：事后想回答的问题几乎都是逐帧量的 ——
                    # "球在第几帧丢的""丢那一下检测耗时是不是飙了""坐标是不是跳了"。
                    # 只在 INFO 记汇总的话，这些**永远查不出来**，只能重跑一次复现
                    # （而现场往往已经变了）。`_common.setup_logging` 的分工就是
                    # 文件收 DEBUG、终端只 INFO，所以这里写 DEBUG 不会刷屏。
                    # 500 fps 下每帧都拼一串 f-string 是白付的：只在真的要写时构造。
                    if _log.isEnabledFor(logging.DEBUG):
                        det = result.detection
                        _log.debug(
                            "帧 %d  seq=%s  detect %.1fms  found=%s  r=%s  c=(%s,%s)  "
                            "trail=%d  age=%.1fms  stalled=%s",
                            health.processed_frames,
                            getattr(got, "seq", "?"),
                            result.detect_ms,
                            det is not None,
                            f"{det.radius:.1f}" if det is not None else "-",
                            f"{det.center[0]:.0f}" if det is not None else "-",
                            f"{det.center[1]:.0f}" if det is not None else "-",
                            len(result.trail or ()),
                            health.frame_age_ms,
                            got.stalled,
                        )
                    process_ms = (time.perf_counter() - t0) * 1000.0
                    frame_times.append(process_ms / 1000.0)
                    if len(frame_times) > 60:
                        frame_times.pop(0)
                    health.end_frame(detect_ms=result.detect_ms, track_ms=0.0, render_ms=0.0,
                                     process_ms=process_ms)
                    last_frame = frame
                    last_result = result
                    if recording:
                        # ⚠️ 录制**不能**录那张 960 的小图 —— 显示要小（省 imshow 开销），
                        # 但存档要好。所以录制时按原始分辨率另渲一张（只有录制才付这份钱）。
                        # 录制必须**逐帧**写：显示节流到 30 Hz 不等于视频只能录 30 fps。
                        rec_vis = pipe.render(frame, result, health=health,
                                              render_scale=1.0)
                        if writer is None and rec_path is not None:
                            try:
                                Path(rec_path).parent.mkdir(
                                    parents=True, exist_ok=True)
                                h, w = rec_vis.shape[:2]
                                raw_writer = cv2.VideoWriter(
                                    rec_path, cv2.VideoWriter.fourcc(*"mp4v"),
                                    rec_fps, (w, h))
                                if not raw_writer.isOpened():
                                    raw_writer.release()
                                    recording = False
                                    print(f"录制失败（编码器不可用）：{rec_path}")
                                    _log.warning("录制失败：编码器不可用 %s", rec_path)
                                    rec_path = None
                                else:
                                    from apps.record_stereo import _AsyncVideoWriter
                                    writer = _AsyncVideoWriter(
                                        raw_writer, drop=True,
                                        name="realtime-record")
                            except Exception as exc:        # noqa: BLE001
                                writer = None
                                recording = False
                                print(f"录制打不开：{rec_path}（{exc}）")
                                _log.warning("录制打不开 %s：%s", rec_path, exc)
                                rec_path = None
                        if recording and writer is not None:
                            try:
                                writer.write(rec_vis)
                            except Exception as exc:        # noqa: BLE001
                                _log.warning("录制写帧失败：%s", exc)
                                print(f"[警告] 录制写帧失败，已停止录制：{exc}")
                                recording = False
                                try:
                                    writer.close()
                                except Exception:           # noqa: BLE001
                                    pass
                                writer = None
                                rec_path = None
            else:
                # 暂停：不读新帧、不检测，10 ms 轮询一次按键即可，别空转吃满 CPU。
                time.sleep(0.01)

            # ---- UI 节流：render / show / waitKey 只在 ~30 Hz 做 ----
            now = time.perf_counter()
            if now - last_ui >= PREVIEW_EVERY_S:
                last_ui = now
                if not paused and last_result is not None and last_frame is not None:
                    vis = pipe.render(last_frame, last_result, health=health,
                                      display_width=args.display_width)
                    last_vis = vis
                else:
                    vis = (
                        last_vis
                        if last_vis is not None
                        else np.zeros((480, 640, 3), np.uint8)
                    )
                wins.show(WINDOW, vis)
                key = cv2.waitKey(1) & 0xFF
                # 全屏相关的键先处理：Esc 在全屏时是退出全屏，只有不在全屏时
                # 才轮到下面的退出程序。否则用户全屏之后一按 Esc 就把程序关了。
                if wins.handle_key(WINDOW, key, vis):
                    continue
                _report_health()

                if key in (ord("q"), 27):
                    _log.info("用户按 q 退出")
                    break
                if key == ord(" "):
                    paused = not paused
                    print("已暂停" if paused else "继续")
                    _log.info("用户%s", "暂停" if paused else "继续")
                elif key == ord("r"):
                    pipe.reset()
                    print("轨迹已重置")
                    _log.info("用户重置轨迹")
                elif key == ord("p"):
                    cfg.predict.enable = not cfg.predict.enable
                    print(f"预测：{'开' if cfg.predict.enable else '关'}")
                    _log.info("用户切换预测：%s", cfg.predict.enable)
                elif key == ord("m"):
                    cfg.viz.show_mask = not cfg.viz.show_mask
                    _log.info("用户切换掩膜显示：%s", cfg.viz.show_mask)
                elif key == ord("3"):
                    cfg.viz.show_axes_3d = not cfg.viz.show_axes_3d
                    _log.info("用户切换三维坐标轴：%s", cfg.viz.show_axes_3d)
                elif key == ord("c"):
                    i = (
                        METHOD_CYCLE.index(cfg.detector.method)
                        if cfg.detector.method in METHOD_CYCLE
                        else 0
                    )
                    cfg.detector.method = METHOD_CYCLE[(i + 1) % len(METHOD_CYCLE)]
                    pipe.detector = build_detector(cfg.detector)
                    print(f"检测方法切换为：{cfg.detector.method}")
                    _log.info("用户切换检测方法为 %s", cfg.detector.method)
                elif key == ord("s"):
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    try:
                        out_dir = ROOT / "outputs" / "images"
                        out_dir.mkdir(parents=True, exist_ok=True)
                        if last_frame is not None and last_vis is not None:
                            cv2.imwrite(str(out_dir / f"snapshot_{stamp}.png"), last_vis)
                            cv2.imwrite(str(out_dir / f"raw_{stamp}.png"), last_frame)
                            print(f"已保存快照：outputs/images/snapshot_{stamp}.png")
                            _log.info("用户保存快照 %s", stamp)
                        save_config(cfg, args.save_config)
                        print(f"配置已保存：{args.save_config}")
                    except (OSError, ValueError, TypeError, cv2.error) as exc:
                        print(f"[警告] 保存快照/配置失败：{exc}")
                        _log.warning("保存快照/配置失败：%s", exc)
                elif key == ord("v"):
                    if not recording:
                        path = args.record or str(
                            ROOT
                            / "outputs"
                            / "videos"
                            / f"session_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
                        )
                        rec_path = path
                        rec_fps = float(
                            src.info.fps
                            if (src.info.fps and src.info.fps > 1.0) else 30.0
                        )
                        # writer 延迟到第一帧（知道 rec_vis 真实尺寸后）再开。
                        recording = True
                        print(f"开始录制：{path}")
                        _log.info("开始录制：%s", path)
                    else:
                        recording = False
                        if writer is not None:
                            _close_recording_writer(writer)
                            writer = None
                        rec_path = None
                        print("录制已停止")
                        _log.info("录制已停止")
    finally:
        # 先停采集线程再放相机 —— 反了的话采集线程会在已释放的源上继续 read
        try:
            cam_thread._stop = True
            cam_thread._thread.join(timeout=1.0)
        except Exception as exc:                            # noqa: BLE001
            _log.warning("停止采集线程失败：%s", exc)
        if writer is not None:
            try:
                _close_recording_writer(writer)
            except Exception as exc:                        # noqa: BLE001
                _log.warning("释放录制 writer 失败：%s", exc)
            writer = None
        try:
            src.release()
        except Exception as exc:                            # noqa: BLE001
            _log.warning("释放相机失败：%s", exc)
        try:
            cv2.destroyAllWindows()
        except Exception:                                   # noqa: BLE001
            pass
        if frame_times:
            avg = sum(frame_times) / len(frame_times)
            if avg > 0:
                print(
                    f"平均每帧处理耗时 {avg * 1000:.1f} ms（约 {1.0 / avg:.1f} FPS 的处理能力）"
                )
                _log.info("平均每帧处理耗时 %.1f ms（约 %.1f FPS 的处理能力）",
                          avg * 1000, 1.0 / avg)
        # 结尾把三个口径一起打出来：cap 与 loop 差得远 = 瓶颈在检测，不是相机
        print(f"本次运行健康度：{health.summary_line()}")
        _report_health(force=True)
        _log.info("运行结束。本次健康度 %s", health.summary_line())
        # 收尾时把完整快照也落一份 —— 事后想画曲线/比对两次运行就不必再解析文本
        try:
            import json
            _log.info("健康度快照 %s", json.dumps(health.to_dict(), ensure_ascii=False))
        except Exception as exc:                              # noqa: BLE001
            _log.warning("健康度快照写不了：%s", exc)
        if health.dropped_frames:
            print(f"  其中 {health.dropped_frames} 帧在取走前被覆盖 —— "
                  f"说明主循环跟不上采集，看的是跳帧后的画面")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
