"""视频源：摄像头 / 视频文件 / 单张图片。

三种源登记为 `source` 插件（`camera` / `file` / `images`，默认 `camera`），
`open_source()` 是**唯一**装配口；`stereo/pair_source.py` 与
`apps/tools/capture_board.py` 都委托它，不各写一份类型判定。

Windows 上打开摄像头的坑都在这里处理掉了：
  - 后端优先级 DSHOW -> MSMF -> 默认；
  - 设置 MJPG 才能拿到高分辨率高帧率（很多摄像头默认 YUY2 只能 5-10 fps）；
  - BUFFERSIZE=1 降低延迟（否则你看到的是几百毫秒前的画面）。
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import video_profiles
from .plugins import register, resolve

#: 模块导入时的真实 OpenCV 类（测试会把 `cv2.VideoCapture` 换成假工厂；
#: 用它区分「真实 3 参数打开已应用属性」与「替身需要补调 cap.set」）。
_REAL_VIDEO_CAPTURE = cv2.VideoCapture

#: 本机 OpenCV 的 MSMF 后端在 3 参数 `VideoCapture(index, api, params)` 里
#: 对 `CAP_PROP_OPEN_TIMEOUT_MSEC`（53）/ `READ_TIMEOUT_MSEC`（54）会报
#: "can't set property 53" 并让整次打开失败（实测 OpenCV 5.0 MSMF）。首次
#: 探测失败后记住结果，后续直接用不含这两个属性的 3 参数打开，避免反复报错/重试。
_MSMF_TIMEOUT_PARAMS_SUPPORTED: bool | None = None
#: 同理：OpenCV 5.0 MSMF 在 openFinalize 里连 FOURCC 等属性也可能拒收
#: （实测 "can't set property 6"）。首次失败后记住，真实后端直接回退 2 参数 + set。
_MSMF_OPEN_PARAMS_SUPPORTED: bool | None = None

WINDOWS_BACKENDS = [
    ("DSHOW", cv2.CAP_DSHOW),
    ("MSMF", cv2.CAP_MSMF),
    ("ANY", cv2.CAP_ANY),
]

# 「这一帧是不是全黑/全平」的判据 —— **全项目唯一的答案在这里**。
#
# 语义：帧的灰度标准差 ≤ 这个数，就认为它没有可用信息（拔线、驱动刚起来、
# 曝光还没稳定时会是这种帧），此时**不当作有效帧**。
#
# 为什么要有这个常量：这个 `1.0` 原本在**两个层、6 处**各写了一遍
# （`sources.py` 5 处 + `apps/tools/camera_quality.py` 1 处）。
# 改一处忘一处不会有任何提示，而它决定了"这帧算不算数"。
BLACK_FRAME_STD = 1.0

#: MSMF 在「采集会话失效」时给出的错误码。
#:
#: `-2147483638` = `MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED`：
#: Media Foundation 认为这个采集会话已经失效，于是每次 `grab` 都失败。
#: **设备本身仍在系统里**（`cameras.py list` 看得见、能"打开成功"），
#: 所以它的表现是「能打开、却没画面」——最容易被人当成"相机坏了"的那一种。
#:
#: ⚠ 2026-11-05 实测（aoni right），把几种归因分清楚了：
#:     · 报这个码时 `bench` 逐台单独开也拿不到帧 → 不是"被 left 拖累"
#:     · 同型号的 left 只要 1.0–1.2 s            → 不是"这型号就慢"
#:     · 两台在同一控制器、同一根 Hub            → 不是 USB 带宽
#:     · **物理拔插一次后立刻恢复**（1.2 / 1.6 s，与 left 同水平）
#:   ⇒ 它是**会话状态坏了**，不是相机坏了、不是带宽、也不该先怀疑"被独占"。
#:   拔插重建会话是最省事也最有效的一条，所以它排在下一步的第一位。
MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED = -2147483638


def explain_grab_error(
    code: int = MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED,
) -> str:
    """把一个抓帧错误码翻译成「含义 + 一条下一步」（纯函数，不碰设备）。

    为什么需要它：这些码只会以 WARN 的形式出现在 OpenCV 日志里，而
    `quiet_repeated_grab_warnings()` 为了不被每 10 秒一条的刷屏**又把它静音了**
    —— 于是用户在**两处**都看不到。只把数字丢给用户等于没说：数字本身没有含义。

    「一条下一步」是刻意的：以前这里罗列 4 条可能原因，读者无法判断是哪一条，
    等于把排查工作又推回给用户。真要再往下试，报错正文里另有顺序。
    """
    if code == MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED:
        return (
            f"{code} = MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED\n"
            "含义：这台相机的采集会话已经失效 —— 设备仍在系统里、能枚举、能「打开成功」，\n"
            "      但那条会话不再接受抓帧，所以每一帧都失败。**不是相机坏了。**\n"
            "下一步（只做这一条）：把这台相机**物理拔插**一次（优先换个直插机身的口），\n"
            "      再重跑。2026-11-05 实测：拔插后 1.2–1.6 s 出图，与正常那台同水平。\n"
            "      拔插仍不行，才轮到「占用」这一类：**也包括你自己开的第二个本程序窗口**\n"
            "      （识别/诊断/标定各开一个就会这样），或 QQ/微信/会议占着；再查线/口。\n"
        )
    return (f"错误码 {code}（本程序只翻译 "
            f"{MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED} = "
            f"MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED，其余请查 OpenCV/MF 文档）")


# ---------------------------------------------------------------------------
# 「用编号开相机」必须配哪个后端 —— 全项目唯一的答案在这里
# ---------------------------------------------------------------------------
#
# 背景：`camera_registry.list_devices()` 给出的编号来自 **Windows PnP 枚举**，
# 而 `cv2.VideoCapture(index, backend)` 用的是**各后端自己的枚举**。两者不是同一套。
#
# 本机实测（同一时刻、同一批设备；用户盖住了内置相机，它在哪一路全黑就是哪一路）：
#
#     PnP   : 0=aoni  1=aoni  2=内置(黑)  3=内置红外
#     DSHOW : 0=aoni  1=内置(黑)  2=aoni  3=打不开     ← 与 PnP **错位**
#     MSMF  : 0=aoni  1=aoni  2=内置(黑)  3=打不开     ← 与 PnP **一致**
#
# 所以：**凡是拿 list_devices() / 角色解析出来的编号去开相机，都必须用 MSMF**，
# 否则编号指向的是另一台相机 —— 而且是静默的：预览窗口有画面、标签有名字，
# 只是名字和画面对不上。踩过两次：
#   1. 标定把 `right` 开成了笔记本内置（用户盖住了它，画面全黑，像相机坏了）；
#   2. `cameras.py identify` 里用户看着 A 的画面按 r，配置记到了 B 上。
#
# 用编号的地方都要引用这个常量，不要再各写各的 —— 写两处就会漂移成两种行为。
INDEX_BACKEND_NAME = "MSMF"
INDEX_BACKEND = cv2.CAP_MSMF


def backend_name(api: int | None) -> str:
    """把 cv2 后端常量翻译成名字（打印/日志用）。"""
    for name, value in WINDOWS_BACKENDS:
        if value == api:
            return name
    return f"backend#{api}"


def _safe_print(*args: object, **kwargs: object) -> None:
    """进度打印：GBK 控制台编不出 ✔/✘/⚠ 时**绝不**让打开相机失败。

    ``CameraSource.__init__`` 的进度行带 ✔(U+2714)/✘(U+2718)/⚠(U+26A0) 等符号；
    中文 Windows 无控制台（``launcher.exe → run.bat guiw → pythonw``，stdout 落到
    管道/文件）时默认用 ANSI 码页（GBK），编不出这些符号就抛 ``UnicodeEncodeError``
    —— 相机已经开了一半，却被一句进度提示整条拖垮（用户截图：正在打开 + 红错）。

    所以这里先照常 ``print``；编不出就用**目标流的编码**（拿不到就 ascii）以
    ``errors='replace'`` 把每个字符串片段重打一次 —— 最坏只是进度符号变成 ``?``，
    打开流程永不因一句进度提示而崩。``sys.stdout`` 为 ``None``（纯 pythonw）或
    不可写时安全吞掉，绝不再抛。
    """
    try:
        print(*args, **kwargs)
        return
    except UnicodeEncodeError:
        pass
    stream = kwargs.get("file") or sys.stdout
    if stream is None or not hasattr(stream, "write"):
        return
    try:
        encoding = getattr(stream, "encoding", None)
        if not isinstance(encoding, str) or not encoding:
            encoding = "ascii"
    except (ValueError, OSError):
        encoding = "ascii"

    def _safe(arg: object) -> str:
        text = str(arg)
        try:
            return text.encode(encoding, "replace").decode(encoding, "replace")
        except (LookupError, UnicodeError):
            return text.encode("ascii", "replace").decode("ascii", "replace")

    try:
        print(*(_safe(a) for a in args), **kwargs)
    except Exception:                                     # noqa: BLE001
        pass


def _decode_fourcc(raw: float) -> str:
    """把 ``CAP_PROP_FOURCC`` 的浮点读回值译成 4 字符 FourCC。

    四个字节**都必须是可打印 ASCII**（32..126）才认为是真 FourCC；否则返回
    空串。测试替身常把 ``get(CAP_PROP_FOURCC)`` 留成默认 ``0.0`` / ``30.0``
    （30 含控制字符 0x1e），必须安全回落请求时的 FourCC，绝不编造格式。
    """
    try:
        value = int(float(raw)) & 0xFFFFFFFF
    except (TypeError, ValueError, OverflowError):
        return ""
    chars = [(value >> shift) & 0xFF for shift in (0, 8, 16, 24)]
    if not all(32 <= b <= 126 for b in chars):
        return ""
    return "".join(chr(b) for b in chars).strip()


def quiet_repeated_grab_warnings() -> None:
    """把 OpenCV 那条**每 10 秒刷一次**的抓帧警告压下去。

    ## 为什么必须压

    相机掉线时 MSMF 会反复打印：

        [ WARN:0@48.612] global cap_msmf.cpp:1816 CvCapture_MSMF::grabFrame
        videoio(MSMF): can't grab frame. Error: -2147483638

    `-2147483638` = `MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED`（设备被别的程序
    抢走 / USB 掉线）。实测它**每 10 秒一条、无限刷**，把真正有用的信息
    （收到第几对、为什么拒收）淹掉。用户来问"日志里全是这条"就是这个。

    ## 为什么只压这一条，而不是整体静音

    整体调高 `OPENCV_LOG_LEVEL` 会把**别的**警告一起吞掉 ——
    而"报错不要吞"是硬规矩。所以按**模块**分别设等级：
    只把 `videoio` 调到 ERROR（丢弃它自己的 WARN），其余模块保持 WARNING。

    ⚠️ 必须在**任何 `cv2.VideoCapture` 之前**调用（OpenCV 只在初始化时读一次）。
    """
    for mod in ("videoio", "videoio_msmf"):
        os.environ.setdefault(f"OPENCV_LOG_LEVEL_{mod}", "ERROR")


#: 抓帧错误已经对用户说过一次没有 —— 只为了「静音了，但至少说一次」。
_grab_error_announced = False


def _report_silent_grab_error() -> None:
    """把被静音的抓帧 WARN **至少说一次**。

    ## 为什么非说不可

    `quiet_repeated_grab_warnings()` 把 `videoio` 的 WARN 压掉了（理由充分：
    每 10 秒一条、无限刷）。但那条 WARN 里唯一的实质信息是错误码 ——
    压掉之后，用户看到的现象只剩「相机打不开、日志里什么都没有」。
    **静音是为了不被刷屏，不是为了让人看不见判据**，所以这里补一次可见的说明。

    只打印一次：真正需要它的是"为什么没画面"那一刻，重复打印又变成噪音。
    """
    global _grab_error_announced
    if _grab_error_announced:
        return
    _grab_error_announced = True
    detail = "\n".join("       " + line
                       for line in explain_grab_error().splitlines())
    _safe_print("[提示] OpenCV 的抓帧 WARN 被本程序静音了（它每 10 秒刷一条，"
                "会把有用信息淹掉）。\n"
                "       它真正想说的是：\n"
                f"{detail}", flush=True)


@dataclass
class SourceInfo:
    kind: str
    width: int
    height: int
    fps: float
    backend: str = ""
    path: str = ""


class VideoSource:
    """统一的帧源接口：read() -> (ok, frame, timestamp)。"""

    info: SourceInfo

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        raise NotImplementedError

    def release(self) -> None:
        pass

    @property
    def is_live(self) -> bool:
        return False


# 自动模式探测用的候选分辨率。
# 为什么需要这个：USB 摄像头的"支持分辨率列表"和"实际帧率"关系很反直觉 ——
# 实测 aoni webcam A25：请求 1280x720 只有 10 fps，请求 1024x768 反而拿到
# 1280x720@30fps（DSHOW 在不同请求下选了不同的内部模式）；
# 1920x1080 更是只有 4.3 fps（YUY2 未压缩，USB 带宽不够）。
# 不探测就只能靠猜。
#
# ⚠️ 2026-10-31：清单改为从 `video_profiles.probe_order(None)` **派生**
# （此前是第三份手写清单，与降档梯子、与 GUI 档位表各写一遍 —— planbook §8.1）。
# **原生档 NATIVE (0,0) 排除在外**：`optimize_mode` 靠具体宽高重开，
# 而原生档语义未验证（planbook §3 的 P5），不该进模式搜索。
CANDIDATE_MODES: tuple[tuple[int, int], ...] = tuple(
    p for p in video_profiles.probe_order(None) if p != video_profiles.NATIVE
)

#: 「一帧都没拿到时**再试一次**」的那一档分辨率。
#:
#: 为什么是 640x480：USB 带宽不足恰恰是「降一档就好」——1920x1080 走 YUY2 只有
#: 4.3 fps 就是这个原因，而"一帧都读不到"也可能只是模式协商失败。旧逻辑把它
#: 一律当成"设备层面不给帧"、跳过所有分辨率，于是**把本来能用的相机判死**。
#: 640x480 是候选里带宽需求最低的一档，用它能区分"带宽/协商不足"与"设备真不给帧"。
LOWRES_RETRY_MODE: tuple[int, int] = (640, 480)
from sphere_tracker.paths import ROOT as _REPO_ROOT

_MODE_CACHE = _REPO_ROOT / "config" / "camera_modes.json"

#: 稳定设备键前缀：`device:<device_id>` 与旧的 `str(index)` 顶层键并存。
#: 旧读法（`.get(str(index))` / `.items()`）仍只看到 dict-of-dicts，不会被打断；
#: 新读法优先按 `device_id` 命中，USB 枚举编号漂移（相机在 #0/#1/#2 之间换位）
#: 后同一台相机仍能命中同一条缓存，不再因编号变化重新探测。
_MODE_CACHE_DEVICE_PREFIX = "device:"


def _device_mode_key(device_id: str) -> str:
    return _MODE_CACHE_DEVICE_PREFIX + str(device_id or "").strip()


def _load_mode_cache() -> dict:
    """读模式缓存；编码/形状问题一律回退空 dict。

    缓存是"上次探测的备忘录"，不是配置真相 —— 一份被记事本存成 ANSI/UTF-16
    或顶层写成数组的 ``camera_modes.json`` 不该让开相机在 ``json.loads`` /
    ``cached.get`` 上崩掉。统一走 `read_json_object`（与相机配置同一份编码口径）。

    顶层键包含旧的 ``str(index)`` 与稳定的 ``device:<device_id>``；两类值都是
    dict，非对象条目逐条丢弃（其余条目照用）。
    """
    from .config import read_json_object

    data = read_json_object(_MODE_CACHE) or {}
    # 每条缓存必须是对象；手改成字符串/数组的那条直接丢掉（其余条目照用）。
    return {k: v for k, v in data.items() if isinstance(v, dict)}


def _save_mode_cache(cache: dict) -> None:
    try:
        _MODE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        _MODE_CACHE.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    except OSError:
        pass


def _remember_mode_cache(cache: dict, index: int | str, device_id: str,
                         entry: dict) -> None:
    """同时写旧编号键与稳定 `device:<id>` 键（保证旧读者/旧缓存兼容）。

    没有 ``device_id`` 时只写旧编号键，行为与升级前完全一致。
    """
    did = str(device_id or "").strip()
    stored = dict(entry)
    if did:
        stored["device_id"] = did
        cache[_device_mode_key(did)] = dict(stored)
    cache[str(index)] = stored


def _find_mode_cache(cache: dict, index: int | str,
                     device_id: str = "") -> dict | None:
    """按 ``device:<id>`` 优先、再按旧 ``str(index)`` 查找模式缓存。

    旧编号键里若带 ``device_id`` 且与当前设备非空不一致，视为另一台相机的
    缓存，返回 None（绝不把上一台的档位套到新设备上）。
    """
    did = str(device_id or "").strip()
    if did:
        dev_entry = cache.get(_device_mode_key(did))
        if isinstance(dev_entry, dict):
            entry_id = str(dev_entry.get("device_id") or did).strip()
            if not entry_id or entry_id == did:
                return dev_entry
    legacy = cache.get(str(index))
    if isinstance(legacy, dict):
        legacy_id = str(legacy.get("device_id") or "").strip()
        if did and legacy_id and legacy_id != did:
            return None
        return legacy
    return None


def _drop_mode_cache(index: int | str, device_id: str = "") -> bool:
    """作废某个相机编号 / 设备身份的模式缓存。返回是否真的删掉了。

    ## 为什么缓存需要"作废"这个动作

    `交接文档.md` 坑 35 记的就是这件事：**缓存没有"过期"概念**。
    `config/camera_modes.json` 里相机 1 一度被钉在 `640x480` ——
    那是相机坏掉那段时间的模式搜索写进去的，之后**一直用**，
    没有任何机制发现它已经不对。

    2026-10-14 又撞上同一类：缓存里相机 1 是 `MSMF @1920x1080`，
    而那个组合**能打开、一帧都拿不到**（`_raw_open` 校验首帧失败 →
    返回 `None`）。原来的代码只是打印一句就继续往下搜索 ——
    **缓存不删**，于是每次启动都要先白等它一遍（实测 **34.3 s**），
    而同一台相机用 DSHOW 是秒开、15/15 帧。

    所以：**一旦确认某条缓存给不出帧，就把它删掉**，
    让下一次启动直接重新探测。删一条缓存是零风险的
    （它本来就只是"上次探测的备忘录"），而留着一个坏模式
    会让人以为相机坏了。

    升级后一条缓存同时存在 ``str(index)`` 与 ``device:<id>`` 两个键；作废时
    两个键都要删（只删编号键会让设备身份键把坏档位继续喂回来）。给了
    ``device_id`` 但编号已漂移时也要能删到——否则换号后的坏缓存永久打不掉。
    """
    cache = _load_mode_cache()
    removed = False
    wanted_id = str(device_id or "").strip()
    if wanted_id and cache.pop(_device_mode_key(wanted_id), None) is not None:
        removed = True
    entry = cache.get(str(index))
    if not cache.pop(str(index), None):
        if not removed:
            return False
        _save_mode_cache(cache)
        return True
    if isinstance(entry, dict):
        entry_id = str(entry.get("device_id") or "").strip()
        if entry_id and cache.pop(_device_mode_key(entry_id), None) is not None:
            removed = True
    _save_mode_cache(cache)
    return True


class LatestFrameCamera:
    """后台线程持续采集，主循环永远拿"最新一帧"。

    为什么必须这样：在一个线程里顺序读两路摄像头，每读一路都要**等**它的下一帧
    （1080p30 就是 33 ms），两路串起来 66 ms —— 主循环再快也被拖到 15 fps。
    更要命的是，如果处理速度跟不上采集，帧会在驱动缓冲里越积越多，
    你看到的是几百毫秒前的画面（标定时表现为"明明停稳了却总说在移动"）。

    这里让采集在自己的线程里跑，主循环用 latest() 取当前帧：
    处理得完就一帧不落，处理不完就自动丢掉旧帧 —— 永远看最新画面。
    """

    def __init__(self, source: VideoSource) -> None:
        self.source = source
        self._lock = threading.Lock()
        self._frame = None
        self._seq = 0
        # **这一帧是什么时候采的**（`perf_counter`，与 `CameraSource.read()` 同一时钟）。
        #
        # 为什么必须存在这里（2026-10-27）：`_run` 原来拿到 `read()` 的第三个值后
        # 直接扔了（`ok, frame, _t = ...`），`latest()` 只回 `(seq, frame)`。
        # 于是**消费方永远拿不到帧时间**，只能用"我开始处理它的时刻"顶替 ——
        # 处理一慢，整条时间轴往后移，而且随负载抖动；预测器吃的就是这条轴
        # （交接文档 §P0-1：滞后 1 帧 → 三维误差 440 mm）。
        self._t_cap = 0.0
        self._stop = False
        self._released = False
        self.dropped = 0
        # ── 采集健康度：为什么必须有这两个计数器 ──────────────────────────
        #
        # 改之前这里是个**纯静默重试**：`except Exception: sleep(0.05); continue`。
        # 后果（2026-10-10 审查定性，本文件最严重的一条）：
        # 相机被拔掉 / USB 掉带宽 / 驱动崩掉之后，采集线程**每 50 ms 静默重试到进程结束**，
        # `self._seq` 不再增长，而主循环照常从 `latest()` 拿到**冻结的旧帧**继续跑 ——
        # 跟踪、预测、HUD 全都在动，操作员只看到画面卡住，**程序不报错、不退出、日志无一行**。
        # 输出的三维位置是静止的，而人会以为"球没动"。
        #
        # 现在这两个计数器把"采集出问题了"变成**可观测**的：
        #   `read_errors`  连续读失败次数（成功一次就清零）
        #   `last_ok_t`    最后一次成功取到帧的时刻（time.monotonic）
        # 调用方拿 `stalled()` 一问就知道：**是"球没动"还是"相机没了"**。
        self.read_errors = 0
        self.last_ok_t = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="camera-reader")
        self._thread.start()

    def _run(self) -> None:
        try:
            while not self._stop:
                try:
                    ok, frame, t_cap = self.source.read()
                except Exception:
                    self.read_errors += 1
                    time.sleep(0.05)
                    continue
                if not ok or frame is None:
                    # 读「成功但没帧」也算一次失败：拔线之后 `read()` 往往返回 (False, None)
                    # 而不是抛异常，两条路径都要计入，否则拔线仍然看不出来。
                    self.read_errors += 1
                    time.sleep(0.005)
                    continue
                with self._lock:
                    self._frame = frame
                    self._seq += 1
                    self._t_cap = t_cap          # 采集时刻**跟着帧走**，不再丢
                    self.read_errors = 0
                    self.last_ok_t = time.monotonic()
        finally:
            # 线程退出时由**它自己**释放：`stop()` 在 join 超时后不再并发
            # release（OpenCV 不保证同一个 VideoCapture 的 read/release 并发安全）。
            self._release_source_once()

    def latest(self, last_seq: int = -1):
        """返回 `(seq, frame, t_capture)`。

        `t_capture` 是 `cap.read()` 返回那一刻的时刻（`perf_counter`），
        **不是**"主循环来取的时刻"。同一帧被取两次返回**同一个** `t_capture`
        —— 否则"帧年龄"会被反复刷新成 0，看起来永远新鲜（那正是改之前的病）。

        三个值必须一起回：只回 `(seq, frame)` 时，消费方没有任何办法知道
        "这帧多老"，只能拿自己的时钟顶替，于是时间轴随处理负载漂移。
        """
        with self._lock:
            return self._seq, self._frame, self._t_cap

    def stalled(self, timeout: float = 1.0) -> bool:
        """采集是否已经"停住"：连续读失败、或超过 `timeout` 秒没有新帧。

        调用方用这个区分**"球没动"与"相机没了"** —— 在改之前这两者长得一模一样。
        """
        return self.read_errors > 0 and (time.monotonic() - self.last_ok_t) > timeout

    @property
    def info(self):
        return self.source.info

    def wait_first(self, timeout: float = 10.0):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            _seq, frame, _t = self.latest()
            if frame is not None:
                return frame
            time.sleep(0.02)
        return None

    def stop(self) -> None:
        """停止采集并释放底层源；线程没能在超时内退出时**不并发 release**。

        `read()` 在设备失效时实测可阻塞 ~10 秒；旧实现 `join(1.5)` 超时后照样
        `source.release()`，等于在主线程与采集线程之间对同一个 `VideoCapture`
        并发调用 `release` / `read` —— 未定义行为。现在超时就把释放交给采集
        线程自己的 `finally`（它退出时会调用同一个 `_release_source_once`），
        释放仍然恰好发生一次，只是稍晚（最多等当前那次 read 返回）。
        """
        self._stop = True
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if not self._thread.is_alive():
            self._release_source_once()

    def _release_source_once(self) -> None:
        """释放底层源，**恰好一次**（stop 与采集线程的 finally 都可能走到）。"""
        if self._released:
            return
        self._released = True
        self.source.release()


class CameraSource(VideoSource):
    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: float = 60.0,
        fourcc: str = "MJPG",
        backend: int | None = None,
        optimize: bool = True,
        target_fps: float = 25.0,
        search_budget_s: float = 60.0,
        first_frame_timeout_s: float = 3.0,
        strict_mode: bool = False,
        exposure_us: float | None = None,
    ) -> None:
        self.cap = None
        self.backend_name = ""
        self.resolution_fallback = False
        self._index, self._api = index, backend
        self._fps_req, self._fourcc = fps, fourcc
        # 构造期打开时已经验证过的首帧：原实现校验完就丢掉，调用方紧接着
        # `read()` 等于再等一帧（界面卡在"已连接，等第一帧…"）。
        self._prefetched_frame: np.ndarray | None = None
        self._prefetched_ts: float = 0.0
        # 打开后从 CAP_PROP_FOURCC 读回的真实格式；读不到时回落请求的 _fourcc。
        self._actual_fourcc = ""
        # UVC 手动曝光（微秒）。None / <=0 = 不请求，完全向后兼容。
        self._req_exposure_us = (
            float(exposure_us)
            if exposure_us is not None and float(exposure_us) > 0 else 0.0
        )
        # 与 HarvesterSource 同名字段：真正设上的 / 没设上的，打开后立即可见。
        self.applied: dict[str, str] = {}
        self.rejected: dict[str, str] = {}
        # 打开失败的相机要**多快放弃**：默认 60 s 适合正式启动（宁可等也别误判），
        # 但设备识别/预览只想知道“能不能看到画面”，不该让人干等一分钟。
        self._search_budget_s = float(search_budget_s)
        # 单个"后端 × 分辨率"组合里，**等第一帧**最多多久。
        # 3 s 对正常相机够（实测 1~2 s），但**有的相机会慢到 20 秒以上**
        # —— 2026-10-18 实测：aoni #0 用 MSMF 要 ~24 s 才给第一帧，
        # 而旧代码 3 s 就判它"一帧都拿不到"，于是它在识别界面里彻底消失。
        # 预览可以给足时间（见 cameras.PREVIEW_*），正式启动保持 3 s。
        self._first_frame_timeout_s = float(first_frame_timeout_s)
        self.mode_probed = False
        # 硬件能力直读的结果（只读查询，不开流）。`None` = 没查到/不支持，
        # 调用方必须平滑回退到原来的 `probe_order` 队列语义。
        self._hw_caps = None
        self._hw_chosen = None
        candidates = (
            [(backend_name(backend), backend)] if backend is not None
            else [(n, b) for n, b in WINDOWS_BACKENDS]
        )
        # 分辨率候选：先试用户要的，失败再降级。
        # 为什么必须降级：不少 USB 摄像头对不支持的分辨率不会报错，
        # 而是"打开成功但每帧都返回全黑"，代码不检查就会一直拿到黑屏。
        #
        # ⚠️ 2026-10-31 改为**自适应**（planbook §8.3 的 S3），列表统一来自
        # `video_profiles.probe_order(...)`（不再手写一份可能漏档的梯子）：
        #   · auto（width<=0 或 height<=0）→ `probe_order(None)`：从最高档（4K）
        #     一路降到原生档，**不被一个写死的默认档限制死**；
        #   · 显式档 → `probe_order(get(width, height))`：**先试用户要的那一档**，
        #     再依次回退后续候选（含 1920x1080；旧梯子恰好漏了它，见 planbook §2）。
        #     注意这是**能力查询不可用时的回退队列**；拿到硬件能力表后下面
        #     会把它替换成能力直选的单档。
        # 原意保留："先试用户要的、失败再降级"。
        if width <= 0 or height <= 0:
            res_candidates: list[tuple[int, int]] = video_profiles.probe_order(None)
        else:
            res_candidates = video_profiles.probe_order(
                video_profiles.get(width, height))
        # `strict_mode=True`：**只试这一档**，失败就失败，绝不拿下一档顶替。
        # `cameras.py modes` 要回答"这个请求档实际给什么"；普通打开仍保留
        # "先试用户要的、失败再降级"的老行为。
        if strict_mode and width > 0 and height > 0:
            res_candidates = [(int(width), int(height))]

        # ---- 能力参数驱动：先只读问硬件，一次选档，不再逐档盲开 ----
        # 只在「非严格单档 + 走优化路径」时查。失败一律 `None`（无设备/非 Windows/
        # 假测试替身），此时 res_candidates 保持上面的 probe_order 队列不变。
        caps_helper = None
        # ⚠️ 2026-12-06：**不再看 `optimize`**。所有真实打开入口（预览 / 配对 /
        # `probe_index` / `list_cameras`）过去传 `optimize=False`，于是统统绕过
        # 毫秒级能力直读、退回 `for 后端 × for probe_order` 逐档盲试（MSMF 每档
        # 6–24 s）。只要不是 `strict_mode`（那一路要回答"请求的这一档实际给什么"，
        # 必须保留逐档语义），就先问一次硬件、一次选档。
        # 拿不到能力表（无设备 / 非 Windows / 测试替身）时 `caps` 为 None，
        # `res_candidates` 保持上面的 probe_order 队列不变 —— 老行为无缝保留。
        if not strict_mode:
            try:
                from . import camera_capabilities as caps_helper

                caps = caps_helper.query_usb_capabilities(index=index)
            except Exception:                                # noqa: BLE001
                caps = None
            if caps is not None and caps.modes:
                chosen = caps_helper.choose_best_mode(
                    caps.modes, width, height,
                    target_fps=max(float(target_fps), float(fps or 30.0)))
                if chosen is not None:
                    self._hw_caps = caps
                    self._hw_chosen = chosen
                    # 硬件不支持的档一律不进队列；真正要开的只有这一档。
                    res_candidates = [(chosen.width, chosen.height)]
                    if chosen.pixel_format in {"MJPG", "YUY2", "NV12"}:
                        self._fourcc = chosen.pixel_format
                    _safe_print(f"[相机 {index}] 硬件能力直读：{len(caps.modes)} 个原生档，"
                                f"选 {chosen.label()}（只读查询，不开流）", flush=True)

        # 硬件能力来自 Windows MF 的设备编号空间。旧 DSHOW 模式缓存既可能
        # 指向另一台设备，也会把本机 UVC 的启动拖到 6 秒以上；自动模式
        # 直接使用同一编号空间的 MSMF。显式指定后端仍严格遵从调用者。
        if self._hw_caps is not None and backend is None:
            candidates = [("MSMF", cv2.CAP_MSMF)]

        self._cached_hit = False
        self._cached_entry: dict | None = None
        # 先看缓存：上次探测出的"后端 + 分辨率"直接拿来打开，
        # 省掉整个后端/分辨率搜索（MSMF 每次打开要 7 秒，不能白白重开）。
        # 指定后端时缓存**只在其后端一致时才用** —— 否则会把用户指定的后端
        # 覆盖成别的（双目两路混用不同后端会直接抓不到帧）。
        #
        # ⚠️ 2026-10-14 又补一道：**缓存里的分辨率必须与这次请求的一致**。
        # 原来只比 `v` 和后端，于是显式请求 1920x1080 时会拿 640x480 的缓存去开 ——
        # 实测（`calibrate_stereo.py --width 1920 --height 1080 --backend dshow`）：
        #
        #     [相机 1] 用上次记住的模式打开：DSHOW 640x480
        #     相机 1: 640x480 @ 24.4 fps      ← 而相机 0 是 1920x1080
        #     ! 两路分辨率不一致：标定要求两路完全一致
        #
        # 后果是**标定直接失败**，而"缓存"本意是省时间、不是改变用户要的东西。
        # 显式请求的分辨率必须优先：它不匹配就**跳过缓存**、走正常搜索
        # （搜索完会把正确的那条写回缓存，所以只贵这一次）。
        want_wh = (int(width), int(height)) if (width and height) else None
        if optimize:
            cache_now = _load_mode_cache()
            current_device_id = (
                str(getattr(self._hw_caps, "device_id", "") or "")
                if self._hw_caps is not None else "")
            # 优先按稳定设备身份查找（USB 枚举编号漂移后仍能命中同一台相机）；
            # 找不到才回退旧编号键（兼容旧缓存 / 无 device_id 的旧格式）。
            cached = None
            if current_device_id:
                dev_cached = cache_now.get(_device_mode_key(current_device_id))
                if isinstance(dev_cached, dict):
                    cached = dev_cached
            if cached is None:
                raw_cached = cache_now.get(str(index))
                # 手改/旧格式：缓存值不一定是对象；不是对象就当没有缓存（不崩）。
                cached = raw_cached if isinstance(raw_cached, dict) else None
                # 「换过相机」必须让旧档位失效：`device_id` 就是为这件事写进缓存的
                # （camera_capabilities 文档串："避免换相机后沿用上一台的档位"）。
                # 以前只写不读 —— 同一编号换了设备会继承上一台的后端/分辨率，
                # 而且 hw_caps 明明选了 1080p，缓存却静默把它钉回 640x480。
                if cached and self._hw_caps is not None:
                    cached_id = str(cached.get("device_id") or "")
                    current_id = str(getattr(self._hw_caps, "device_id", "") or "")
                    if cached_id and current_id and cached_id != current_id:
                        _safe_print(
                            f"[相机 {index}] 缓存属于另一台设备（{cached_id} ≠ "
                            f"{current_id}）—— **跳过缓存**，按当前设备重新协商",
                            flush=True)
                        cached = None
            cached_api = (getattr(cv2, f"CAP_{cached['backend']}", None)
                          if cached and cached.get("backend") else None)
            if cached:
                cache_wh = (int(cached.get("width", 0) or 0),
                            int(cached.get("height", 0) or 0))
            # v2 之前的缓存存的是"实际分辨率"而不是"请求分辨率"，会导致重开掉速，一律作废
            if cached and want_wh and cache_wh and cache_wh != want_wh:
                _safe_print(f"[相机 {index}] 缓存里记的是 {cache_wh[0]}x{cache_wh[1]}，"
                            f"而这次请求 {want_wh[0]}x{want_wh[1]} —— **跳过缓存**，"
                            f"按请求值重新探测", flush=True)
                cached = None
            if self._hw_caps is not None and backend is None and cached_api != cv2.CAP_MSMF:
                cached = None
            if cached and cached.get("v") == 2 and cached_api is not None \
                    and (backend is None or cached_api == backend):
                api = cached_api
                # ⚠️ **这条路也可能要等几十秒**（实测同一型号两台相机：
                # 0.63s vs 9.7s，负载高时 40.7s）。缓存命中**不等于快**，
                # 所以这里必须先说"我要开始开了、用的是记住的模式"，
                # 否则用户点完按钮之后是一片死寂 —— 和卡死没有区别。
                _safe_print(f"[相机 {index}] 用上次记住的模式打开："
                            f"{cached['backend']} {cached.get('width')}x{cached.get('height')}"
                            f"（已记住，不必重新搜索；但**MSMF 本身可能就要十几秒**）",
                            flush=True)
                t_c = time.perf_counter()
                cap = self._raw_open(api, int(cached.get("width", width)),
                                     int(cached.get("height", height)))
                took_c = time.perf_counter() - t_c
                if cap is not None:
                    self.cap = cap
                    self.backend_name = str(cached["backend"])
                    self._api = api
                    self._cached_hit = True
                    self._cached_entry = dict(cached)
                    _safe_print(f"[相机 {index}] ✔ 打开完成（{took_c:.1f}s）",
                                flush=True)
                else:
                    # ── 缓存命中了，但**这个模式给不出帧** ──────────────────
                    #
                    # ⚠️ 2026-10-14 修的真缺陷：这里原来只是打印一句
                    # "记住的模式这次打不开、继续往下试"，然后照常往下走 ——
                    # **但缓存不删**。而 `_raw_open` 已经校验过首帧
                    # （3 次内要拿到非黑帧），所以走到这里就意味着
                    # **这条缓存是坏的**；不删它，下次启动还会先等它一遍。
                    #
                    # 实测代价（本机相机 1，缓存里是 MSMF@1920x1080）：
                    #   `probe_index(1)` = 34.3 s 才失败，然后才去重新搜索；
                    #   而同一台相机用 DSHOW 是 15/15 帧、秒开。
                    # 也就是说**每次启动都白等半分钟，而且看到的报错是
                    # "MSMF 一帧都拿不到"** —— 用户会以为相机坏了。
                    #
                    # 坏缓存必须**自己作废**，否则 `camera_modes.json` 会一直
                    # 把用户钉在那个后端上（`交接文档.md` 坑 35 记过同一件事：
                    # "缓存没有过期概念"）。
                    drop_id = current_device_id or str(cached.get("device_id") or "")
                    if _drop_mode_cache(index, device_id=drop_id):
                        _safe_print(f"[相机 {index}] ⚠ 记住的模式（{cached['backend']} "
                                    f"{cached.get('width')}x{cached.get('height')}）"
                                    f"这次给不出帧，**已作废这条缓存**"
                                    f"（下次启动会重新探测，不必再白等）", flush=True)
                    if self._hw_caps is not None and getattr(
                            self._hw_caps, "modes", ()):
                        _safe_print(f"[相机 {index}] ✘ 记住的模式这次打不开"
                                    f"（{took_c:.1f}s），按硬件能力支持档重新打开",
                                    flush=True)
                    else:
                        _safe_print(f"[相机 {index}] ✘ 记住的模式这次打不开"
                                    f"（{took_c:.1f}s），改为逐个尝试", flush=True)

        errors: list[str] = []
        # ---- 打开过程必须**可见**（2026-10-14 修的真缺陷）----
        #
        # 下面这个双层循环是 `for 后端 × for 分辨率`，而 MSMF 实测**单次打开要 22.9 秒**
        # （DSHOW 0.7 秒）。全程一个字都不打印 —— 用户看到的就是"卡死了"，
        # 于是去点关闭，或者以为程序坏了。
        #
        # **"慢"和"卡死"在用户眼里是同一件事，除非程序说出来它在干什么。**
        # 所以每一步都报：现在试哪个后端、哪个分辨率、已经等了多久。
        # 用的是**同一个计时基准**，这样"已等 Xs"是可比的。
        t_start = time.perf_counter()

        def _log(msg: str) -> None:
            took = time.perf_counter() - t_start
            # 刚开始那几毫秒报"已等 0.0s"是噪音；只在真的等了一会儿之后才报时长
            suffix = f"（已等 {took:.1f}s）" if took >= 1.0 else ""
            _safe_print(f"[相机 {index}] {msg}{suffix}", flush=True)

        if (self.cap is None and self._hw_caps is None
                and len(candidates) * len(res_candidates) > 1):
            # ⚠️ 这里原来写死"**MSMF 后端单次可能要 20 秒以上**"。但走 DSHOW
            # 时它照样打这一句（实测：`--backend dshow` 的日志里也有），
            # 于是读者会以为"在用 MSMF"——用户 2026-10-14 两次被它误导。
            # 改成把**本次真的要试的后端**列出来，不再替某一种后端说话。
            # 只有拿不到硬件能力表（真走回退梯子）时才用"逐个尝试"的措辞。
            tried = "、".join(n for n, _a in candidates) or "（无）"
            _log(f"开始逐个尝试打开：{len(candidates)} 个后端 × "
                 f"{len(res_candidates)} 个分辨率（本次试：{tried}）。"
                 f"**个别后端单次可能要 20 秒以上，请耐心等**")
        # ---- **总时间预算**（2026-10-14 加）----
        #
        # 实测：相机出不了帧时，MSMF 的**每一次** `cap.read()` 都要 **10 秒**才返回失败
        # （内部等 MF 的抓帧超时）。于是 12 次读 = 120 秒，4 个分辨率 = **8 分钟以上**，
        # 再乘后端数。用户看到的就是"点了运行，然后什么都没有"。
        #
        # 搜索本身是**为了更好**，不是为了**卡住**。给它一个上限：
        # 到点就带着"已经试过哪些、为什么都不行"收场，让上层报错。
        # 60 秒足够正常相机试完（正常打开 1~2 秒），也不会让人干等。
        #
        # ⚠️ **2026-10-15 修：预算必须按后端切分，否则后面的后端根本轮不到。**
        # 实测（`cameras.py identify`，相机 0 两个后端都坏）：
        #
        #     MSMF  试 1 档就花了 ~21 s（每次 read 约 0.9 s，12 次 ≈ 10.5 s，
        #           再加上打开本身的几秒）
        #     MSMF  三档 + ANY 三档 = 已过 60 s → **DSHOW 一次都没被试**
        #     报错却写着「已尝试全部后端与分辨率」  ← **这句话是假的**
        #
        # 而"换个后端"恰恰是这台机器上最有效的一招，所以**第一个后端把预算吃光
        # = 把最有效的排查手段跳过**。现在给每个后端一份**均分**的预算，
        # 并且预算真的不够时**如实说**，不再谎报"全部试过"。
        search_budget_s = float(getattr(self, "_search_budget_s", 60.0))
        # 每个后端一份均分预算（下限 12 s，免得后端多时每份太短试不出东西）
        per_backend_s = max(12.0, search_budget_s / max(1, len(candidates)))
        budget_hit = False
        # 一帧都没有 -> **先补试一次 640x480**，仍然没有才认定是设备层面。
        #
        # 旧判断（"一帧都没有 = 设备层面，换分辨率救不回来"）只在**有一种**原因时成立：
        # 设备掉线 / 采集会话失效（-2147483638，拔插可修） / 后端不工作。而 USB 带宽
        # 不足、模式协商失败也会表现为"能打开但读不到帧"，那种情况**降一档就能好**
        # —— 一律跳过分辨率等于把本来能用的相机判死。所以这里给最低带宽的那一档
        # 一次机会（只一次：每档失败实测要 10~30 秒，多试几档就又变成"卡死"）。
        lowres_retried = False
        retried_mode: tuple[int, int] | None = None
        no_frame_at_all = False
        # 用可追加的队列而不是 `for res_candidates`：补试那一档要**插到队首**，
        # 而不是等其余分辨率试完才轮到它（那就白等了）。
        for name, api in ([] if self.cap is not None else candidates):
            t_backend = time.perf_counter()
            res_queue: list[tuple[int, int]] = list(res_candidates)
            pos = 0
            while pos < len(res_queue):
                rw, rh = res_queue[pos]
                pos += 1
                if no_frame_at_all:
                    if retried_mode is not None:
                        tried_txt = (f"（{retried_mode[0]}x{retried_mode[1]} "
                                     f"也试过）")
                    elif self._hw_caps is not None and caps_helper is not None:
                        tried_txt = "（硬件没有更低档可退）"
                    else:
                        tried_txt = (f"（{LOWRES_RETRY_MODE[0]}x"
                                     f"{LOWRES_RETRY_MODE[1]} 也试过）")
                    errors.append(f"{name}: 一帧都读不到{tried_txt}，跳过其余分辨率")
                    _log(f"⏭ {name} 一帧都读不到（设备层面问题），"
                         f"不再试其它分辨率")
                    break
                if time.perf_counter() - t_backend > per_backend_s:
                    errors.append(
                        f"{name}: 已用满本后端的 {per_backend_s:.0f}s 预算，"
                        f"**转下一个后端**（不是「全试过了」）")
                    _log(f"⏱ {name} 用满 {per_backend_s:.0f}s 预算，转下一个后端")
                    break
                if time.perf_counter() - t_start > search_budget_s:
                    budget_hit = True
                    errors.append(
                        f"搜索总超时（已试 {search_budget_s:.0f}s）：相机持续给不出画面，"
                        f"**后面的后端没轮到**（不要说成「全部后端都试过」）")
                    _log(f"⏱ 已超总预算 {search_budget_s:.0f}s，停止搜索"
                         f"（相机一直给不出画面，继续试只是让人干等）")
                    break
                if (self._hw_caps is not None and self._hw_chosen is not None
                        and (int(rw), int(rh)) == (
                            int(self._hw_chosen.width), int(self._hw_chosen.height))):
                    _log(f"按硬件支持档打开：{name} @ {rw}x{rh}…")
                else:
                    _log(f"试 {name} @ {rw or '原始'}x{rh or '原始'}…")
                cap = self._open_capture(api, rw, rh,
                                         fourcc=self._fourcc, fps=fps)
                if not cap.isOpened():
                    cap.release()
                    errors.append(f"{name}: 打不开")
                    _log(f"{name} 整个后端打不开，换下一个")
                    break                      # 该后端整体不可用，换下一个后端
                frame = None
                frame_ts = 0.0
                # ⚠️ **每次读也要有上限**：正常情况下 `cap.read()` 是**毫秒级**，
                # 而设备不响应时 MSMF 一次要 **10 秒**才返回失败。
                # 12 次 × 10 秒 = 120 秒，光"等它自己承认失败"就两分钟。
                # 3 秒足够正常相机出首帧（实测 1~2 秒），超出就是设备不给帧。
                t_read = time.perf_counter()
                # ⚠️ 上限来自构造参数：慢相机（实测 ~24 s）在这里被误杀过一次。
                ff_budget = float(getattr(self, "_first_frame_timeout_s", 3.0))
                for _ in range(12):
                    if time.perf_counter() - t_read >= ff_budget:
                        break                  # 这个组合不值得再等
                    t_one = time.perf_counter()
                    ret, f = cap.read()
                    read_took = time.perf_counter() - t_one
                    if ret and f is not None:
                        frame = f
                        frame_ts = time.perf_counter()
                        # 真实传感器一定有噪声：整帧完全不变 = 这条流是假的
                        if float(f.std()) > BLACK_FRAME_STD:
                            break
                    elif read_took >= ff_budget:
                        # 单次 read 已经吃满首帧预算：再读只会重复阻塞。
                        break
                    else:
                        time.sleep(0.05)
                if frame is not None and float(frame.std()) > BLACK_FRAME_STD:
                    self.cap = cap
                    self._prefetched_frame = frame
                    self._prefetched_ts = frame_ts or time.perf_counter()
                    self.backend_name = name
                    # ⚠️ `_api` 必须跟着更新：`optimize_mode()` 用它决定"在哪个
                    # 后端上重新协商"。以前这里只写 backend_name，而 `_api` 仍是
                    # 构造参数（auto 时是 None），于是 `optimize_mode` 落到
                    # `CAP_DSHOW` 的默认值 —— 明明是用 MSMF 打开成功的相机，帧率
                    # 偏低时却改成 DSHOW 重开/搜索：打不开就报"重新打开失败"，
                    # 打开成功则 backend 报 MSMF、实际跑 DSHOW，模式缓存也跟着错。
                    self._api = api
                    # ⚠️ auto（width<=0 或 height<=0）时**不许谎报回退**：
                    # 此时用户没要任何具体档，`(rw,rh) != (width,height)` 恒为真，
                    # 于是每次都打一句"[提示] 摄像头 N 不支持 0x0"——纯噪音，
                    # 且会让人以为相机不支持某个分辨率。只有**显式档**被静默
                    # 降级才算真回退（那时提示才有用）。
                    self.resolution_fallback = bool(
                        width > 0 and height > 0 and (rw, rh) != (width, height))
                    got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    _log(f"✔ {name} @ {rw or '原始'}x{rh or '原始'} 打开成功"
                         f"（实际 {got_w}x{got_h}）")
                    if self.resolution_fallback:
                        if got_w * got_h > int(width) * int(height):
                            change = f"已自动改用硬件支持档 {got_w}x{got_h}。"
                        else:
                            change = f"已自动降到 {got_w}x{got_h}。"
                        _safe_print(
                            f"[提示] 摄像头 {index} 不支持 {width}x{height}"
                            f"（该分辨率下拿不到可用画面），{change}"
                        )
                    break
                cap.release()
                why = "读不到画面" if frame is None else "输出全黑（分辨率不支持）"
                errors.append(f"{name} @ {rw or '默认'}x{rh or ''}: {why}")
                _log(f"✘ {name} @ {rw or '原始'}x{rh or '原始'}：{why}")
                if frame is None:
                    # 12 次读里**一次都没拿到帧**（不是"拿到但全黑"）。
                    #
                    # 以前这里直接判"设备层面不给帧，换分辨率没用" —— 但那是把
                    # **两种原因当成一种**：USB 带宽不足 / 模式协商失败同样会
                    # "能打开、读不到帧"，而那种情况**降一档就好**。
                    # 所以先补试一次最低带宽的 640x480；它也不行，才认定是设备层面
                    # （掉线 / 采集会话失效 -2147483638 / 后端不工作）并跳过其余分辨率。
                    # 有硬件能力表时，降级也只从**硬件真实存在**的档里取下一档；
                    # 没有更低档就**不再凭空造一个 640x480**（设备根本没有这档，
                    # 硬试只会在 MSMF 上再白等一轮）；只有没有能力表时才退回
                    # 写死的 LOWRES_RETRY_MODE（旧测试语义保留）。
                    lowres_mode: tuple[int, int] | None = LOWRES_RETRY_MODE
                    if self._hw_caps is not None and caps_helper is not None:
                        lower = caps_helper.fallback_modes_below(
                            self._hw_caps.modes, (rw, rh))
                        if lower:
                            lowres_mode = (lower[0].width, lower[0].height)
                        else:
                            lowres_mode = None
                    if (lowres_mode is not None and not lowres_retried
                            and (rw, rh) != lowres_mode):
                        lowres_retried = True
                        retried_mode = lowres_mode
                        _log(f"↓ 一帧都没有，补试更低带宽的一档 "
                             f"{lowres_mode[0]}x{lowres_mode[1]}"
                             f"（带宽/协商不足时降档就好）")
                        res_queue.insert(pos, lowres_mode)
                    else:
                        no_frame_at_all = True
            if self.cap is not None:
                break
            # ⚠️ **这里刻意不做"自动换后端"**（2026-10-14 实测后撤回）。
            #
            # 第一版我让它自动换：MSMF 出不了帧就改用 DSHOW。**结果更糟** ——
            # 换完之后 `optimize_mode` 在**混合后端的进程**里测量，
            # 相机变成 0.0 fps，于是又去做那个几十秒的模式搜索，
            # 最后把分辨率降到 1280x720 并写进缓存。
            # 而**单独测同一台相机的 MSMF 是 10/10 帧全好的** —— 是这次"回退"弄坏的。
            #
            # 根本原因在代码里早有记录（`stereo/pair_source.py`）：
            # **同一进程里混用 DSHOW + MSMF，MSMF 那路会"打开成功但抓不到帧"**。
            # 所以"自动换后端"是在亲手制造那个已知的坏状态。
            #
            # 正确做法：**说清怎么办，让人显式选**。用户可以接受一次重新指定，
            # 而"自动换完偷偷降分辨率"他完全看不见。
            if no_frame_at_all and backend is not None:
                others = "、".join(n for n, a in WINDOWS_BACKENDS if a != backend)
                # 静音的 WARN 里唯一有信息量的就是那个错误码，这里**至少说一次**。
                _report_silent_grab_error()
                detail = "\n".join("  " + ln
                                   for ln in explain_grab_error().splitlines())
                if retried_mode is not None:
                    tried_suffix = (
                        f"读 12 次全空，含 "
                        f"{retried_mode[0]}x{retried_mode[1]} 这一档")
                else:
                    tried_suffix = (
                        "硬件能力表无更低原生档，已跳过盲试降档，一帧都拿不到")
                raise RuntimeError(
                    f"摄像头 {index} 用 {backend_name(backend)} 能打开，"
                    f"但**一帧都拿不到**（{tried_suffix}）。\n"
                    f"{detail}\n"
                    f"  ⚠ 本程序**不会自动换后端** —— 同一进程里混用 DSHOW + MSMF\n"
                    f"     会让 MSMF 那路「打开成功但抓不到帧」（本项目已实测过），\n"
                    f"     所以自动切换会把好的一路也弄坏。\n"
                    f"  上面那一步做完还不行，才依次：\n"
                    f"    ① **拔掉相机再插回** —— 报 -2147483638 时这一步最有效；\n"
                    f"    ② 换一个直接插在机身上的 USB 口（别经 HUB / 扩展坞）；\n"
                    f"    ③ 仍不行就换后端 —— **两路必须同后端**"
                    f"（只换一路，双目直接取不到帧）：\n"
                    f"       `--backend {others.split('、')[0].lower()}`"
                )
        if self.cap is None:
            if no_frame_at_all:
                _report_silent_grab_error()
            raise RuntimeError(
                f"无法打开摄像头 {index}，已尝试全部后端与分辨率。\n  " + "\n  ".join(errors) +
                "\n可能原因：\n"
                "  1) 被别的程序占用（QQ / 微信 / 腾讯会议 / 浏览器 / Windows Hello）"
                "—— **也包括你自己开的第二个本程序窗口**；\n"
                "  2) 是红外摄像头（IR，无彩色输出）；\n"
                "  3) 镜头上有物理遮挡（隐私滑块 / 盖子合上）；\n"
                "  4) USB 供电或带宽不足（换一个直接插在机身上的 USB 口试试）。"
            )
        # ---- 指定后端但一帧都拿不到：**报错，不自动换后端**（2026-10-14 实测后撤回）----
        #
        # 实测现象：MSMF 对相机 **打开成功**（有时要 60 秒才返回），
        # 而之后 **一帧都读不到**，只有每 10 秒一条
        # `can't grab frame. Error: -2147483638`（= MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED）。
        #
        # ⚠️ 我第一版让它**自动改用 DSHOW**，结果**更糟**：
        #   · 换完之后 `optimize_mode` 在**混合后端的进程**里测量，读到 0.0 fps；
        #   · 于是又去做几十秒的模式搜索，最后把分辨率降到 1280x720 写进缓存；
        #   · 而**单独测同一台相机的 MSMF 是 10/10 帧全好的** —— 是这次回退弄坏的。
        #
        # 根因在 `stereo/pair_source.py` 早有记录：
        # **同一进程里混用 DSHOW + MSMF，MSMF 那路会"打开成功但抓不到帧"**。
        # 所以"自动换后端"是在亲手制造那个已知的坏状态。
        #
        # 正确做法：**抛错、说清怎么办、让人显式选** —— 用户能接受一次重新指定，
        # 而"自动换完偷偷降分辨率"他完全看不见。
        #
        # 真正的失败收场（跳过其余分辨率、换后端的说明）在上面的搜索循环里，
        # 那里才有 `no_frame_at_all` 这个状态。
        if optimize and not self._cached_hit:
            saved_fast = False
            if self._hw_caps is not None and self._hw_chosen is not None:
                # 硬件能力直选档已打开：短测一次；达到目标帧率 80% 就直接记进
                # 模式缓存，不再跑 optimize_mode() 的降档 sweep（每档重开 MSMF
                # 要 6–24 s，而且硬件表之外的档本来就不支持）。
                rate = self._measure_rate(self.cap, 0.25)
                need = float(target_fps or 0.0) * 0.8
                if rate > 0 and rate >= need:
                    self.mode_fps = rate
                    self.mode_probed = True
                    cache_now = _load_mode_cache()
                    ch_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    ch_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    dev_id = str(getattr(self._hw_caps, "device_id", "") or "")
                    # `width`/`height` 记**请求值**（与 optimize_mode 最终写缓存同口径，
                    # 下次同请求才能通过 want_wh 守卫命中）；实际给帧尺寸记 actual_*。
                    req_w = int(width) if width > 0 else int(self._hw_chosen.width)
                    req_h = int(height) if height > 0 else int(self._hw_chosen.height)
                    _remember_mode_cache(cache_now, index, dev_id, {
                        "v": 2,
                        "backend": self.backend_name or backend_name(
                            self._api if self._api is not None else cv2.CAP_MSMF),
                        "width": req_w,
                        "height": req_h,
                        "actual_width": ch_w, "actual_height": ch_h,
                        "fps": round(rate, 2),
                    })
                    _save_mode_cache(cache_now)
                    saved_fast = True
            if not saved_fast:
                self.optimize_mode(target_fps=target_fps)
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        real_fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.fps_measured = False
        # CAP_PROP_FPS 在很多摄像头上返回的是"你请求的值"而不是真实帧率
        # （实测请求 60、实际 29.8）。用它去写录像会让播放速度错一倍，
        # 所以优先用探测/缓存里实测到的值。
        if getattr(self, "mode_fps", None):
            real_fps = float(self.mode_fps)
            self.fps_measured = True
        elif self._cached_hit:
            _c = (self._cached_entry
                  if isinstance(getattr(self, "_cached_entry", None), dict)
                  else _load_mode_cache().get(str(index), {}))
            if isinstance(_c, dict) and _c.get("fps"):
                real_fps = float(_c["fps"])
                self.fps_measured = True
        if not real_fps or real_fps <= 1.0 or real_fps != real_fps:
            # 很多 USB 摄像头（尤其是走 DSHOW 的）CAP_PROP_FPS 会返回 -1 或 0，
            # 直接拿这个值会让录像文件帧率变成 -1 -> 写出来是坏文件。
            # 这里实测一段时间的真实帧率兜底。
            real_fps = self.measure_fps(duration=1.0, warmup=3)
            self.fps_measured = True
        self.info = SourceInfo("camera", w, h, real_fps, self.backend_name, str(index))
        self._interval = 1.0 / real_fps if real_fps and real_fps > 1 else 0.0
        self._emit_interval = 0.0
        self._next_t = 0.0
        # ---- 统一控制报告：打开后如实记下"设上了什么 / 没设上什么" ----
        self.applied["Width"] = str(w)
        self.applied["Height"] = str(h)
        self.applied["FPS"] = f"{real_fps:.2f}"
        # 读回硬件真正给出的 FourCC（内置相机常见 NV12 原生未压缩流）。
        # 读不到 / 是测试替身的假值（0.0 / 30.0）时安全回落请求的 _fourcc。
        try:
            readback = _decode_fourcc(float(self.cap.get(cv2.CAP_PROP_FOURCC)))
        except Exception:                                    # noqa: BLE001
            readback = ""
        self._actual_fourcc = readback or str(self._fourcc or "")
        if self._actual_fourcc:
            self.applied["FOURCC"] = self._actual_fourcc
        if width > 0 and height > 0 and (w, h) != (int(width), int(height)):
            self.rejected["Resolution"] = (
                f"Resolution: 请求 {width}x{height}，实际 {w}x{h}")
        if self._req_exposure_us > 0 and self.cap is not None:
            self._apply_uvc_exposure()

    def _apply_uvc_exposure(self) -> None:
        """尝试 UVC 手动曝光；设不上就**明确**记进 rejected（绝不静默假装生效）。

        Windows UVC 的 ``CAP_PROP_EXPOSURE`` 常用 log2(秒) 表示，所以把微秒
        换成 ``log2(us/1e6)`` 再写；``CAP_PROP_AUTO_EXPOSURE`` 先切到手动（1）。
        只有两个 set 都返回 True、且读回值有限且不是已知无效哨兵，才算生效。
        """
        shot = round(math.log2(max(self._req_exposure_us / 1e6, 1e-6)), 2)
        auto_ok = False
        exp_ok = False
        try:
            auto_ok = bool(self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1))
        except Exception:                                    # noqa: BLE001
            auto_ok = False
        if auto_ok:
            try:
                exp_ok = bool(self.cap.set(cv2.CAP_PROP_EXPOSURE, shot))
            except Exception:                                # noqa: BLE001
                exp_ok = False
        readback = float("nan")
        if exp_ok:
            try:
                readback = float(self.cap.get(cv2.CAP_PROP_EXPOSURE))
            except Exception:                                # noqa: BLE001
                readback = float("nan")
        # -1 / 0 / INT32_MIN 是 OpenCV/UVC 常见的"不支持"哨兵，不能当成生效。
        invalid = {-1.0, 0.0, float("-2147483648")}
        if exp_ok and math.isfinite(readback) and readback not in invalid:
            self.applied["ExposureTime"] = f"{readback:g}"
        else:
            self.rejected["ExposureTime"] = (
                f"ExposureTime: 请求 {self._req_exposure_us:g} us "
                f"(UVC={shot:g})，set 返回 {auto_ok}/{exp_ok}，"
                f"读回 {readback!r} —— 曝光未生效（自动曝光可能仍开着）")

    def control_report(self) -> dict[str, Any]:
        """所有后端同构的控制报告（9 个键，不各写一份）。"""
        return {
            "width": int(self.info.width),
            "height": int(self.info.height),
            "fps": float(self.info.fps),
            "pixel_format": str(self._actual_fourcc or self._fourcc or ""),
            "exposure_us": float(self._req_exposure_us or 0.0),
            "backend": str(self.backend_name or self.info.backend),
            "capability_source": (
                # 缓存命中的优先级最高：这一档**实际来自缓存**，即使硬件能力表
                # 也算出了同一档。先报 hw_caps 会让日志说"硬件选的"却掩盖
                # "这次其实没重新协商"。
                "cache" if self._cached_hit
                else ("hw_caps" if self._hw_caps is not None else "probe")
            ),
            "applied": dict(self.applied),
            "rejected": dict(self.rejected),
        }

    def measure_fps(self, duration: float = 1.0, warmup: int = 3) -> float:
        """实测摄像头真实帧率（读若干帧计时）。

        注意：暗光下摄像头会自动拉长曝光时间，帧率可能掉到个位数 ——
        这时的低帧率是光照问题，不是代码问题。
        """
        if self.cap is None:
            return 30.0
        for _ in range(warmup):
            self.cap.read()
        count = 0
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < duration:
            ret, frame = self.cap.read()
            if ret and frame is not None:
                count += 1
            else:
                break
        elapsed = time.perf_counter() - t0
        if count < 2 or elapsed <= 0:
            return 30.0
        fps = count / elapsed
        return float(fps) if fps > 1.0 else 30.0

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        # 构造/重开时已经验证过的首帧直接交付（不额外等设备下一帧）。
        if self._prefetched_frame is not None:
            frame = self._prefetched_frame
            ts = self._prefetched_ts or time.perf_counter()
            self._prefetched_frame = None
            self._prefetched_ts = 0.0
            return True, frame, ts
        assert self.cap is not None
        ret, frame = self.cap.read()
        t = time.perf_counter()
        if not ret or frame is None:
            return False, None, t
        return True, frame, t

    # ------------------------------------------------------------------
    def _clear_prefetched(self) -> None:
        self._prefetched_frame = None
        self._prefetched_ts = 0.0

    def _open_capture(self, api: int | None, width: int, height: int, *,
                      fourcc: str | None = None, fps: float | None = None):
        """打开 `cv2.VideoCapture`：MSMF 一次带属性+超时，旧版/替身回退 2 参数 + set。

        为什么不能继续「2 参数打开 + 连续 4 次 cap.set」：MSMF 每次 set 都会
        重新协商 Media Foundation topology（单步可达数秒）；没有
        `CAP_PROP_READ_TIMEOUT_MSEC` 时坏态 `cap.read()` 还要在 C++ 里死等 ~10 s。
        """
        global _MSMF_TIMEOUT_PARAMS_SUPPORTED, _MSMF_OPEN_PARAMS_SUPPORTED
        api_id = int(cv2.CAP_ANY if api is None else api)
        fc = str(self._fourcc if fourcc is None else fourcc or "")
        fps_req = float(self._fps_req if fps is None else fps)
        props: list[tuple[int, int]] = []
        if fc:
            try:
                fc_val = int(cv2.VideoWriter.fourcc(*fc))
            except Exception:                                # noqa: BLE001
                fc_val = 0
            if fc_val:
                props.append((int(cv2.CAP_PROP_FOURCC), fc_val))
        if int(width or 0) > 0:
            props.append((int(cv2.CAP_PROP_FRAME_WIDTH), int(width)))
        if int(height or 0) > 0:
            props.append((int(cv2.CAP_PROP_FRAME_HEIGHT), int(height)))
        if fps_req > 0:
            props.append((int(cv2.CAP_PROP_FPS), int(round(fps_req))))
        props.append((int(cv2.CAP_PROP_BUFFERSIZE), 1))

        def _flatten(pairs: list[tuple[int, int]]) -> list[int]:
            out: list[int] = []
            for prop, val in pairs:
                out.extend([int(prop), int(val)])
            return out

        cap = None
        opened_via_params = False
        real_vc = (cv2.VideoCapture is _REAL_VIDEO_CAPTURE)
        if api_id == cv2.CAP_MSMF:
            base_params = _flatten(props)
            timeout_pairs: list[tuple[int, int]] = []
            open_to = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
            read_to = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
            if open_to is not None and read_to is not None:
                ff_budget = float(getattr(self, "_first_frame_timeout_s", 3.0))
                timeout_ms = max(2000, min(int(max(ff_budget, 0.0) * 1000), 7000))
                timeout_pairs = [(int(open_to), timeout_ms),
                                 (int(read_to), timeout_ms)]
            timeout_params: list[int] = []
            if timeout_pairs and (not real_vc
                                  or _MSMF_TIMEOUT_PARAMS_SUPPORTED is not False):
                timeout_params = _flatten(timeout_pairs + props)
            include_base = bool(base_params)
            if real_vc and _MSMF_OPEN_PARAMS_SUPPORTED is False:
                include_base = False
            attempts: list[tuple[list[int], str]] = []
            if timeout_params:
                attempts.append((timeout_params, "timeout"))
            if include_base and (not attempts
                                 or attempts[0][0] != base_params):
                attempts.append((base_params, "base"))
            for attempt_params, kind in attempts:
                cand = None
                try:
                    cand = cv2.VideoCapture(self._index, api_id, attempt_params)
                except (TypeError, cv2.error):
                    cand = None
                if cand is None:
                    continue
                try:
                    is_open = bool(cand.isOpened())
                except Exception:                            # noqa: BLE001
                    is_open = False
                if is_open:
                    cap = cand
                    opened_via_params = True
                    if real_vc:
                        if kind == "timeout":
                            _MSMF_TIMEOUT_PARAMS_SUPPORTED = True
                        else:
                            _MSMF_OPEN_PARAMS_SUPPORTED = True
                    break
                try:
                    cand.release()
                except Exception:                            # noqa: BLE001
                    pass
                if real_vc:
                    # 该 OpenCV 的 MSMF 不支持这些 open params（实测 prop 53/54 与
                    # FOURCC prop 6 会被 openFinalize 拒收）：记住，后续直接回退。
                    if kind == "timeout":
                        _MSMF_TIMEOUT_PARAMS_SUPPORTED = False
                    else:
                        _MSMF_OPEN_PARAMS_SUPPORTED = False
        if cap is None:
            cap = cv2.VideoCapture(self._index, api_id)
        # 真实 OpenCV 的 3 参数打开已把属性写进去，不再逐条 set；
        # 替身（测试 monkeypatch 的工厂）或回退路径必须补 set（测试靠它观测请求档）。
        if not (opened_via_params and real_vc):
            try:
                is_open_now = bool(cap.isOpened())
            except Exception:                                # noqa: BLE001
                is_open_now = False
            if is_open_now:
                for prop, val in props:
                    try:
                        cap.set(prop, val)
                    except Exception:                        # noqa: BLE001
                        pass
        return cap

    def _open_attempt(self, width: int, height: int, api: int | None = None):
        """按给定分辨率重开一次，返回可用的 cap（画面非全黑）或 None。"""
        use_api = api if api is not None else (self._api if self._api is not None else cv2.CAP_ANY)
        self._clear_prefetched()
        cap = self._open_capture(use_api, width, height)
        if not cap.isOpened():
            cap.release()
            return None
        frame = None
        frame_ts = 0.0
        for _ in range(12):
            ret, f = cap.read()
            if ret and f is not None:
                frame = f
                frame_ts = time.perf_counter()
                if float(f.std()) > BLACK_FRAME_STD:
                    break
            else:
                time.sleep(0.03)
        if frame is None or float(frame.std()) <= BLACK_FRAME_STD:
            cap.release()
            self._clear_prefetched()
            return None
        self._prefetched_frame = frame
        self._prefetched_ts = frame_ts or time.perf_counter()
        return cap

    @staticmethod
    def _measure_rate(cap, budget: float = 0.25, warmup: int = 2) -> float:
        for _ in range(warmup):
            cap.read()
        n = 0
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < budget:
            ok, _f = cap.read()
            if ok:
                n += 1
        dt = max(time.perf_counter() - t0, 1e-6)
        return n / dt


    def _raw_open(self, api: int, width: int, height: int):
        """探测用的快速打开：只等首帧，不做全黑多帧检查。

        ⚠️ **这里也会慢，而且慢得很隐蔽**（2026-10-14 实测）：
        缓存命中时走的就是这条路径，看上去"只是开一下"。但实测**同一型号的两台相机**
        在 MSMF 下差别巨大：

            相机 0：0.63 ~ 2.0 s
            相机 1：9.7 s（负载高时到过 40.7 s）

        所以它不能是静默的 —— 用户点「标定前置检查」之后，
        **两路都开好之前一个画面都没有**（实测累计 44.9 s），
        而屏幕上什么都不说。那与"卡死"在用户眼里没有区别。

        调用方（`__init__` 的缓存分支 / `optimize_mode`）负责打印上下文，
        这里只保证**打开动作本身**可被观测：先报"开始打开"，成功/失败各报一次。
        """
        self._clear_prefetched()
        t0 = time.perf_counter()
        cap = self._open_capture(api, width, height)
        if not cap.isOpened():
            cap.release()
            return None
        for _ in range(3):
            ret, f = cap.read()
            if ret and f is not None and float(f.std()) > BLACK_FRAME_STD:
                ts = time.perf_counter()
                self._prefetched_frame = f
                self._prefetched_ts = ts
                took = ts - t0
                # 只有**真的等了一会儿**才值得报一句（<2s 属于正常，报了是噪音）
                if took >= 2.0:
                    print(f"[相机 {self._index}] 打开用了 {took:.1f}s（{backend_name(api)} "
                          f"请求 {width}x{height}）", flush=True)
                return cap
        cap.release()
        self._clear_prefetched()
        return None

    def optimize_mode(self, target_fps: float = 25.0, budget: float = 0.25) -> None:
        """自动挑出"这个摄像头跑得最顺"的后端与分辨率，并缓存结果。

        为什么要挑后端：实测同一台 USB 摄像头
            DSHOW  打开 0.7 s，1080p 只有 4.3 fps
            MSMF   打开 6.8 s，1080p 有 32.5 fps
        差别是 7 倍。但 MSMF 打开很慢，所以绝不能每个分辨率都开一次 ——
        **先只比后端（2 次打开），只有最好的后端还达不到目标帧率时才去试分辨率。**
        结果缓存到 config/camera_modes.json，之后启动直接用它打开。
        """
        cache = _load_mode_cache()
        api = self._api if self._api is not None else cv2.CAP_DSHOW
        name = self.backend_name or "DSHOW"
        # 当前帧率不达标时先看硬件能力表：构造时查过就直接用，否则现场查一次
        # （毫秒级）；查不到才走旧的 CANDIDATE_MODES 兜底。
        try:
            from . import camera_capabilities as caps_helper
        except Exception:                                    # noqa: BLE001
            caps_helper = None
        caps = self._hw_caps
        if caps is None and caps_helper is not None:
            try:
                caps = caps_helper.query_usb_capabilities(index=self._index)
            except Exception:                                # noqa: BLE001
                caps = None
            if caps is not None and caps.modes:
                self._hw_caps = caps
        dev_id = str(getattr(caps, "device_id", "") or "") if caps is not None else ""
        cw = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        ch = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cur_rate = self._measure_rate(self.cap, budget)

        # ⚠️ **刚打开时帧率可能测成 0.0，必须等它稳下来再判**（2026-10-14 修）
        #
        # 实测（相机 1，MSMF）：打开成功后立刻测，得到 **0.0 fps**，
        # 而同一台相机**缓存里记的是 25.08 fps**。于是这里误判"太慢"，
        # 触发下面那个**每个分辨率都要重开 30 秒**的搜索 ——
        # 5 个候选 = **150 秒纯浪费**，最后还绕回一个更差的模式。
        #
        # 刚打开的相机还没开始出帧（或首帧还没到）时，测出来必然是 0 ——
        # 那是**测量时机的问题，不是设备慢**。所以先等首帧、再测；
        # 仍为 0 就再等一会儿重测，最多 ~6 秒。**"测不准"不能当成"设备不行"。**
        if cur_rate < 0.1:
            t_wait = time.perf_counter()
            while time.perf_counter() - t_wait < 6.0:
                time.sleep(0.25)
                cur_rate = self._measure_rate(self.cap, 0.4)
                if cur_rate >= 0.1:
                    break
            if cur_rate < 0.1:
                print(f"[相机 {self._index}] 等了 6 秒仍测不到帧"
                      f"（相机可能没真的在出帧）—— 按 0 fps 处理", flush=True)
            else:
                print(f"[相机 {self._index}] 刚打开时测不到帧，等了 "
                      f"{time.perf_counter() - t_wait:.1f}s 后测到 {cur_rate:.1f} fps",
                      flush=True)

        # 快路径：已经够快就什么都不做（内置摄像头 1080p 有 29 fps，走这条）。
        # 但仍要把实测帧率记下来 —— CAP_PROP_FPS 会返回"请求值 60"，
        # 拿它去写录像会让播放速度错一倍。
        if cur_rate >= target_fps * 0.9:
            self.mode_fps = cur_rate
            self.mode_probed = True
            _remember_mode_cache(cache, self._index, dev_id, {
                "v": 2, "backend": name, "width": cw, "height": ch,
                "actual_width": cw, "actual_height": ch,
                "fps": round(cur_rate, 2),
            })
            _save_mode_cache(cache)
            return

        # 真的慢（不是"没测到"）才走搜索。而且**只要缓存里已经有一个可用的模式，
        # 就先别搜** —— 缓存的模式是"上次实测够快"才写进去的，重新搜一轮
        # 每个候选都要 30 秒，代价远大于收益。
        cached = _find_mode_cache(cache, self._index, dev_id)
        if cached and cached.get("v") == 2 and cached.get("fps", 0) >= target_fps * 0.9:
            print(f"[相机 {self._index}] 当前 {cw}x{ch} 只有 {cur_rate:.1f} fps，"
                  f"但缓存里有上次实测 {cached.get('fps')} fps 的模式"
                  f"（{cached.get('backend')} {cached.get('width')}x{cached.get('height')}）——"
                  f"**沿用缓存，不做昂贵搜索**", flush=True)
            self._clear_prefetched()
            self.cap.release()
            cap2 = self._raw_open(api, int(cached["width"]), int(cached["height"]))
            if cap2 is not None:
                self.cap = cap2
                self.backend_name = str(cached["backend"])
                self._api = api
                self.mode_fps = float(cached.get("fps") or 0.0)
                self.mode_probed = True
                return
            print(f"[相机 {self._index}] 缓存的模式这次打不开，改为搜索", flush=True)

        self._clear_prefetched()
        self.cap.release()
        self.cap = None
        print(f"[相机 {self._index}] 当前 {cw}x{ch} 只有 {cur_rate:.1f} fps，"
              f"正在寻找更合适的模式（约 10-40 秒，只需一次）…", flush=True)
        # best 里存的是**请求值**（rw, rh）—— 必须用它重开。
        # 真实例：请求 1024x768 能得到 1280x720@29fps，
        # 但按"实际值 1280x720"重开只有 10 fps（DSHOW 选了不同的内部模式）。
        best = (name, api, cw, ch, cw, ch, cur_rate)
        # 同一后端下逐个分辨率试。DSHOW 打开只要 0.7 秒，试几个可以接受；
        # MSMF 打开要 7 秒且每次 set 都要重协商，所以**不做后端对比**
        # （实测那样启动要 30-60 秒，比卡顿更难受）。
        #
        # ⚡ 有硬件能力表时，候选**只从硬件真实存在的档里取**（按分辨率递减），
        # 不再遍历写死的 CANDIDATE_MODES 去试硬件根本不支持的档。没有能力表
        # （非 Windows / 假测试替身 / 查询失败）才保留旧的盲搜语义。
        if caps is not None and caps_helper is not None:
            hw = caps_helper.fallback_modes_below(
                caps.modes, (cw, ch), target_fps=target_fps)
            search_modes = [(m.width, m.height) for m in hw]
            if search_modes:
                print(f"[相机 {self._index}] 硬件档优先，只试真实存在的 "
                      f"{len(search_modes)} 档："
                      + "、".join(f"{w}x{h}" for w, h in search_modes),
                      flush=True)
            else:
                search_modes = list(CANDIDATE_MODES)
        else:
            search_modes = list(CANDIDATE_MODES)
        for (rw, rh) in search_modes:
            if (rw, rh) == (cw, ch):
                continue
            cap = self._raw_open(api, rw, rh)
            if cap is None:
                continue
            gw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            gh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            rate = self._measure_rate(cap, budget)
            cap.release()
            self._clear_prefetched()
            print(f"    请求 {rw}x{rh} -> 实际 {gw}x{gh} @ {rate:.1f} fps", flush=True)
            # 评分 = 像素数 x min(帧率, 目标)：既不牺牲流畅度，也不白白降分辨率
            if (gw * gh * min(rate, target_fps)) > (best[4] * best[5] * min(best[6], target_fps)):
                best = (name, api, rw, rh, gw, gh, rate)

        name, api, bw, bh, aw, ah, brate = best
        self.cap = self._open_attempt(bw, bh, api=api)
        if self.cap is None:
            self.cap = self._open_attempt(cw, ch, api=api)
            if self.cap is None:
                raise RuntimeError(f"摄像头 {self._index} 重新打开失败")
            return
        self.mode_probed = True
        self.mode_fps = brate
        self.backend_name = name
        self._api = api
        gw = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        gh = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # 重开之后必须复测一次：请求值 → 实际模式 的映射不是一一对应的，
        # 不复测就可能"报告 29 fps、实际 10 fps"
        verify = self._measure_rate(self.cap, budget)
        if verify < brate * 0.6:
            print(f"[相机 {self._index}] 警告：重开后实测只有 {verify:.1f} fps"
                  f"（探测时 {brate:.1f}），已按实测值记录", flush=True)
            brate = verify
        self.mode_fps = brate
        if (gw, gh) != (cw, ch) or brate > cur_rate * 1.3:
            print(f"[相机 {self._index}] 自动改到 请求{bw}x{bh} -> 实际 {gw}x{gh} "
                  f"@ {brate:.1f} fps（原 {cw}x{ch} @ {cur_rate:.1f} fps）")
        _remember_mode_cache(cache, self._index, dev_id, {
            "v": 2, "backend": name, "width": bw, "height": bh,
            "actual_width": gw, "actual_height": gh, "fps": round(brate, 2),
        })
        _save_mode_cache(cache)

    def release(self) -> None:
        self._clear_prefetched()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    @property
    def is_live(self) -> bool:
        return True


class FileSource(VideoSource):
    """视频文件。时间戳用文件里的帧号 / fps，保证预测的时间轴正确。"""

    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"视频文件不存在：{p}")
        self.cap = cv2.VideoCapture(str(p))
        if not self.cap.isOpened():
            # 打开失败也必须 release：Windows 上一个失败的 VideoCapture 可能已
            # 占住设备/文件句柄，不释放会让"同一进程里重试打开"或删除这个文件失败。
            self.cap.release()
            raise RuntimeError(f"无法打开视频：{p}")
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 30.0
        self.info = SourceInfo("video", w, h, fps, "file", str(p))
        self.path = p
        self._idx = 0
        self._fps = fps if fps > 0 else 30.0

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        ret, frame = self.cap.read()
        t = self._idx / self._fps
        if ret and frame is not None:
            self._idx += 1
        return ret, frame, t

    def release(self) -> None:
        self.cap.release()


def open_camera_source(
    *,
    index: int | None = None,
    identity: str = "",
    port: str = "",
    symbolic_link: str = "",
    serial: str = "",
    cti_path: str = "",
    width: int = 1280,
    height: int = 720,
    fps: float = 30.0,
    backend: int | None = None,
    optimize: bool = False,
    first_frame_timeout_s: float = 3.0,
    capture_api: str = "auto",
    exposure_us: float = 0.0,
) -> VideoSource:
    """按 `capture_api` 打开相机：MF（按 symlink）、GenTL（按 serial）或 OpenCV（按编号）。

    - ``opencv``：原 `CameraSource`，行为不变；
    - ``mf``：必须给 identity/port/symbolic_link；不给就报错，不猜编号；
    - ``gentl``：必须给 serial；由 Harvesters + MVS GenTL producer 打开，
      **绝不**把 GenTL 设备塞进 OpenCV 编号空间；
    - ``auto``：有 identity/port 先走 MF；有 serial 时走 GenTL；否则回退 OpenCV。
    """
    api = (capture_api or "auto").strip().lower()
    if api not in ("auto", "mf", "opencv", "gentl"):
        raise ValueError(
            f"capture_api 只能是 auto/mf/opencv/gentl，收到 {capture_api!r}")
    if api in ("auto", "gentl") and str(serial or "").strip():
        from .harvester_camera import HarvesterSource  # 惰性：不用 GenTL 不加载 SDK
        # 2026-11-29：这里以前**丢掉 exposure_us** —— 于是
        # `open_camera_source(capture_api="gentl", exposure_us=100)` 静默无效。
        # `HarvesterSource` 本来就支持它（harvester_camera.py:490），只是没传。
        return HarvesterSource(
            str(serial).strip(), width=width, height=height, fps=fps,
            exposure_us=float(exposure_us or 0.0), cti_path=cti_path)
    if api == "gentl":
        raise RuntimeError(
            "capture_api=gentl 需要相机 serial；显式数字编号没有 GenTL 身份。"
            "请先在「相机设备」里识别 Hikrobot 相机并绑定 serial。")
    if api in ("auto", "mf") and (identity or port or symbolic_link):
        try:
            from .mf_camera import MFCameraSource  # 惰性：不用 MF 就不加载 COM
            return MFCameraSource(
                identity=identity, port=port, symbolic_link=symbolic_link,
                width=width, height=height, fps=fps,
                read_timeout_s=float(first_frame_timeout_s or 3.0))
        except Exception as exc:                         # noqa: BLE001
            if api == "mf":
                raise
            print(f"[采集] MF 不可用，回退 OpenCV：{exc}", flush=True)
    elif api == "mf":
        raise RuntimeError(
            "capture_api=mf 需要 identity/port/symbolic_link；"
            "显式数字编号没有设备身份，请用 capture_api=opencv")
    if index is None:
        raise RuntimeError(
            "capture_api=opencv 需要相机编号；按角色/设备打开请给 identity/port")
    return CameraSource(
        index=int(index), width=width, height=height, fps=fps,
        backend=backend, optimize=optimize,
        first_frame_timeout_s=first_frame_timeout_s,
        exposure_us=exposure_us)


class ImageSource(VideoSource):
    """单张图片（可以喂一个文件夹，当序列处理）。"""

    def __init__(self, paths: Sequence[str | Path], fps: float = 30.0) -> None:
        self.paths = [Path(p) for p in paths]
        if not self.paths:
            raise ValueError("没有可用的图片")
        first = cv2.imread(str(self.paths[0]), cv2.IMREAD_COLOR)
        if first is None:
            raise RuntimeError(f"无法读取图片：{self.paths[0]}")
        h, w = first.shape[:2]
        self.info = SourceInfo("image", w, h, fps, "file", str(self.paths[0]))
        self._fps = fps
        self._idx = 0

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        if self._idx >= len(self.paths):
            return False, None, self._idx / self._fps
        p = self.paths[self._idx]
        frame = cv2.imread(str(p), cv2.IMREAD_COLOR)
        t = self._idx / self._fps
        self._idx += 1
        if frame is None:
            return False, None, t
        return True, frame, t


# ---------------------------------------------------------------------------
# 「什么算图片」—— 全项目唯一的答案在这里
# ---------------------------------------------------------------------------
#
# 这份后缀清单原来写了三遍（`open_source` 里两遍 + `stereo/pair_source.py`
# 的 `IMG_EXT`）。漏改一处的后果不是报错，而是**同一个文件夹在一个入口能读、
# 在另一个入口读成空**（或者单张图被当成视频打不开）—— 静默的不一致。
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"})


def image_files(path: str | Path) -> list[Path]:
    """`path` 是图片目录 -> 目录里的图片（按名排序）；是单张图片 -> `[它]`；否则 `[]`。"""
    p = Path(path)
    if p.is_dir():
        return sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)
    return [p] if p.suffix.lower() in IMAGE_EXTENSIONS else []


def infer_source_kind(path: str | Path) -> str:
    """**没给 `kind=` 时**靠路径猜类型 —— 全项目唯一一份推断（即重构前的行为）。

    空目录也判 `images`：由 `ImageSource` 报出「没有可用的图片」，
    比当视频去 `cv2.VideoCapture(目录)` 报「无法打开视频」更能指到问题。
    """
    p = Path(path)
    if p.is_dir() or p.suffix.lower() in IMAGE_EXTENSIONS:
        return "images"
    return "file"


# ---------------------------------------------------------------------------
# 三种源注册为 `source` 插件（`docs/插件化架构.md` §3）
# ---------------------------------------------------------------------------
# 三个工厂吃同一套参数 `(path=None, camera=None, **kwargs)`：`open_source` 是
# **唯一**装配口，`stereo/pair_source.py` 与 `apps/tools/capture_board.py` 都委托它。
# 以前这条装配路径有三份，第三份（`capture_board`）只支持 camera/video。


def _build_camera(*, path: str | Path | None = None,
                  camera: int | None = None, **kwargs) -> VideoSource:
    """实时相机。`path` 忽略（相机没有路径）；`camera=None` 就是 0 号。"""
    return CameraSource(index=0 if camera is None else camera, **kwargs)


def _build_file(*, path: str | Path | None = None,
                camera: int | None = None, **kwargs) -> VideoSource:
    """视频文件。**kwargs 不转发 —— 与重构前 `FileSource(p)` 逐字一致。"""
    if not path:
        raise ValueError("file 源必须给 path（视频文件路径）")
    return FileSource(path)


def _build_images(*, path: str | Path | None = None,
                  camera: int | None = None, **kwargs) -> VideoSource:
    """图片目录（或单张图片）当序列。`fps` 等 kwargs 转给 `ImageSource`。"""
    if not path:
        raise ValueError("images 源必须给 path（图片文件夹或单张图片）")
    files = image_files(path)
    if not files:
        raise ValueError(f"没有可用的图片：{path}")
    return ImageSource(files, **kwargs)


# 顺序 = 展示顺序（GUI 下拉/CLI help），首项就是默认项，两者不再是两件事。
# 默认 `camera`：重构前 `open_source()` 不传任何参数走的就是 CameraSource。
register("source", "camera", _build_camera,
         summary="实时相机（默认；接上相机直接跑，可边看边调）", default=True)
register("source", "file", _build_file,
         summary="视频文件（录好的片子，离线复算/对拍结果）")
register("source", "images", _build_images,
         summary="图片文件夹或单张图片（按文件名排序当序列，逐帧核对/标定）")


def open_camera_arg(
    camera: int | str | None = None,
    *,
    width: int | None = None,
    height: int | None = None,
    fps: float | None = None,
    backend: int | None = None,
    exposure_us: float | None = None,
) -> VideoSource:
    """统一的单路相机打开入口：同时支持数字索引 / OpenCV 角色 / GenTL 角色 / auto。

    为什么单列这一函数（2026-12-03）：
    ``run_realtime`` / ``record_mono`` / ``calibrate_focal`` / ``calibrate_color``
    各自做参数解析时，有的写死 ``type=int``（传角色名直接报 invalid int），
    有的只调 ``resolve_camera_arg``（传 GenTL 工业相机角色直接报错）。
    收归一处后，所有单路入口自动支持普通 USB 相机与工业 GenTL 相机。
    """
    from . import camera_registry as cr

    use_backend = INDEX_BACKEND if backend is None else backend
    cam_kwargs: dict = {"backend": use_backend}
    if width is not None:
        cam_kwargs["width"] = int(width)
    if height is not None:
        cam_kwargs["height"] = int(height)
    if fps is not None:
        cam_kwargs["fps"] = float(fps)
    if exposure_us is not None:
        cam_kwargs["exposure_us"] = float(exposure_us)

    if isinstance(camera, int):
        return CameraSource(index=camera, **cam_kwargs)

    raw = "" if camera is None else str(camera).strip()
    if not raw or raw.lower() == cr.AUTO_TOKEN:
        sel = cr.select_cameras_detailed(need=1)
        if not sel.ok:
            av = cr.camera_availability(need=1)
            raise RuntimeError(f"{av.reason}\n{av.remedy}")
        return CameraSource(index=sel.picks[0].index, **cam_kwargs)

    if raw.isdigit():
        return CameraSource(index=int(raw), **cam_kwargs)

    # 角色名：先看是不是 GenTL 工业相机（它没有 OpenCV 采集索引，必须按 serial 打开）
    reg = cr.load_registry()
    role = reg.roles.get(raw)
    if role is not None and getattr(role, "backend", "opencv") == "gentl":
        from .harvester_camera import HarvesterSource

        return HarvesterSource(
            serial=role.serial,
            model=getattr(role, "name", "") or "",
            width=int(width or 0),
            height=int(height or 0),
            fps=float(fps or 0.0),
            exposure_us=float(exposure_us or 0.0),
            cti_path=getattr(role, "cti_path", "") or "",
        )

    idx = cr.resolve_camera_arg(raw, interactive=False)
    if idx is None:
        raise RuntimeError(f"无法将相机参数 {raw!r} 解析为相机索引；请先运行 apps/tools/cameras.py list 检查。")
    return CameraSource(index=idx, **cam_kwargs)


def open_source(path: str | None = None, camera: int | str | None = None,
                kind: str | None = None, **kwargs) -> VideoSource:
    """按 `kind=`（camera / file / images）或路径/摄像头编号打开帧源。

    三条路，优先级就是用户的意思：

    1. 给了 `kind=` -> 直接查注册表；名字拼错抛 `UnknownPlugin` 并列候选（R3，不猜）；
    2. 没给 `kind` 但给了 `path` -> 按**旧行为**推断（目录/图片后缀 = images，其余 = file）；
    3. 都没给 -> 默认项 `camera`（`camera=None` 即 0 号；字符串支持角色名 / GenTL / auto）。

    兼容性：`open_source(p)` / `open_source(camera=0)` 与重构前逐字同行为 ——
    推断只是"没给 kind 时的兼容路径"，不是主导航。
    """
    if kind is not None:
        return resolve("source", kind)(path=path, camera=camera, **kwargs)
    if path:
        return resolve("source", infer_source_kind(path))(path=path, **kwargs)
    if isinstance(camera, str):
        return open_camera_arg(camera, **kwargs)
    return resolve("source", "camera")(camera=camera, **kwargs)
