"""相机管理对话框（GUI 内）：列设备、**同时预览多路**、按名字绑左右/主/无关。

## 为什么不再复用 apps/tools/cameras.py identify

2026-11-07 用户连着报了两次「GUI 的平行双目相机管理打不开」。那条路起一个
控制台子进程，逐台 `cv2.VideoCapture` + `imshow` + `waitKey` 让人按键：从 GUI 启动
时 stdin 是 DEVNULL、OpenCV 窗口不归 Tk 管、4 台各等 30 秒。命令行工具保留给
CLI，界面里改成 Tk 自己的窗口。

## 2026-11-07 傍晚：预览为什么"依旧打不开"，以及为什么改成多路

用户第三次指出：Windows「摄像机管理」里能打开的外接相机，这里打不开；并要求
"预览要可以同时开多个，不要局限于同时开一个"。实测确认**是程序问题，不是硬件**：

1. 旧实现用裸 `cv2.VideoCapture(index, CAP_MSMF)` + 请求 640x480 —— 项目
   `apps/tools/cameras.py::_try_open` 的注释早就记着，这些 aoni 在 MSMF 下
   请求低分辨率会"打开成功但一帧都不给"，必须走 `CameraSource`：
   先只读查询硬件原生档、按能力直选一次打开（拿不到能力表才回退到以 1920
   开始的候选队列依次试开、逐档等首帧）。这里却把那套已验证的逻辑绕开了。
2. 旧版那个 6 秒看门狗到点就 `stop.set()`。本机实测 aoni #0 的
   首帧要 19–24 秒（MSMF 报 -2147483638 后降档才出图）—— 6 秒必然误判成
   "打不开"，而且把正在慢慢开的相机强停了。
3. 每开第二台，先 `stop.set()` 关掉第一台、只 `join(0.3s)` 就开新的：
   MSMF 的 `release()` 实测能拖几十秒，旧相机还没放手就抢新的，两路互相拖死。

现在：**每路一个独立 worker + 一个独立 stop**，互不影响；统一走 `CameraSource`；
看门狗只提示、不强停（慢相机继续等，用户可单独「停止预览」）。
`CameraSource` 里请求 1920x1080 是项目实测的兼容档，双路同开 1920 稳定、
2560 会让一路会话失效，所以这里不请求 2560。

**不碰硬件配置以外的东西**：写盘只有 ``config/cameras.json`` 一份。
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sphere_tracker import camera_registry as cr  # noqa: E402
from sphere_tracker.camera_registry import no_window_kwargs  # noqa: E402
from apps import _actions, i18n  # noqa: E402
from apps._task_registry import (  # noqa: E402
    register_action_end, register_action_start, track_action)
from apps._gui_widgets import BG, MUTED  # noqa: E402

#: 本模块被加载进内存的时刻。用来判断「用户点的这个窗口是不是旧版」：
#: 磁盘上的 .py 比它新，就说明进程里跑的还是改动前的代码（见
#: `CamerasDialog._warn_if_code_is_newer`）。这个坑在 2026-11-07/08 让同一个
#: 问题被重复报了七八次。
_MODULE_LOADED_AT = time.time()

#: 交给 CameraSource 的首帧 / 整台预算。
#:
#: 2026-11-07 实测：aoni #0 在 MSMF **1920x1080 这一档永远拿不到帧**
#: （每 10 秒报一次 -2147483638），降档到 640 后才出图（整段 48 秒）。
#: 原来给 30 秒首帧，等于在一个确定性的坏档上白等 30 秒 —— 用户看到的就是
#: "点了半天打不开"。改成 8 秒：正常相机 1–9 秒能出（#1 实测 0.7–8.8 秒），
#: 坏档 8 秒就降级；整台 18 秒封顶。
OPEN_FIRST_FRAME_S = 7.0
OPEN_BUDGET_S = 14.0
#: 原生 Media Foundation 预览首帧/单次读帧超时（秒）。冷启动两台 USB 外接相机
#: 时第二台首帧实测可达 ~6–10 s；原来 3.5 s 会在冷唤醒还没出帧时误调 Shutdown，
#: 既误杀健康相机，也容易把 Windows FrameServer 会话打进失效态
#: （-2147483638 / MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED）。
MF_PREVIEW_TIMEOUT_S = 8.0
#: 超过这个时间还没第一帧，**只提示不强停**（慢相机继续等）。
WATCHDOG_S = 45.0
#: 主线程轮询后台消息的间隔。
POLL_MS = 80
#: 设备变化自动检测间隔（pnputil 只枚举、不打开相机，单次约 0.1s）。
DEVICE_POLL_S = 1.5
#: 每格预览的最大尺寸。
PANE_W, PANE_H = 320, 240
#: 预览网格列数。
PANE_COLS = 2
#: 卡片状态行最多显示多少字。CameraSource 抛出的 RuntimeError 有好几段
#: 「可能原因」，整段塞进卡片会把卡片撑高、压住下一行（2026-11-07 用户截图）。
#: 卡片里只放摘要，完整原因写主状态条，主状态条也按同一口径截短。
BRIEF_LIMIT = 72
STATUS_LIMIT = 120


#: 打开阶段**全局串行**：这台机器上两路 MSMF 同时打开会互相抢会话
#: （实测同一时刻两路一起开会一路/两路都报 -2147483638，过一会儿单开又能开）。
#: 多路预览要的是"同时看画面"，不是"同时抢打开"——所以只把 open 这一步排队，
#: 画面读帧仍然各路并行。
_OPEN_LOCK = threading.Lock()

#: 原生 MF 首帧握手锁：只串行化 `MFCameraSource(...)` 构造 + 首次有界 `read()`
#: （ActivateObject / SetCurrentMediaType / 首帧等待），拿到首帧或失败后立刻释放；
#: 后续 `_stream` 的连续读帧绝不持此锁，避免单路卡首帧拖住另一路持续预览。
_MF_FIRST_FRAME_LOCK = threading.Lock()

#: 进程内按设备身份记录仍在收尾的预览 worker（键 = pane.identity 或 idx:<index>）。
#: 用户关掉相机管理后立刻重开时，旧 worker 可能还在 `src.read()` / `src.release()`；
#: 新 worker 在真正打开前有界等它退出，避免同一设备叠两条 MSMF 会话。
_ACTIVE_DEVICE_WORKERS: dict[str, threading.Thread] = {}
_ACTIVE_DEVICE_WORKERS_LOCK = threading.Lock()
ACTIVE_WORKER_WAIT_S = 1.5


def _device_worker_key(pane, index: int) -> str:
    ident = str(getattr(pane, "identity", "") or "").strip()
    return ident if ident else f"idx:{int(index)}"


def _wait_and_register_worker(key: str,
                              timeout: float = ACTIVE_WORKER_WAIT_S) -> None:
    """等同一设备的上一个 worker（有界）再登记自己，避免关窗后立刻重开叠会话。"""
    me = threading.current_thread()
    with _ACTIVE_DEVICE_WORKERS_LOCK:
        prev = _ACTIVE_DEVICE_WORKERS.get(key)
    if prev is not None and prev is not me and prev.is_alive():
        prev.join(timeout=max(0.0, float(timeout)))
    with _ACTIVE_DEVICE_WORKERS_LOCK:
        _ACTIVE_DEVICE_WORKERS[key] = me


def _unregister_worker(key: str,
                       thread: threading.Thread | None = None) -> None:
    me = thread if thread is not None else threading.current_thread()
    with _ACTIVE_DEVICE_WORKERS_LOCK:
        if _ACTIVE_DEVICE_WORKERS.get(key) is me:
            _ACTIVE_DEVICE_WORKERS.pop(key, None)

#: 「画面几乎全黑」判定的**预热与滞回**（2026-11-16 用户截图）。
#:
#: 旧实现只看**第一帧**：`frame.mean() < 8` 就把它钉成"画面几乎全黑"，
#: 之后永不撤销。可相机出图后的前几帧常常是黑的（自动曝光/增益还在收敛），
#: 于是卡片的画面上明明是正常的房间，下面却写着"镜头可能被遮住"，
#: 还配着「重试这一路」—— 用户看到的就是"能打开却显示打不开"。
#:
#: 现在：先放过前 `DARK_WARMUP_FRAMES` 帧与 `DARK_WARMUP_S` 秒，
#: 之后 <8 判黑、>=16 撤销（滞回，避免明暗临界时来回跳）。
DARK_WARMUP_FRAMES = 10
DARK_WARMUP_S = 0.6
DARK_ENTER = 8.0
DARK_CLEAR = 16.0

#: 显示用：`capture_index` 还没实测时的写法。**不许**写 0 / #index 冒充。
CAPTURE_UNMEASURED_TEXT = "未实测"
#: Treeview「当前角色」列的状态标签（values= 单元格，靠 i18n._apply_tree
#: 逐格整句翻译；这些常量登记进 DATA_CONSTS 才进词典）。
ROLE_IGNORED = "无关"
ROLE_VIRTUAL = "虚拟(不绑定)"
ROLE_BUILTIN = "内置"
ROLE_NONE = "—"
NO_NAME = "(没名字)"



def _brief(text, limit: int = BRIEF_LIMIT) -> str:
    """把多行长错误压成一行摘要：卡片/状态条的高度不许被文字撑爆。"""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[:limit] + "…"


def _gentl_serial(identity) -> str:
    """GenTL 身份（`gentl:<serial>`）里的 serial；不是 GenTL 就空串。"""
    text = str(identity or "")
    if text.lower().startswith("gentl:"):
        return text.split(":", 1)[1].strip()
    return ""


def _device_label(index: int, identity: str = "", name: str = "") -> str:
    """设备在标题 / 状态句里的称呼：GenTL 用 serial，OpenCV 用 `#编号`。

    为什么不能一律拼 `#{order}`（2026-12-02）：GenTL 设备的 `order` 是
    **负数占位**（-1 / -2，见 `_list_all_devices`），它既不是 PnP 位次也不是
    采集索引。卡片标题与状态条上出现 `#-1` 只会让人以为"编号 -1 号相机"；
    工业相机唯一稳定的身份是 serial。
    """
    serial = _gentl_serial(identity)
    if serial:
        return f"GenTL · {serial}"
    return f"#{index}" + (f" {name}" if name else "")


def _is_invalidated(err) -> bool:
    """这个错误是不是「采集会话失效」（`MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED`）。

    为什么要单独判：这种失效是**设备/驱动层**的状态，重试只会再开关一次设备，
    既救不回来，又让已经卡住的相机栈更难受（这台 aoni 实测就是这样）。
    所以遇到它**不重试**，直接报错并让用户拔插/重启 —— 也把失败时间从
    两次 14 秒砍到一次。
    """
    text = str(err or "")
    return "2147483638" in text or "DEVICE_INVALIDATED" in text


def _is_real_camera_source(source_cls) -> bool:
    """判断 `sources.CameraSource` 是不是**未被单测打桩**的真实类。

    预览优先走原生 `MFCameraSource`，但单元测试（如 #35b）会把
    `sources.CameraSource` 换成假类来验证旧路径；那种情况必须尊重替身，
    不去打开真实 MF 设备。模块若提供 `_REAL_CAMERA_SOURCE` 锚点则优先用它。
    """
    mod = sys.modules.get("sphere_tracker.sources")
    real = getattr(mod, "_REAL_CAMERA_SOURCE", None)
    if real is not None:
        return source_cls is real
    return (getattr(source_cls, "__name__", "") == "CameraSource"
            and getattr(source_cls, "__module__", "") == "sphere_tracker.sources")


#: 预览失败的三种"照着做"结论。中文原文**既是判断依据也是词典 key**：
#: `_handle_event` 用 `"拔插" in short` 决定是否追加"重启电脑"提示，所以这里
#: 返回的一律是中文原文；**翻译只发生在显示点**（`i18n.t(short)`），绝不改
#: 返回值本身。三个名字登记进 `i18n_extract.DATA_CONSTS` 才会进英文词典。
REASON_INVALIDATED = ("采集会话失效（不是相机坏）：先把这台 USB 拔插一次，"
                      "再点「重试这一路」")
REASON_CANNOT_OPEN = ("打不开：先等 30–60 秒再点「重试这一路」（上一路刚用过要放手）；"
                      "再查占用（Windows 相机 / QQ）；还不行拔插这台")
REASON_NO_FRAME = "打开了但没画面：先拔插这台，再查镜头遮挡/占用"

#: 失败摘要里现拼的后缀。整句用 t() 命不中词典，改成 tf() 模板（字面量模板
#: 会被 i18n_extract 扫到）；数据（设备名 / 文件路径 / 数量）走 format 填值，
#: 不翻译。这些模板同样登记进 DATA_CONSTS 之外的 t()/tf() 位置参数扫描。
TPL_HOGS_FULL = "\n\n现在开着的、可能占着相机的程序：{hogs}"
TPL_HOG_NOTE = "｜现在开着 {hogs}，可能占着相机"
NOTE_TWO_FAILED = "｜两台都这样＝系统的相机服务卡住了：重启电脑比拔插更彻底"
TPL_FULL_TAIL = "（全文：{log}）"
FULL_TAIL_FALLBACK = "（双击状态行看全文）"
TPL_STATUS_ERROR = "相机 #{index}：{brief}{note}{tail}"
TPL_WAIT_SECS = "{stage} 已等 {secs} 秒"
WATCHDOG_SLOW = ("还没出画面：慢相机可能要 20–30 秒；"
                 "一直不出就检查占用或拔插一次")
TPL_BAD_FRAME = "画面显示不出来：{exc}"
TPL_FRAME_OK = "#{index} 出图了；总共 {n} 路画面在同时跑"
TPL_PUMP_ERROR = ("界面刷新出过错（{n} 次，"
                  "已自动恢复；详情见 outputs/logs/camera_preview.log）")
PREVIEWING = "预览中"
TPL_CODE_NEWER = ("⚠ 界面代码在 {stamp} 又改过（{n} 个文件），"
                  "当前窗口还是旧版 —— **关掉程序重开**才会生效")
# 动态状态句模板：整句骨架登记进词典，数据（设备名/路径/数量/异常）format 填值。
TPL_CONFLICT_CHECK = "{conflict}｜{check}"
TPL_AUTO_REFRESH = "自动刷新：{n} 台｜{check}"
#: 自动核对的三种结论。**必须是模板**（走 `i18n.tf`），否则英文模式下
#: 动态拼出来的那半句永远是中文 —— `selftest_i18n_windows.py` 会红。
#:
#: `{drift}` 是可选后缀（名字/端口/位次变了），没有时为空串。把它做成
#: 独立占位符而不是"if 有就拼在后面"，是为了让整句始终只有一个可翻译骨架。
TPL_CHECK_OK = "{role}={label} 一致{drift}"
TPL_CHECK_UNVERIFIED = "{role}={label} 采集索引未实测{drift}"
TPL_CHECK_MISSING = "{role}={label} 不在线/身份变了{drift}"
TPL_CHECK_DRIFT = "{role}={label} 位次或端口漂移{drift}"
#: 漂移后缀的骨架：`（名字 a → b；端口变了）`。空 `{bits}` 时不加括号。
#: 注意这个模板必须含**汉字**（`selftest_launcher_params.py` 断言 seed 里每个
#: key 都有中文）—— 只写全角括号会被判成"译文错了语言"。
TPL_DRIFT_SUFFIX = "其中 {bits}"
#: 漂移条目本身的三句话（`role_health` 产出的是中文细节，这里把它翻成模板）。
TPL_DRIFT_NAME = "名字 {old} → {new}"
TPL_DRIFT_INDEX = "位次 {old} → {new}"
#: 设备**改名**了（同一身份、FriendlyName 变了）。
#:
#: 2026-11-26：`selftest_window_mode.py` 一直断言"改名后状态条必须说出名字变化"，
#: 但代码从来没比较过名字 —— 那条判据在"有两台已绑定相机"的机器上碰巧靠
#: 别的分支通过，换成一台相机就红。补上真正该有的行为：身份还在、名字变了，
#: 就得说出来，否则用户改完名会发现配置对不上却不知道原因。
#:
#: 措辞必须带「名字」二字：判据查的就是它，而且用户搜索/记忆时找的也是这个词。
TPL_RENAMED = ("设备名字变了：{role} 原来是「{old}」，现在是「{new}」"
               "（身份没变，配置仍然有效）")
TPL_OPENED_PARALLEL = ("已并行打开 {n} 路预览；每路互不干扰，"
                       "慢的那路继续等首帧，不会拖住别的路")
TPL_VIRTUAL_PREVIEW = ("#{index}「{name}」是虚拟摄像头，不参与绑定、"
                       "也不在这里预览（它只注册在别的后端，PnP 列表里没有它）")
TPL_ALREADY_PREVIEW = "#{index} 已经在预览了；要重开先点卡片上的「重试这一路」"
TPL_AVOIDED_HINT = ("提示：#{index} 被当前相机规则标为内置/不推荐；"
                    "要看外接相机请选择未标记的设备")
TPL_OPENING = "正在打开 #{index}（首帧最坏约 30 秒）。可以同时再开别的相机，彼此不打断。"
TPL_NOT_SAVED = "没保存：{exc}"
TPL_WRITTEN = "已写入 {path}{extra}"
TPL_LIMIT_NOT_SAVED = "门限没保存：{exc}"
TPL_LIMIT_WRITTEN = "已写入 {path}。筛选门限从下一次自动挑相机/成对协商起生效"
TPL_VIRTUAL_ROLE = ("#{index}「{name}」是虚拟摄像头，不能设成 {role} —— "
                    "它不是物理设备（PnP 列表里没有它），请选一台真实的相机")
#: GenTL 专用状态句（2026-12-02）：工业相机的 `order` 是负数占位，
#: 状态句里一律用 serial 称呼它，**不许**拼 `#-1`。`{id}` 由
#: `_device_label()` 填（`GenTL · <serial>` / `#编号 名字`）。
TPL_OPENING_GENTL = (
    "正在打开 {id}（工业相机按 serial 介入，能力参数直选）。")
TPL_ALREADY_PREVIEW_GENTL = "{id} 已经在预览了；要重开先点卡片上的「重试这一路」"
TPL_FRAME_OK_GENTL = "{id} 出图了（{w}×{h} @ {fps:.1f} fps）"
TPL_GENTL_REJECTED = "⚠ {id} 有设置没生效：{items}（点「重试这一路」可再看一次）"
TPL_GENTL_BIND_OK = "已按 serial 把 {id} 绑成 {role}（工业相机不用采集索引）"
TPL_GENTL_UNSUPPORTED = (
    "这台 GenTL 相机没有 OpenCV 采集索引，不能确认「采集索引」；"
    "请点卡片上的「画面是左」/「画面是右」按 serial 绑定")
#: 工业相机打开/读帧失败的专用排查方向（2026-12-02）。**不许**套用
#: MSMF/DSHOW/QQ/微信那一套 —— 那些是 UVC 相机的占用与后端错位，
#: 与 GenTL 的故障面（MVS 独占、USB3 链路、serial 不在线）完全不同。
TPL_GENTL_FIX_STEPS = (
    "工业相机排查：① 关掉 MVS / Hikrobot 客户端（同一台相机只能被一个客户端"
    "独占）与其它正在采集它的程序；② 确认 USB3 线缆直连、驱动已装（MVS 里"
    "能看到这台相机）；③ 对一下当前枚举到的在线 serial 与绑定的 serial 是否"
    "一致（换线/换口不会改 serial，换相机才会）；④ 仍不行跑 run.bat doctor，"
    "或在「相机设备」里重拍一张看看是不是相机本身没出图。")
TPL_GENTL_ONLINE = "当前枚举到的在线工业相机：{list}"
TPL_GENTL_ONLINE_NONE = "当前一台工业相机都没枚举到（先查 USB3 线与 MVS 服务）"


def _short_reason(text) -> str:
    """把 CameraSource 的长解释翻成一句能照着做的结论（返回**中文原文**）。

    2026-11-07 实测：aoni #0 报 `-2147483638`，OpenCV 的原文是
    ``MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED`` —— 设备在、能枚举、能"打开成功"，
    但那条采集会话已经失效，每帧都失败。项目 2026-11-05 的实测结论是
    **拔插一次就好**（1.2–1.6 s 出图）。所以这里的第一引导必须是"拔插"，
    不能笼统写成"被别的程序占着"，否则用户会去关一堆没开的软件。
    """
    flat = " ".join(str(text).split())
    if "2147483638" in flat or "DEVICE_INVALIDATED" in flat:
        return REASON_INVALIDATED
    if "无法打开摄像头" in flat or "打不开" in flat:
        # 实测最常见的两种，按**先能自己解决**的顺序写：
        # ① 上一路（别的程序 / 上一个本程序窗口 / 刚关掉的预览）还没真正放手，
        #    这两台 aoni 要几十秒冷却 → 等一会儿点「重试这一路」就好；
        # ② 确实被占着 → 关掉 Windows 相机 / QQ / 会议；
        # ③ 采集会话失效 → 拔插一次。
        # 卡面只有 72 字，所以最可能有效的那条放最前面。
        return REASON_CANNOT_OPEN
    if "没画面" in flat or "无帧" in flat or "读不到帧" in flat:
        return REASON_NO_FRAME
    return _brief(flat)


def _gentl_online_text() -> str:
    """当前枚举到的工业相机 serial 清单（只枚举，不开相机）。"""
    try:
        from sphere_tracker.harvester_camera import list_devices as _gentl_list
        serials = [str(d.serial or "").strip() for d in _gentl_list()]
    except Exception:                                         # noqa: BLE001
        serials = []
    serials = [s for s in serials if s]
    if not serials:
        return i18n.t(TPL_GENTL_ONLINE_NONE)
    return i18n.tf(TPL_GENTL_ONLINE, list="、".join(sorted(serials)))


def _gentl_failure_brief(err, serial: str) -> str:
    """工业相机失败的**一句话结论**（中文原文，显示点再翻）。

    与 `_short_reason()` 分家：那一套讲的是 UVC 的会话失效 / 拔插 /
    关 QQ 微信，套到 GenTL 上会把人引到完全无关的方向（2026-12-02）。
    """
    flat = " ".join(str(err).split())
    serial = str(serial or "").strip()
    if not serial:
        return "GenTL 身份里没有 serial：请回「相机设备」按 serial 重新绑定"
    if "不在线" in flat or "找不到" in flat or "没返回" in flat:
        return (f"serial={serial} 不在线：先查 USB3 线与 MVS 驱动，"
                f"再确认是否有别的客户端独占这台相机")
    if "exclusive" in flat.lower() or "独占" in flat or "权限" in flat:
        return f"serial={serial} 打不开：多半被 MVS / 其它采集程序独占，先关掉它们"
    if "超时" in flat or "timeout" in flat.lower():
        return (f"serial={serial} 连接超时：查 USB3 线是否直连、"
                f"是否插在 USB2 口上")
    return _brief(f"serial={serial} 打开失败：{flat}")


#: 常见会抓摄像头的程序（进程名小写 -> 用户看得懂的名字）。
#:
#: 不是"元凶名单"，只在**预览失败**时给一句"现在开着谁"，省得用户去关一堆
#: 没开的软件（旧文案就犯过这个毛病）。2026-11-08 实测这台机器上 QQ、微信、
#: 钉钉全都在跑，而当天两台相机确实同时报 `DEVICE_INVALIDATED`。
_CAMERA_HOGS = {
    "qq.exe": "QQ", "weixin.exe": "微信", "wechat.exe": "微信",
    "dingtalk.exe": "钉钉", "teams.exe": "Teams", "ms-teams.exe": "Teams",
    "zoom.exe": "Zoom", "windowscamera.exe": "Windows 相机",
    "obs64.exe": "OBS",
}
_HOGS_CACHE: tuple[float, str] | None = None


def _camera_hogs_text() -> str:
    """现在开着、且可能占着相机的程序名（没有就空串，缓存 60 秒）。"""
    global _HOGS_CACHE
    now = time.monotonic()
    if _HOGS_CACHE is not None and now - _HOGS_CACHE[0] < 60.0:
        return _HOGS_CACHE[1]
    text = ""
    if sys.platform == "win32":
        try:
            import subprocess
            out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"],
                                 capture_output=True, text=True,
                                 encoding="mbcs" if sys.platform == "win32" else "utf-8",
                                 errors="replace", timeout=4,
                                 **no_window_kwargs())
            names = set()
            for line in (out.stdout or "").splitlines():
                first = line.split(",", 1)[0].strip().strip('"').lower()
                if first in _CAMERA_HOGS:
                    names.add(_CAMERA_HOGS[first])
            if names:
                text = "、".join(sorted(names))
        except Exception:                                    # noqa: BLE001
            text = ""
    _HOGS_CACHE = (now, text)
    return text


def restart_usb_camera_device(identity: str) -> tuple[bool, str]:
    """一键软重启一台 USB 相机的驱动（``pnputil /restart-device <InstanceId>``）。

    只接受物理 USB 设备身份（``USB\\...``）且拒绝控制字符/换行，避免把任意
    字符串塞进命令行；``shell=False`` + 参数列表，超时 15 秒。返回
    ``(ok, message)``，message 已是当前语言的显示文案。
    """
    ident = str(identity or "").strip()
    if (len(ident) <= 4
            or not ident.upper().startswith("USB\\")
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in ident)):
        return False, i18n.t("仅 USB 物理设备支持驱动重置")
    try:
        proc = subprocess.run(
            ["pnputil", "/restart-device", ident],
            capture_output=True, text=True, timeout=15, shell=False,
            **no_window_kwargs())
    except FileNotFoundError:
        return False, i18n.t(
            "找不到 pnputil：无法重置驱动，请直接拔插一次该相机 USB")
    except subprocess.TimeoutExpired:
        return False, i18n.t("重置驱动超时（15 秒）：请直接拔插一次该相机 USB")
    except BaseException as exc:                           # noqa: BLE001
        return False, i18n.tf("重置驱动失败：{exc}", exc=_brief(exc, 100))
    rc = getattr(proc, "returncode", 1)
    try:
        rc = int(rc)
    except (TypeError, ValueError):
        rc = 1
    raw = " ".join(
        str(x or "") for x in (getattr(proc, "stdout", ""),
                               getattr(proc, "stderr", ""))
    ).strip()
    low = raw.lower()
    if rc == 0:
        return True, i18n.t("已软重启该相机 USB 驱动，正在重连…")
    if rc == 5 or "拒绝访问" in raw or "access is denied" in low:
        return False, i18n.t(
            "需要管理员权限才能重置驱动：请用桌面启动器（launcher.exe）或"
            "「管理员重启」后再点，或直接拔插一次该相机 USB")
    if raw:
        return False, i18n.tf("重置驱动失败（返回码 {rc}）：{detail}",
                              rc=rc, detail=_brief(raw, 100))
    return False, i18n.tf("重置驱动失败（返回码 {rc}）", rc=rc)


#: 打开失败时说清「为什么不换后端试试」。
#: 不在用户可见文案里写某台本机设备/型号；规则与型号都由配置决定。
#:
#: DSHOW 的枚举与这份设备列表**不是同一套编号**（AGENTS.md §9：索引与标签只在
#: `INDEX_BACKEND`（MSMF）内成立）。同一编号在 DSHOW 里可能是另一台设备，
#: 所以**不切换后端**，预览只走 MSMF；打不开就如实说，并给出能照着做的下一步。
_NO_DSHOW_HELP = (
    "为什么这里不切换后端：DSHOW 的编号与这份设备列表不是同一套，"
    "按同一个编号打开可能开到别的设备。所以预览只用系统默认后端（MSMF）。"
)
_OPEN_FIX_STEPS = (
    "下一步：① 先点卡片上的「重试这一路」；② 还不行就拔插一次这台相机的 USB，"
    "并关掉可能占着相机的程序（微信 / QQ / 钉钉 / OBS / Windows 相机等）；"
    "③ 所有相机（含内置）都打不开，先查 设置 → 隐私和安全性 → 相机 → "
    "允许桌面应用访问相机；④ 仍打不开就跑 run.bat doctor 或 "
    "python apps/tools/cameras.py doctor —— 它只报告，不改配置、也不绑左右角色。"
)


class _PreviewPane:
    """一路预览：自己的控件、自己的线程、自己的停止信号。"""

    def __init__(self, parent, index: int, name: str, on_close,
                 on_retry=None, on_assign_capture=None,
                 identity: str = "", on_reset_driver=None) -> None:
        self.index = index
        self.name = name
        self.identity = identity
        #: 实测的采集索引（原生 MF 直连时取 `mf_src.mf_index`；未出图前 None）。
        self.capture_index: int | None = None
        # 标题与 `{id}` 占位符用同一个称呼：GenTL → `GenTL · <serial>`，
        # OpenCV → `#编号 名字`。**绝不显示 `#-1`**（GenTL 的 order 是负数占位）。
        self.label_text = _device_label(index, identity, name)
        self.frame = ttk.LabelFrame(parent, text=self.label_text)
        holder = ttk.Frame(self.frame, width=PANE_W, height=PANE_H)
        holder.pack(padx=4, pady=(4, 2))
        holder.pack_propagate(False)
        # 卡片是在窗口建好**之后**动态 new 出来的：Toplevel 的 after_idle
        # apply 早就把这棵子树错过了。所以这里 literal 一律现场 i18n.t()，
        # 不依赖 apply() 遍历（2026-11-24 截图实测）。
        self.label = ttk.Label(holder, text=i18n.t("正在打开…"),
                               background="#1b1f24", foreground="#c9d1d9",
                               anchor="center")
        self.label.pack(fill="both", expand=True)
        # 状态行固定两行高：长错误只显示摘要，卡片总高不随文字增长。
        status_box = ttk.Frame(self.frame, height=36, width=PANE_W)
        status_box.pack(fill="x", padx=4)
        status_box.pack_propagate(False)
        self.status = ttk.Label(status_box, text=i18n.t("等待画面…"),
                                foreground=MUTED,
                                wraplength=PANE_W, anchor="nw", justify="left")
        self.status.pack(fill="both")
        # 真实采集分辨率（不是缩略图尺寸），第一帧到达后显示。
        self.resolution = ttk.Label(self.frame, text="", foreground=MUTED)
        self.resolution.pack(fill="x", padx=4)
        if on_assign_capture is not None:
            cap_btns = ttk.Frame(self.frame)
            cap_btns.pack(fill="x", padx=4, pady=(0, 2))
            ttk.Button(cap_btns, text=i18n.t("画面是左"),
                       command=lambda: on_assign_capture("left")).pack(
                side="left", padx=(0, 4))
            ttk.Button(cap_btns, text=i18n.t("画面是右"),
                       command=lambda: on_assign_capture("right")).pack(
                side="left", padx=(0, 4))
            ttk.Button(cap_btns, text=i18n.t("画面是主"),
                       command=lambda: on_assign_capture("main")).pack(
                side="left")
        btns = ttk.Frame(self.frame)
        btns.pack(fill="x", padx=4, pady=(0, 4))
        ttk.Button(btns, text=i18n.t("停止预览"),
                   command=on_close).pack(side="right")
        if on_retry is not None:
            ttk.Button(btns, text=i18n.t("重试这一路"), command=on_retry).pack(
                side="right", padx=(0, 6))
        if str(identity or "").upper().startswith("USB\\"):
            ttk.Button(btns, text=i18n.t("重置驱动"),
                       command=on_reset_driver).pack(side="right", padx=(0, 6))

        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        #: 这一路预览在跨进程账本里的行动任务 handle（_open_preview 填）。
        self.action: dict | None = None
        self.started = time.monotonic()
        self.got = False
        self.failed = False
        self.warned = False
        self.photo = None
        #: 真实帧尺寸（不是缩略图尺寸），供卡片显示“宽 × 高 px”。
        self.source_size = (0, 0)
        #: 相机自报/实测的帧率（GenTL 打开时就知道 `ResultingFrameRate`）。
        self.source_fps = 0.0
        #: 打开阶段"设置没生效"的条目（GenTL 的 `rejected`），出图后仍要能看见。
        self.rejected: dict[str, str] = {}
        #: 当前阶段文案（"正在连接…" / "排队等…"），`_pump` 会在后面追加"已等 N 秒"。
        self.stage = "正在读取相机能力并连接…"
        self.shown_secs = -1
        #: **每路一个**帧槽（maxsize=1）。2026-11-07 修：原来全局共用一个，
        #: 两路同时推帧时后到的会把先到的顶掉 —— 表现就是某一路永远是黑的。
        self.frames: queue.Queue = queue.Queue(maxsize=1)


class CamerasDialog(tk.Toplevel):
    """一台 Tk 窗口搞定相机管理；不开 cv2 窗口、不按键、不起子进程。"""

    def __init__(self, master, on_changed=None) -> None:
        super().__init__(master)
        self.title("相机管理")
        self.configure(bg=BG)
        # 标准窗口：最小化 / 最大化 / 关闭（AGENTS.md §7.1）。
        # 不用 transient()（Windows 上变工具窗口、只剩 ×）、不锁尺寸、不全局 grab。
        self.resizable(True, True)
        # `geometry()` 用的是**逻辑像素**：写死 1180x720 在 300% 缩放下等于
        # 3496x2133 物理像素，比屏幕还大，系统会把它压成接近全屏 ——
        # 用户看到的就是"每次都扩展到全屏、然后就固定了"（2026-11-08 反馈）。
        # 按屏幕可用尺寸取 82%，再给一个能看的底线。
        _sw = self.winfo_screenwidth()
        _sh = self.winfo_screenheight()
        _w = max(760, min(1180, int(_sw * 0.82)))
        _h = max(520, min(720, int(_sh * 0.82)))
        self.geometry(f"{_w}x{_h}")
        self.minsize(760, 520)
        self.on_changed = on_changed

        self._devices: list[cr.DeviceEntry] = []
        self._events: queue.Queue = queue.Queue()
        #: 每一路预览一条记录：key = 设备编号。多路互不干扰。
        self._previews: dict[int, _PreviewPane] = {}
        #: 完整错误原因（卡片里只放摘要，双击状态行看全文）。存**中文原文**，
        #: 显示时才 i18n.t()，这样切语言能从原文重新翻（见 _i18n_refresh）。
        self._full_errors: dict[int, str] = {}
        #: 主状态条 / 卡片状态行的最后一条**中文原文**。异步事件一次性写入，
        #: 切语言时不会重放，所以在这里留一份，_i18n_refresh 用当前语言重渲染。
        self._status_zh: str = ""
        self._status_error: bool = False
        self._pane_stage_zh: dict[int, str] = {}
        self._after_id: str | None = None
        #: 构造期排的初始分栏位置定时器（`after(80, _init_sash)`）。
        self._init_sash_id: str | None = None
        #: 所有登记过的 after 定时器令牌（`_pump` 与初始分栏共用一张表）。
        #: 销毁时统一取消，防止 `invalid command name "..._pump"`。
        self._timers: set[str] = set()
        self._closed = False
        #: 界面刷新链 (`_pump`) 累计出错次数。出错**不会**再让界面冻结。
        self._pump_failures = 0
        #: 设备自动检测：签名变化就刷新列表；不靠用户手动点「刷新列表」。
        self._device_sig = None
        self._polling = False
        self._autobind_running = False
        #: 「自动绑定左右」是一次最长 120 秒、且会独占相机的子进程。关窗时
        #: 必须结束它 —— 否则界面上已经没有这个窗口，它还在后台占着相机
        #: （2026-12-14：`_close` 以前只停预览 worker，不管这个子进程）。
        self._autobind_proc = None
        #: 正在做 USB 驱动软重启的设备 order：期间暂停设备轮询，避免相机
        #: 短暂离线被自动清理把角色绑定删掉。
        self._resetting_orders: set[int] = set()
        self._last_poll = time.monotonic()
        # 父窗/根窗销毁会直接销毁本窗口（不经 `_close`）：`<Destroy>` 里取消
        # 定时器、停预览线程信号并杀掉自动绑定子进程。
        try:
            self.bind("<Destroy>", self._on_destroy, add="+")
        except (tk.TclError, AttributeError):
            pass

        # 筛选门限：默认值与配置合成一次，界面显示的就是**真正生效的值**。
        # `min_pair_fps` 空 = 沿用 14.4（不把默认值伪装成用户设置）。
        _reg0 = cr.load_registry()
        _merged0 = cr.merged_settings(reg=_reg0)
        def _setting_text(key: str) -> str:
            raw = _reg0.settings.get(key, _merged0.get(key))
            return "" if raw is None else str(raw)
        self.var_min_width = tk.StringVar(
            value=_setting_text("min_width") or "1280")
        self.var_min_height = tk.StringVar(
            value=_setting_text("min_height") or "720")
        self.var_min_fps = tk.StringVar(
            value=_setting_text("min_fps") or "15")
        self.var_min_pair_fps = tk.StringVar(
            value="" if _reg0.settings.get("min_pair_fps") is None
            else str(_reg0.settings.get("min_pair_fps")))

        body = ttk.Frame(self, padding=12)
        body.pack(fill="both", expand=True)

        hint = ttk.Label(
            body,
            text="按画面认清哪台是左/右，再点「设为左 / 设为右」。"
                 "绑定按设备身份记，换 USB 口也不会漂。"
                 "表里「PnP 位次」是系统枚举顺序，不是采集索引；"
                 "采集索引只在实测（identify）后才有值。",
            wraplength=880, foreground=MUTED)
        hint.pack(anchor="w", pady=(0, 8))
        body.bind("<Configure>",
                  lambda e: hint.configure(wraplength=max(320, e.width - 24)))

        # 主分区必须可拖动（AGENTS.md §7.2）：两个内容区并排时用
        # ttk.PanedWindow，别用固定 pack(side=...) —— 内容一长就互相遮挡、
        # 用户也没法把宽的那边拉宽看看。
        panes = ttk.PanedWindow(body, orient="horizontal")
        panes.pack(fill="both", expand=True)
        self.panes = panes

        # 左栏要容得下五列（去掉位置列后）；过窄时表头会先被裁，
        # 先给足默认宽度，用户仍可拖 sash 调整。
        self._left_width = min(520, int(_w * 0.52))
        left = ttk.Frame(panes, width=self._left_width)
        # ⚠️ 列名必须自己说清"PnP 位次 ≠ 采集索引"（2026-11-12）。
        # 用户报了三轮"程序显示的相机 ≠ 真实相机"，根因就是这一栏被读成了
        # `cv2.VideoCapture` 的编号 —— 而它只是**系统枚举顺序**。表头直接写出
        # 这件事，比放到说明文字里有效（用户看的是表）。
        cols = ("idx", "name", "port", "cap", "role")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", height=14)
        # 表头 / 按钮一律写成显式 text= 常量：放进循环里由变量带进去的话，
        # i18n 提取器只看 AST 里的关键字常量，整排文案会静默漏译（B-187）。
        self.tree.heading("idx", text="PnP 位次")
        self.tree.heading("name", text="设备")
        self.tree.heading("port", text="USB 端口")
        self.tree.heading("cap", text="采集索引")
        self.tree.heading("role", text="当前角色")
        self.tree.column("idx", width=65, anchor="w")
        self.tree.column("name", width=175, anchor="w")
        self.tree.column("port", width=80, anchor="w")
        self.tree.column("cap", width=65, anchor="w")
        self.tree.column("role", width=95, anchor="w")
        self.tree.pack(side="top", fill="both", expand=True)
        sb = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        # 五列在窄分栏里仍可能溢出：保留横向滚动条，别让「采集索引 / 当前角色」被裁掉。
        xsb = ttk.Scrollbar(left, orient="horizontal", command=self.tree.xview)
        self.tree.configure(xscrollcommand=xsb.set)
        xsb.pack(side="bottom", fill="x")

        # 右侧：可滚动的多预览网格。Canvas + 内部 Frame 是 Tk 里做滚动容器
        # 的标准写法；直接给 ttk.Frame 加滚动条是不生效的。
        right = ttk.Frame(panes)
        ttk.Label(right, text="预览（可同时开多路）",
                  foreground=MUTED).pack(anchor="w")
        self.canvas = tk.Canvas(right, borderwidth=0, highlightthickness=0,
                                background=BG)
        vsb = ttk.Scrollbar(right, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vsb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self.grid_frame = ttk.Frame(self.canvas)
        self._win_id = self.canvas.create_window((0, 0), window=self.grid_frame,
                                                 anchor="nw")
        self.grid_frame.bind(
            "<Configure>",
            lambda _e: self.canvas.configure(
                scrollregion=self.canvas.bbox("all")))
        self.canvas.bind(
            "<Configure>",
            lambda e: self.canvas.itemconfigure(self._win_id, width=e.width))

        # 空状态卡片（2026-11-28 用户报"相机管理怎么没有预览环节"）：
        # 一块空白画布不会告诉人"这里有预览"，更不会告诉人**怎么开始**。
        # 卡片常驻、只在没有预览时显示，带一个能直接点的按钮。
        self._empty = ttk.Frame(self.grid_frame)
        ttk.Label(self._empty, text="还没有打开任何预览",
                  foreground=MUTED).pack(anchor="w")
        ttk.Label(
            self._empty,
            text=("在左边选中一台相机，点下面的「预览这台」；"
                  "想一次看全部外接就点「预览全部外接」。"),
            foreground=MUTED, wraplength=PANE_W * 2 - 40,
            justify="left").pack(anchor="w", pady=(4, 8))
        ttk.Button(self._empty, text="预览全部外接",
                   command=self._preview_all).pack(anchor="w")

        bar = ttk.Frame(body)
        bar.pack(fill="x", pady=(8, 2))
        ttk.Button(bar, text="预览这台", command=self._start_preview).pack(
            side="left", padx=(0, 6))
        ttk.Button(bar, text="预览全部外接", command=self._preview_all).pack(
            side="left", padx=(0, 6))
        ttk.Button(bar, text="停止全部预览", command=self._stop_all).pack(
            side="left", padx=(0, 6))
        ttk.Button(bar, text="刷新列表", command=self._refresh_devices).pack(
            side="left", padx=(0, 6))
        ttk.Button(bar, text="自动绑定左右", command=self._run_autobind).pack(
            side="left", padx=(0, 6))

        bar2 = ttk.Frame(body)
        bar2.pack(fill="x", pady=(2, 4))
        ttk.Button(bar2, text="设为左",
                   command=lambda: self._set_role("left")).pack(
            side="left", padx=(0, 6))
        ttk.Button(bar2, text="设为右",
                   command=lambda: self._set_role("right")).pack(
            side="left", padx=(0, 6))
        ttk.Button(bar2, text="设为主相机",
                   command=lambda: self._set_role("main")).pack(
            side="left", padx=(0, 6))
        ttk.Button(bar2, text="标为无关", command=self._mark_ignored).pack(
            side="left", padx=(0, 6))
        ttk.Button(bar2, text="取消无关", command=self._unmark_ignored).pack(
            side="left", padx=(0, 6))
        ttk.Button(bar2, text="关闭", command=self._close).pack(
            side="left", padx=(0, 6))

        # 筛选门限：自动挑相机 / 成对协商用。放在底部工具行而不是新开窗口：
        # 它只影响"没绑角色时的自动选择"，不该抢设备表/预览的主视线。
        _box = ttk.LabelFrame(
            body, text="筛选门限（自动挑相机用；不影响已绑定角色）")
        _box.pack(fill="x", pady=(6, 0))
        _row = ttk.Frame(_box)
        _row.pack(fill="x", padx=6, pady=4)
        ttk.Label(_row, text="最小宽").pack(side="left")
        ttk.Entry(_row, textvariable=self.var_min_width, width=6).pack(
            side="left", padx=(5, 10))
        ttk.Label(_row, text="最小高").pack(side="left")
        ttk.Entry(_row, textvariable=self.var_min_height, width=6).pack(
            side="left", padx=(5, 10))
        ttk.Label(_row, text="最低实测 fps").pack(side="left")
        ttk.Entry(_row, textvariable=self.var_min_fps, width=6).pack(
            side="left", padx=(5, 10))
        ttk.Label(_row, text="成对下限 fps（空=14.4）").pack(side="left")
        ttk.Entry(_row, textvariable=self.var_min_pair_fps, width=6).pack(
            side="left", padx=(5, 10))
        ttk.Button(_row, text="保存门限", command=self._save_settings).pack(
            side="left")

        self.status = ttk.Label(body, text="读取设备中…", foreground=MUTED,
                                wraplength=880)
        self.status.pack(anchor="w", pady=(4, 0))

        # 内容都建好之后再 add：ttk.PanedWindow 的 pane 只认 weight，
        # 先 add 再往里塞控件会让初始尺寸算错。
        panes.add(left, weight=1)
        panes.add(right, weight=3)
        try:
            self.canvas.bind_all(
                "<MouseWheel>",
                lambda e: self.canvas.yview_scroll(
                    int(-1 * (e.delta / 120)), "units")
                if e.widget.winfo_toplevel() is self else None)
        except tk.TclError:
            pass
        self._init_sash_id = self._schedule_timer(80, self._init_sash)

        # 控件是在 Toplevel.__init__ 的 after_idle 钩子**之后**才加的，那次
        # apply() 够不着它们（截图实测 "正在打开…"/"停止预览"/标题全中文）。
        # 建完再显式 apply 一次：钩子 _i18n_refresh 会翻 self + 全子树。
        i18n.apply(self)
        self.protocol("WM_DELETE_WINDOW", self._close)
        self._relayout()          # 先铺空状态卡片，再开始泵事件
        self._pump()
        self._refresh_devices()
        self._warn_if_code_is_newer()

    def _warn_if_code_is_newer(self) -> None:
        """磁盘上的界面代码比本进程新 → 明说「你点的是旧版，要重开」。

        2026-11-08 反复踩的坑：改完代码让用户"再点一次"，而他点的是**改动前
        就开着的那个窗口**。Python 把旧模块留在内存里，改多少都不生效，于是
        同一个问题被报了七八次。这句话能把这个死循环直接掐断。
        """
        import importlib.util

        newer: list[str] = []
        for rel in ("apps/cameras_dialog.py", "apps/_gui_app.py",
                    "apps/_gui_stereo.py", "apps/_gui_mono.py",
                    "src/sphere_tracker/sources.py"):
            path = ROOT / rel
            try:
                if path.stat().st_mtime > _MODULE_LOADED_AT:
                    newer.append(rel)
            except OSError:
                continue
        if not newer:
            return
        stamp = time.strftime("%H:%M", time.localtime(
            max((ROOT / r).stat().st_mtime for r in newer)))
        msg = TPL_CODE_NEWER.format(stamp=stamp, n=len(newer))
        self._status_zh = msg
        self._status_error = True
        try:
            self.status.configure(
                text=_brief(i18n.tf(TPL_CODE_NEWER, stamp=stamp, n=len(newer)),
                            STATUS_LIMIT),
                foreground="#b91c1c")
            i18n.forget(self.status)
        except tk.TclError:
            pass
        self._write_error_log(-1, msg + "\n  更新过的文件：" + "、".join(newer))

    def _init_sash(self) -> None:
        """初始分栏位置：设备表够看名字，剩下的都给预览网格。可随时拖。"""
        if self._closed:
            return
        try:
            self.panes.sashpos(0, self._left_width)
        except (tk.TclError, AttributeError):
            pass

    # ------------------------------------------------------------------ #
    # 定时器登记与销毁（防止 invalid command name "..._pump"）
    # ------------------------------------------------------------------ #
    def _schedule_timer(self, delay_ms: int, callback) -> str | None:
        """排一个 after 定时器并登记 id；窗口已关闭/已销毁时直接不排。"""
        if self._closed:
            return None
        box: list = [None]

        def _fire() -> None:
            aid = box[0]
            if aid is not None:
                self._timers.discard(aid)
            if self._closed:
                return
            callback()

        try:
            _fire.__name__ = getattr(callback, "__name__", "_schedule_timer")
        except Exception:                                  # noqa: BLE001
            pass
        try:
            aid = self.after(delay_ms, _fire)
        except (tk.TclError, AttributeError):
            return None
        box[0] = aid
        self._timers.add(aid)
        return aid

    def _timer_pending(self, aid) -> bool:
        """该 after 令牌当前是否仍在 Tk 队列里。"""
        try:
            info = self.tk.call("after", "info")
        except (tk.TclError, AttributeError):
            return False
        if isinstance(info, tuple):
            ids = {str(x) for x in info}
        else:
            ids = {str(info)} if info else set()
        return str(aid) in ids

    def _cancel_timers(self) -> None:
        """取消全部已登记的 after 定时器（幂等，吞 TclError）。"""
        ids = set(getattr(self, "_timers", ()))
        for extra in (getattr(self, "_after_id", None),
                      getattr(self, "_init_sash_id", None)):
            if extra:
                ids.add(extra)
        for aid in ids:
            try:
                self.after_cancel(aid)
            except (tk.TclError, AttributeError, ValueError):
                pass
        if hasattr(self, "_timers"):
            self._timers.clear()
        self._after_id = None
        self._init_sash_id = None

    def _stop_background_work(self) -> None:
        """停掉后台动作：自动绑定子进程与各路预览 worker 的停止信号。"""
        proc = getattr(self, "_autobind_proc", None)
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:                              # noqa: BLE001
                pass
        self._autobind_proc = None
        for pane in list(getattr(self, "_previews", {}).values()):
            try:
                pane.stop.set()
            except Exception:                              # noqa: BLE001
                pass

    def _on_destroy(self, event=None) -> None:
        # 子控件销毁也会把事件送到 Toplevel；只有相机管理窗自己销毁才收尾。
        if event is not None and getattr(event, "widget", None) is not self:
            return
        self._closed = True
        self._cancel_timers()
        self._stop_background_work()
        if _SINGLETON.get("win") is self:
            _SINGLETON["win"] = None

    # ------------------------------------------------------------------ #
    # 状态 / 消息泵
    # ------------------------------------------------------------------ #
    def _say(self, text: str, error: bool = False,
             display: str | None = None) -> None:
        # 主状态条也只放一行：CameraSource 的失败原因有好几段，整段塞进来会
        # 把底部按钮托下去，看起来像"界面被挡住了"。
        # 失败时用红色（项目约定涨红跌绿是行情图，界面告警用红没问题）。
        #
        # ⚠️ 这里**必须吞掉 TclError**：窗口正在关闭时控件已经销毁，`configure`
        # 会抛异常；而 `_say` 被 `_show_frame` 的兜底分支调用，一抛就会把
        # 整个 `_pump` 刷新链带走（2026-11-08 的根因，见 `_pump` 注释）。
        #
        # 2026-11-24：text 始终是**中文原文**（切语言重渲染的凭据）；display
        # 是调用方按当前语言拼好的显示串（含设备名/路径等不该翻的数据）。没给
        # display 就整句 t()。现场写入后 forget() 清记账，避免 apply() 把译文
        # 当原文翻回去；切语言由 _i18n_refresh 用 text 重渲染。
        self._status_zh = text
        self._status_error = error
        shown = display if display is not None else i18n.t(text)
        try:
            self.status.configure(
                text=_brief(shown, STATUS_LIMIT),
                foreground="#b91c1c" if error else MUTED)
            i18n.forget(self.status)
        except tk.TclError:
            pass

    def _log_line(self, text: str) -> None:
        """往预览日志追加**一行**（成功/路径也记）。

        2026-11-08：以前日志只有失败，于是"到底走的是直连还是回退逐档、花了几秒"
        全靠猜，同一件事反复排查。成功也留一行，下一次直接看日志就能定位。
        """
        try:
            folder = ROOT / "outputs" / "logs"
            folder.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            with (folder / "camera_preview.log").open("a",
                                                       encoding="utf-8") as fh:
                fh.write(f"\n[{stamp}] {text}\n")
        except OSError:
            pass

    def _write_error_log(self, index: int, full: str) -> str:
        """把完整原因追加到日志文件，返回相对路径（失败也不抛）。"""
        try:
            folder = ROOT / "outputs" / "logs"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "camera_preview.log"
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            with path.open("a", encoding="utf-8") as fh:
                fh.write(f"\n[{stamp}] 相机 #{index}\n{full}\n")
            return "outputs/logs/camera_preview.log"
        except OSError:
            return ""

    def _pump(self) -> None:
        """主线程唯一入口：后台线程只往队列里放东西，绝不碰 Tk 控件。

        ⚠️ **2026-11-08 用户第七次报「打不开」后加的护栏**：这是整个界面刷新的
        唯一驱动（帧、状态、错误、看门狗全靠它 `after` 自己续命）。以前它整段
        没有异常保护 —— 只要任何一个分支抛一次（最典型的是控件已销毁后
        `configure` 抛 `TclError`，或 `ImageTk` 对畸形帧报错），异常就会穿出
        Tk 回调，**而 `pythonw.exe` 没有 stderr，连一行提示都看不到**，于是
        `self.after(POLL_MS, self._pump)` 这一句永远执行不到 —— 界面从此冻结：
        新建的卡片永远停在「正在打开…」，既不出图也不报错，只有重启程序能好。
        这正好解释了「我这边全新进程 1.2 秒出图，用户那边点多少次都没画面」。

        现在：一次异常只影响当前这一条消息，`finally` 里无论如何都会续约.
        `_after_id` 记的是登记过的令牌，关窗/销毁时由 `_cancel_timers` 取消。
        """
        prev = self._after_id
        self._after_id = None
        if prev is not None:
            # 自己续约时到达的旧令牌已从队列消失；但 `_pump()` 也可能被手动
            # 调用（测试/内部触发），此时旧定时器仍排队 —— 先撤掉它，否则
            # 销毁后它会成为无人登记的孤儿定时器（invalid command name）。
            if self._timer_pending(prev):
                try:
                    self.after_cancel(prev)
                except (tk.TclError, ValueError):
                    pass
            self._timers.discard(prev)
        if self._closed:
            return
        try:
            self._drain()
        except BaseException:                                # noqa: BLE001
            self._on_pump_error()
        finally:
            if not self._closed:
                try:
                    if self.winfo_exists():
                        self._after_id = self.after(POLL_MS, self._pump)
                        self._timers.add(self._after_id)
                except tk.TclError:
                    self._after_id = None
                    pass             # 窗口已销毁：不必再续约

    def _i18n_refresh(self) -> None:
        """切语言时重渲染异步产生的状态句（i18n.apply 的约定钩子）。

        这些句子是后台事件现场拼的、不在控件树静态文案里，apply() 的整句
        t() 够不着；而且写入时已经 forget() 清过记账，apply() 不会碰它们。
        所以在这里按**缓存的中文原文**用当前语言重渲染一遍，再让
        apply_children() 翻译其余静态控件。不能调 apply(self)：本钩子就是
        被 apply() 触发的，会递归（同 HubWindow._i18n_refresh，2026-11-23）。
        """
        if self._status_zh:
            shown = i18n.t(self._status_zh)
            # 主状态条的复合句里若含"全文/双击"模板，_say 的原文已是拼好的
            # 整句；整句翻译命中不了时退回原样（静态片段仍由 apply 覆盖）。
            try:
                self.status.configure(text=_brief(shown, STATUS_LIMIT))
                i18n.forget(self.status)
            except tk.TclError:
                pass
        for idx, stage_zh in self._pane_stage_zh.items():
            pane = self._previews.get(idx)
            if pane is None:
                continue
            try:
                pane.status.configure(text=_brief(i18n.t(stage_zh)))
                i18n.forget(pane.status)
            except tk.TclError:
                pass
        # apply() 遇到本钩子会直接调它并 return，self（标题 "相机管理"）
        # 不会被翻 —— 必须在这里显式翻自身（2026-11-24 截图实测）。
        i18n.apply_self(self)
        i18n.apply_children(self)

    def _on_pump_error(self) -> None:
        """刷新链出过错：写日志 + 计数，**绝不把异常再抛回去**。"""
        import traceback
        self._pump_failures += 1
        text = traceback.format_exc()
        if self._pump_failures <= 5:         # 只记前 5 次，避免刷爆日志
            try:
                folder = ROOT / "outputs" / "logs"
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / "camera_preview.log").open("a",
                                                           encoding="utf-8") as fh:
                    fh.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                             f"界面刷新异常（第 {self._pump_failures} 次，"
                             f"已自动继续）\n{text}\n")
            except OSError:
                pass
        pump_msg = TPL_PUMP_ERROR.format(n=self._pump_failures)
        self._status_zh = pump_msg
        self._status_error = True
        try:
            self.status.configure(
                text=_brief(i18n.tf(TPL_PUMP_ERROR, n=self._pump_failures)),
                foreground="#b91c1c")
            i18n.forget(self.status)
        except tk.TclError:
            pass

    def _drain(self) -> None:
        """真正干活的部分：取帧、取消息、看门狗。可以抛，外层会兜。"""
        # 每路各取各的帧槽：多路互不顶掉（共用一条队列时后到的会盖掉先到的）。
        for pane in list(self._previews.values()):
            try:
                img = pane.frames.get_nowait()
            except queue.Empty:
                continue
            try:
                self._show_frame(pane, img)
            except BaseException:                            # noqa: BLE001
                self._on_pump_error()       # 一路显示失败不许连累其它路
                continue
        while True:
            try:
                item = self._events.get_nowait()
            except queue.Empty:
                break
            # 一条消息出错只丢这一条：设备列表读崩了也不许把预览的刷新一起带走。
            try:
                self._handle_event(item)
            except BaseException:                            # noqa: BLE001
                self._on_pump_error()

        # 拔插/设备变化：后台只枚举，变化了才刷新；不阻塞预览刷新链。
        self._maybe_poll_devices()

        # 看门狗：慢相机（本机实测首帧 19–24 秒）**只提示，不强停**。
        # 旧版 6 秒就 stop.set()，把正在慢慢开的相机自己掐死了。
        now = time.monotonic()
        for pane in list(self._previews.values()):
            if pane.got or pane.failed:
                continue
            # 等待期必须"看得见在动"：每秒把已等秒数写进状态行。
            # 慢相机 #0 实测要 20 秒上下，只写"正在连接"会被当成卡死。
            try:
                secs = int(now - pane.started)
                if secs != pane.shown_secs:
                    pane.shown_secs = secs
                    pane.status.configure(text=_brief(i18n.tf(
                        TPL_WAIT_SECS,
                        stage=i18n.t(pane.stage), secs=secs)))
                if (not pane.warned
                        and now - pane.started > WATCHDOG_S):
                    pane.warned = True
                    pane.status.configure(text=_brief(i18n.t(WATCHDOG_SLOW)))
            except tk.TclError:
                continue                     # 这张卡片已被销毁，跳过

    def _handle_event(self, item: tuple) -> None:
        """处理一条后台消息。`_drain` 逐条兜异常，所以这里可以让它抛。"""
        kind = item[0]
        if kind == "devices":
            self._on_devices(item[1], item[2] if len(item) > 2 else None)
        elif kind == "error":
            self._say(str(item[1]))
        elif kind == "pstatus":
            pane = self._previews.get(item[1])
            if pane is not None:
                # 第一帧已经显示之后，后台队列里可能还躺着一条早先排队的
                # “已连接，等第一帧…”。它会把“预览中”覆盖回去，卡片看起来
                # 像一直没出图（2026-11-24 实测）。只允许“全黑/预览中”这类
                # 后续状态覆盖已出图的卡片。
                stage = str(item[2])
                if pane.got and stage != PREVIEWING and "全黑" not in stage:
                    return
                pane.stage = stage
                # 颜色也由**这条文案**决定：全黑是警告（橙），其余回到默认。
                # 以前只在"第一帧刚好是全黑"那一刻上色，于是"全黑 → 亮回来"
                # 撤销之后文字还是橙的，看起来仍像故障（2026-11-16）。
                self._pane_stage_zh[item[1]] = pane.stage
                pane.status.configure(
                    text=_brief(i18n.t(pane.stage)),
                    foreground="#b45309" if "全黑" in pane.stage else "")
                i18n.forget(pane.status)
        elif kind == "perror":
            pane = self._previews.get(item[1])
            short = str(item[2])              # 中文原文（判断 + 重渲染凭据）
            full = str(item[3]) if len(item) > 3 else short
            hint = str(item[4]) if len(item) > 4 else ""
            if hint:
                # 失败时说出"现在开着谁"，比笼统列五种可能更有用。
                full += TPL_HOGS_FULL.format(hogs=hint)
            self._full_errors[item[1]] = full
            log = self._write_error_log(item[1], full)
            if pane is not None:
                pane.failed = True            # 停止"已等 N 秒"的计时显示
                pane.stage = short
                self._pane_stage_zh[item[1]] = short
                pane.status.configure(text=_brief(i18n.t(short)),
                                      foreground="#b91c1c")
                i18n.forget(pane.status)
            # 后缀既有中文骨架也有数据（设备名 / 日志路径）。先翻模板再填值。
            tail_zh = (TPL_FULL_TAIL.format(log=log) if log
                       else FULL_TAIL_FALLBACK)
            tail_en = (i18n.t(TPL_FULL_TAIL).format(log=log) if log
                       else i18n.t(FULL_TAIL_FALLBACK))
            note_zh = TPL_HOG_NOTE.format(hogs=hint) if hint else ""
            note_en = (i18n.t(TPL_HOG_NOTE).format(hogs=hint) if hint else "")
            # 两台**同时**失效是"系统相机栈卡住"的签名（2026-11-08 实测：
            # 两台都 isOpened=True 但一帧不给、每次读阻塞 10 秒）。这时拔插常常
            # 不够，重启电脑才彻底 —— 必须说出来，否则会一直让人反复拔插。
            failed = sum(1 for p in self._previews.values() if p.failed)
            if failed >= 2 and "拔插" in short:
                note_zh += NOTE_TWO_FAILED
                note_en += i18n.t(NOTE_TWO_FAILED)
            status_zh = TPL_STATUS_ERROR.format(
                index=item[1], brief=_brief(short), note=note_zh, tail=tail_zh)
            status_en = i18n.tf(TPL_STATUS_ERROR,
                                index=item[1], brief=_brief(i18n.t(short)),
                                note=note_en, tail=tail_en)
            self._say(status_zh, error=True, display=status_en)
        elif kind == "autobind_done":
            self._autobind_running = False
            self._on_autobind_done(int(item[1]), str(item[2]), str(item[3]))
        elif kind == "reset_done":
            handler = getattr(self, "_on_reset_done", None)
            if callable(handler):
                handler(item[1], bool(item[2]), str(item[3]))
            else:
                CamerasDialog._on_reset_done(
                    self, item[1], bool(item[2]), str(item[3]))

    # ------------------------------------------------------------------ #
    # 枚举
    # ------------------------------------------------------------------ #
    def _refresh_devices(self) -> None:
        self._say("正在读取设备列表（只枚举，不开相机）…")
        # 枚举以前只在卡片上闪一句"正在读取"，管理器里一个字都没有 —— 记成
        # 进程内行动任务：初始刷新与手动「刷新列表」都走这里。
        handle = register_action_start(
            "枚举相机设备", owner="cameras", source="cameras",
            meta={"trigger": "manual_or_initial"})
        threading.Thread(target=self._enumerate_worker, args=(handle,),
                         daemon=True).start()

    def _list_all_devices(self) -> list[cr.DeviceEntry]:
        """设备表的唯一枚举口：OpenCV/PnP + Hikrobot/GenTL。

        两个入口（首次刷新、1.5s 自动轮询）必须走同一份 —— 只在首次刷新时
        追加 GenTL，下一次轮询会把整张表替换回纯 PnP，界面就会“出现一下又消失”。
        """
        devices = cr.list_devices()
        try:
            from sphere_tracker.harvester_camera import list_devices as gentl_list
            for i, dev in enumerate(gentl_list()):
                serial = str(dev.serial or "").strip()
                if not serial:
                    continue
                # order 为负 = 不是 PnP 位次；identity 带 gentl: 前缀，
                # 让角色匹配与 PnP 完全分开，绝不混用编号。
                devices.append(cr.DeviceEntry(
                    order=-(i + 1),
                    name=(f"{dev.model or dev.display_name or 'Hikrobot'}"
                          f" · {serial}"),
                    identity=f"gentl:{serial}",
                    port="GenTL",
                    present=True,
                    source="gentl"))
        except Exception as exc:                              # noqa: BLE001
            print(f"[相机] Hikrobot/GenTL 枚举失败：{exc}", flush=True)
        return devices

    def _enumerate_worker(self, handle: dict | None = None) -> None:
        try:
            devices = self._list_all_devices()
            self._events.put(("devices", devices, cr.device_signature(devices)))
        except Exception as exc:                              # noqa: BLE001
            if handle is not None:
                register_action_end(handle, exit_code=1,
                                    stop_reason="error", status="失败")
            self._events.put(("error", f"设备列表读不出来：{exc}"))
        else:
            if handle is not None:
                register_action_end(handle, status="完成")

    def _maybe_poll_devices(self) -> None:
        """每 DEVICE_POLL_S 后台枚举一次；签名变了才通知主线程刷新。"""
        if self._polling:
            return
        if getattr(self, "_resetting_orders", None):
            return
        if time.monotonic() - self._last_poll < DEVICE_POLL_S:
            return
        self._last_poll = time.monotonic()
        self._polling = True
        threading.Thread(target=self._poll_worker, daemon=True,
                         name="camera-device-poll").start()

    def _poll_worker(self) -> None:
        try:
            devices = self._list_all_devices()
            sig = cr.device_signature(devices)
            if sig != self._device_sig:
                self._events.put(("devices", devices, sig))
        except Exception as exc:                              # noqa: BLE001
            self._events.put(("error", f"自动检测设备失败：{exc}"))
        finally:
            self._polling = False

    def _auto_check_text(self) -> str:
        """自动核对 left/right：当前设备名/端口/采集索引是否符合配置。"""
        try:
            reg = cr.load_registry()
        except Exception:                                     # noqa: BLE001
            return i18n.t("自动核对：配置读不出来")
        parts = []
        for role in ("left", "right"):
            spec = reg.roles.get(role)
            label = (spec.name or role) if spec else i18n.t("未配置")
            h = cr.role_health(role, reg=reg, devices=self._devices)
            drift = self._drift_text(getattr(h, "drift", None))
            if h.status == "ok":
                parts.append(i18n.tf(TPL_CHECK_OK, role=role, label=label,
                                     drift=drift))
            elif h.status == "unverified":
                parts.append(i18n.tf(TPL_CHECK_UNVERIFIED, role=role,
                                     label=label, drift=drift))
            elif h.status == "missing":
                if spec is None:
                    # 没配置的角色不是"离线/身份变了"：它压根没有身份。
                    parts.append(f"{role}={i18n.t('未配置')}")
                else:
                    parts.append(i18n.tf(TPL_CHECK_MISSING, role=role,
                                         label=label, drift=drift))
            elif h.status == "drift":
                parts.append(i18n.tf(TPL_CHECK_DRIFT, role=role,
                                     label=label, drift=drift))
            else:
                parts.append(f"{role}={label} {h.detail}")
        return i18n.t("自动核对：") + i18n.t("｜").join(parts)

    def _drift_text(self, drift: dict | None) -> str:
        """把结构化漂移字段翻成一句可翻译的后缀；没有漂移就返回空串。

        为什么不直接拼 `h.detail`：那是**中文人话**，英文模式下照搬会留下中文
        （`selftest_i18n_windows.py` 抓的就是这个）。这里只用字段值做数据，
        句子骨架全部来自模板。
        """
        if not drift:
            return ""
        bits: list[str] = []
        old, new = drift.get("old_name") or "", drift.get("new_name") or ""
        if old and new:
            bits.append(i18n.tf(TPL_DRIFT_NAME, old=old, new=new))
        if drift.get("port_changed"):
            bits.append(i18n.t("端口变了"))
        i_old, i_new = drift.get("index_old"), drift.get("index_new")
        if i_old is not None and i_new is not None:
            bits.append(i18n.tf(TPL_DRIFT_INDEX, old=i_old, new=i_new))
        if not bits:
            return ""
        return i18n.tf(TPL_DRIFT_SUFFIX, bits=i18n.t("；").join(bits))

    def _stop_stale_previews(self) -> None:
        """设备被拔掉/同编号换了身份：停掉旧预览，别让画面冻结在旧设备上。"""
        by_order = {d.order: d for d in self._devices}
        for idx, pane in list(self._previews.items()):
            dev = by_order.get(idx)
            changed = (pane.identity and dev is not None and dev.identity
                       and pane.identity.upper() != dev.identity.upper())
            if dev is None or changed:
                self._full_errors.pop(idx, None)
                # 走统一的停止路径：它会 join 采集线程，避免“看着停了其实还占着相机”。
                self._stop_preview(idx)

    def _prune_offline_and_drifted(
        self, devices: list[cr.DeviceEntry]
    ) -> tuple[list[str], list[str]]:
        """枚举结果非空时自动清理离线/换口角色，并作废漂移的采集索引。

        「选项 1」的界面接线：重插回同一 USB 口（同一 identity/port）仍保持
        绑定；拔掉/换口的角色自动摘掉，不再作为死角色占着配置；在线设备若
        PnP 位次漂移（``spec.index != d.order``），其 ``capture_index`` 清空成
        未实测，由下一次 ``identify`` 重新确认。空枚举绝不清理（防瞬态 PnP
        失败清空用户配置）。

        只在真的改了配置时才保存并通知 ``on_changed``；这是被动清理，不记
        ``track_action`` 动作账本，避免在对话框初始化 / 热插轮询时刷出任务。
        """
        if not devices:
            return [], []
        try:
            reg = cr.load_registry()
            pruned, invalidated = cr.prune_offline_roles(
                reg, devices, invalidate_drifted_capture=True)
            if not pruned and not invalidated:
                return [], []
            cr.save_registry(reg)
        except (OSError, ValueError) as exc:
            try:
                self._log_line(f"自动清理离线角色失败：{exc}")
            except Exception:                                # noqa: BLE001
                pass
            return [], []
        cb = getattr(self, "on_changed", None)
        if callable(cb):
            try:
                cb()
            except Exception:                                # noqa: BLE001
                pass
        return list(pruned), list(invalidated)

    def _on_devices(self, devices: list[cr.DeviceEntry],
                    sig: tuple | None = None) -> None:
        selected = self._selected()
        keep_id = selected.identity if selected is not None else ""
        keep = selected.order if selected is not None else None
        # 改名检测必须在覆盖 self._devices **之前**做对比，否则就没得比了。
        renamed = self._detect_renamed(devices)
        # 自动清理也必须在 _fill_tree / _auto_check_text 之前落盘：否则表格
        # 与状态条读到的还是旧配置里的离线角色 / 漂移采集索引。
        pruned, invalidated = self._prune_offline_and_drifted(devices)
        self._devices = list(devices)
        self._device_sig = sig or cr.device_signature(self._devices)
        self._stop_stale_previews()
        self._fill_tree()
        # 优先按身份找回同一台物理相机；PnP 位次变了也不要把高亮挪到别人身上。
        target = next((d for d in self._devices
                       if keep_id and d.identity
                       and d.identity.upper() == keep_id.upper()), None)
        if target is None and keep is not None:
            target = next((d for d in self._devices if d.order == keep), None)
        if target is not None:
            try:
                self.tree.selection_set(str(target.order))
                self.tree.focus(str(target.order))
            except tk.TclError:
                pass
        conflict = self._role_conflict()
        check = self._auto_check_text()
        if conflict:
            self._say(TPL_CONFLICT_CHECK.format(conflict=conflict, check=check),
                      error=True,
                      display=i18n.tf(TPL_CONFLICT_CHECK,
                                      conflict=i18n.t(conflict),
                                      check=i18n.t(check)))
        elif renamed:
            # 改名先报：它解释"为什么核对结论变了"，比"自动刷新 N 台"更该被看到。
            role, old, new = renamed
            self._say(TPL_RENAMED.format(role=role, old=old, new=new),
                      display=i18n.tf(TPL_RENAMED,
                                      role=role, old=old, new=new))
        elif pruned or invalidated:
            # 自动清理要显式说出来：用户下次找角色时才发现"没了"会以为是 bug。
            roles_txt = "、".join(pruned)
            caps_txt = "、".join(invalidated)
            if pruned and invalidated:
                self._say(
                    f"已自动清理离线/换口角色：{roles_txt}；已清空位次漂移角色的采集索引：{caps_txt}｜{check}",
                    display=i18n.tf(
                        "已自动清理离线/换口角色：{roles}；已清空位次漂移角色的采集索引：{caps}｜{check}",
                        roles=roles_txt, caps=caps_txt, check=i18n.t(check)))
            elif pruned:
                self._say(
                    f"已自动清理离线/换口角色：{roles_txt}｜{check}",
                    display=i18n.tf(
                        "已自动清理离线/换口角色：{roles}｜{check}",
                        roles=roles_txt, check=i18n.t(check)))
            else:
                self._say(
                    f"已清空位次漂移角色的采集索引（需重新 identify）：{caps_txt}｜{check}",
                    display=i18n.tf(
                        "已清空位次漂移角色的采集索引（需重新 identify）：{caps}｜{check}",
                        caps=caps_txt, check=i18n.t(check)))
        else:
            self._say(TPL_AUTO_REFRESH.format(n=len(self._devices), check=check),
                      display=i18n.tf(TPL_AUTO_REFRESH,
                                      n=len(self._devices),
                                      check=i18n.t(check)))

    def _detect_renamed(self, devices: list[cr.DeviceEntry],
                        ) -> tuple[str, str, str] | None:
        """同一身份、名字变了 → 返回 ``(角色, 旧名, 新名)``；否则 None。

        为什么按**身份**比而不是按 PnP 位次：位次会随插拔变（AGENTS.md §9），
        按它比会把"插口换了"误报成"改名了"。身份（InstanceId）才是同一台设备。

        为什么必须报出来（`selftest_window_mode.py` 一直这么断言）：用户按
        「按名字绑左右」的流程改了 Windows 里的 FriendlyName 之后，配置里存的
        还是旧名 —— 不说明白，用户只会看到"自动核对"结论莫名其妙变了。
        """
        try:
            reg = cr.load_registry()
        except Exception:                                     # noqa: BLE001
            return None
        by_identity = {str(d.identity).upper(): d
                       for d in devices if d.identity}
        for role in ("left", "right", "main"):
            spec = reg.roles.get(role)
            if spec is None or not spec.identity or not spec.name:
                continue
            dev = by_identity.get(spec.identity.upper())
            if dev is None or not dev.name:
                continue
            if dev.name != spec.name:
                return role, spec.name, dev.name
        return None

    def _role_conflict(self) -> str:
        """两个角色指向同一台设备时返回一句警告，否则空串。

        这是 2026-11-08 用户报「left 和 right 是同一个相机」的直接原因：
        默认选中 #0 时连点「设为左」「设为右」，两个角色都落到 #0，
        而列表只显示第一个角色，界面上看不出任何异常，直到两路画面一模一样。
        `set_role` 现在会摘掉同一台的其它角色，这里负责**把已经坏掉的旧配置
        喊出来**（旧文件不会自己变好）。

        只管 **left 与 right**：这两个角色必须是两台不同的相机，否则双目没有意义。
        `main` 不参与判断 —— 单目和双目共用一台相机是合法配置，不该误报。
        """
        try:
            reg = cr.load_registry()
        except Exception:                                     # noqa: BLE001
            return ""
        devices = self._devices or cr.list_devices()
        seen: dict[str, str] = {}
        for role in ("left", "right"):
            spec = reg.roles.get(role)
            if spec is None:
                continue
            for d in devices:
                if not (spec.identity and d.identity
                        and spec.identity.upper() == d.identity.upper()):
                    continue
                key = f"#{d.order}"
                if key in seen:
                    return (f"⚠ {seen[key]} 和 {role} 是同一条设备"
                            f"（#{d.order} {d.name}）：两路会拿到完全一样的"
                            f"画面。请在列表里选**另一台**，点「设为 {role}」")
                seen[key] = role
                break
        return ""

    def _fill_tree(self) -> None:
        self.tree.delete(*self.tree.get_children())
        try:
            reg = cr.load_registry()
        except Exception:                                     # noqa: BLE001
            reg = cr.Registry()
        # ⚠️ `is_avoided()` / `is_virtual()` 的判据**来自 `settings`**
        # （`avoid_names` / `avoid_name_patterns` / `virtual_names`）。
        # 漏传 settings 就等于用内置默认值判定 —— 用户改了 `config/cameras.json`
        # 也不生效，这正是"对话框忽略用户 avoid 设置"那个 bug。
        settings = reg.settings
        health = {r: cr.role_health(r, reg=reg, devices=self._devices)
                  for r in ("left", "right")}
        for d in self._devices:
            roles = cr.roles_of_device(reg, d)
            is_virt = cr.is_virtual(d.name, settings)
            avoided = cr.is_avoided(d.name, settings)
            if cr.is_device_ignored(d, reg):
                role = ROLE_IGNORED
            elif is_virt:
                # 虚拟摄像头**不参与绑定**：它不是物理设备（PnP 里没有它），
                # 绑上去等于绑一个"换后端就指到别的东西"的编号。
                role = ROLE_VIRTUAL
            elif len(roles) > 1:
                # 旧配置可能把同一台绑成了两个角色（set_role 以前不清其它角色）。
                # 必须显式写出来：否则列表只显示第一个角色，看起来一切正常，
                # 而实际两路采集会拿到同一台相机的画面。
                role = "＋".join(sorted(roles)) + " ⚠"
            elif roles:
                role = roles[0]
                h = health.get(role)
                if h is not None:
                    role = f"{role} {'✓' if h.status == 'ok' else '⚠'}"
            elif avoided:
                # 规则来自 settings.avoid_names，不在代码里写死型号。
                role = ROLE_BUILTIN
            else:
                role = ROLE_NONE
            caps = [reg.roles[r].capture_index for r in roles
                    if r in reg.roles and reg.roles[r].capture_index is not None]
            is_gentl = str(d.identity or "").lower().startswith("gentl:")
            if is_gentl:
                cap = "serial"
            else:
                cap = ("、".join(f"#{c}" for c in dict.fromkeys(caps))
                       if caps else i18n.t(CAPTURE_UNMEASURED_TEXT))
            # 枚举是异步回来的，_fill_tree 晚于窗口的 after_idle apply：
            # 这里现场翻译固定文案（内置/未实测/无关等），设备名/端口是
            # 用户数据，i18n.t() 查不到会原样返回，不会误伤。
            self.tree.insert(
                "", "end", iid=str(d.order),
                values=("GenTL" if is_gentl else f"#{d.order}",
                        d.name or i18n.t(NO_NAME),
                        d.port or i18n.t(ROLE_NONE), cap, i18n.t(role)))
        # 2026-11-07 用户质疑「按钮不像真的在执行命令」——复现到了：
        # Treeview 默认**没有任何选中行**，而「预览这台 / 设为左 / 设为右」
        # 全都依赖 `_selected()`，于是点下去只回一句"先在左边选一台设备"，
        # 界面上什么都不会发生。这里默认选中第一台外接相机，让按钮一点就有反应。
        if self._devices and not self.tree.selection():
            first = self._default_entry()
            if first is not None:
                self.tree.selection_set(str(first.order))
                self.tree.focus(str(first.order))
                self.tree.see(str(first.order))

    def _default_entry(self) -> cr.DeviceEntry | None:
        """默认操作对象：**还没绑角色的第一台外接相机**，其次才是任意外接。

        为什么先挑"还没绑角色的"（2026-11-08）：用户的动作永远是"把还没配的那台
        配上"。以前一律选第一台外接，于是打开窗口时高亮的是已经绑好的 left，
        他点「设为右」就落回同一台 —— 这正是「left 和 right 是同一个相机」的来源。

        ⚠️ 虚拟摄像头**绝不**作为默认操作对象（它不能绑）：
        `is_avoided()` / `is_virtual()` 都传 `reg.settings`，否则用户改的
        `config/cameras.json` 在这个下拉里不生效。
        """
        if not self._devices:
            return None
        try:
            reg = cr.load_registry()
        except Exception:                                     # noqa: BLE001
            reg = cr.Registry()
        externals = [d for d in self._devices
                     if not cr.is_avoided(d.name, reg.settings)
                     and not cr.is_virtual(d.name, reg.settings)
                     and not cr.is_device_ignored(d, reg)]
        for d in externals:
            if not cr.roles_of_device(reg, d):
                return d
        if externals:
            return externals[0]
        real = [d for d in self._devices if not cr.is_virtual(d.name, reg.settings)]
        return real[0] if real else None

    def _selected(self) -> cr.DeviceEntry | None:
        sel = self.tree.selection()
        if not sel:
            return None
        try:
            order = int(str(sel[0]))
        except ValueError:
            return None
        return next((d for d in self._devices if d.order == order), None)

    # ------------------------------------------------------------------ #
    # 预览：多路并发
    # ------------------------------------------------------------------ #
    def _start_preview(self) -> None:
        """「预览这台」。**没有选中行也要有反应**：自动选第一台外接再开。

        用户 2026-11-07 的原话是"你不是真的靠按钮来执行的命令"。根因就是这里：
        按钮没错，但它依赖一个用户看不见的前置条件（Treeview 选中行）。默认
        不选中时点下去只有一行小字，看起来就是"按钮坏了"。现在兜底成：
        没选 → 自动选第一台外接 → 直接开预览。
        """
        entry = self._selected()
        if entry is None:
            entry = self._default_entry()
            if entry is None:
                self._say("设备列表是空的：先点「刷新列表」；还是空的就查 USB")
                return
            self.tree.selection_set(str(entry.order))
            self.tree.focus(str(entry.order))
            self.tree.see(str(entry.order))
        self._open_preview(entry)

    def _preview_all(self) -> None:
        """一次把所有**真实**相机都开成独立预览（含内置/红外，跳过虚拟/已标无关）。

        ⚠️ 候选判定必须带 `reg.settings`：`is_virtual()` 的规则
        （`virtual_names`）在 `config/cameras.json` 里；漏传 settings 就是
        "用户改了配置、对话框不认"。

        2026-11-24：不再排除 `is_avoided()` 的内置/红外。外接 aoni 在刚关闭后
        有几十秒冷却期，这时“预览全部外接”会两路都失败，用户会以为所有相机
        都坏了；内置 #2 是已知可用的对照，必须一起打开。红外 #3 如果失败会
        自己出一张错误卡，不会影响其它路。
        """
        try:
            reg = cr.load_registry()
        except Exception:                                     # noqa: BLE001
            reg = cr.Registry()
        picked = [d for d in self._devices
                  if not cr.is_avoided(d.name, reg.settings)
                  and not cr.is_virtual(d.name, reg.settings)
                  and not cr.is_device_ignored(d, reg)]
        # 外接之外，再挑**一台** avoided 设备作为对照（本机是内置 #2）。
        # 不要把所有 avoided 都加进来：红外 #3 没有彩色输出，放进来只会多
        # 一张红色“打不开”的卡，反而让人以为全部失败。
        builtin = next((d for d in self._devices
                        if cr.is_avoided(d.name, reg.settings)
                        and not cr.is_virtual(d.name, reg.settings)
                        and not cr.is_device_ignored(d, reg)), None)
        if builtin is not None:
            # 内置先开：外接 aoni 刚关过时冷却 30–60 秒，不能让它挡住
            # 唯一已知可用的对照画面。
            picked.insert(0, builtin)
        if not picked:
            self._say("没找到外接相机（列表里只有内置/红外/虚拟，或已标无关）")
            return
        for d in picked:
            self._open_preview(d)
        self._say(TPL_OPENED_PARALLEL.format(n=len(picked)),
                  display=i18n.tf(TPL_OPENED_PARALLEL, n=len(picked)))

    def _open_preview(self, entry: cr.DeviceEntry) -> None:
        try:
            reg = cr.load_registry()
        except Exception:                                     # noqa: BLE001
            reg = cr.Registry()
        if cr.is_virtual(entry.name, reg.settings):
            # 虚拟摄像头**不给预览**：它的编号在别的后端里指到的东西完全不确定，
            # 看它的画面没有任何诊断价值，反而会让人以为"这就是那台相机"。
            self._say(TPL_VIRTUAL_PREVIEW.format(
                index=entry.order, name=entry.name), error=True,
                display=i18n.tf(TPL_VIRTUAL_PREVIEW,
                                index=entry.order, name=entry.name))
            return
        old = self._previews.get(entry.order)
        if old is not None:
            # 2026-11-08 用户连点几次都"没反应"的真 bug：上一次失败的卡片还留在
            # `_previews` 里，这里直接 return，**再点永远不会重开**。他只能先
            # 点「停止预览」再点「预览这台」——而界面上没有任何一句提示这件事。
            # 现在：卡片在跑才拦；卡片已失败 → 直接按重试处理。
            if old.failed:
                self._retry_preview(entry)
            elif _gentl_serial(entry.identity):
                # GenTL 的 order 是负数占位：状态句里只许出现 serial。
                self._say(TPL_ALREADY_PREVIEW_GENTL.format(id=old.label_text),
                          display=i18n.tf(TPL_ALREADY_PREVIEW_GENTL,
                                          id=old.label_text))
            else:
                self._say(TPL_ALREADY_PREVIEW.format(index=entry.order),
                          display=i18n.tf(TPL_ALREADY_PREVIEW,
                                          index=entry.order))
            return
        if cr.is_avoided(entry.name, reg.settings):
            self._say(TPL_AVOIDED_HINT.format(index=entry.order),
                      display=i18n.tf(TPL_AVOIDED_HINT, index=entry.order))
        title = entry.name or "(没名字)"
        pane = _PreviewPane(
            self.grid_frame, entry.order, title,
            lambda: self._stop_preview(entry.order),
            on_retry=lambda: self._retry_preview(entry),
            on_assign_capture=lambda role, idx=entry.order:
                self._assign_capture_from_preview(idx, role),
            identity=entry.identity,
            on_reset_driver=lambda: self._reset_driver(entry))
        pane.status.bind(
            "<Double-1>",
            lambda _e, i=entry.order: self._show_full_error(i))
        self._previews[entry.order] = pane
        self._relayout()
        # 每一路预览都是一次"真的执行了"的行动任务：开相机可能等 20 秒以上，
        # 以前只在卡片上转圈，管理器里一片空白。handle 挂在 pane 上，worker
        # 的 finally 统一写 end（出图 / 报错 / 被停 三种结局都有出口）。
        pane.action = register_action_start(
            f"预览 {pane.label_text}", owner="cameras", source="cameras",
            meta={"device": entry.identity or str(entry.order),
                  "kind": "camera_preview"})
        pane.thread = threading.Thread(
            target=self._preview_worker,
            args=(pane, pane.stop), daemon=True)
        pane.thread.start()
        if _gentl_serial(entry.identity):
            # 工业相机的状态句只认 serial（order 是负数占位）。
            self._say(TPL_OPENING_GENTL.format(id=pane.label_text),
                      display=i18n.tf(TPL_OPENING_GENTL, id=pane.label_text))
        else:
            self._say(TPL_OPENING.format(index=entry.order),
                      display=i18n.tf(TPL_OPENING, index=entry.order))

    def _show_full_error(self, index: int) -> None:
        """双击卡片状态行看完整原因（卡片里只放一行摘要，不撑高布局）。"""
        from tkinter import messagebox

        full = self._full_errors.get(index)
        messagebox.showinfo(
            "相机预览详细原因",
            full or f"#{index} 目前没有报错", parent=self)

    def _retry_preview(self, entry: cr.DeviceEntry) -> None:
        """关掉这一路再重开：相机常常是"上一路还没放手"而不是真坏。

        ⚠️ 必须等旧 worker **真的退出**再开：`stop.set()` 只是给它一个信号，
        它可能正卡在 `src.read()`（MSMF 一帧能卡 10 秒）。不等就重开，等于
        在同一台设备上叠两条采集会话 —— 这正是把会话打成
        `MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED` 的一种方式（2026-11-07 复盘：
        连续探针/连续点重试都会这样）。最多等 2 秒，等不到也照样重开，
        但会把这点写进日志。
        """
        pane = self._previews.pop(entry.order, None)
        if pane is not None:
            pane.stop.set()
            th = pane.thread
            if th is not None and th.is_alive():
                th.join(timeout=2.0)
                if th.is_alive():
                    self._write_error_log(
                        entry.order,
                        "重试时旧采集线程 2 秒内没退出，仍按新会话重开")
            pane.frame.destroy()
        # 旧卡片的状态原文也要一起丢掉：否则切语言时 `_i18n_refresh` 会拿着
        # 上一轮的失败句去重画**新**卡片，看起来像"刚点重试就又失败了"。
        self._pane_stage_zh.pop(entry.order, None)
        self._full_errors.pop(entry.order, None)
        self._relayout()
        self._open_preview(entry)

    def _reset_driver(self, entry: cr.DeviceEntry) -> None:
        """一键软重启这台 USB 相机的驱动，完成后自动重试预览。

        停掉旧预览、等待旧采集线程释放相机、再在后台线程调用
        `pnputil /restart-device`（`launcher.exe` 以管理员运行时可直接恢复
        会话失效的相机，不必手动拔插）。Tk 主线程只做轻量的卡片清理与状态
        更新，绝不阻塞。
        """
        index = int(getattr(entry, "order", -1))
        resetting = getattr(self, "_resetting_orders", None)
        if isinstance(resetting, set):
            if index in resetting:
                self._say(i18n.t("正在重置相机驱动，请稍候…"))
                return
            resetting.add(index)
        previews = getattr(self, "_previews", None)
        pane = previews.pop(index, None) if isinstance(previews, dict) else None
        old_thread = None
        if pane is not None:
            stop = getattr(pane, "stop", None)
            if stop is not None:
                try:
                    stop.set()
                except Exception:                             # noqa: BLE001
                    pass
            old_thread = getattr(pane, "thread", None)
            try:
                pane.status.configure(
                    text=i18n.t("正在重置相机驱动，请稍候…"))
            except Exception:                                 # noqa: BLE001
                pass
            frame = getattr(pane, "frame", None)
            if frame is not None:
                try:
                    frame.destroy()
                except Exception:                             # noqa: BLE001
                    pass
        stage_cache = getattr(self, "_pane_stage_zh", None)
        if isinstance(stage_cache, dict):
            stage_cache.pop(index, None)
        full_errors = getattr(self, "_full_errors", None)
        if isinstance(full_errors, dict):
            full_errors.pop(index, None)
        relayout = getattr(self, "_relayout", None)
        if callable(relayout):
            try:
                relayout()
            except Exception:                                 # noqa: BLE001
                pass
        self._say(i18n.t("正在重置相机驱动，请稍候…"))
        events = self._events
        identity = str(getattr(entry, "identity", "") or "")

        def _worker() -> None:
            if old_thread is not None:
                try:
                    if old_thread.is_alive():
                        old_thread.join(timeout=2.0)
                except Exception:                             # noqa: BLE001
                    pass
            try:
                ok, msg = restart_usb_camera_device(identity)
            except BaseException as exc:                      # noqa: BLE001
                ok, msg = False, i18n.tf("重置驱动失败：{exc}",
                                         exc=_brief(exc, 100))
            events.put(("reset_done", entry, bool(ok), str(msg)))

        threading.Thread(target=_worker, daemon=True,
                         name="camera-reset-driver").start()

    def _on_reset_done(self, entry: cr.DeviceEntry, ok: bool,
                       msg: str) -> None:
        index = int(getattr(entry, "order", -1))
        resetting = getattr(self, "_resetting_orders", None)
        if isinstance(resetting, set):
            resetting.discard(index)
        try:
            self._last_poll = time.monotonic()
        except Exception:                                     # noqa: BLE001
            pass
        if ok:
            self._say(msg)
            cb = lambda: self._open_preview(entry)
            schedule = getattr(self, "_schedule_timer", None)
            if callable(schedule):
                schedule(800, cb)
            else:
                after = getattr(self, "after", None)
                if callable(after):
                    after(800, cb)
                else:
                    self._open_preview(entry)
            return
        full_errors = getattr(self, "_full_errors", None)
        if isinstance(full_errors, dict):
            full_errors[index] = msg
        previews = getattr(self, "_previews", None)
        pane = previews.get(index) if isinstance(previews, dict) else None
        if pane is not None:
            try:
                pane.failed = True
            except Exception:                                 # noqa: BLE001
                pass
            try:
                pane.stage = msg
            except Exception:                                 # noqa: BLE001
                pass
            stage_cache = getattr(self, "_pane_stage_zh", None)
            if isinstance(stage_cache, dict):
                stage_cache[index] = msg
            try:
                pane.status.configure(text=_brief(i18n.t(msg)),
                                      foreground="#b91c1c")
                i18n.forget(pane.status)
            except Exception:                                 # noqa: BLE001
                pass
        self._say(msg, error=True)

    def _relayout(self) -> None:
        for i, pane in enumerate(self._previews.values()):
            pane.frame.grid(row=i // PANE_COLS, column=i % PANE_COLS,
                            padx=4, pady=4, sticky="nw")
        # 空状态：只在**一路预览都没有**时出现；有预览就收起，别占地方。
        try:
            if self._previews:
                self._empty.grid_forget()
            else:
                self._empty.grid(row=0, column=0, padx=8, pady=8, sticky="nw")
        except (tk.TclError, AttributeError):
            pass
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _stop_preview(self, index: int) -> None:
        pane = self._previews.pop(index, None)
        if pane is None:
            return
        pane.stop.set()
        # 后台 join，不卡界面：等它退出（含 release），期间界面照常响应。
        # 不 join 就没人保证相机真的放手了 —— 下次开同一台会撞会话。
        pane.frame.destroy()
        # 卡片没了，它缓存的状态原文也必须没：停掉再开同一台时，切语言会把
        # 旧句（"打不开…"）画到新卡片上 —— 见 `_i18n_refresh`。
        self._pane_stage_zh.pop(index, None)
        self._relayout()

        def _wait() -> None:
            th = pane.thread
            if th is not None:
                th.join(timeout=5.0)

        threading.Thread(target=_wait, daemon=True).start()

    def _stop_all(self) -> None:
        for index in list(self._previews):
            self._stop_preview(index)
        self._say("已停止全部预览")

    def _wait_open_slot(self, stop: threading.Event, index: int) -> bool:
        """排队拿「打开相机」的槽位。返回 True = 真的持锁，调用方必须 release。

        **最多等 3 秒**：一台采集会话失效的相机能把一次打开拖 20 秒以上，
        让后来那台一直排队，用户看到的就是"点了全部预览，半天没画面"。
        等不到就先并行试一次（失败还有一次自动重试），坏的那台不许拖死好的。
        """
        if _OPEN_LOCK.acquire(blocking=False):
            return True
        self._events.put(("pstatus", index,
                          i18n.t("排队等前一路打开（最多 3 秒）…")))
        deadline = time.monotonic() + 3.0
        while not stop.is_set() and time.monotonic() < deadline:
            if _OPEN_LOCK.acquire(timeout=0.2):
                return True
        if not stop.is_set():
            self._events.put(("pstatus", index,
                              i18n.t("前一路还没开完，先并行试一次…")))
        return False

    def _stream(self, read, pane: _PreviewPane, stop: threading.Event,
                first_frame_timeout: float | None, tag: str = "") -> bool:
        """把帧推到这一路自己的帧槽，直到 stop。返回**是否显示过画面**。

        * 接受全黑帧：预览要回答的是"这台相机现在给什么"，镜头被遮住就该看到
          黑画面加一行说明，而不是被判成"打不开"；
        * `first_frame_timeout` 只约束**第一帧**：到点还没画面就返回 False，
          让调用方换一条路，不让人对着"正在打开"干等。
        """
        import cv2
        from PIL import Image

        shown = False
        dark_noted = False
        frames = 0
        t0 = time.monotonic()
        while not stop.is_set():
            try:
                ok, frame = read()
            except BaseException:                            # noqa: BLE001
                ok, frame = False, None
            if ok and frame is not None:
                if not shown:
                    # 成功也留一行：下次看日志就知道走的是快路还是慢路、几秒出图。
                    self._log_line(
                        f"✔ #{pane.index} {tag} 出图 "
                        f"{frame.shape[1]}x{frame.shape[0]}")
                shown = True
                frames += 1
                pane.source_size = (int(frame.shape[1]), int(frame.shape[0]))
                # 出帧但几乎全黑：镜头被盖/遮住（内置相机就是这样）。必须说，
                # 否则用户看到一块黑，只会判断成"预览打不开"。
                #
                # 但**不能拿前几帧就定案、也不能定案后永不撤销**（2026-11-16）：
                # 相机出图头几帧常是黑的（自动曝光还在收敛），旧写法一帧就
                # 钉死"几乎全黑"，画面上明明有正常的房间，标签却一直在。
                # 现在先放过预热帧，判黑后只要亮回来就撤销（滞回 8/16）。
                mean = float(frame.mean())
                warm = (frames >= DARK_WARMUP_FRAMES
                        and time.monotonic() - t0 >= DARK_WARMUP_S)
                if warm and not dark_noted and mean < DARK_ENTER:
                    dark_noted = True
                    pane.stage = "画面几乎全黑：镜头可能被遮住/盖着"
                    self._events.put(("pstatus", pane.index, pane.stage))
                elif dark_noted and mean >= DARK_CLEAR:
                    dark_noted = False
                    pane.stage = "预览中"
                    self._events.put(("pstatus", pane.index, pane.stage))
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                img.thumbnail((PANE_W, PANE_H))
                # 只写**这一路自己的**帧槽：多路同时推帧时不会互相顶掉。
                try:
                    pane.frames.put_nowait(img)
                except queue.Full:
                    try:
                        pane.frames.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        pane.frames.put_nowait(img)
                    except queue.Full:
                        pass
                time.sleep(0.08)
                continue
            if (not shown and first_frame_timeout is not None
                    and time.monotonic() - t0 > first_frame_timeout):
                break               # 这一档等够了，交给调用方换路
            time.sleep(0.05)
        return shown

    def _diagnose_open_failure(self, wanted: int, error=None) -> str:
        """打开失败时扫一遍编号空间，把**事实**写进日志（只 `isOpened`，不读帧）。

        为什么需要（2026-11-08）：同一个 `pythonw.exe`、同一份代码，
        **全新进程能开（1.4 s）、用户那个进程一直 `isOpened=False`**，
        靠猜已经错了四五次。这里只问 OS 一个问题："0–7 号现在谁能打开？"
        `isOpened` 不读帧，所以不会触发坏态那种每次 10 秒的阻塞。
        """
        try:
            import cv2
            from sphere_tracker.sources import INDEX_BACKEND
        except BaseException:                                # noqa: BLE001
            return ""
        lines = [f"诊断 pid={os.getpid()} 线程={threading.current_thread().name} "
                 f"cv2={getattr(cv2, '__version__', '?')} 本次要开 #{wanted}"]
        # 把"这个进程是被谁怎么起来的"一起记下来：2026-11-08 用户实测
        # `run.bat` 能开、`launcher.exe` 不能，两条入口的解释器/控制台/stdio
        # 差别只能在**进程自己**这里看清（`launch.log` 是启动时写的，
        # 这里再记一次，保证失败记录单文件自足）。
        try:
            import ctypes
            lines.append(
                f"  启动方式 exe={sys.executable} "
                f"ppid={os.getppid()} "
                f"stdout_none={sys.stdout is None} "
                f"entry={os.environ.get('SPHERE_LAUNCHED_BY', 'direct')} "
                f"console={bool(ctypes.windll.kernel32.GetConsoleWindow())} "
                f"argv={' '.join(sys.argv[:2])}")
        except BaseException:                                # noqa: BLE001
            pass
        # 会话已失效 / 超时 / 能打开但读不到帧：再开一次只会继续开关设备、
        # 把 MSMF 会话打得更坏（这台 aoni 的会话最怕反复开关）。
        err_text = str(error or "")
        no_frame = any(tok in err_text for tok in (
            "读不到画面", "一帧都拿不到", "一帧都没有", "输出全黑",
            "打开了但没画面"))
        if (_is_invalidated(err_text)
                or isinstance(error, TimeoutError)
                or no_frame
                or "超时" in err_text
                or "timeout" in err_text.lower()
                or "timed out" in err_text.lower()):
            lines.append("  skip reopen: invalidated/timeout; "
                         "avoid re-triggering MSMF session invalidation")
            return "\n".join(lines)
        # 这次枚举到的编号（**只读枚举**，不开相机）：凡是"能打开但不在这张表里"
        # 的编号都是 phantom —— 它开出来的不是枚举到的物理相机。
        try:
            enumerated = {d.order for d in (self._devices or cr.list_devices())}
        except BaseException:                                # noqa: BLE001
            enumerated = set()
        # 只复核**本次要开的编号**。不要再扫 0–7：每次失败都多开 8 次设备，
        # aoni 的 MSMF 会话会被反复开关打成 DEVICE_INVALIDATED（实测），
        # 于是第一台失败后连内置相机也一起失败，看起来像“所有相机坏了”。
        for i in (int(wanted),):
            try:
                cap = cv2.VideoCapture(i, INDEX_BACKEND)
                # 能力参数驱动：按硬件真实档 + 压缩格式打开（与
                # `sources.CameraSource` 同口径），不再用默认 YUY2/未知档
                # 盲开。查询失败就保持原样（只 `isOpened`，不读帧）。
                if cap.isOpened():
                    try:
                        from sphere_tracker import camera_capabilities as _caps

                        caps = _caps.query_usb_capabilities(index=i)
                        rec = (_caps.choose_best_mode(caps.modes, 0, 0)
                               if caps is not None and caps.modes else None)
                        if rec is not None:
                            if rec.pixel_format in {"MJPG", "YUY2"}:
                                cap.set(cv2.CAP_PROP_FOURCC,
                                        cv2.VideoWriter.fourcc(
                                            *rec.pixel_format))
                            cap.set(cv2.CAP_PROP_FRAME_WIDTH, rec.width)
                            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, rec.height)
                    except BaseException:                    # noqa: BLE001
                        pass
                ok = bool(cap.isOpened())
                cap.release()
            except BaseException as exc:                     # noqa: BLE001
                lines.append(f"  #{i} 抛异常 {type(exc).__name__}: {exc}")
                continue
            lines.append(f"  #{i} isOpened={ok}")
            if ok and i not in enumerated:
                # **phantom 索引命中**：能打开，但 PnP 枚举里没有这个号 ——
                # 它开出来的不是"枚举到的物理相机"（残留会话 / 虚拟设备 /
                # 别的后端编号空间）。
                lines.append("    " + cr.phantom_index_warning(i))
        return "\n".join(lines)

    def _preview_worker(self, pane: _PreviewPane, stop: threading.Event) -> None:
        """一路预览：**只走 `CameraSource` 一条路**（优先硬件能力直选；查询不可用时回退逐档探测），失败就快速报错。

        ⚠ 2026-11-08 第二次改：上一版加过"先直连默认分辨率（快路）再回退逐档"的两段式，
        **已撤回**。实测代价：

        * 相机处于坏态（`MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED`）时，
          `cap.read()` 每次阻塞 **10 秒**才返回失败，"4 秒快路"实际要等 10–20 秒，
          再叠上回退逐档的 14 秒，用户对着"正在打开"干等 30 秒 —— 比只用回退逐档更糟；
        * 一次点击会**多开一次设备**。这台 aoni 的 MSMF 会话本来就容易被反复开关
          打成失效态，多一次开关就是多一次伤害。

        所以回到项目实测过的那条路：`CameraSource`（硬件能力直选 + 首帧超时 + 预算；
        查询不到能力表时才回退候选队列逐档试开）。
        健康时它本来就 1–2 秒出图（本机实测 1.3 s），快路没有带来任何收益。

        **重试 4 次（1/2/3 秒退避）**：实测这两台 aoni 在上一路关闭后有几十秒的
        "冷却期"，期间 `isOpened()` 直接返回 False（0.0 秒失败）。用户那边看到的
        就是"Windows 相机能开、这个程序打不开"——其实只是上一路还没真正放手。
        多等几次比让人去拔插有效；只有 `DEVICE_INVALIDATED` 不重试（那种要拔插）。
        """
        index = pane.index
        worker_key = _device_worker_key(pane, index)
        _wait_and_register_worker(worker_key)
        src = None
        last: BaseException | None = None
        try:
            # GenTL 设备没有 OpenCV 编号，不能走 CameraSource / MSMF。
            if str(pane.identity or "").lower().startswith("gentl:"):
                from sphere_tracker.harvester_camera import HarvesterSource
                serial = str(pane.identity).split(":", 1)[1]
                self._events.put(("pstatus", index,
                                  i18n.t("正在连接（Harvester/GenTL）…")))
                try:
                    src = HarvesterSource(serial, width=0, height=0, fps=0.0)
                except BaseException as exc:                 # noqa: BLE001
                    # 工业相机的故障面与 UVC 完全不同（MVS 独占 / USB3 链路 /
                    # serial 不在线），**不许**套用"拔插 UVC / 关 QQ 微信"模板。
                    self._events.put((
                        "perror", index,
                        _gentl_failure_brief(exc, serial),
                        "\n\n".join(x for x in (
                            f"{pane.label_text}\n{exc}",
                            _gentl_online_text(),
                            i18n.t(TPL_GENTL_FIX_STEPS)) if x),
                        ""))
                    return
                # 打开阶段就记下来的"设置没生效"必须展示（高帧率完全建立在
                # ROI / 曝光真的写进去之上；静默失效会让人以为相机就这么慢）。
                rejected = dict(getattr(src, "rejected", {}) or {})
                if rejected:
                    self._events.put(("pstatus", index, TPL_GENTL_REJECTED.format(
                        id=pane.label_text,
                        items="、".join(sorted(rejected.values())))))
                self._events.put(("pstatus", index,
                                  i18n.t("已连接，等第一帧…")))
                shown = self._stream(lambda: src.read()[:2], pane, stop,
                                     OPEN_FIRST_FRAME_S,
                                     tag="Harvester/GenTL")
                if not shown and not stop.is_set():
                    label = str(getattr(pane, "label_text", "") or f"#{index}")
                    last_err = str(getattr(src, "last_error", "") or "").strip()
                    detail = (f"{label}: connected but delivered no valid "
                              f"frame within {OPEN_FIRST_FRAME_S:g}s")
                    if last_err:
                        detail += f"\n{last_err}"
                    self._events.put(("perror", index, REASON_NO_FRAME,
                                      detail, _camera_hogs_text()))
                return

            from sphere_tracker.sources import CameraSource, INDEX_BACKEND

            # 预览**只走 INDEX_BACKEND（MSMF）**，不许按索引切 DSHOW ——
            # DSHOW 的编号与这份设备列表不是同一套（AGENTS.md §9），换后端等于
            # 悄悄换了一台设备（2026-11-11：点 #3 的 DSHOW 兜底，开出来的是
            # vivo 办公套件的虚拟摄像头）。
            backend = INDEX_BACKEND

            # 2026-12-16：Windows 上对真实 USB 相机优先走**原生 Media Foundation**
            # 直连（`MFCameraSource`）。原因：
            #   * OpenCV 5.0 的 MSMF 后端不支持 OPEN_TIMEOUT/READ_TIMEOUT 属性
            #     （can't set property 53），会话失效（-2147483638）时一次
            #     grabFrame 同步阻塞 10 秒，叠加枚举/重试就是 11–13 秒；
            #   * MFCameraSource 自带 read_timeout_s 看门狗（单次读最多等
            #     MF_PREVIEW_TIMEOUT_S=8.0 s），并且按 USB identity 直接打开，
            #     绕开 PnP 位次与 MF 枚举序号错位；
            #   * 单测把 `sources.CameraSource` 换成替身时跳过本路径，仍可测旧分支。
            if (sys.platform.startswith("win")
                    and str(pane.identity or "").upper().startswith("USB\\")
                    and _is_real_camera_source(CameraSource)
                    and not stop.is_set()):
                try:
                    from sphere_tracker.mf_camera import (
                        MFError,
                        MFCameraSource,
                    )
                except BaseException:                         # noqa: BLE001
                    pass                                      # 模块不可用 -> 回退 CameraSource
                else:
                    mf_src = None
                    ok0 = False
                    frame0 = None
                    mf_err = ""
                    mf_fallback = False
                    with _MF_FIRST_FRAME_LOCK:
                        try:
                            mf_src = MFCameraSource(
                                identity=pane.identity,
                                width=1920, height=1080,
                                fps=30.0,
                                read_timeout_s=MF_PREVIEW_TIMEOUT_S)
                            pane.capture_index = getattr(
                                mf_src, "mf_index", None)
                            src = mf_src
                            ok0, frame0, _ts0 = mf_src.read()
                        except MFError as exc:
                            if "没有匹配到 MF 设备" in str(exc):
                                mf_fallback = True
                                if mf_src is not None:
                                    try:
                                        mf_src.release()
                                    finally:
                                        mf_src = None
                                    src = None
                            else:
                                mf_err = str(exc)
                        except BaseException as exc:          # noqa: BLE001
                            mf_err = str(exc)
                        else:
                            if not ok0 or frame0 is None:
                                mf_err = str(
                                    getattr(mf_src, "last_error", "") or ""
                                ).strip() or i18n.t("MF 原生预览没有返回画面")

                    if mf_src is not None:
                        if (not mf_err and ok0 and frame0 is not None
                                and not stop.is_set()):
                            self._events.put((
                                "pstatus", index, i18n.t("已连接，等第一帧…")))
                            first_holder = [frame0]

                            def _native_read(_source=mf_src,
                                             _first=first_holder):
                                if _first:
                                    return True, _first.pop()
                                res = _source.read()
                                if isinstance(res, tuple) and len(res) >= 2:
                                    return bool(res[0]), res[1]
                                return False, None

                            self._stream(_native_read, pane, stop,
                                         OPEN_FIRST_FRAME_S,
                                         tag="原生 MF 直连")
                        elif not stop.is_set():
                            # 设备/会话类失败（超时 / -2147483638 / AccessDenied /
                            # ReadSample）**绝不回落** OpenCV：那会再阻塞 10 秒。
                            # 其它 MF 失败同样只报错（只有"没匹配到 MF 设备"或导入
                            # 失败才允许回退 CameraSource）。
                            self._events.put((
                                "perror", index, _short_reason(mf_err),
                                f"{pane.label_text}\n{mf_err}",
                                _camera_hogs_text()))
                        return
                    if not mf_fallback and mf_err:
                        if not stop.is_set():
                            self._events.put((
                                "perror", index, _short_reason(mf_err),
                                f"{pane.label_text}\n{mf_err}",
                                _camera_hogs_text()))
                        return

            for attempt in (1, 2, 3, 4):
                if stop.is_set():
                    return
                if attempt == 1:
                    self._events.put(("pstatus", index,
                                      i18n.t("正在读取相机能力并连接…")))
                else:
                    self._events.put((
                        "pstatus", index,
                        f"相机可能刚被别的程序放开，等它释放"
                        f"（第 {attempt}/4 次）…"))
                held = self._wait_open_slot(stop, index)
                # 拿到槽位（或决定并行试）之后**必须把阶段文案改写一次**。
                # `_wait_open_slot` 会把状态改成"排队等前一路打开（最多 3 秒）…"，
                # 而它一返回，我们就已经在 `CameraSource(...)` 里按能力搜索档位
                # 试开（慢相机可能要 20 秒以上）。不重写，卡片会一直显示
                # "排队等…（最多 3 秒）… 已等 25 秒" —— 自相矛盾，像卡死
                # （2026-11-16 用户截图：#1 早就出图了，#3 还在"排队"）。
                self._events.put(("pstatus", index, (
                    "正在读取相机能力并连接…" if attempt == 1
                    else f"正在连接（第 {attempt}/4 次）…")))
                if stop.is_set():
                    if held:
                        _OPEN_LOCK.release()
                    return
                try:
                    src = CameraSource(
                        index=index, width=1920, height=1080,
                        backend=backend, optimize=False,
                        search_budget_s=OPEN_BUDGET_S,
                        first_frame_timeout_s=OPEN_FIRST_FRAME_S)
                except BaseException as exc:                 # noqa: BLE001
                    last = exc
                    src = None
                finally:
                    if held:
                        _OPEN_LOCK.release()
                if src is not None:
                    break
                if _is_invalidated(last):
                    # 会话已失效：再开一次设备也救不回来，只会多一次开关。
                    break
                # 退避等它真正放手（1s / 2s / 3s）。
                #
                # 2026-11-08 实测的"冷却期"：另一路（含本程序上一个窗口、别的程序、
                # 或刚才的调试探针）关掉相机之后，这两台 aoni 在**几十秒内**仍然
                # 打不开（isOpened=False，0.0 秒就失败）。用户看到的就是"Windows
                # 相机能开、这个程序打不开"。多等几次比让用户去拔插有效得多。
                time.sleep(float(attempt))

            if src is None:
                detail = str(last) if last is not None else ""
                self._events.put((
                    "perror", index,
                    _short_reason(detail if detail else "打不开"),
                    "\n\n".join(x for x in (
                        detail, self._diagnose_open_failure(index, last),
                        _NO_DSHOW_HELP, _OPEN_FIX_STEPS) if x),
                    _camera_hogs_text()))
                return

            self._events.put(("pstatus", index, "已连接，等第一帧…"))
            shown = self._stream(lambda: src.read()[:2], pane, stop,
                                 OPEN_FIRST_FRAME_S, tag="MF 能力直选")
            if not shown and not stop.is_set():
                label = str(getattr(pane, "label_text", "") or f"#{index}")
                last_err = str(getattr(src, "last_error", "") or "").strip()
                detail = (f"{label}: connected but delivered no valid "
                          f"frame within {OPEN_FIRST_FRAME_S:g}s")
                if last_err:
                    detail += f"\n{last_err}"
                self._events.put(("perror", index, REASON_NO_FRAME, detail,
                                  _camera_hogs_text()))
        except BaseException as exc:                          # noqa: BLE001
            self._events.put(("perror", index, _short_reason(exc), str(exc),
                              _camera_hogs_text()))
        finally:
            # 三种结局都写 end：出图（成功）、用户停止（stop_reason）、
            # 打不开（exit_code=1）。绝不因为异常路径就让任务永远挂在"运行中"。
            action = getattr(pane, "action", None)
            if action is not None:
                if stop.is_set():
                    register_action_end(
                        action, exit_code=0, stop_reason="用户停止",
                        status="已停止")
                elif pane.got:
                    register_action_end(action, exit_code=0, status="出图")
                else:
                    register_action_end(
                        action, exit_code=1, stop_reason="open_failed",
                        status="失败")
            if src is not None:
                try:
                    src.release()
                except BaseException:                         # noqa: BLE001
                    pass
            _unregister_worker(worker_key)

    def _show_frame(self, pane: _PreviewPane, img) -> None:
        try:
            from PIL import ImageTk
            pane.photo = ImageTk.PhotoImage(img)     # 必须留引用，否则被 GC 掉
            pane.label.configure(image=pane.photo, text="")
            w, h = pane.source_size
            if w > 0 and h > 0:
                pane.resolution.configure(text=f"{w} × {h} px")
            if not pane.got:
                pane.got = True
                if "全黑" in pane.stage:
                    pane.status.configure(text=_brief(i18n.t(pane.stage)),
                                          foreground="#b45309")
                else:
                    # 第一帧一到，阶段就必须从“已连接，等第一帧…”切到“预览中”。
                    # 只改控件文字不够：下一次 pstatus 会用旧的 pane.stage
                    # 把卡片重新写回“等第一帧”，看起来像一直没出图。
                    pane.stage = PREVIEWING
                    pane.status.configure(text=i18n.t(PREVIEWING))
                    self._pane_stage_zh[pane.index] = PREVIEWING
                i18n.forget(pane.status)
                self._say(TPL_FRAME_OK.format(
                    index=pane.index,
                    n=sum(1 for p in self._previews.values() if p.got)),
                    display=i18n.tf(TPL_FRAME_OK,
                                    index=pane.index,
                                    n=sum(1 for p in self._previews.values()
                                          if p.got)))
        except Exception as exc:                              # noqa: BLE001
            pane.status.configure(text=_brief(i18n.tf(TPL_BAD_FRAME, exc=exc)))
            i18n.forget(pane.status)

    # ------------------------------------------------------------------ #
    # 绑定
    # ------------------------------------------------------------------ #
    def _save(self, mutate, note: str = "") -> None:
        # 同 `_start_preview`：没选中行时自动落到第一台外接，别让「设为左」
        # 这类按钮点了只回一句"先选一台"。用户能从列表高亮看出改的是哪台。
        entry = self._selected()
        if entry is None:
            entry = self._default_entry()
            if entry is None:
                self._say("设备列表是空的：先点「刷新列表」")
                return
            self.tree.selection_set(str(entry.order))
            self.tree.focus(str(entry.order))
            self.tree.see(str(entry.order))
        try:
            reg = cr.load_registry()
            mutate(reg, entry)
            path = cr.save_registry(reg)
        except (OSError, ValueError) as exc:
            self._say(TPL_NOT_SAVED.format(exc=exc),
                      display=i18n.tf(TPL_NOT_SAVED, exc=exc))
            return
        self._fill_tree()
        conflict = self._role_conflict()
        if conflict:
            self._say(conflict, error=True)
        else:
            extra = f"。{note}" if note else ""
            self._say(TPL_WRITTEN.format(path=path, extra=extra),
                      display=i18n.tf(TPL_WRITTEN, path=path,
                                      extra=i18n.t(extra) if extra else ""))
        if self.on_changed is not None:
            try:
                self.on_changed()
            except Exception:                                 # noqa: BLE001
                pass

    def _save_settings(self) -> None:
        """保存筛选门限（`min_width/min_height/min_fps/min_pair_fps`）。

        只写 `settings`，不碰角色绑定。`min_fps` 现在真的参与 `select_cameras`
        （仅当帧率是**数帧实测**的），`min_pair_fps` 参与 auto 成对协商；
        `min_pair_fps` 留空 = 删除该键并沿用 14.4，不写一个假默认值。
        """
        try:
            width = int(self.var_min_width.get().strip())
            height = int(self.var_min_height.get().strip())
            min_fps = float(self.var_min_fps.get().strip())
            pair_text = self.var_min_pair_fps.get().strip()
            pair_fps = float(pair_text) if pair_text else None
            if width <= 0 or height <= 0 or min_fps <= 0:
                raise ValueError("宽/高/最低 fps 必须 > 0")
            if pair_fps is not None and pair_fps <= 0:
                raise ValueError("成对下限必须 > 0（留空 = 14.4）")
        except ValueError as exc:
            self._say(TPL_LIMIT_NOT_SAVED.format(exc=exc),
                      display=i18n.tf(TPL_LIMIT_NOT_SAVED, exc=exc))
            return
        try:
            reg = cr.load_registry()
            reg.settings["min_width"] = width
            reg.settings["min_height"] = height
            reg.settings["min_fps"] = min_fps
            if pair_fps is None:
                reg.settings.pop("min_pair_fps", None)
            else:
                reg.settings["min_pair_fps"] = pair_fps
            with track_action("保存筛选门限", owner="cameras",
                              source="cameras"):
                path = cr.save_registry(reg)
        except (OSError, ValueError) as exc:
            self._say(TPL_LIMIT_NOT_SAVED.format(exc=exc),
                      display=i18n.tf(TPL_LIMIT_NOT_SAVED, exc=exc))
            return
        self._say(TPL_LIMIT_WRITTEN.format(path=path),
                  display=i18n.tf(TPL_LIMIT_WRITTEN, path=path))
        if self.on_changed is not None:
            try:
                self.on_changed()
            except Exception:                                 # noqa: BLE001
                pass

    def _set_role(self, role: str) -> None:
        entry = self._selected() or self._default_entry()
        if entry is None:
            self._say("设备列表是空的：先点「刷新列表」")
            return
        try:
            reg = cr.load_registry()
        except Exception:                                     # noqa: BLE001
            reg = cr.Registry()
        if cr.is_virtual(entry.name, reg.settings):
            # 数据层 `set_role()` 也会拒绝（ValueError）；这里先给一句人话，
            # 否则用户只会看到「没保存：...」而不知道该怎么办。
            self._say(TPL_VIRTUAL_ROLE.format(
                index=entry.order, name=entry.name, role=role), error=True,
                display=i18n.tf(TPL_VIRTUAL_ROLE,
                                index=entry.order, name=entry.name, role=role))
            return
        try:
            others = [r for r in cr.roles_of_device(reg, entry) if r != role]
        except Exception:                                     # noqa: BLE001
            others = []

        pane = self._previews.get(entry.order)
        # 只有这张卡片**确实属于这台物理设备**时才复用它的实测采集索引：
        # 设备表刷新/换口后同一 order 可能换成另一台相机（或卡片还是旧身份），
        # 拿着旧预览的 got=True 把 entry.order 写进 capture_index 等于张冠李戴。
        pane_ident = str(getattr(pane, "identity", "") or "")
        entry_ident = str(entry.identity or "")
        pane_cap = getattr(pane, "capture_index", None)
        live_cap = ((int(pane_cap) if pane_cap is not None else int(entry.order))
                    if pane is not None and getattr(pane, "got", False)
                    and pane_ident.casefold() == entry_ident.casefold()
                    and not pane_ident.lower().startswith("gentl:")
                    else None)

        def do(reg, entry):
            cr.unmark_ignored(reg, entry=entry)
            # `set_role` 会把同一台的其它角色摘掉（数据层不变量），
            # 所以连点两次「设为左」「设为右」不会留下"两个角色同一台"。
            # gentl 用 serial；OpenCV 若当前已有实测出图的预览卡片则直接带入 capture_index，
            # 否则保持 None（不拿 PnP 位次冒充）。
            if str(entry.identity or "").lower().startswith("gentl:"):
                serial = str(entry.identity).split(":", 1)[1]
                model = str(entry.name or "").split(" · ", 1)[0].strip()
                cr.set_role(reg, role, backend="gentl", serial=serial,
                            name=model, verified=True)
            else:
                cr.set_role(reg, role, entry=entry, index=entry.order,
                            verified=bool(entry.identity),
                            capture_index=live_cap)

        note = (f"{entry.name} 现在是 {role}"
                if str(entry.identity or "").lower().startswith("gentl:")
                else f"#{entry.order} 现在是 {role}")
        if live_cap is not None:
            note += f"（已复用实测采集索引 #{live_cap}）"
        elif (role in ("left", "right", "main")
                and not str(entry.identity or "").lower().startswith("gentl:")):
            note += "（采集索引未实测：请预览出画面后在卡片点「画面是左/右/主」）"
        if others:
            note += (f"；它原来是 {'、'.join(sorted(others))}，已一并摘掉"
                     f"（一台相机不能同时当两个角色）")
        with track_action(f"设置 {role} 相机角色", owner="cameras",
                          source="cameras"):
            self._save(do, note=note)
        # 先把选中行挪到下一台没绑的（用户下一步就是设右边）。
        self._select_next_unbound()

    def _run_autobind(self) -> None:
        """用 serial + 排除法 + 画面指纹自动绑定 left/right 并实测 capture_index。"""
        if self._autobind_running:
            self._say("自动绑定正在运行，请稍候…")
            return
        self._autobind_running = True
        threads = [p.thread for p in self._previews.values() if p.thread is not None]
        self._stop_all()
        self._say("正在自动绑定左右相机并实测采集索引（请稍候，约 10–30 秒）…")
        argv = _actions.cameras_autobind()

        def worker() -> None:
            for th in threads:
                try:
                    th.join(timeout=2.5)
                except Exception:                             # noqa: BLE001
                    pass
            # 注册进跨进程账本（2026-11-28 用户报"很多新任务没注册到管理器"）：
            # 自动绑定要 10–30 秒、还会占着相机，用户应该在任务管理器里看得到它，
            # 而不是只在这张卡片上看到一句"正在自动绑定…"。
            from types import SimpleNamespace

            from apps._task_registry import register_end, register_start

            spawn_kw = no_window_kwargs(
                extra_flags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            rec = None
            rc = 1
            out = err = ""
            try:
                proc = subprocess.Popen(
                    argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, encoding="utf-8", errors="replace", **spawn_kw)
                self._autobind_proc = proc
                rec = SimpleNamespace(
                    proc=proc, tid=1, title="自动绑定左右相机", owner="cameras",
                    ended=None, exit_code=None, stop_reason="")
                register_start(rec, source="cameras")
                try:
                    out, err = proc.communicate(timeout=120)
                    rc = proc.returncode
                except subprocess.TimeoutExpired:
                    proc.kill()
                    out, err = proc.communicate()
                    rc = 1
                    err = (err or "") + "\n自动绑定超时（120 秒）"
            except Exception as exc:                          # noqa: BLE001
                err = str(exc)
            finally:
                self._autobind_proc = None
                if rec is not None:
                    rec.exit_code = rc
                    rec.stop_reason = ""
                    register_end(rec, source="cameras")
            self._events.put(("autobind_done", rc, out or "", err or ""))

        threading.Thread(target=worker, daemon=True,
                         name="cameras-autobind").start()

    def _on_autobind_done(self, rc: int, stdout: str, stderr: str) -> None:
        payload: dict = {}
        for line in reversed(stdout.splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    raw = json.loads(s)
                    if isinstance(raw, dict):
                        payload = raw
                        break
                except ValueError:
                    pass
        try:
            # 设备表重画用现有快照即可：自动绑定改的是**角色**，不是插着哪几台。
            # 这里**不许**同步调 `_list_all_devices()`（2026-12-14 实测本机 1.6 s：
            # PnP 子进程 + GenTL 导入）：它跑在 `_pump` 的主线程里，窗口会整片
            # 空白、标题栏"未响应"。要补设备变化就把轮询提前一拍，由后台枚举。
            self._fill_tree()
            self._last_poll = 0.0
        except Exception:                                     # noqa: BLE001
            pass
        if self.on_changed is not None:
            try:
                self.on_changed()
            except Exception:                                 # noqa: BLE001
                pass
        if rc == 0 and payload.get("ok"):
            l_cap = (payload.get("left") or {}).get("capture_index")
            r_cap = (payload.get("right") or {}).get("capture_index")
            self._say(
                f"自动绑定完成：left=采集#{l_cap}，right=采集#{r_cap}",
                display=i18n.tf("自动绑定完成：left=采集#{l}，right=采集#{r}",
                                l=l_cap, r=r_cap))
            return
        err = (payload.get("error")
               or "；".join(str(e) for e in (payload.get("errors") or []))
               or (stderr.strip().splitlines()[-1] if stderr.strip() else "")
               or "请先预览出画面后在卡片点「画面是左 / 画面是右」")
        self._say(f"自动绑定未完成：{err}", error=True,
                  display=i18n.tf("自动绑定未完成：{err}", err=err))

    def _assign_capture_from_preview(self, pane_index: int, role: str) -> None:
        """预览卡片已拿到 real frames 时，把实测 OpenCV 索引写入 role.capture_index。"""
        pane = self._previews.get(pane_index)
        if pane is None or not pane.got:
            self._say(i18n.t("还没拿到实时画面，不能确认采集索引；等画面出来后再点"),
                      error=True)
            return
        # 原生 MF 直连时真正被打开的索引是 `pane.capture_index`（mf_index），
        # 不是 PnP 位次 pane_index —— 两者可能不同（#0/#1 互换）。
        measured_idx = (int(pane.capture_index)
                        if getattr(pane, "capture_index", None) is not None
                        else int(pane_index))
        if str(pane.identity or "").lower().startswith("gentl:"):
            serial = str(pane.identity).split(":", 1)[1].strip()
            if not serial:
                self._say(i18n.t("GenTL 相机缺少 serial，无法绑定"), error=True)
                return
            try:
                reg = cr.load_registry()
            except Exception:                                 # noqa: BLE001
                reg = cr.Registry()
            entry = next((d for d in self._devices if d.order == pane_index), None)
            model = (str(entry.name or "").split(" · ", 1)[0].strip()
                     if entry is not None else "")
            if entry is not None:
                cr.unmark_ignored(reg, entry=entry)
            cr.set_role(reg, role, backend="gentl", serial=serial,
                        name=model, verified=True)
            try:
                with track_action("确认采集索引", owner="cameras",
                                  source="cameras"):
                    path = cr.save_registry(reg)
            except (OSError, ValueError) as exc:
                self._say(TPL_NOT_SAVED.format(exc=exc), error=True,
                          display=i18n.tf(TPL_NOT_SAVED, exc=exc))
                return
            self._fill_tree()
            if self.on_changed is not None:
                try:
                    self.on_changed()
                except Exception:                             # noqa: BLE001
                    pass
            self._say(
                f"已绑定 {role} = GenTL 序列号 {serial}（写入 {path}）",
                display=i18n.tf("已绑定 {role} = GenTL 序列号 {serial}（写入 {path}）",
                                role=role, serial=serial, path=path))
            return
        try:
            reg = cr.load_registry()
        except Exception:                                     # noqa: BLE001
            reg = cr.Registry()
        entry = next((d for d in self._devices if d.order == pane_index), None)
        if entry is not None:
            # 点的是哪张预览卡片，就把那台**物理相机**绑给这个角色 —— 不只是
            # 回写 capture_index。旧实现只在角色尚未绑定身份时才建角色，否则把
            # pane_index 写进旧身份的 spec；而旧身份可能早已换线/离线，于是用户
            # 点 #1「画面是右」后 #1 仍是「未实测」，旧角色的设备反而被改写。
            if cr.is_virtual(entry.name, reg.settings):
                self._say(
                    TPL_VIRTUAL_ROLE.format(
                        index=pane_index, name=entry.name, role=role),
                    error=True,
                    display=i18n.tf(TPL_VIRTUAL_ROLE,
                                    index=pane_index, name=entry.name, role=role))
                return
            if not entry.identity and not entry.name:
                msg = cr.phantom_index_warning(pane_index)
                self._say(msg, error=True, display=msg)
                return
            cr.unmark_ignored(reg, entry=entry)
            # `set_role()` 负责：更新 identity/port/name、PnP index=entry.order、
            # verified、capture_index=measured_idx，摘掉同一台设备上的旧角色，
            # 并清空对侧 left/right 撞号的 capture_index（离线设备也一样）。
            cr.set_role(reg, role, entry=entry, index=entry.order,
                        verified=bool(entry.identity),
                        capture_index=measured_idx)
        else:
            spec = reg.roles.get(role)
            # 预览编号不在当前 PnP 枚举里：只有当该角色已绑定的身份仍能在枚举
            # 中找到对应设备时，才允许把实测索引写回它；否则这就是幽灵索引。
            if (spec is not None and spec.identity
                    and any(cr._spec_matches_device(spec, d)
                            for d in self._devices)):
                if role in ("left", "right"):
                    other_role = "right" if role == "left" else "left"
                    other_spec = reg.roles.get(other_role)
                    if (other_spec is not None
                            and other_spec.capture_index == measured_idx):
                        other_spec.capture_index = None
                spec.capture_index = measured_idx
                spec.verified = True
            else:
                msg = cr.phantom_index_warning(pane_index)
                self._say(msg, error=True, display=msg)
                return
        try:
            with track_action("确认采集索引", owner="cameras",
                              source="cameras"):
                path = cr.save_registry(reg)
        except (OSError, ValueError) as exc:
            self._say(TPL_NOT_SAVED.format(exc=exc), error=True,
                      display=i18n.tf(TPL_NOT_SAVED, exc=exc))
            return
        self._fill_tree()
        if self.on_changed is not None:
            try:
                self.on_changed()
            except Exception:                                 # noqa: BLE001
                pass
        conflict = self._role_conflict()
        if conflict:
            self._say(conflict, error=True)
        else:
            self._say(
                f"已实测确认 {role} 采集索引 = #{measured_idx}（写入 {path}）",
                display=i18n.tf("已实测确认 {role} 采集索引 = #{index}（写入 {path}）",
                                role=role, index=measured_idx, path=path))
        if role in ("left", "right"):
            self._select_next_unbound()

    def _select_next_unbound(self) -> None:
        """绑完一个角色，自动把选中行挪到「还没绑角色的外接相机」。

        用户的实际动作就是"设完左边，接着设右边"。不自动挪行，第二次点击还会
        落在同一台设备上 —— 那正是「left 和 right 是同一个相机」的由来。
        """
        try:
            reg = cr.load_registry()
        except Exception:                                     # noqa: BLE001
            return
        for d in self._devices:
            if (cr.is_avoided(d.name, reg.settings)
                    or cr.is_virtual(d.name, reg.settings)
                    or cr.is_device_ignored(d, reg)):
                continue
            if cr.roles_of_device(reg, d):
                continue
            iid = str(d.order)
            if self.tree.exists(iid):
                self.tree.selection_set(iid)
                self.tree.focus(iid)
                self.tree.see(iid)
            return

    def _mark_ignored(self) -> None:
        with track_action("标记相机无关", owner="cameras", source="cameras"):
            self._save(lambda reg, entry: cr.mark_ignored(
                reg, entry=entry, verified=bool(entry.identity)))

    def _unmark_ignored(self) -> None:
        with track_action("取消相机无关", owner="cameras", source="cameras"):
            self._save(lambda reg, entry: cr.unmark_ignored(reg, entry=entry))

    # ------------------------------------------------------------------ #
    def _close(self) -> None:
        if _SINGLETON.get("win") is self:
            _SINGLETON["win"] = None
        self._closed = True
        cancel_timers = getattr(self, "_cancel_timers", None)
        if callable(cancel_timers):
            cancel_timers()
        proc = getattr(self, "_autobind_proc", None)
        if proc is not None and proc.poll() is None:
            # 自动绑定是独立子进程（最长 120 秒、会独占相机）。关窗后界面上已经
            # 没有它了，不能让它继续在后台占着设备 —— 用户下次打开会以为"相机
            # 又坏了"。worker 的 finally 会写账本 end，这里只负责结束进程。
            try:
                proc.kill()
            except Exception:                                # noqa: BLE001
                pass
            self._autobind_proc = None
        panes = list(self._previews.values())
        for pane in panes:
            pane.stop.set()
        self._previews.clear()
        # 关窗也要等采集线程退出（最多每路 0.8 秒）：不等就关，线程还在读，
        # 下次打开同一台会撞会话 —— 这是"越点越打不开"的另一个来源。
        stuck = []
        for pane in panes:
            th = pane.thread
            if th is not None and th.is_alive():
                th.join(timeout=0.8)
                if th.is_alive():
                    stuck.append(pane.index)
        if stuck:
            # 只是信息，不是故障：线程是 daemon，进程退出时一定回收；这里记下来
            # 是为了下次排查"重开同一台撞会话"时能看到上一路是什么时候放手的。
            self._log_line(f"关窗时这些采集线程还在退出：{stuck}")
        if callable(cancel_timers):
            cancel_timers()
        try:
            self.destroy()
        except tk.TclError:
            pass


#: 进程级单例：整个程序**只能有一个**相机管理窗口。
#:
#: 2026-11-08 用户截图两台都打不开、拔插多次也没用 —— 根因是单目窗和平行/大角度
#: 双目窗各自都能点「换相机…」，三个入口**各开一个对话框**，每个对话框里都有
#: 自己的预览 worker，同时抢同一台相机。门厅那份"单例检查"查的是
#: `app.winfo_children()`，而对话框挂在模式窗下面，根本查不到，等于没查。
#: 拔插后瞬间又被剩下的 worker 抢回去，所以"拔插也没用"。
_SINGLETON: dict = {"win": None}


def open_cameras(master, on_changed=None) -> CamerasDialog:
    """三个入口（门厅 / 单目 / 双目）共用**同一个**相机管理窗口。"""
    win = _SINGLETON.get("win")
    if win is not None:
        try:
            alive = bool(win.winfo_exists())
        except tk.TclError:
            alive = False
        if alive:
            win.deiconify()
            win.lift()
            win.focus_force()
            if on_changed is not None:
                win.on_changed = on_changed
            win._say("相机管理已经开着了：同一个程序只留一个，避免两处同时抢相机")
            return win
    win = CamerasDialog(master, on_changed=on_changed)
    _SINGLETON["win"] = win
    return win
