"""摄像头设备管理：列出设备 / 目视确认角色 / 固定身份 / 标"无关" / 检查漂移。

**索引会漂移，身份不会。** `cv2.VideoCapture(0)` 的 0 由系统枚举顺序决定，
换一次 USB 口就可能从"外接相机"变成"笔记本内置"——启动器里写死 `--left 0`
就会悄悄用错设备、标定白做。这个工具把"哪台是左、哪台是右"记成**设备身份**
（Windows 上取 PnP InstanceId / USB 端口），之后用**角色名**启动即可。

十二个子命令（另含 `ignored` / `disable-platform-dmft`）：

    python apps/tools/cameras.py list                # 列设备（不开相机，任何机器都能跑）
    python apps/tools/cameras.py list --probe        # 顺带真开一下，报实际分辨率/是否全黑
    python apps/tools/cameras.py identify            # 逐个索引显示画面，让你确认哪个是左/右/无关
    python apps/tools/cameras.py pin left port:Port_#0001.Hub_#0003
    python apps/tools/cameras.py ignore 2            # 把某台标成「无关」（自动挑相机时跳过它）
    python apps/tools/cameras.py unignore --all      # 取消「无关」标记
    python apps/tools/cameras.py check               # 重插相机后比对：有没有漂移/被别的设备占用
    python apps/tools/cameras.py probe               # 逐后端 × 逐编号：能不能出图
    python apps/tools/cameras.py bench               # 逐台单独打开计时（谁慢）
    python apps/tools/cameras.py modes               # 只读硬件能力，秒级报原生档/推荐档（默认）
    python apps/tools/cameras.py modes --probe       # 显式逐档真开：实际分辨率/实测帧率（慢）
    python apps/tools/cameras.py doctor              # 真开体检：现在能不能跑双目（只报告）
    python apps/tools/cameras.py autobind            # serial 锚点 + 排除法 + 画面指纹，自动绑定左右
    python apps/tools/cameras.py disable-platform-dmft  # 虚拟机里平台 DMFT 致相机打不开时，显式关闭它（需管理员，可逆）

`identify` 的按键：窗口里

    l = 记为左相机      r = 记为右相机      n = 标为「无关」（这台不要用）
    m = 记为单目主相机   s = 跳过这台（不改配置）   q = 退出

「左 / 右 / 无关」三者是**互斥**的：把一台相机改标成别的，旧标记会自动摘掉
（一台相机不能既是左相机又是「无关」，否则自动挑相机时两边打架）。
结果写入 `config/cameras.json`（本机相关，不入库）。
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sphere_tracker import camera_autobind as ab  # noqa: E402
from sphere_tracker import camera_fingerprint as fp  # noqa: E402
from sphere_tracker import camera_registry as cr  # noqa: E402
from sphere_tracker import video_profiles  # noqa: E402
from apps._window import WindowManager  # noqa: E402

from sphere_tracker.sources import (  # noqa: E402
    INDEX_BACKEND,
    CameraSource,
    quiet_repeated_grab_warnings,
)


# --------------------------------------------------------------------------- #
def _first_line(exc: BaseException) -> str:
    return (str(exc).splitlines() or [type(exc).__name__])[0]


def parse_indices(text: str | None, devices: list[cr.DeviceEntry],
                  max_index: int) -> list[int]:
    """`--indices 0,1,2` -> [0,1,2]；不给就优先用枚举到的设备，再补 0..max。"""
    if text:
        out = []
        for piece in text.split(","):
            piece = piece.strip()
            if piece.isdigit():
                out.append(int(piece))
        return out
    if devices:
        return sorted({d.order for d in devices})
    return list(range(max_index + 1))


def positive_seconds(text: str) -> float:
    """argparse 的 `type=`：接受有限正数，其余一律报错。

    为什么不能让 argparse 直接 `type=float`：`float("nan")` / `float("inf")`
    都能过，而它们进到预算计算里会得到"永远等"或"立刻超时"两种极端 ——
    前者看着就是"卡死"（正是本次要修的病症），后者把好相机判死。
    0 / 负数同理：`budget = timeout + 10` 会退化成极小值。
    这里**报错退出**而不是静默回退默认值：用户明确传了数，就该知道自己传错了。
    """
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"不是数字：{text!r}") from None
    if not (0.0 < value < 1e6):
        raise argparse.ArgumentTypeError(
            f"必须是 (0, 1000000) 秒内的有限正数，收到 {text!r}")
    return value


# --------------------------------------------------------------------------- #
# GenTL / Hikrobot 段：`list` 的文本模式与 `--json` 共用的**唯一**枚举口
# --------------------------------------------------------------------------- #
#: `available=false` 时必须能照着做的那几步。缺一条用户就卡在"然后呢"——
#: 这三件事（Python 依赖 / MVS 驱动包 / producer 路径）是本机实测过的全部关卡。
_GENTL_NEXT_STEPS = (
    "  下一步（缺哪步补哪步，按顺序）：\n"
    "    ① 装 Python 侧依赖：python -m pip install harvesters\n"
    "    ② 装 Hikrobot MVS —— 它提供 USB3 Vision 驱动与 GenTL producer "
    "MvProducerU3V.cti\n"
    "    ③ MVS 装在非默认路径时用环境变量指过去：\n"
    "       set MVS_GENTL_CTI=C:\\Program Files (x86)\\Common Files\\MVS\\Runtime"
    "\\Win64_x64\\MvProducerU3V.cti\n"
    "  装好后自检：python apps/tools/cameras.py list（GenTL 段应列出相机）\n"
    "  注意：GenTL 相机不属于 Windows 的 Camera 设备类，所以它**不会**出现在"
    "上面的 devices 里。"
)


def _gentl_section() -> tuple[dict, str]:
    """枚举 GenTL 相机，返回 ``(给 JSON 的段, 文本模式要打的那行说明)``。

    ## 为什么是**并列**的一段，而不是并进 `devices`

    `devices` 的语义是 **PnP 设备**：`order` 是 PnP 枚举位次，而 `capture_index`
    只在那套编号空间里成立。GenTL 相机按 serial 由 Harvesters 打开，它连
    Windows 的 Camera 设备类都不属于 —— 混进 `devices` 会让"这个号到底能不能
    喂给 `cv2.VideoCapture`"这个问题失去答案，而这正是本项目最贵的一类 bug
    （见 `camera_registry.py` 模块 docstring 的语义表）。

    ## `available` 的判据

    「后端能不能跑」（依赖齐 + producer 能加载），**不是**「有没有插相机」：
    装了 MVS 但没插相机时 `available=true`、`devices=[]` —— 这时该查线，
    而不是去装驱动。两者混为一谈会让人反复重装已经装好的东西。

    第二个返回值只服务文本模式：旧行为是**只对**"缺 harvesters / 缺 GenTL
    producer"这类环境错误多说一行，别的异常不回显。这里保持原样（文本输出
    不变），而 JSON 的 `error` 一律带可执行的下一步。
    """
    try:
        from sphere_tracker.harvester_camera import list_devices as _gentl_list
        found = _gentl_list()
    except Exception as exc:                                  # noqa: BLE001
        first = _first_line(exc)
        note = ""
        if "Harvesters" in str(exc) or "GenTL" in str(exc):
            note = f"\nGenTL 相机：不可用（{first}）"
        return ({"available": False,
                 "error": f"{first}\n{_GENTL_NEXT_STEPS}",
                 "devices": []}, note)
    return ({"available": True,
             "error": "",
             "devices": [{"serial": d.serial,
                          "model": d.model,
                          "display_name": d.display_name,
                          "tl_type": d.tl_type,
                          "cti_path": d.cti_path}
                         for d in found]}, "")


# --------------------------------------------------------------------------- #
# list
# --------------------------------------------------------------------------- #
def cmd_list(args) -> int:
    devices = cr.list_devices()
    max_index = args.max_index

    probes: dict[int, cr.ProbeResult] = {}
    if args.probe:
        indices = sorted({d.order for d in devices} | set(range(max_index + 1)))
        for i in indices:
            # 用带回退的版本：MSMF 在本机**间歇性**给不出帧（实测一个下午里
            # 好→坏→坏→又好），而 DSHOW 一直正常。没有回退时这里会等 33 秒
            # 然后报"一帧都拿不到"，用户会以为相机坏了。理由详见
            # `camera_registry.probe_index_with_fallback()` 的文档串。
            probes[i] = cr.probe_index_with_fallback(i)

    if args.json:
        # `gentl` 是**并列**的一段（不是塞进 devices）：消费端按 `available`
        # 判断后端就绪、按 `devices[].serial` 绑定角色。见 `_gentl_section()`。
        gentl_section, _note = _gentl_section()
        payload = {
            "platform": cr.current_platform(),
            "devices": [asdict(d) for d in devices],
            "probes": {str(k): asdict(v) for k, v in probes.items()},
            "gentl": gentl_section,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(f"平台：{cr.current_platform()}")
    if cr.current_platform() != "windows":
        print("（非 Windows：不做身份识别，功能退化为按索引使用）")
    reg = cr.load_registry()
    print("检测到的相机（`#N` = **PnP 枚举位次**，不是采集索引；请用 identify 目视确认）：")
    print(cr.format_device_table(devices, probes, settings=reg.settings, reg=reg))
    # Hikrobot / USB3 Vision 不经过 PnP 的 Camera 类，也不该混进上面的
    # `#N`（那是 OpenCV/MSMF 的语义）。单独列出 serial；不自动绑定。
    # 文本模式与 `--json` 走**同一个** `_gentl_section()`：两份枚举迟早漂移，
    # 而"文本看得见、JSON 看不见"正是本次要修的那个缺陷。
    _gentl_json, gentl_note = _gentl_section()
    if gentl_note:
        print(gentl_note)
    gentl = _gentl_json["devices"]
    if gentl:
        print("\nGenTL / Hikrobot 相机（按 serial 绑定，不使用 #N）：")
        for i, d in enumerate(gentl, 1):
            print(f"  [{i}] {d['model'] or d['display_name'] or 'Hikrobot'}"
                  f"  serial={d['serial'] or '-'}  tl={d['tl_type'] or '-'}")
        print("  绑定：在 GUI「相机设备」里选中后点「设为左/右」；"
              "或命令行 cameras.py pin left serial:<serial>")
    virtuals = [d for d in devices if cr.is_virtual(d.name, reg.settings)]
    if virtuals:
        # 虚拟摄像头**必须单独点名**：它们不是物理设备，绑上去等于绑了一个
        # "换个后端就指到别的东西"的编号（2026-11-11 vivo 事件）。
        print()
        print(f"⚠ 其中 {len(virtuals)} 台是**虚拟摄像头**（不参与绑定）：")
        for d in virtuals:
            print(f"     #{d.order}  {d.name}")
        print("   含义：它们由别的软件（虚拟摄像头 / OBS / 手机投屏…）注册，"
              "在系统设备列表里**根本不是一台相机**。")
        print("   所以：不能设成 left/right，也不会进「预览全部外接」的候选。")

    if args.probe:
        extra = [i for i in probes if i not in {d.order for d in devices}]
        for i in sorted(extra):
            r = probes[i]
            tail = (f"实测 {r.width}x{r.height}@{r.fps:.1f}" if r.ok
                    else f"实测失败({r.error})")
            print(f"  #{i}  (不在设备枚举里)  {tail}")

    if not devices and not args.probe:
        print("\n提示：加 --probe 可以不管枚举、直接逐个索引试开一次。")

    # 末尾固定放一句"更快的路"：`identify` 要**真的开相机**（慢相机 24 秒/台），
    # 而大多数人只是想"把左/右绑到这两台名字上"—— 那条路 `pin` 秒级完成。
    # 放在末尾是因为用户看完设备表，正好在决定"下一步做什么"。
    # 「插着但读不出描述符」的设备不属于 Camera 类，上面那张表看不到它 ——
    # 只补一句，用户就不会以为"根本没插"（2026-11-05 现场为此白讨论两轮）。
    fails = cr.descriptor_failures()
    if fails:
        print()
        print(f"⚠ 有 {len(fails)} 个 USB 设备**插着但读不出描述符**"
              f"（它们不会出现在上表里）：")
        for f in fails:
            print(f"     {f['InstanceId']}")
        print("   含义：口上有东西（系统感知到插入），但连设备的自我介绍都读不出来。")
        print("   这几乎总是**线材/接口接触不良** —— 换一根线、或换一个口；")
        print("   不是「没插」，也不是驱动/后端/程序的问题。")

    print()
    for line in _pin_hint_lines(
            devices, "只想把左/右绑到某台设备、不打算逐台确认画面？"
                     "按名字绑身份即可（秒级，不开相机、不碰编号）："):
        print(line)
    return 0


# --------------------------------------------------------------------------- #
# identify
# --------------------------------------------------------------------------- #
# 「无关」不是一个"角色"，但它是用户在识别画面时能做的第三种选择，
# 所以和其它三个放在同一张键位表里，由 cmd_identify 分流处理。
IGNORE_TOKEN = "ignore"
_ASSIGN_KEYS = {ord("l"): "left", ord("r"): "right",
                ord("m"): "main", ord("n"): IGNORE_TOKEN}
_KEY_HINT = "l=左相机  r=右相机  n=无关(这台不要用)  m=单目主相机  s=跳过  q=退出"
# 每个索引的预览**实际用上了哪个后端**（`_preview_and_assign` 填）。
# 为什么值得记：标定/检测要用同一个后端才稳，而这个后端不一定等于偏好后端 ——
# 打不开时会回退。不告诉用户，他标定时就得再踩一次同样的坑。
_backend_used: dict[int, str] = {}


def _open_preview(index: int, backend: int, *, enumerated: bool = False,
                  timeout_s: float | None = None):
    """按**给定的那一个后端**打开预览；返回 (src, 后端名)，打不开返回 (None, None)。

    `timeout_s=None` → 用模块默认 `PREVIEW_FIRST_FRAME_S`（首帧），整台上限
    派生为 `timeout_s + 10`（保持现 30→40 的关系）；给了值就按值走（P6：
    默认值**不变**，只有显式传入才会改）。

    ## 为什么**绝不**在这里换后端（2026-10-18 第三次修正，用户实测反馈）

    教训链（两次都是我改坏的）：

    1. f8bb30 加了"按索引换后端" → 用户看到 **aoni 被标成 Integrated**
       （DSHOW 的编号与 PnP 错位）；
    2. 33b7164 把回退整个删掉 → MSMF 打不开的那台 **从界面消失**
       （"只能检测到一个"）；
    3. 我又改成"回退只为显示、不许绑定" → 用户看到 **同一台 aoni left 出现两次**
       而 right 不见 —— 因为回退让 DSHOW #2 与 MSMF #0 **可能是同一台**。

    **结论：按索引回退在"显示"这一层也站不住** —— 它会**重复**同一台物理相机。
    PnP 与各后端的编号是**互不相容的三套命名空间**，任何"混着用"的方案都会
    要么贴错标签、要么重复、要么遗漏。

    所以这里只做一件事：**在同一个后端内**开一个编号。
    想确认"另一台在别的后端下能不能出图"，用 cameras.py probe（它逐后端
    分别列出，本来就**不下结论说"哪台是哪台"**），或显式 --backend dshow。

    ## 2026-10-29：开之前先说"要等多久"，开完说"用了多久"

    用户报"相机管理卡死"，实测是**每台最坏等 30 秒**、6 台连着 = 3 分钟一个
    窗口都不出现，而这段时间**一个字都不打** —— 只能被理解成卡死。
    所以这里必须把等待**显式说出来**：开头一行、结果一行（带耗时）、
    等待期间每 5 秒一行（`_WaitTicker`）。

    失败时还会区分 `enumerated`：**"枚举不到这个编号"** 和 **"在清单里却开不出图"**
    是两件不同的事（前者查线/查编号漂移，后者查占用/拔插/换后端），
    而旧文案对两者都只说"打不开"。
    """
    from sphere_tracker.sources import backend_name

    used_name = backend_name(backend)
    # `timeout_s` 为 None 时用模块默认（现值不变）；给了值就按值派生整台上限。
    first_timeout = timeout_s if timeout_s else PREVIEW_FIRST_FRAME_S
    budget = (timeout_s + 10.0) if timeout_s else PREVIEW_BUDGET_S
    # 为什么把"整台上限"也写出来：首帧 30 秒只是**一个分辨率**的上限，
    # 出不了图时会再降分辨率试一次，整台最多 `budget` 秒。
    # 只说 30 秒，用户在第 35 秒会以为"说好的 30 秒呢、是不是又卡死了"。
    print(f"  正在打开 #{index}（{used_name}）…最多等 "
          f"{first_timeout:.0f} 秒（首帧；整台上限 "
          f"{budget:.0f} 秒）", flush=True)
    tick = _WaitTicker(index, used_name, budget_s=budget)
    tick.start()
    t0 = time.perf_counter()
    try:
        src = _try_open(index, backend, first_frame_timeout=first_timeout,
                        budget=budget)
    except RuntimeError as exc:
        took = time.perf_counter() - t0
        tick.stop()
        # 为什么把"枚举不到"和"在线却开不出图"分成两句话：
        # 原来的 `✘ 打不开` 两种情况同一个词，而**处置完全不同** ——
        # 前者是没插/编号漂（去 list、pin），后者是设备在但没帧（拔插、查占用、
        # 换后端）。本机实测 #0 就是后者（在线、MSMF 30.8 s 打不开），
        # 用户当时把这种"慢失败"一律读成了"程序卡死/相机坏了"。
        why = ("在线但开不出图" if enumerated else "设备清单里没有这台")
        print(f"  ✘ #{index}（{used_name}）{why}，用了 {took:.1f} s："
              f"{_first_line(exc)}", flush=True)
        return None, None
    finally:
        tick.stop()
    took = time.perf_counter() - t0
    print(f"  ✔ #{index}（{used_name}）出图了，用了 {took:.1f} s", flush=True)
    _backend_used[index] = used_name
    return src, used_name


def _try_open(index: int, api: int, *, first_frame_timeout: float | None = None,
              budget: float | None = None):
    """按给定后端开一路预览；失败**抛 RuntimeError**，由调用方决定是否回退。

    optimize=False + 短预算（2026-10-18，用户反馈"卡顿明显"）：
    设备识别只需要"把画面抓出来让人按键"，**不需要**挑最优分辨率/帧率。
    之前用默认参数时：optimize=True 会跑模式搜索（冷缓存最坏 10~40 s），
    search_budget_s 默认 60 s —— 遇到打不开的相机会干等一分钟。两者叠加
    就是用户看到的"卡顿"。

    `first_frame_timeout` / `budget` 为 None 时用模块默认
    （`PREVIEW_FIRST_FRAME_S` / `PREVIEW_BUDGET_S`，**现值不变**）。
    """
    # ⚠️ **请求 1920x1080（兼容档）而不是 640x480**。
    #
    # 2026-10-18 实测这台 aoni：MSMF 下请求 640x480 / 1280x720 会"打开成功但
    # 一帧都不给"（10.6 s 后判死），而 1920x1080 能出帧（约 23 s；另一台约 2 s）。
    # 2026-10-24 复测（旧版按请求开流时）：两台外接相机对 1920/1280 请求都回报
    # 2560x1440。现在 CameraSource 优先只读查询硬件原生档、按硬件能力直选一次
    # 打开（查询不可用才回退这里的请求档梯度）；实际分辨率仍以 `src.info` 为准。
    return CameraSource(index=index, width=1920, height=1080, backend=api,
                        optimize=False,
                        search_budget_s=(budget if budget is not None
                                         else PREVIEW_BUDGET_S),
                        first_frame_timeout_s=(first_frame_timeout
                                               if first_frame_timeout is not None
                                               else PREVIEW_FIRST_FRAME_S))


def _open_preview_interruptible(index: int, backend: int, *, enumerated: bool = False,
                                timeout_s: float | None = None, key_poll=None,
                                skipped_out: list[int] | None = None):
    """在后台线程里开预览；主线程轮询键盘，Esc/s 立即放弃（不阻塞等待）。

    返回 `(src, 后端名)`；被跳过 / 打不开 → `(None, None)`。

    `timeout_s=None` → 用模块默认（`PREVIEW_FIRST_FRAME_S`，派生
    budget = timeout+10）。`key_poll=None` → 用 `_console_key`。

    `skipped_out`：传一个 list 进来，**用户主动跳过**的索引会写进去。
    返回值把"跳过"和"打不开"合并成 `(None, None)`（形状不变，第 21 节守着），
    所以调用方要区分两者就只能靠这个出口 —— 它决定收尾文案该不该说"打不开"。

    ## 为什么必须另起线程（P4，2026-10-31）

    `CameraSource(...)` 是**在构造函数里开相机 + 等首帧**的，整段发生在主线程、
    没有任何钩子能插进去（最多能等 `PREVIEW_FIRST_FRAME_S`=30 秒）。旧代码里
    按键循环在 `_preview_and_assign` 的**首帧之后**才跑，所以这 30 秒内按 Esc
    完全无效 —— 用户看到的就是"卡死"。这里把"开相机"搬进后台线程，
    主线程只做"轮询键盘 + 等一小步"，于是等待期也能按键放弃。

    ## 不留悬空相机（资源安全）

    若用户跳过，**后台线程可能仍在尝试打开**。一旦它最终把 `src` 开出来，
    由 worker 的 `finally` 负责 `release()`（见 `box["skipped"]` 分支），
    所以**不会留一台没人管的相机**。若线程永不返回，它只是 `daemon` 线程，
    不影响进程退出（放弃即返回，主线程不再等它）。

    ## 无控制台时退化为"不可中断"（P5）

    `key_poll` 恒返回 None（如 `_console_key` 在没有真控制台时）→ 本函数就只是
    "在后台开、主线程等它结束"，行为等价于旧的阻塞版，但**绝不崩**。
    """
    key_poll = key_poll or _console_key
    box = {"src": None, "bname": None, "done": False, "skipped": False}
    lock = threading.Lock()

    def _store_or_drop(src, bname) -> None:
        """收尾：已被跳过就**就地释放**（不留悬空相机），否则把结果交给主线程。

        为什么读 `skipped` 与写 `src` 必须在**同一把锁**里：主线程可能在 worker
        赋值的**同一瞬间**按下 Esc。旧写法（先置 `done`、再查 `skipped`）会留下
        一个窗口 —— 主线程已判定"跳过"并返回 `(None, None)`，worker 稍后才把
        相机开出来，于是**没人 release**（独立 Critic 实测到过，窗口长度 = 一次
        `key_poll()`）。现在两侧共用这一把锁：任一侧先到都能正确收尾，且
        `box["src"]` 只会被置空一次，不会重复 `release()`。
        """
        with lock:
            if box["skipped"]:
                drop, box["src"] = src, None
            else:
                box["src"], box["bname"] = src, bname
                drop = None
            box["done"] = True
        if drop is not None:
            # 同一把锁里 release 会拖住 worker；用带超时的版本（见 _release_with_timeout）。
            _release_with_timeout(drop)

    def _worker() -> None:
        src = bname = None
        try:
            src, bname = _open_preview(index, backend, enumerated=enumerated,
                                       timeout_s=timeout_s)
        except BaseException as exc:                     # noqa: BLE001
            # 后台线程里抛异常若不接住，`box["done"]` 会永远为 False、主线程
            # 空转 —— 比"打印一行"糟得多。原因照旧打出来，不静默。
            print(f"  ✘ #{index} 后台打开时异常：{type(exc).__name__}: "
                  f"{_first_line(exc)}", flush=True)
        _store_or_drop(src, bname)

    th = threading.Thread(target=_worker, daemon=True)
    th.start()

    # ⚠️ 等首帧期间必须**看得见在动**（2026-11-05 用户报 aoni 卡顿/无响应）。
    # aoni 在 MSMF 下要 ~23 秒才给第一帧，而这段时间 `_preview_and_assign` 的
    # 预览窗口还没建 —— 屏幕上什么都不变，Windows 也会把没有消息循环的进程
    # 标成"未响应"。这里先开一个自己的进度窗，把"已等几秒 / 最多几秒"画出来。
    # 没有图形环境时静默降级（纯终端照样能跑，只是没有这个窗）。
    wait_win = f"正在打开 #{index}…（Esc / s 跳过）"
    have_wait_win = False
    try:
        import cv2 as _cv2
        import numpy as _np
        _cv2.namedWindow(wait_win, _cv2.WINDOW_NORMAL)
        _cv2.resizeWindow(wait_win, 620, 190)
        have_wait_win = True
    except Exception:                                    # noqa: BLE001
        have_wait_win = False
    _wait_budget = timeout_s if timeout_s else PREVIEW_BUDGET_S
    _wait_t0 = time.perf_counter()

    def _paint_wait() -> bool:
        """画一帧进度；返回 False 表示这窗口已经不能用了（调用方据此停手）。"""
        if not have_wait_win:
            return False
        el = time.perf_counter() - _wait_t0
        canvas = _np.full((190, 620, 3), 45, _np.uint8)
        _cv2.putText(canvas, f"opening #{index} ... {el:.0f}s / max "
                             f"{_wait_budget:.0f}s",
                     (22, 78), _cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                     (80, 220, 120), 2, _cv2.LINE_AA)
        _cv2.putText(canvas, "Esc / s = skip this camera",
                     (22, 126), _cv2.FONT_HERSHEY_SIMPLEX, 0.66,
                     (200, 200, 200), 1, _cv2.LINE_AA)
        try:
            _cv2.imshow(wait_win, canvas)
            _cv2.waitKey(1)
            return True
        except _cv2.error:
            return False

    while not box["done"]:
        if not _paint_wait():
            have_wait_win = False
        k = key_poll()
        if k in (27, ord("s"), ord("S")):
            with lock:
                box["skipped"] = True
                drop, box["src"] = box["src"], None
            if drop is not None:
                try:
                    drop.release()
                except Exception:                        # noqa: BLE001
                    pass
            if skipped_out is not None and index not in skipped_out:
                skipped_out.append(index)
            print(f"  ⏭ 已跳过 #{index}（后台仍在尝试打开；一旦打开会自动释放）",
                  flush=True)
            if have_wait_win:
                try:
                    import cv2 as _cv2
                    _cv2.destroyWindow(wait_win)
                except Exception:                        # noqa: BLE001
                    pass
            return None, None
        th.join(timeout=0.05)
    if have_wait_win:
        try:
            import cv2 as _cv2
            _cv2.destroyWindow(wait_win)
        except Exception:                                # noqa: BLE001
            pass
    return box["src"], box["bname"]


# 预览里"等第一帧"的上限（秒）。**慢相机实测要 ~24 秒**才给第一帧
#（aoni #0 + MSMF）；3 秒会把它误判成"一帧都拿不到"，于是它在界面上彻底消失。
# 预览窗口的**显示宽度**（超过就等比降采样）。识别只需看清是哪台，
# 而 1920x1080 每帧约 6 MB，直接 imshow 在核显上会明显掉帧。
PREVIEW_DISPLAY_W = 960
# 预览只节流"给人看"那条路：相机 read 每帧都跑（掉帧警告口径不变），
# 但 resize + putText + imshow + waitKey 限到 ~30 Hz，避免高帧率相机把
# 认相机的过程拖成一团卡顿。
PREVIEW_EVERY_S = 1.0 / 30.0

PREVIEW_FIRST_FRAME_S = 30.0

# 单台预览的**总**预算：要能容纳上面那次首帧等待 + 一次分辨率降级。
PREVIEW_BUDGET_S = 40.0

# 等相机出图时，每隔几秒说一句"还在等"。
#
# 为什么是 5 秒：用户点完「换相机…」之后，如果 3 分钟里**一个字都没有**，
# 他只能判断成"卡死"并去关窗口 —— 而这 3 分钟其实一直在正常等待
#（每台最多 `PREVIEW_FIRST_FRAME_S` 秒，慢相机实测 ~24 秒/台）。
# 5 秒一行既够密（看得出程序还活着），又不会把屏幕刷满。
_WAIT_TICK_S = 5.0


class _WaitTicker:
    """阻塞等待期间定时打印"已等 X 秒"的守护线程。

    ## 为什么要另起一条线程说话

    `CameraSource(...)` 是**在构造函数里开相机**的：从构造到返回，主线程完全
    被占住，没有任何回调/钩子能插进去（2026-10-29 查过 `sphere_tracker/sources.py`
    —— 它只有 `_log()` 打自己的日志，而"等第一帧"那个循环里**一句话都不打**）。
    用户等 24 秒看不到输出，就认为程序死了。

    所以这里只做一件事：**读时钟、打印**。它不碰 `CameraSource`、不碰 cv2、
    不改任何状态，因此和正在开相机的那条线程**没有共享状态**，不需要锁。
    `daemon=True` 保证用户 Ctrl+C 时它不会拖住进程。

    为什么不用 `\\r` 原地覆盖：`CameraSource` 自己也会往 stdout 打日志
    （`试 MSMF @ 1920x1080…`、`✔ … 打开成功`），两股输出抢同一行会糊成一片。
    """

    def __init__(self, index: int, backend_name: str,
                 tick_s: float = _WAIT_TICK_S,
                 budget_s: float = PREVIEW_BUDGET_S) -> None:
        self._index, self._backend = index, backend_name
        self._tick_s, self._budget_s = tick_s, budget_s
        self._t0 = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        while not self._stop.wait(self._tick_s):
            el = time.perf_counter() - self._t0
            print(f"    … 还在等 #{self._index}（{self._backend}）出第一帧："
                  f"已等 {el:.0f} 秒（整台上限 {self._budget_s:.0f} 秒）"
                  f"（慢相机实测 ~24 秒才有画面，别关窗口）", flush=True)


def _stdin_interactive() -> bool:
    """stdin 能不能真读一行（GUI 起的子进程是 ``DEVNULL``，``input()`` 立刻 EOF）。

    2026-11-07 修「点换相机，预览窗口打开又马上自己关了」时加：OpenCV 窗口
    万一没建起来，老代码会退到 ``input()``；从 GUI 启动的那个进程 stdin 是
    ``DEVNULL``，``input()`` 抛 ``EOFError`` → 被当成"用户按了 q" → 整个
    identify 退出 → ``finally`` 销毁窗口 → 用户看到的就是"一闪就没了"，
    而任务日志末尾还写着"已写入配置"，像成功了。
    """
    try:
        return bool(sys.stdin and sys.stdin.isatty())
    except (AttributeError, ValueError, OSError):
        return False


def _console_keys_available() -> bool:
    """当前进程能否读控制台按键（Windows msvcrt）。无控制台 → False。

    ## 为什么必须**兜底成不可用**（P5）

    GUI 用 `tasks.start([...cameras.py...])` 起的是**子进程**，它的 stdin
    不一定是真控制台（可能被重定向 / 根本没有）。此时 `msvcrt.kbhit()` 会抛
    （`OSError` / `ValueError`）或恒假。**这条判据只用于决定是否提示"可按 Esc"**，
    绝不能因为读不到键盘而崩掉整个 identify。

    所以整体 try/except `(ImportError, OSError, ValueError)` → False，**绝不抛**。
    """
    try:
        import msvcrt
        msvcrt.kbhit()          # 真探一次：有控制台才会正常返回 bool
        return True
    except (ImportError, OSError, ValueError):
        return False


def _console_key() -> int | None:
    """非阻塞读一个按键（返回码位；无键 / 不可用 → None）。**绝不抛**。

    `msvcrt.getwch()` 返回 str（普通键是单个字符，特殊键是 `'\\x00'` / `'\\xe0'`
    前缀 + 一个字节），统一用 `ord(ch)` 取码位。扩展键原样返回其前缀码位即可，
    调用方只关心 Esc(27) / s / S —— 不需要为特殊键做特殊解析。
    """
    try:
        import msvcrt
        if not msvcrt.kbhit():
            return None
        ch = msvcrt.getwch()
        return ord(ch) if ch else None
    except (ImportError, OSError, ValueError):
        return None


def _preview_label(index: int, entry: cr.DeviceEntry) -> str:
    """预览窗口上的标签。**必须写明"推测"** —— 这不是事实，是我们猜的。

    ## 为什么必须标"推测"（2026-10-18，用户第二次纠正）

    用户问："你的相机管理的视频画面的内容是不是根本不是通过相机的名字来设置的?
    为什么我的命名为 right 的相机却在画面上是 left?"

    **他说得对，而且这条比上一轮更根本。**

    `cv2.VideoCapture(N, backend)` **只能按编号打开** —— 名字根本不参与。
    窗口上那行 `#N <名字>` 是"编号 N 对应设备列表里第 N 台"这个**假设**的产物。

    我的证据缺口在这里：

    | 我验证过的 | 结论 |
    | --- | --- |
    | aoni vs Integrated（MSMF `#2` 黑 = PnP `#2` 内置） | 成立 |
    | **两台一模一样的 aoni 谁在 `#0`、谁在 `#1`** | **从未验证** |

    拿"`#2` 是内置"外推到"整个顺序都对"，是**用一条弱证据支撑了一个强结论**。
    两台 aoni 同 VID/PID、同分辨率、同画面特征 —— **在软件层面不可区分**，
    所以这个顺序**原理上无法由 OpenCV 证明**。

    于是：这条标签**永远只能是推测**。把推测写成事实，用户就会按错的标签绑定角色
    （他说"命名为 right 的相机在画面上是 left"就是这么来的）。

    正确做法：**标签照实说它是推测**，绑定走 `cameras.py pin <role> name:"<完整名字>"`
    —— 那条路径按**用户赋予的名字**解析到身份，**完全不开相机、也不碰编号**。
    """
    return f"#{index}  推测:{entry.name or '(无名字)'}  端口 {entry.port or '-'}"


def _release_with_timeout(src, timeout_s: float = 3.0) -> None:
    """释放相机，但**最多等 timeout_s 秒**；超时就留给后台线程慢慢收尾。

    为什么不能直接 `src.release()`（2026-11-05）：MSMF 后端下某些相机
    （实测这台 aoni）释放要**几十秒**，而它是"认完一台、开下一台"的同步
    路径上的一环 —— 卡在这里，用户按完 `r` 之后整个识别会话就不动了，
    看起来就是"按下 r 就卡死"。

    超时后仍让它跑完（daemon 线程），**不留悬挂句柄**：只是不再等它。
    正常情况下（release < 3s）行为与原来完全一致。
    """
    box = {"done": False}

    def _do() -> None:
        try:
            src.release()
        except Exception:                                # noqa: BLE001
            pass
        finally:
            box["done"] = True

    th = threading.Thread(target=_do, daemon=True)
    th.start()
    th.join(timeout=timeout_s)
    if not box["done"]:
        print(f"  ⚠ 相机释放超过 {timeout_s:.0f} 秒还没完成（后端在等驱动）——"
              f"不等它了，继续下一台；它在后台自己收尾", flush=True)


def _preview_and_assign(index: int, entry: cr.DeviceEntry, status: str = "",
                        *, backend: int, first_frame_timeout: float | None = None,
                        key_poll=None,
                        failed_out: list[int] | None = None,
                        no_gui_out: list[int] | None = None) -> str | None:
    """开一台相机显示实时画面，返回用户按下的角色（None=跳过，''=退出）。

    `failed_out`：传一个 list 进来，**"这个后端打不开这台"**的索引会写进去。
    它把"**用户主动跳过**（Esc/s）"与"**后端开不出来**"分开 —— 两者都返回
    `None`，但收尾时说的是两件事：主动跳过不该被报成"没能打开、去换个后端试试"。
    （独立 Critic 指出的误导：用户按 Esc 跳过 #2 后，收尾却提示去 `probe` 查后端。）

    ⚠️ `_open_preview` **必须**返回 `(src, 后端名)` 两元组 —— 两个分支形状一致。
    这里崩过一次（2026-10-15）：早退分支写成 `return None`，解包时抛
    `TypeError: cannot unpack non-iterable NoneType object`，整个 identify 崩掉。
    判据放在 `tests/selftest_camera_registry.py` 第 14 节（**穷举返回路径**验形状）。

    ⚠️ `backend` 是**整个 identify 会话共用的**，不允许按索引换（见 `_open_preview`
    里的长注释与那张实测表）。`keyword-only` 是为了让每个调用点都必须显式交代它。
    """
    label = _preview_label(index, entry)
    skipped: list[int] = []
    try:
        # `enumerated` 决定失败文案：编号在 PnP 清单里 = "在线却开不出图"，
        # 不在清单里 = "枚举不到这个编号"。没有名字的一律按"没枚举到"算
        # （`cmd_identify` 对查不到的索引塞的是一个空白 DeviceEntry）。
        src, backend_used = _open_preview_interruptible(
            index, backend, enumerated=bool(entry.name),
            timeout_s=first_frame_timeout, key_poll=key_poll,
            skipped_out=skipped)
    except RuntimeError as exc:
        print(f"  #{index} 打不开：{_first_line(exc)}")
        if failed_out is not None and index not in failed_out:
            failed_out.append(index)
        return None
    if src is None:
        # 这个后端出不了图 -> 跳过这台（**不崩、也不换后端**）。
        # ⚠️ 只有**不是**用户主动跳过时才算"打不开"：两者返回值都是 `None`，
        # 靠 `skipped` 区分（`_open_preview_interruptible` 的 `skipped_out`）。
        if not skipped and failed_out is not None and index not in failed_out:
            failed_out.append(index)
        return None
    _backend_used[index] = backend_used

    win = "相机识别（l=左 r=右 n=无关 m=主 s=跳过 q=退出 / f 全屏）"
    wins = WindowManager()
    # 这窗口画着大字提示与状态，**不主动改尺寸**（靠内容决定大小最稳）
    wins.keep_size(win)
    gui_ok = True
    try:
        import cv2
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        # 从 GUI 起的子进程不会自动获得前台焦点：OpenCV 窗口常常被主窗口压住，
        # 用户只看到"点了一下什么都没有"。置顶 + 挪到屏幕左上，让它一定看得见。
        try:
            cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
            cv2.moveWindow(win, 80, 60)
        except cv2.error:
            pass
    except Exception:                                    # noqa: BLE001
        gui_ok = False

    try:
        if gui_ok:
            print(f"  正在显示 #{index}：{label}")
            if status:
                print(f"  当前状态：{status}（改选会覆盖它）")
            print(f"  {_KEY_HINT}")
            # ⚠️ **相机掉线必须能自己退出来**（2026-10-14 修）。
            # 原来这里 `while True` 里对 `read()` 失败**不做任何处理** ——
            # 相机被别的程序抢走、或者 USB 掉线之后，循环照转，
            # 画面冻在最后一帧、按键也没有反馈，用户看到的就是"卡死了"，
            # 只能去关整个窗口。**这正是"启动器卡死"报告的一个来源。**
            miss = 0
            # 卡顿要能**被说清楚**（2026-11-05 用户报 aoni 打开后卡/无响应）：
            # 单次读帧耗时和实际 fps 是两个不同的证据 —— 前者说明"某次卡住了"
            # （MSMF 下某些相机常见），后者说明"一直慢"。只报一个都会误导。
            _read_t0 = time.perf_counter()
            _fps_n = 0
            _slow_warned = False
            _fps_warned = False
            last_show = 0.0
            disp = None                 # 最近一次预览图：读不到帧时也要能按键退出
            while True:
                _t_read = time.perf_counter()
                ok, frame, _t = src.read()
                _dt_read = time.perf_counter() - _t_read
                if _dt_read > 3.0 and not _slow_warned:
                    _slow_warned = True
                    print(f"  ⚠ #{index} 这次读帧用了 {_dt_read:.1f} 秒 —— 相机出帧在卡。"
                          f"先看是不是被别的程序（QQ/会议/浏览器）占着；"
                          f"若要录制请换后端试（dshow 索引顺序与系统不一致，识别会错位）",
                          flush=True)
                poll_key = False
                if ok and frame is not None:
                    miss = 0
                    _fps_n += 1
                    if _fps_n == 60 and not _fps_warned:
                        _el = time.perf_counter() - _read_t0
                        _fps = _fps_n / _el if _el > 0 else 0.0
                        if _fps < 8.0:
                            _fps_warned = True
                            print(f"  ⚠ #{index} 实际只有 {_fps:.1f} fps（这台出帧慢）。"
                                  f"认它是哪台不受影响，但**别拿这台做录制**",
                                  flush=True)
                    now = time.perf_counter()
                    if now - last_show >= PREVIEW_EVERY_S:
                        last_show = now
                        poll_key = True
                        import cv2
                        # ⚠️ **显示前先降采样**（2026-10-18，用户反馈"画面依然很卡顿"）。
                        #
                        # 外接相机旧版请求被无视时实际给 2560x1440（现在优先按
                        # 硬件能力直选档位，实际分辨率仍可能高于显示宽度）；而识别
                        # 只需要"能看出这是哪台"。每帧直接 imshow 高分辨率帧在
                        # 中低端核显上会明显掉帧，加上 putText 也在全尺寸上做更慢。
                        # 降到 960 宽后，imshow 的拷贝量降到 1/4。
                        disp = frame
                        if frame.shape[1] > PREVIEW_DISPLAY_W:
                            ratio = PREVIEW_DISPLAY_W / float(frame.shape[1])
                            disp = cv2.resize(
                                frame,
                                (PREVIEW_DISPLAY_W, max(1, int(frame.shape[0] * ratio))),
                                interpolation=cv2.INTER_AREA)
                        cv2.putText(disp, label, (8, 26), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.7, (0, 255, 255), 2, cv2.LINE_AA)
                        if status:
                            cv2.putText(disp, f"now: {status}", (8, 54),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                                        cv2.LINE_AA)
                        try:
                            wins.show(win, disp)
                        except cv2.error:
                            gui_ok = False
                            break
                else:
                    miss += 1
                    poll_key = True          # 读不到帧时也要能按 q 退出
                    if miss == 30:                    # 约 1 秒
                        print(f"  ⚠ #{index} 读不到画面了…（镜头被挡 / 被别的程序抢走 / "
                              f"USB 掉线？）再等 1 秒，还不行就跳过这台")
                    if miss >= 60:                    # 约 2 秒
                        print(f"  ✘ #{index} 连续 2 秒读不到画面，跳过这台相机。")
                        # ⚠️ 排查顺序**先问"这台是哪台"**（2026-10-15 加，坑 37）：
                        # 本机的**笔记本内置相机被用户有意遮住**，它必然读不到画面 ——
                        # 那是**预期行为**。原来的提示只写"是不是别的程序占着"，
                        # 会把内置相机这种正常情况也引向"去查占用/拔插"。
                        print(f"     排查（按顺序）：① 这台是不是**笔记本内置相机**"
                              f"（名字含 `Integrated`）？内置相机可能被遮住/关闭，"
                              f"读不到画面属正常 → 按 `n` 标「无关」即可；")
                        print(f"     ② 若是外接那台：镜头是否被挡/盖 → 别的程序"
                              f"（QQ/会议/浏览器）是否占着 → 拔插 USB。")
                        return None
                if poll_key and disp is not None:
                    key = cv2.waitKey(1) & 0xFF
                    if wins.handle_key(win, key, disp):
                        continue
                    if key == ord("q") or key == 27:
                        return ""
                    if key in _ASSIGN_KEYS:
                        return _ASSIGN_KEYS[key]
        if not gui_ok:
            # 没有图形界面**而且没有控制台**时，绝不能退到 input()：
            # DEVNULL 会立刻 EOF，老代码把 EOF 当成"用户按了 q"，整个 identify
            # 当场退出、窗口被 finally 销毁（2026-11-07 用户报"一闪就关"）。
            # 现在如实报错、记下来，让 cmd_identify 用非 0 退出码结束。
            if not _stdin_interactive():
                print(f"  [错误] #{index} 没能显示预览窗口，而本进程没有控制台可按键"
                      "（从 GUI 启动时就是这样）。这一台跳过，角色没改；"
                      "要绑左右请用 pin（按名字，不开相机）", flush=True)
                if no_gui_out is not None and index not in no_gui_out:
                    no_gui_out.append(index)
                return None
            # 没有图形界面：打印设备信息，用命令行输入角色名
            print(f"  #{index}：{label}")
            if status:
                print(f"    当前状态：{status}")
            try:
                ans = input(f"  记为哪个？[left/right/main/none(无关)，回车=跳过，q=退出] "
                            ).strip().lower()
            except (EOFError, KeyboardInterrupt):
                return ""
            if ans in ("q", "quit", "exit"):
                return ""
            if ans in ("n", "no", "none", "ignore", "无关", "无"):
                return IGNORE_TOKEN
            return ans or None
        return None
    finally:
        # ⚠️ **先销毁窗口，再 release 相机**（2026-11-05 用户报"按下 r 后窗口变白、
        # 未响应"）。原来是反的：`src.release()` 在 MSMF 后端下会阻塞（这台 aoni
        # 实测几秒到几十秒都出现过），而这段时间窗口还活着、却没人调 `waitKey`
        # 泵消息 —— 表现就是**窗口变白 + Windows 标"未响应"**，用户只能以为程序死了。
        # 先 destroyWindow + 一次 waitKey，窗口立刻消失；释放相机另走
        # `_release_with_timeout`（最多等 3 秒，超时转后台），所以"按完 r
        # 之后要等相机慢慢关"这件事不会再卡住认下一台。
        try:
            import cv2
            cv2.destroyWindow(win)
            cv2.waitKey(1)      # 让销毁真正生效（不 pump 一次，窗口会僵在白屏）
        except Exception:                                # noqa: BLE001
            pass
        _release_with_timeout(src)


def _describe_status(reg: cr.Registry, index: int,
                     entry: cr.DeviceEntry) -> str:
    """这台设备当前是什么状态（left / right / main / 无关 / 未设置）。"""
    device = entry if entry.identity or entry.port or entry.name \
        else cr.DeviceEntry(order=index)
    role = cr.role_of_device(reg, device)
    if role:
        return role
    if cr.is_device_ignored(device, reg):
        return "无关"
    return ""



def cmd_bench(args) -> int:
    """逐台**单独**开、计时。回答"某台慢，是它自己慢，还是被前一台拖累"。

    为什么不能拿 identify 的耗时当答案（2026-11-05 用户问"为什么 left 秒开、
    right 要等很久甚至打不开"）：identify 是**连着**开的，第 2 台的耗时会混进
    "前一台还没释放干净"——而 MSMF 的 `release()` 慢是已知的（这台 aoni 能拖
    几十秒）。逐台单独开、每次都等 release 走完，量出来的才是这台**自己**的成本。

    两个结论怎么用：
      · 单独开也慢  → 相机/端口/驱动的问题（换口、换线、查是不是这台的固件）
      · 单独开很快  → 是被"上一台没释放"拖的（那就该在采集流程里等释放）
    """
    from sphere_tracker.sources import backend_name

    backend = {
        "msmf": __import__("cv2").CAP_MSMF,
        "dshow": __import__("cv2").CAP_DSHOW,
    }[args.backend]

    devices = cr.list_devices()
    if not devices:
        print("枚举不到任何相机设备。")
        return 1
    want = (parse_indices(args.indices, devices, args.max_index)
            if args.indices else [d.order for d in devices])

    print("=" * 70)
    print("逐台单独打开计时（每次等 release 走完，再开下一台）")
    print("=" * 70)
    print(f"后端：{backend_name(backend)}   次数：{args.repeat}   "
          f"单次上限：{args.timeout:.0f}s")
    print()

    rows: list[tuple[str, float | None, str]] = []
    for idx in want:
        entry = next((d for d in devices if d.order == idx),
                     cr.DeviceEntry(order=idx))
        label = f"#{idx} {entry.name or '(无名)'}"
        print(f"{label}（端口 {entry.port or '-'}）")
        times: list[float] = []
        fail = ""
        for i in range(args.repeat):
            t0 = time.perf_counter()
            try:
                src, _bn = _open_preview(idx, backend,
                                         enumerated=bool(entry.name),
                                         timeout_s=args.timeout)
            except RuntimeError as exc:
                fail = _first_line(exc)
                print(f"   第{i + 1}次：✘ {fail}")
                break
            dt = time.perf_counter() - t0
            if src is None:
                fail = "打不开（等不到首帧）"
                print(f"   第{i + 1}次：✘ {fail}（{dt:.1f}s）")
                break
            times.append(dt)
            print(f"   第{i + 1}次：{dt:.1f}s")
            _release_with_timeout(src)
        med = sorted(times)[len(times) // 2] if times else None
        rows.append((label, med, fail))
        print()

    print("=" * 70)
    print("小结（中位耗时）")
    slow_any = False
    for label, med, fail in rows:
        if med is None:
            print(f"  {label:30s} ✘ {fail or '失败'}")
            slow_any = True
            continue
        tag = ""
        if med > args.slow:
            tag = f"   ⚠ 超过 {args.slow:.0f}s，这台明显慢"
            slow_any = True
        print(f"  {label:30s} {med:5.1f}s{tag}")
    print()
    if slow_any:
        print("有相机单独打开就很慢 → 不是「被上一台拖累」。按这个顺序查：")
        print("  ① 把慢的那台换到另一侧的 USB 口（优先主板后置 USB 3.0 口，")
        print("     别插前面板/扩展坞/Hub）")
        print("  ② 退出可能占用摄像头的程序（QQ / 微信 / 会议 / 浏览器）")
        print("  ③ 换一根线（劣质线在 2560x1440 下会握手失败或极慢）")
        print("  ④ 只插慢的那一台，别的都拔掉，再跑一次本命令对比")
    else:
        print("每台单独开都不慢 → 慢的是「连着开」这件事本身（上一台没释放干净），")
        print("  那属于采集流程的释放时序问题，不是相机的问题。")
    return 0 if not slow_any else 3


def cmd_probe(args) -> int:
    """回答一个**不需要知道"哪台是哪台"**的问题：**现在有几台相机真的能出图？**

    ## 为什么必须有这个命令（2026-10-18 用户的真实困惑）

    用户反馈：「刷新设备列表和检查映射不能保证有用」+「aoni 摄像头又是只能检测到一个」。

    前半句是**对的**，因为那两个功能都**只读配置/枚举，根本不打开相机**：

    | 入口 | 实际做了什么 | 能不能回答"相机活着吗" |
    | ---- | ------------ | ----------------------- |
    | 刷新设备列表 | list_devices()（读注册表/PnP） | ❌ 只能列出**存在**的设备 |
    | 检查相机映射 | cameras.py check（比对配置 vs 枚举） | ❌ 只看配置有没有漂移 |

    而后半句的机制是本机 **MSMF 间歇性变慢/打不开**（实测 MSMF #0 一次要 20 s 以上，
    另一次直接超时），于是"单个后端试着开"的界面就只剩一台。

    ## 这个命令的口径（**只说它敢保证的事**）

    对**每个后端**、每个编号，真的开一次、读几帧，报「有图 / 纯黑 / 打不开 / 读不到帧」。
    于是"两台 aoni 是不是都活着"有了确定答案。

    ⚠️ **它不能用来绑角色**：两个后端的编号**不是同一台设备**
    （实测 DSHOW #1 = 笔记本内置、#2 才是外接）。本命令只回答"有几台能出图"，
    绑角色请用 pin <role> name:"<完整名字>" —— 那条路不开相机、不碰编号。
    """
    from sphere_tracker.sources import backend_name

    import cv2

    devices = cr.list_devices()
    names = {d.order: d.name for d in devices}
    max_index = args.max_index
    which = args.backends
    backends = []
    if which in ("both", "msmf"):
        backends.append(cv2.CAP_MSMF)
    if which in ("both", "dshow"):
        backends.append(cv2.CAP_DSHOW)

    print("=" * 68)
    print("相机能不能出图（真的开一次，逐后端 × 逐编号）")
    print("=" * 68)
    if devices:
        print(f"系统里存在 {len(devices)} 台：")
        for d in devices:
            print(f"    #{d.order}  {d.name or '(无名字)'}")
    else:
        print("（枚举不到设备 —— 只能按编号盲探）")
    print()
    print("⚠️ **不同后端的编号不是同一台设备**，所以下面只回答"
          "「这个后端下这个编号能不能出图」，")
    print("   **不能**用来决定哪台是 left / 哪台是 right（绑角色请用 pin name:）。")
    print()

    # "能打开"不等于"有可用画面"：**每帧几乎恒定的纯色**（std 很小）说明镜头被挡/
    # 被遮住/没曝光。本机那台内置相机就是被有意遮住的 —— 若把它算进"能出图"，
    # 用户会得到"两台都在"的错误结论，而这正是他这次困惑的来源之一。
    DARK_STD = 5.0

    counts: dict[str, int] = {}
    working: dict[str, set[int]] = {}          # 每个后端下"真正出图"的编号
    for api in backends:
        nm = backend_name(api)
        ok_n = 0
        dark_n = 0
        working[nm] = set()
        cells = []
        for idx in range(max_index + 1):
            r = cr.probe_index(idx, width=640, height=480, fps=30.0, backend=api)
            if r.ok and r.std >= DARK_STD:
                ok_n += 1
                working[nm].add(idx)
                cells.append(f"#{idx} ✅ 有图 {r.width}x{r.height} std{r.std:.0f}")
            elif r.ok:
                dark_n += 1
                cells.append(f"#{idx} ⚠ 近乎纯黑（std{r.std:.1f}，std<{DARK_STD:.0f}）"
                             f" —— 可能是镜头被挡/被遮住")
            else:
                first = (r.error or "").splitlines()[0][:26]
                cells.append(f"#{idx} ✘ {first}")
        counts[nm] = ok_n
        print(f"  {nm:5} **真正出图 {ok_n} 台**" +
              (f"（另有 {dark_n} 台能打开但画面近乎纯黑）" if dark_n else ""))
        for c in cells:
            print(f"        {c}")
        print()

    best = max(counts.values()) if counts else 0
    print("-" * 68)
    print(f"结论：**最多 {best} 台**能真正出图"
          f"（{'、'.join(f'{k} {v} 台' for k, v in counts.items())}）。")
    if best >= 2:
        print("  → 有一个后端能同时开出两台，可用来做双目。"
              "标定时请**显式指定**该后端（--backend dshow|msmf）。")
    elif len(working) >= 2 and sum(len(v) for v in working.values()) >= 2 \
            and not (set.intersection(*working.values()) if working else set()):
        # 每个后端各只有一台、且**编号互不相同** —— 本机实测就是这种状态
        print("  → ⚠️ **两台各自只在不同的后端下工作，没有任何后端能同时开出两台。**")
        for nm, idxs in working.items():
            print(f"        {nm}：编号 {sorted(idxs)} 能出图")
        print("     这不是识别逻辑的问题，是**后端/驱动层面的状态**。"
              "双目要求同一个后端同时开两路，所以现在**标定跑不起来**。")
        print("     按顺序试：① 两台都拔掉、等 5 秒、插回（重置驱动状态）；"
              "② 换到机身不同的 USB 口；")
        print("     ③ 关掉可能占用相机的程序；④ 再跑一次本命令，"
              "看是否变成「两台都在同一个后端」。")
    else:
        print("  → 只有一台能出图。按顺序查：① 是否有一台**镜头被挡/被遮住**"
              "（近乎纯黑就是它）；")
        print("     ② 拔插换 USB 口；③ 是否被别的程序（会议/浏览器）占着。")
    return 0 if best >= 1 else 1


def _parse_mode_list(text: str | None) -> list[tuple[int, int]] | None:
    """`"2560x1440,1920x1080"` -> 档位列表；空 -> None（用默认梯子）。"""
    if not text:
        return None
    out: list[tuple[int, int]] = []
    for piece in text.split(","):
        raw = piece.strip()
        if not raw:
            continue
        norm = raw.lower().replace("×", "x").replace(" ", "")
        prof = video_profiles.parse(raw, default=None)  # type: ignore[arg-type]
        if prof is None or prof.label != norm:
            raise ValueError(f"分辨率档看不懂：{raw!r}（要 WxH，如 1920x1080）")
        out.append((prof.width, prof.height))
    if not out:
        raise ValueError("--modes 给了但没有任何有效档")
    return out


def _parse_fps_list(text: str | None) -> tuple[float, ...]:
    """`"24,30"` -> (24.0, 30.0)；空 -> (0.0,)（请求 30、报实测）。"""
    if not text:
        return (0.0,)
    out: list[float] = []
    for piece in text.split(","):
        v = video_profiles.parse_fps(piece)
        if v is None:
            raise ValueError(f"帧率看不懂：{piece!r}（要 0<fps<=1000，可带小数）")
        out.append(v)
    return tuple(out)


def _cmd_modes_capabilities(args, targets: list[dict], reg, errors: list[str],
                            notes: list[str]) -> int:
    """默认快速模式：只读硬件能力，秒级列出原生档与推荐档，**不开流**。

    与 `--probe` 的分工：这里回答"硬件声称支持什么"（MF `GetNativeMediaType`
    / GenTL `NodeMap`，毫秒级）；`--probe` 回答"逐档真开实测给什么"
    （旧行为，慢相机每档 6–24 s）。不写配置、不写缓存，JSON 仍是一行。
    """
    from sphere_tracker import camera_capabilities as cc

    dual_usb = len(targets) > 1
    if not args.json:
        print("=" * 72)
        print("相机原生能力（只读查询，不开流、不等首帧；秒级）")
        print("=" * 72)
        print("要逐档真开测实际帧率，请显式加 --probe（旧行为，较慢）。")
        print()

    roles_payload: list[dict] = []
    for target in targets:
        idx = target["capture_index"]
        caps = cc.query_usb_capabilities(index=idx)
        rec = (cc.choose_best_mode(caps.modes, 0, 0, target_fps=30.0,
                                   dual_usb=dual_usb)
               if caps is not None else None)
        if not args.json:
            print(f"[{target['role']}] 采集 #{idx}  {target['name'] or '(无名字)'}")
            if caps is None:
                print("    （硬件能力查询不可用：非 Windows / 无设备 / 查询失败；"
                      "加 --probe 逐档真开实测）")
            else:
                for mode in caps.modes:
                    print(f"    {mode.label()}"
                          + ("   ← 推荐" if rec is not None and mode == rec else ""))
                if rec is None:
                    print("    （没有可用档）")
            print()
        roles_payload.append({
            **target,
            "source": caps.source if caps is not None else None,
            "device_id": caps.device_id if caps is not None else "",
            "modes": [asdict(m) for m in caps.modes] if caps is not None else [],
            "recommended": asdict(rec) if rec is not None else None,
        })

    # GenTL 角色不在 OpenCV targets 里（它们不接受分辨率档），但能力查询
    # 对它们同样有意义：按 serial 只读 NodeMap，不调用 start() 取流。
    for role_name, spec in sorted(reg.roles.items()):
        if getattr(spec, "backend", "opencv") != "gentl":
            continue
        serial = str(getattr(spec, "serial", "") or "")
        if not serial:
            continue
        caps = cc.query_gentl_capabilities(serial)
        rec = (cc.choose_best_mode(caps.modes, 0, 0, target_fps=30.0)
               if caps is not None else None)
        if not args.json:
            print(f"[{role_name}] GenTL  {serial}")
            if caps is None:
                print("    （GenTL 能力查询不可用：缺 Harvesters/MVS 或相机未连；"
                      "接上相机后重试）")
            else:
                for mode in caps.modes:
                    print(f"    {mode.label()}"
                          + ("   ← 推荐" if rec is not None and mode == rec else ""))
                if caps.exposure_range:
                    print(f"    曝光范围：{caps.exposure_range}")
                if caps.gain_range:
                    print(f"    增益范围：{caps.gain_range}")
            print()
        roles_payload.append({
            "role": role_name, "capture_index": None, "name": serial,
            "location": getattr(spec, "location", ""), "pnp_index": None,
            "source": caps.source if caps is not None else None,
            "device_id": caps.device_id if caps is not None else f"gentl:{serial}",
            "modes": [asdict(m) for m in caps.modes] if caps is not None else [],
            "recommended": asdict(rec) if rec is not None else None,
        })

    payload = {"backend": args.backend, "mode": "capabilities",
               "roles": roles_payload, "errors": errors, "notes": notes}
    if args.json:
        # 必须是最后一行：TaskRunner 只保留 tail，界面按最后一行 JSON 解析。
        print(json.dumps(payload, ensure_ascii=False))
    else:
        for note in notes:
            print(f"[不适用] {note}")
        for err in errors:
            print(f"[错误] {err}")
        print("完成。本命令只读硬件能力，不改配置、不写 camera_modes.json；"
              "要逐档真开实测请加 --probe。")
    return 0


def cmd_modes(args) -> int:
    """`modes` 子命令入口：默认能力直读（快），显式 `--probe` 逐档真开（慢）。

    与 `probe` 的分工：`probe` 回答"这个编号能不能出图"；本命令回答
    "这个编号支持/实际给哪些档"。默认走 `camera_capabilities` 只读查询；
    `--probe`（或显式 `--modes`）保留旧行为：逐档真开、报实际尺寸/实测帧率，
    供界面「使用相机实际模式」。整场只用一个后端（默认 MSMF），不按索引换后端，
    也不自动按名字找回。只报告，不写配置与缓存。
    """
    import cv2

    devices = cr.list_devices()
    names = {d.order: d.name for d in devices}
    reg = cr.load_registry()
    errors: list[str] = []
    # 「不适用」与「错误」是两件事，必须分两个列表（以前都塞进 errors，
    # 于是 gentl 角色既打印 `[错误] …` 又 `return 0` —— 自相矛盾）。
    notes: list[str] = []
    targets: list[dict] = []
    seen: set[int] = set()

    def _add_target(role: str, index: int, name: str, location: str = "",
                    pnp_index: int | None = None) -> None:
        if index in seen:
            errors.append(f"{role}：采集 #{index} 与前面重复，跳过第二次")
            return
        seen.add(index)
        targets.append({"role": role, "capture_index": int(index),
                        "name": name, "location": location,
                        "pnp_index": pnp_index})

    if args.indices:
        for idx in parse_indices(args.indices, devices, args.max_index):
            nm = names.get(idx, "")
            if not nm:
                errors.append(f"#{idx}：不在 PnP 枚举里（phantom/虚拟设备），仍会试开但请勿据此设角色")
            _add_target(f"#{idx}", idx, nm)
    else:
        for role in (args.left, args.right):
            role = (role or "").strip()
            if not role:
                continue
            spec = reg.roles.get(role)
            if spec is None:
                errors.append(f"角色 {role} 不在 config/cameras.json 里")
                continue
            if spec.backend == "gentl":
                # **不适用 ≠ 错误**：GenTL 相机不接受 OpenCV 的分辨率/帧率档，
                # 它读自身的 *Max 自由跑。放进 errors 再 return 0 就是自相矛盾
                # （说错了却报成功）；放进 errors 也进 --json 会被界面当真错误处理。
                notes.append(
                    f"{role}：GenTL 相机自动使用自身最高分辨率/帧率"
                    "（不需要 --indices/modes 逐档探测）")
                continue
            try:
                got = cr.resolve_role(role, reg=reg, devices=devices, interactive=False)
            except cr.CaptureIndexNotVerified as exc:
                errors.append(f"{role}：{_first_line(exc)}")
                continue
            except RuntimeError as exc:
                errors.append(f"{role}：{_first_line(exc)}")
                continue
            _add_target(role, got.index, spec.name,
                        location=spec.location, pnp_index=spec.index)

    if not targets:
        for e in errors:
            print(f"[错误] {e}")
        for note in notes:
            print(f"[不适用] {note}")
        payload = {"backend": args.backend, "roles": [], "errors": errors,
                   "notes": notes}
        if args.json:
            print(json.dumps(payload, ensure_ascii=False))
        # 退出码 0：gentl 的「不适用」不是错误（其余 errors 的退出码本次不动，
        # 保持既有行为 —— 见交接说明，免得改变 GUI 任务的成功/失败判定）。
        return 0

    # 默认：能力直读快速模式。只有显式 --probe 或显式 --modes 才逐档真开。
    if not getattr(args, "probe", False) and not args.modes:
        return _cmd_modes_capabilities(args, targets, reg, errors, notes)

    try:
        modes = _parse_mode_list(args.modes)
        fps_list = _parse_fps_list(args.fps)
    except ValueError as exc:
        print(f"[错误] {exc}")
        payload = {"backend": args.backend, "roles": [], "errors": [str(exc)]}
        if args.json:
            print(json.dumps(payload, ensure_ascii=False))
        return 0

    api = cv2.CAP_MSMF if args.backend == "msmf" else cv2.CAP_DSHOW
    backend_label = "MSMF" if args.backend == "msmf" else "DSHOW"

    if not args.json:
        print("=" * 72)
        print(f"相机能力实测（{backend_label}；只报告，不写 config/ 与 camera_modes.json）")
        print("=" * 72)
        print("⚠️ 采集索引是 OpenCV 编号，不是 `cameras.py list` 的 PnP 位次；")
        print("   下面的角色已经按 capture_index 解析（未实测的会明确拒绝）。")
        print()

    roles_payload: list[dict] = []
    for target in targets:
        idx = target["capture_index"]
        if not args.json:
            print(f"[{target['role']}] 采集 #{idx}  {target['name'] or '(无名字)'}")
        results = cr.probe_modes(
            idx, modes, fps_list=fps_list, backend=api,
            sample_s=args.sample, first_frame_timeout_s=args.first_frame_timeout,
            progress=None if args.json else (
                lambda w, h, fps, _idx=idx: print(
                    f"    试 {w}x{h}" + (f" @ {fps:g}" if fps else ""), flush=True)),
        )
        usable = [r for r in results if r.ok]
        best = max(usable, key=lambda r: (r.width * r.height, r.fps)) if usable else None
        if not args.json:
            if not usable:
                print("    ✘ 没有任何一档能出图")
            for r in results:
                if not r.ok:
                    print(f"    {r.requested:>10} -> ✘ {r.error}")
                    continue
                fall = "（请求档被相机回退）" if r.fell_back else ""
                fps_txt = (f"{r.fps:.1f} fps" if r.fps_measured else "fps 未测到")
                print(f"    {r.requested:>10} -> {r.actual:>10}  {fps_txt}  "
                      f"{r.frames} 帧/{r.seconds:.1f}s{fall}")
            if best is not None:
                fps_txt = f"{best.fps:.1f} fps" if best.fps_measured else "fps 未测到"
                print(f"    → 最清晰可用：{best.actual} @ {fps_txt}"
                      f"（由请求 {best.requested} 实测）")
            print()
        roles_payload.append({
            **target,
            "modes": [asdict(r) for r in results],
            "best": asdict(best) if best is not None else None,
        })

    payload = {"backend": args.backend, "roles": roles_payload, "errors": errors,
               "notes": notes}
    if args.json:
        # 必须是**最后一行**：TaskRunner 只保留 tail，界面按最后一行 JSON 解析。
        print(json.dumps(payload, ensure_ascii=False))
    else:
        if notes:
            # 「不适用」单独报：它不是错误，也不影响退出码。
            for note in notes:
                print(f"[不适用] {note}")
        if errors:
            print("提示：")
            for e in errors:
                print(f"  - {e}")
        print("完成。结论仅供人工/界面填入，程序仍按 config/camera_modes.json 打开；"
              "本命令不改任何配置。")
    return 0


def _read_last_frame(src, attempts: int = 40):
    last = None
    for _ in range(attempts):
        try:
            ok, frame, _t = src.read()
        except Exception:                                    # noqa: BLE001
            break
        if ok and frame is not None:
            last = frame
    return last


def cmd_autobind(args) -> int:
    """自动绑定 left/right：serial 锚点 + 排除法 + 画面指纹映射 OpenCV 索引。

    - 角色：恰好两台外接相机；left 用 serial 锚点，right 用排除法；
    - OpenCV 索引：MF 打开 left/right 取参考帧，再扫 OpenCV 0..max-index，
      用画面指纹匹配；分不清就不写，绝不猜；
    - `--no-opencv`：只做角色串行绑定，不扫索引；
    - `--dry-run`：照常探测，但不写 `config/cameras.json`。

    ## GenTL 角色**一律跳过**（2026-11-29）

    本命令的产物是一个 `RoleSpec(identity/port/index, capture_index=…)` ——
    也就是**纯 OpenCV 角色**。如果某个角色已经是 `backend="gentl"`（按 serial
    打开），拿这份产物去覆盖它等于把一台 GenTL 相机**静默改回 OpenCV 编号**：
    serial 被抹掉、`identity` 被填成一个跟它无关的 UVC 设备 —— 这是数据损坏，
    而且下次启动会开到另一台相机（或者直接打不开）。

    所以：
      · 两路都是 gentl → 什么都不用做，直接说明并返回 0（serial 已经固定，
        不存在"哪台是左"的歧义）；
      · 一路是 gentl → **只处理另一路**，并在开头说清跳过了哪一路。
    """
    devices = cr.list_devices()
    reg = cr.load_registry()
    settings = reg.settings

    # ---- 0. GenTL 角色：不许被自动绑定覆盖 ----
    gentl_roles = [r for r in ("left", "right")
                   if (reg.roles.get(r) is not None
                       and reg.roles[r].backend == "gentl")]
    opencv_roles = [r for r in ("left", "right") if r not in gentl_roles]
    if len(gentl_roles) == 2:
        fixed = "；".join(f"{r} serial={reg.roles[r].serial or '(缺失)'}"
                         for r in gentl_roles)
        msg = (f"两台都是 GenTL 相机，不需要自动绑定，serial 已经固定（{fixed}）。"
               "GenTL 按 serial 打开，不存在「哪台在哪个 OpenCV 编号」的问题。")
        print(msg)
        for r in gentl_roles:
            print(f"  {r}: backend=gentl serial={reg.roles[r].serial or '(缺失)'}")
        print("  自检：python apps/tools/cameras.py check")
        if args.json:
            print(json.dumps({"ok": True, "gentl": True,
                              "roles": {r: {"backend": "gentl",
                                            "serial": reg.roles[r].serial}
                                        for r in gentl_roles}},
                             ensure_ascii=False))
        return 0
    if gentl_roles:
        skipped = gentl_roles[0]
        print(f"{skipped} 是 GenTL 角色，自动绑定只处理 OpenCV 相机，已跳过那一部"
              f"（serial={reg.roles[skipped].serial or '(缺失)'} 保持不变）。")
    need = len(opencv_roles)                       # 两路都 OpenCV 时 = 2

    raw = ab.external_candidates(devices, settings=settings)
    if len(raw) != need:
        msg = (f"需要恰好 {need} 台外接 OpenCV 相机，当前 {len(raw)} 台："
               + "；".join(f"#{d.order} {d.name or '(无名字)'}" for d in raw))
        if gentl_roles:
            msg += (f"（{gentl_roles[0]} 是 GenTL 角色，已跳过；"
                    f"另一路需要 1 台 OpenCV 相机）")
        print(f"[错误] {msg}")
        if args.json:
            print(json.dumps({"ok": False, "error": msg}, ensure_ascii=False))
        return 2

    candidates: list[ab.RoleCandidate] = []
    for d in raw:
        print(f"[设备] #{d.order} {d.name or '(无名字)'} 寻找父设备…", flush=True)
        parent = cr.device_parent(d.identity)
        serial = cr.serial_from_parent(parent)
        cand = ab.RoleCandidate(device=d, parent=parent, serial=serial)
        candidates.append(cand)
        print(f"       parent={parent or '(读不到)'} serial={serial or '(无)'}")

    left_serial = (str(args.left_serial or "").strip()
                   or str(reg.roles.get("left").serial if reg.roles.get("left") else "")
                   or str(settings.get("autobind_left_serial") or ""))
    right_serial = (str(args.right_serial or "").strip()
                    or str(reg.roles.get("right").serial
                           if reg.roles.get("right") else ""))
    if gentl_roles:
        # 只有一路待绑：**没有"选谁"的余地** —— 就是这一台，绑到唯一那个
        # OpenCV 角色上。这里仍然要求"恰好 1 台"，多一台就不猜。
        pairs: dict[str, ab.RoleCandidate] = {opencv_roles[0]: candidates[0]}
    else:
        try:
            left, right = ab.choose_roles(
                candidates, left_serial=left_serial, right_serial=right_serial)
        except ab.AutobindError as exc:
            print(f"[错误] {exc}")
            if args.json:
                print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
            return 2
        pairs = {"left": left, "right": right}
    print("[角色] " + "；".join(f"{r}={c.label}" for r, c in pairs.items()))

    captures: dict[str, tuple[int, float]] = {}
    refs: dict[str, fp.Fingerprint] = {}
    scores: dict[str, dict[str, float]] = {r: {} for r in pairs}
    errors: list[str] = []
    if not args.no_opencv:
        from sphere_tracker.mf_camera import MFCameraSource
        for role, cand in pairs.items():
            src = None
            try:
                print(f"[MF] 取 {role} 参考帧：{cand.device.identity}", flush=True)
                src = MFCameraSource(
                    identity=cand.device.identity, port=cand.device.port,
                    width=args.width, height=args.height, fps=30.0)
                frame = _read_last_frame(src, attempts=20)
                if frame is None:
                    raise RuntimeError("没有读到参考帧")
                refs[role] = fp.make_fingerprint(frame)
            except Exception as exc:                         # noqa: BLE001
                errors.append(f"{role} MF 参考帧失败：{exc}")
                print(f"[警告] {role} MF 参考帧失败：{exc}")
            finally:
                if src is not None:
                    src.release()

        if len(refs) == len(pairs):
            for idx in range(int(args.max_index) + 1):
                src = None
                print(f"[OpenCV] 扫 #索引 {idx}…", flush=True)
                try:
                    src = CameraSource(
                        index=idx, width=args.width, height=args.height, fps=30.0,
                        backend=INDEX_BACKEND, optimize=False,
                        first_frame_timeout_s=20.0, search_budget_s=30.0)
                    frame = _read_last_frame(src, attempts=30)
                    if frame is None:
                        print("        无帧")
                        continue
                    one = fp.make_fingerprint(frame)
                    for role in pairs:
                        score = fp.similarity(one, refs[role])
                        scores[role][str(idx)] = score
                        print(f"        {role}={score:.3f}")
                    match = fp.match_fingerprint(one, refs)
                    if match is not None:
                        role, score = match
                        old = captures.get(role)
                        if old is None or score > old[1]:
                            captures[role] = (idx, score)
                except Exception as exc:                     # noqa: BLE001
                    print(f"        打不开/读不到：{exc}")
                finally:
                    if src is not None:
                        src.release()
        else:
            errors.append(f"MF 参考帧不足 {len(pairs)} 路，跳过 OpenCV 索引扫描")

    if len(captures) == 2 and captures["left"][0] == captures["right"][0]:
        errors.append("left/right 指纹落到同一个 OpenCV 索引，拒绝写入")
        captures.clear()

    if not args.no_opencv and len(captures) != len(pairs):
        errors.append(f"OpenCV 索引没有同时匹配到 {'/'.join(pairs)}；保留原值/不猜")

    def _side(role: str) -> dict:
        """一路的摘要。**没参与本次绑定的一律不带**（免得被当成刚写过的）。"""
        if role in gentl_roles:
            spec = reg.roles[role]
            return {"backend": "gentl", "serial": spec.serial,
                    "name": spec.name, "capture_index": None,
                    "skipped": "gentl"}
        cand = pairs[role]
        return {"identity": cand.device.identity, "port": cand.device.port,
                "name": cand.device.name, "index": cand.device.order,
                "serial": cand.serial, "parent": cand.parent,
                "capture_index": captures.get(role, (None, 0.0))[0]}

    payload = {
        "ok": len(captures) == len(pairs) or args.no_opencv,
        "left": _side("left"),
        "right": _side("right"),
        "scores": scores,
        "errors": errors,
        "dry_run": bool(args.dry_run),
        "skipped": list(gentl_roles),
    }

    if not args.dry_run:
        # ⚠️ 只写 `pairs` 里的角色。直接用 `for role in ("left","right")` 会
        # 把跳过的 GenTL 角色覆盖成 OpenCV（serial 被抹、identity 被填成别台）。
        for role, cand in pairs.items():
            old = reg.roles.get(role)
            cap = captures.get(role, (None, 0.0))[0]
            reg.roles[role] = cr.RoleSpec(
                identity=cand.device.identity,
                port=cand.device.port,
                name=cand.device.name,
                index=cand.device.order,
                verified=True,
                capture_index=cap,
                location=(old.location if old is not None else ""),
                serial=cand.serial,
            )
        for role, cand in pairs.items():
            if cand.serial:
                reg.settings[f"autobind_{role}_serial"] = cand.serial
        path = cr.save_registry(reg)
        payload["written"] = str(path)
        print(f"[写入] {path}")
        if gentl_roles:
            print(f"  未改动：{'、'.join(gentl_roles)}（GenTL 角色，按 serial 打开）")
    else:
        print("[dry-run] 不写 config/cameras.json")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    return 0 if payload["ok"] else 2


def _pin_example_lines(devices: list[cr.DeviceEntry]) -> list[str]:
    """按**当前实际设备**生成 `pin` 示例命令（不写死任何型号名）。

    ## 为什么改成动态生成（2026-10-18）

    原来这两行是写死的：

        python apps/tools/cameras.py pin left  name:"aoni webcam A25 left"
        python apps/tools/cameras.py pin right name:"aoni webcam A25 right"

    换一台相机、或用户改了名，这段提示就变成**错的/看不懂的** ——
    而它正是"名字不可靠时该怎么办"的关键指引，错不起。
    现在从 `list_devices()` 取**真实存在**、且未被标「无关」/未被判为内置的设备。
    """
    usable = _usable_for_pin(devices)
    if len(usable) < 2:
        return ["     python apps/tools/cameras.py list   # 先看有哪些设备名可用"]

    # ⚠ 不能机械地「第一台→left、第二台→right」（2026-11-05 现场）。
    # 交换 USB 口之后，枚举顺序可能变成「原 right 在前、原 left 在后」，而名字
    # 里还带着各自的 left/right —— 那时按顺序配对会把两个角色**绑反**，
    # 用户照着抄完，录出来的左右就是反的（三维坐标会镜像，且很难看出来）。
    # 名字是设备自己报的（或用户改过的），比枚举顺序可信得多。
    def _by_name(word: str) -> cr.DeviceEntry | None:
        for d in usable:
            if word in (d.name or "").lower():
                return d
        return None

    left_dev = _by_name("left")
    right_dev = _by_name("right")
    if left_dev is None or right_dev is None or left_dev is right_dev:
        # 名字里没有角色线索（或两台同名）→ 回落顺序配对，但**避开已选中的那台**
        rest = [d for d in usable if d is not left_dev]
        if left_dev is None:
            left_dev = rest[0] if rest else usable[0]
            rest = [d for d in usable if d is not left_dev]
        if right_dev is None or right_dev is left_dev:
            right_dev = rest[0] if rest else None

    lines = [f'     python apps/tools/cameras.py pin left  name:"{left_dev.name}"']
    if right_dev is None:
        lines.append("     python apps/tools/cameras.py list   "
                     "# 另一台与它同名，name 分不开 —— 改用 port: 或 id: 绑")
    else:
        lines.append(f'     python apps/tools/cameras.py pin right name:"{right_dev.name}"')
    return lines


def _usable_for_pin(devices: list[cr.DeviceEntry]) -> list[cr.DeviceEntry]:
    """能拿来当 `pin` 示例的设备：有名字、没被标「无关」、不是内置/红外。

    单独抽出来是为了让 `_pin_hint_lines()` 能判断"示例够不够两台" ——
    提示语和示例必须**同一套判据**，否则会出现"提示说可以照抄"、
    下面却只给了一行 `list` 的自相矛盾。
    """
    reg = cr.load_registry()
    return [d for d in devices
            if d.name
            and not cr.is_device_ignored(d, reg)
            and not cr.is_virtual(d.name, reg.settings)
            and not cr.is_avoided(d.name, reg.settings)]


def _pin_hint_lines(devices: list[cr.DeviceEntry], lead: str) -> list[str]:
    """一条"跳过开相机、按名字绑身份"的提示块（含可复制的两行命令）。

    为什么要专门做成提示块（2026-10-29）：`pin` 是**秒级**的快路，
    却只藏在 `--help` 里 —— 用户在 identify 里为每台等 30 秒时，
    完全不知道还有这条路。提示词**必须**和实际示例一起打，
    光说"用 pin"没人会去翻帮助找参数格式。

    示例一律走 `_pin_example_lines()`（从**当前真实设备名**生成），
    不另拼一份 —— 两份示例迟早对不上。
    """
    lines = [lead, *_pin_example_lines(devices)]
    n = len(_usable_for_pin(devices))
    if n < 2:
        # 少于两台时上面只能给一行 `list` 提示，读起来像"没有示例可用" ——
        # 说明白**为什么**没有，比让用户自己去猜"是不是工具坏了"强。
        # 列出的原因要覆盖"插着却没被识别"那种（描述符读失败）—— 只说"没插"
        # 会和上方那条 ⚠ 直接打架，用户又得猜哪个是真的。
        lines.append(f"     （当前只枚举到 {n} 台可用设备：另一台没插、插着但没被识别")
        lines.append("       （见上方 ⚠）、被标成「无关」，或被判为内置/红外；")
        lines.append("       插好后重跑 list，上面就是现成的两行）")
    return lines


# 头部先报这几个角色（其余自定义角色排在后面）—— left/right/main 是启动器
# 实际会用的三个，先报它们才能对上用户的直觉。
_HEADER_ROLES = ("left", "right", "main")


def _role_expected(spec: cr.RoleSpec) -> str:
    """把 `RoleSpec` 拼成"期望 名字 … / 端口 …"（有哪个写哪个）。

    不写死任何值、也不复用 `resolve_role` 的报错文本 —— 那段报错很详细，
    但它是给"解析失败"用的整块提示，塞进一行头部会淹没其它信息。

    只有名字和端口**都没有**时才写身份：InstanceId 又把端口编在里面、
    又特别长，三者一起打会把这一行拖成两屏（实测那行 90+ 字）。
    """
    parts = []
    if spec.name:
        parts.append(f"名字 {spec.name}")
    if spec.port:
        parts.append(f"端口 {spec.port}")
    if not parts and spec.identity:
        parts.append(f"身份 {spec.identity}")
    return " / ".join(parts) if parts else "配置里没记任何身份信息"


def _role_status_lines(devices: list[cr.DeviceEntry]) -> list[str]:
    """每个已配置角色**现在指向哪台**：✔ 身份对上 / ⚠ 只是旧索引兜底 / ✘ 不在线。

    ## 为什么放在 identify 的最前面（2026-10-29）

    用户点「换相机…」时的处境经常是"配置先错了"：本机实测 `left` 绑的那台
    **枚举不到**，而 `right` 绑的恰好是在线的那台（左右绑反 + left 离线）。
    这时逐台开相机只会得到一串 ✘ —— 用户看到的是"程序有问题"，
    真正该做的是重新 `pin`。先把角色指向报出来，"配置错"和"开不出图"
    才分得开（前者不用开相机就能看见）。

    全程**不开相机**：`resolve_role(interactive=False, require_capture_index=False)`
    只做 identity/port/name 静态匹配，毫秒级。这里**故意**允许缺 capture_index
    （它只回答"这台在不在清单里"），但会把"采集索引未实测"写在同一行 ——
    否则用户会以为"角色是 ✔ 的，那就能开"，而那正是用错相机的起点。

    返回空列表 = 配置里一个角色都没有（此时整段不打，免得开局就吓人）。
    """
    reg = cr.load_registry()
    if not reg.roles:
        return []
    order = [r for r in _HEADER_ROLES if r in reg.roles]
    order += [r for r in sorted(reg.roles) if r not in order]

    out: list[str] = []
    for role in order:
        spec = reg.roles[role]
        cap_txt = (f"采集 #{spec.capture_index}" if spec.capture_index is not None
                   else "采集索引**未实测**")
        try:
            got = cr.resolve_role(role, reg=reg, devices=devices, interactive=False,
                                  require_capture_index=False)
        except RuntimeError:
            out.append(f"  ✘ 角色 {role} 当前不在线（期望 {_role_expected(spec)}）")
            continue
        if got.how == "index-fallback":
            # ⚠ 千万别把它写成 ✔：`index-fallback` = 身份/端口都没对上，
            # 只是蒙了配置里的旧编号。换过 USB 口 / 换过机器时这个编号会漂，
            # 而**它照样能把画面开出来** —— 用户会以为绑定是对的。
            out.append(f"  ⚠ 角色 {role} 身份/端口没对上，只是按旧索引 "
                       f"#{got.index} 兜底 —— 换过 USB 口/换过机器时索引会漂，"
                       f"先确认这一台是不是它")
            continue
        how_cn = {"identity": "身份", "port": "端口", "name": "名字",
                  "manual": "手动指定"}.get(got.how, got.how)
        shown = f"#{got.index}"
        if got.entry is not None and got.entry.name:
            shown += f" {got.entry.name}"
        where = cr.location_text(spec)
        out.append(f"  ✔ 角色 {role} → {shown}（按{how_cn}对上；"
                   f"PnP 位次 #{spec.index}；{cap_txt}；位置 {where}）")

    out.append("  （以上只是身份匹配，不开相机：✔/⚠ 只代表\"这台在设备清单里\"，"
               "能不能出图看下面逐台的 ✔/✘；采集索引未实测的角色**不能**按角色名启动）")
    return out


def cmd_identify(args) -> int:
    devices = cr.list_devices()
    by_order = {d.order: d for d in devices}
    indices = parse_indices(args.indices, devices, args.max_index)
    if not indices:
        print("没有可识别的索引。先跑 python apps/tools/cameras.py list 看看设备。")
        return 1

    # ---- "要等多久"必须在**动手之前**说清（2026-10-29，用户报"卡死"）----
    #
    # 用户点「换相机…」后 2~3 分钟一个窗口都不出现，就判定卡死。真实原因是
    # 逐台开、每台最坏 `PREVIEW_FIRST_FRAME_S` 秒（慢相机实测 ~24 秒/台），
    # 而这段时间**一句话都不打**。所以：先报总预算，再报"还能只挑几台"，
    # 最后给出**不用开相机**的快路（pin）。

    # ---- 等待期能不能按键跳过，先在开头说一声（2026-10-31，P4/P5）--------
    #
    # 旧版等待期**按什么键都无效**（按键循环在首帧之后）。现在等待期可中断，
    # 但前提是**能读到控制台键盘** —— 从 GUI 子进程启动时读不到，必须如实告知
    # "跳不了，要中止请 Ctrl+C"，而不是让用户以为按了没反应。
    if _console_keys_available():
        print("等待期间可按 Esc 或 s 跳过当前这台（不留悬空相机）")
    else:
        print("（从非控制台启动，无法按键跳过；要中止请 Ctrl+C）")

    n = len(indices)
    timeout = args.first_frame_timeout
    worst = n * timeout
    extra = f"（约 {worst / 60:.0f} 分钟）" if worst >= 60 else ""
    print(f"共 {n} 台待识别，最坏约 {n}×{timeout:.0f} 秒{extra}"
          f"；慢相机实测 ~24 秒/台。")
    if not args.indices:
        # 只在**用户没指定**时提示：已经写了 --indices 还提示一次，读起来像没生效。
        print(f"  只想确认某几台：加 --indices "
              f"{','.join(str(i) for i in indices[:2])}（逗号分隔，其余整台跳过）")
    for line in _pin_hint_lines(
            devices, "想跳过这 30 秒/台的等待？按名字绑身份即可（不开相机）："):
        print(line)
    print()

    # ---- 角色现在指向哪台（纯静态匹配，**不开相机**，毫秒级）--------------
    #
    # 为什么要在开相机之前先报：本机 2026-10-29 的真实状态是"left 绑的那台
    # 枚举不到、right 绑的倒是在线"—— 也就是说用户点「换相机…」之前，
    # 配置已经错了。不先说出来，用户只会看到一堆窗口、并把"配置错"当成"程序卡"。
    #
    # 边界：**只提示、不阻止**。`--indices` 是用户显式指定的编号，绝不能拿
    # 角色解析去否决它（否则就是"我写了 --indices 0 它却不给我看"）。
    role_lines = _role_status_lines(devices)
    for line in role_lines:
        print(line)
    if role_lines:
        print()

    # ---- 选定**本次会话唯一**的后端（绝不在索引之间切换）-----------------
    #
    # 为什么必须在会话级定死：`#N` 的标签来自 PnP 枚举，而 cv2 用的是**后端自己的
    # 枚举**。只有 MSMF 实测与 PnP 位次一致；DSHOW 整体错位（#1=内置、#2=aoni）。
    # 所以换后端 = 标签与画面脱钩 = 用户把角色绑到错的相机上（2026-10-18 的真 bug）。
    from sphere_tracker.sources import INDEX_BACKEND, INDEX_BACKEND_NAME, backend_name

    backend = INDEX_BACKEND if not getattr(args, "backend", None) else {
        "msmf": __import__("cv2").CAP_MSMF,
        "dshow": __import__("cv2").CAP_DSHOW,
    }[args.backend]
    used = backend_name(backend)
    print(f"后端：**{used}**（整场只用这一个，不会中途换）")
    if backend != INDEX_BACKEND:
        print("=" * 70)
        print(f"⚠️ 你指定了 {used}。**它的枚举顺序与本机设备列表不一致**：")
        print("   实测本机 DSHOW 的编号整体错位（`#1` 是笔记本内置、"
              "`#2` 才是外接那台），")
        print(f"   而 {INDEX_BACKEND_NAME} 与设备列表一致。")
        print(f"   用 {used} 识别，**可能把画面上的相机贴成另一台的名字**。")
        print("   除非你已经确认过这个后端的编号，否则建议：按 Ctrl+C 退出，改用")
        for line in _pin_example_lines(devices):
            print(line)
        print("   —— 按名字直接绑，**根本不用开相机**，也就没有错位问题。")
        print("=" * 70)

    reg = cr.load_registry()
    # 🔴 这段警告是 2026-10-18 用户第二次纠正后加的，**不要删**。
    #
    # 用户问："视频画面的内容是不是根本不是通过相机的名字来设置的?
    #          为什么我的命名为 right 的相机却在画面上是 left?"
    #
    # 答案：**是，画面只按编号打开，名字根本不参与。**
    # 窗口上 `#N 推测:<名字>` 里的名字，是"编号 N ↔ 设备列表第 N 台"这个**假设**的产物。
    # 而这条假设 **只在"两台 aoni 谁在 #0/#1"这一层上从未被验证过** ——
    # 两台同 VID/PID、同分辨率、同画面特征，**软件层面不可区分**。
    # 所以标签可能是反的，**必须以你眼睛看到的画面为准**；
    # 要"名字说了算"，请用 `pin name:`（那条路径不开相机、不碰编号）。
    print("⚠️ 下面每台窗口的标签写着「推测:<名字>」——**名字是猜的，不是事实。**")
    print("   `cv2.VideoCapture` 只能按**编号**打开，名字不参与；"
          "而编号与设备列表的对应关系")
    print("   在两台同型号相机之间**无法由程序证明**（它们同 VID/PID、同分辨率）。")
    print("   所以：**请以画面为准**按键。若你已用名字区分了左右，更可靠的做法是")
    for line in _pin_example_lines(devices):
        print(line)
    print("   —— 按名字绑身份，**不开相机、不碰编号**，也就不存在左右颠倒。")
    print("\n逐个索引显示画面，请按提示确认哪台是左、哪台是右、哪台「无关」：")
    print(f"（按键：{_KEY_HINT}）\n")

    # `_unopened` 只收"这个后端打不开"的编号（由 `_preview_and_assign` 的
    # `failed_out` 写进来）；**用户主动按 Esc/s 跳过的不算** —— 收尾文案说的是
    # "没能打开、去换个后端试试"，把主动跳过混进去会误导用户（2026-10-31 修）。
    _unopened: list[int] = []
    #: 预览窗口没能显示、又没有控制台的索引。这种情况**不能算成功**：
    # 老代码会静默退出并打印"已写入配置"，GUI 那边看起来就是"窗口一闪就没了"。
    _no_gui: list[int] = []
    for idx in indices:
        entry = by_order.get(idx) or cr.DeviceEntry(order=idx)
        status = _describe_status(reg, idx, entry)
        role = _preview_and_assign(idx, entry, status, backend=backend,
                                   first_frame_timeout=timeout,
                                   failed_out=_unopened,
                                   no_gui_out=_no_gui)
        if role == "":                                   # 退出
            break
        if not role:                                     # 跳过/打不开：不改配置
            continue

        verified = bool(entry.identity)
        if role == IGNORE_TOKEN:
            # 标「无关」：顺手把它从 left/right/main 里摘掉（mark_ignored 内部做）
            cr.mark_ignored(reg, entry=entry, index=idx, verified=verified)
            where = f"#{idx} {entry.name}" if entry.name else f"#{idx}"
            print(f"  [无关] <- {where}（自动挑相机时会跳过它）")
            continue

        if role not in ("left", "right", "main"):
            print(f"  忽略未知角色「{role}」（只支持 left/right/main/无关）")
            continue
        # 🚨 虚拟摄像头**不参与绑定**（2026-11-09，见交接文档 §109）：它只注册在
        # 某个后端（vivo 只在 DSHOW、PnP 列表里根本没有），绑上去等于绑了一个
        # "换个后端就指到别的东西"的编号。数据层 `set_role()` 也会拒绝，这里只是
        # 把原因说在用户眼前（否则他会以为按键没生效）。
        if cr.is_virtual(entry.name, reg.settings):
            print(f"  [拒绝] #{idx} 「{entry.name}」是**虚拟摄像头**，不参与绑定 —— "
                  f"它不是物理设备（PnP 列表里没有它）。请换一台真实相机。")
            continue
        # phantom 索引（不在 PnP 枚举里）能把画面开出来，但它**不是枚举到的物理相机**
        # —— 拿它设角色等于绑了一个下次找不到的编号。警告后拒绝，并指路 pin。
        if not entry.identity and not entry.name:
            print(f"  {cr.phantom_index_warning(idx)}")
            print(f"  [拒绝] 不给 #{idx} 设角色（它不是枚举到的物理相机）。"
                  f"要绑左右请用 `pin <角色> name:/port:/id:`（按身份绑，不开相机）。")
            continue
        # 反过来：一旦成为角色，就不再是「无关」
        cr.unmark_ignored(reg, entry=entry, index=idx)
        # ⭐ 这里写入 **capture_index**：`idx` 正是刚刚**真的打开并显示出画面**的那个
        # 编号 —— 这是全项目唯一能拿到"实测采集索引"的地方。不写它，`resolve_role`
        # 就只能猜 PnP 位次（= "程序显示的相机 ≠ 真实相机"的根因）。
        cr.set_role(reg, role, entry=entry, index=idx, verified=verified,
                    capture_index=idx)
        if verified:
            print(f"  [{role}] <- #{idx} {entry.name}（身份 + 采集索引 capture_index={idx} 已记录）")
        else:
            print(f"  [{role}] <- #{idx}（**拿不到设备身份**，只记了采集索引 capture_index={idx}；"
                  f"重插 USB 后可能漂移，请务必先用 identify 确认）")

    if _no_gui:
        print(f"\n[错误] 有 {len(_no_gui)} 台没能显示预览窗口"
              f"（{', '.join('#' + str(i) for i in _no_gui)}），"
              "而当前进程没有控制台可按键 —— 这次**没有确认任何角色**，"
              "配置保持原样。请到任务日志看那台的原因，或改用 "
              "`cameras.py pin left/right name:\"...\"`（按名字绑，不开相机）")
        return 2

    try:
        path = cr.save_registry(reg)
    except OSError as exc:
        print(f"\n[错误] 写配置失败：{exc}")
        return 1
    print(f"\n已写入 {path}")
    print("之后启动标定/检测可直接用角色名：--left left --right right")
    # ⚠️ 角色指向同一台相机 = 配置自相矛盾（2026-10-15 加）。
    # 这次就是这么坏的：相机 #0 用 MSMF 打不开 → 用户只能给 #1 按键 →
    # 先后按了 r 和 l → left 与 right 记成同一台，**而工具一声不响**。
    # 双目拿这个配置去标定必然失败，且失败点离原因很远。
    by_identity: dict[str, list[str]] = {}
    for role, spec in reg.roles.items():
        key = spec.identity or f"idx:{spec.index}"
        by_identity.setdefault(key, []).append(role)
    clash = {k: v for k, v in by_identity.items() if len(v) > 1}
    if _unopened:
        print()
        print(f"以下编号在 {used} 下**没能打开**（不是没插，是这个后端打不开）：{_unopened}")
        print("  想确认它们在**别的后端**下是否可用：")
        print(f"     python apps/tools/cameras.py probe --max-index {max(_unopened)}")
        print("  （probe 逐后端分别列出 —— **不同后端的编号不是同一台**，它也不下结论说哪台是哪台）")
    if clash:
        print("\n⚠ **配置有问题**：以下角色指向的是**同一台**相机 ——")
        for key, roles in clash.items():
            print(f"    {' / '.join(roles)}  ->  {key}")
        print("    双目要求左右是**两台不同的相机**，现在这份配置没法用来标定。")
        print("    原因通常是**有一台没能打开**，于是你只能给另一台按键 ——")
        print("    于是两个角色记到了同一台上。改法有两种：")
        print("      · 重跑 identify，确保两台各按一次（要目视确认画面）；")
        print("      · 或者**不开相机**直接改绑（推荐：不受后端/编号影响）：")
        print("          python apps/tools/cameras.py pin left  port:<左路那台的端口>")
        print("          python apps/tools/cameras.py pin right port:<另一台的端口>")
    if _backend_used:
        used = "、".join(f"#{i}->{b}" for i, b in sorted(_backend_used.items()))
        print(f"预览实际用的后端：{used}")
        names = {b.lower() for b in _backend_used.values()}
        if len(names) > 1:
            print("⚠ 两台用的后端**不一样**。标定/检测要用同一个后端，"
                  "请显式指定其中一个（建议 `--backend dshow`）。")
    if reg.ignored:
        names = "、".join((s.name or f"#{s.index}") for s in reg.ignored)
        print(f"已标为「无关」的相机（自动挑相机时跳过）：{names}")
    return 0


# --------------------------------------------------------------------------- #
# pin / ignore / unignore 共用的取值解析
# --------------------------------------------------------------------------- #
def _resolve_device_value(
    value: str, devices: list[cr.DeviceEntry]
) -> tuple[cr.DeviceEntry | None, int | None]:
    """`0` / `port:xx` / `id:xx` / `name:xx` -> (设备, 编号)。认不出来返回 (None, None)。

    纯数字即使枚举不到设备也认（返回的 entry 为 None），这样"离线清记录"也能做。
    """
    low = value.lower()
    if value.isdigit():
        idx = int(value)
        return next((d for d in devices if d.order == idx), None), idx
    for prefix, attr in (("port:", "port"), ("id:", "identity"), ("name:", "name")):
        if low.startswith(prefix):
            needle = value[len(prefix):].strip().lower()
            if not needle:
                return None, None
            entry = next((d for d in devices
                          if needle in str(getattr(d, attr)).lower()), None)
            return (entry, entry.order) if entry else (None, None)
    return None, None


_VALUE_HINT = ("取值要写成 索引(0) / port:xxx / id:xxx / name:xxx / "
               "capture-index:N（实测的采集索引，只对已有角色）")

#: `pin` 专用的取值提示：`serial:` **只有 pin 支持**（ignore/unignore 记的是
#: PnP 设备，而 GenTL 相机压根不在 PnP 列表里，标「无关」对它没有意义）。
#: 两条提示分开，是为了不让 `ignore` 的报错教用户写一个它不认的写法。
_PIN_VALUE_HINT = (_VALUE_HINT + " / serial:DB0448677"
                   "（GenTL/Hikrobot 相机按序列号绑定，没有 OpenCV 编号）")

# `pin <角色> capture-index:N` 的写法（大小写不敏感；下划线/连字符都收）。
#
# 为什么需要它：`capture_index`（OpenCV/MSMF 真正的采集编号）**只能实测得到**，
# 而它和 PnP 位次**不是一回事**。已经自己确认过某号就是那台相机的人（比如刚在
# Windows 相机里看过、或刚跑完 identify 但不想再开一次）需要一个**不开相机**
# 就能把这个号落盘的入口 —— 否则他只能反复跑 identify。
_CAPTURE_INDEX_PREFIXES = ("capture-index:", "capture_index:", "capture:")


def _split_capture_index(value: str) -> int | None:
    """`capture-index:3` -> 3；不是这种写法 / 号码非法 -> None。"""
    low = (value or "").strip().lower()
    for prefix in _CAPTURE_INDEX_PREFIXES:
        if low.startswith(prefix):
            raw = value.split(":", 1)[1].strip()
            return int(raw) if raw.isdigit() else None
    return None


#: `pin <角色> serial:DB0448677` 的写法（大小写不敏感）。
#:
#: 为什么必须单独一条前缀，而不是让 `_resolve_device_value()` 多认一种：
#: GenTL 相机不在 PnP 的 `devices` 里（它不属于 Windows Camera 设备类），
#: 所以那条按 `DeviceEntry` 匹配的路**原理上**永远匹配不到它 —— 落到
#: `(None, None)` 之后 `cmd_pin` 只会打印"没有匹配"，用户拿到的下一步还是
#: OpenCV 那一套，而他手里根本没有 OpenCV 编号。这条前缀直接走
#: `cr.set_role(backend="gentl", serial=...)`，把两套编号彻底分开。
_SERIAL_PREFIX = "serial:"


def _split_serial(value: str) -> str | None:
    """`serial:DB0448677` -> "DB0448677"；不是这种写法 -> None（空值也算 None）。"""
    low = (value or "").strip().lower()
    if not low.startswith(_SERIAL_PREFIX):
        return None
    return (value or "").split(":", 1)[1].strip() or None


def _gentl_by_serial(serial: str):
    """按 serial 在当前 GenTL 枚举里找一台；**找不到/枚举失败都返回 None**。

    找不到时调用方要报错，所以这里不抛 —— 但枚举失败的原因要能说清楚：
    返回的 `None` 与"枚举到 0 台"在下游是两件不同的事（前者该装驱动，后者
    该查线），所以调用方另外调 `_gentl_section()` 取 `error` 正文。
    """
    try:
        from sphere_tracker.harvester_camera import list_devices as _gentl_list
        found = _gentl_list()
    except Exception:                                         # noqa: BLE001
        return None
    want = str(serial or "").strip().casefold()
    if not want:
        return None
    return next((d for d in found
                 if str(d.serial or "").strip().casefold() == want), None)


def _gentl_serial_list() -> list[str]:
    """当前枚举到的 serial 列表（报错时列给用户，0 台也要列成空表而不是省略）。"""
    try:
        from sphere_tracker.harvester_camera import list_devices as _gentl_list
        return [str(d.serial or "").strip() for d in _gentl_list()
                if str(d.serial or "").strip()]
    except Exception:                                         # noqa: BLE001
        return []


def _pin_gentl(role: str, serial: str) -> int:
    """`pin <角色> serial:<S>`：把角色绑成 GenTL 角色（按 serial，不碰 OpenCV 编号）。

    ## 为什么"找不到该 serial"必须**硬报错**

    静默回落到 opencv 是这个工具最贵的一类缺陷：用户以为绑好了，启动时
    `resolve_role` 拿一个 OpenCV 编号去开 GenTL 相机（根本开不出来），而
    报错正文会把他引向"查占用/换后端"——与真实原因（serial 打错/相机没插）无关。
    所以这里**先确认设备存在**，不存在就列出当前枚举到的 serial（空表也要说
    "一台都没枚举到"，那指向驱动/线缆，而不是打字）。
    """
    dev = _gentl_by_serial(serial)
    if dev is None:
        listed = _gentl_serial_list()
        known = "、".join(listed) if listed else "（一台都没枚举到）"
        section, _note = _gentl_section()
        print(f"[错误] 没有 serial={serial} 的 GenTL 相机。\n"
              f"  当前枚举到的 GenTL serial：{known}")
        if not section["available"]:
            print(f"  GenTL 后端本身没就绪：\n{section['error']}")
        else:
            print("  下一步：① 用 `python apps/tools/cameras.py list` 核对 serial"
                  "（字母大小写不敏感，但没有前缀）；\n"
                  "          ② 确认相机已插在 USB3 口、MVS 里能看到它；\n"
                  "          ③ 不要用 capture-index / 数字去绑 GenTL 相机 —— "
                  "它没有 OpenCV 编号。")
        return 1

    model = str(dev.model or dev.display_name or "").strip() or serial
    reg = cr.load_registry()
    try:
        # `verified=True`：serial 是**读出来的**事实（producer 报的），
        # 不是用户手填的推测 —— 与 OpenCV 那条"没目视确认过就别写 verified"
        # 的口径不冲突。
        cr.set_role(reg, role, backend="gentl", serial=serial,
                    name=model, verified=True)
    except ValueError as exc:
        print(f"[错误] 不能把 {role} 绑成 GenTL 角色：{exc}")
        return 2
    try:
        path = cr.save_registry(reg)
    except OSError as exc:
        print(f"[错误] 写配置失败：{exc}")
        return 1

    print(f"[{role}] <- GenTL serial={serial}（{model}）  已写入 {path}")
    print("  按 serial 打开：GenTL 相机不用 OpenCV 编号，所以 capture_index 为空是正常的；")
    print("  换 USB 口 / 换机器都不会漂（serial 不编在端口里）。")
    print(f"  自检：python apps/tools/cameras.py check"
          f"（应显示「{role}」GenTL serial={serial} 在线）")
    return 0


# --------------------------------------------------------------------------- #
# pin
# --------------------------------------------------------------------------- #
def cmd_pin(args) -> int:
    role, value = args.role, args.value

    # ---- `pin <角色> serial:S`：绑定 GenTL 相机（按 serial，不进 OpenCV 编号空间）----
    #
    # 放在 `capture-index` 之后、`list_devices()` 之前：它也不需要 PnP 枚举，
    # 而且**绝不能**走到下面那条按 `DeviceEntry` 匹配的路 —— 那条路找不到
    # GenTL 设备（它不在 PnP 里），会把"serial 打错"变成"没有匹配"的 OpenCV 文案。
    serial = _split_serial(value)
    if serial:
        return _pin_gentl(role, serial)
    if (value or "").strip().lower().startswith(_SERIAL_PREFIX):
        # `serial:` 后面是空的：说清楚要写什么，别让它掉到下面变成"没有匹配"。
        print(f"serial: 后面要写相机的序列号，例如 serial:DB0448677"
              f"（收到 {value!r}）。\n"
              f"  序列号怎么找：python apps/tools/cameras.py list"
              f"（GenTL 段的 serial=…），或 MVS 客户端里看。")
        return 1

    # ---- `pin <角色> capture-index:N`：只改采集索引，**不碰**身份/位次/无关清单 ----
    #
    # 刻意放在 `list_devices()` **之前**：这条路径根本不需要枚举设备
    # （用户给的是他自己确认过的采集号），也就不该为它扫一遍系统。
    low = (value or "").strip().lower()
    if any(low.startswith(p) for p in _CAPTURE_INDEX_PREFIXES):
        cap = _split_capture_index(value)
        if cap is None:
            print(f"capture-index 后面要写一个非负整数，例如 capture-index:0"
                  f"（收到 {value!r}）")
            return 1
        reg = cr.load_registry()
        if str(role) not in reg.roles:
            known = "、".join(sorted(reg.roles)) or "（一个都没配）"
            print(f"配置里没有角色「{role}」，无法只写采集索引。"
                  f"已配置的角色：{known}\n先用 pin {role} port:<端口> 绑设备。")
            return 1
        reg.roles[str(role)].capture_index = int(cap)
        try:
            path = cr.save_registry(reg)
        except OSError as exc:
            print(f"[错误] 写配置失败：{exc}")
            return 1
        print(f"[{role}] capture_index <- {cap}  已写入 {path}")
        print("  之后按角色名启动（--left left / --right right）就用这个号；"
              "PnP 位次只作显示。")
        print("  ⚠ 这个号只在**当前这台机器 + 当前后端**成立：换 USB 口、换机器、"
              "换后端后要重新确认。")
        return 0

    devices = cr.list_devices()
    entry, index = _resolve_device_value(value, devices)

    if index is None:
        print(f"没有匹配 {value} 的相机。\n{_PIN_VALUE_HINT}")
        if devices:
            print(f"检测到的相机：\n{cr.format_device_table(devices)}")
        return 1

    reg = cr.load_registry()
    # 虚拟摄像头**不参与绑定**：数据层 `set_role()` 也会拒绝，这里先给出人话原因。
    if entry is not None and cr.is_virtual(entry.name, reg.settings):
        print(f"[拒绝] 「{entry.name}」是**虚拟摄像头**，不参与绑定 —— "
              f"它不是物理设备（PnP 列表里没有它），编号换个后端就指到别的东西。\n"
              f"请换一台真实相机：python apps/tools/cameras.py list")
        return 2
    verified = bool(entry and entry.identity)
    old = cr.unmark_ignored(reg, entry=entry, index=index)
    cr.set_role(reg, role, entry=entry, index=index, verified=verified)
    try:
        path = cr.save_registry(reg)
    except OSError as exc:
        print(f"[错误] 写配置失败：{exc}")
        return 1

    where = f"#{index} {entry.name}" if entry else f"#{index}"
    print(f"[{role}] <- {where}  已写入 {path}")
    if old:
        print("（它原来被标为「无关」，已自动摘掉 —— 一台相机不能既是角色又是无关）")
    if not verified:
        print("提醒：这台拿不到设备身份，只记了索引；建议改用 identify 目视确认，"
              "否则重插 USB 后索引可能漂移。")
    # pin **不写** capture_index（它不开相机，没有实测）—— 缺它时按角色名启动会被
    # `resolve_role` 明确拒绝，而不是拿 PnP 位次顶上。这句话必须说，否则用户会以为
    # "pin 完就能用了"，然后在标定/录制时撞上一条他看不懂的报错。
    if reg.roles[str(role)].capture_index is None:
        print("下一步：这条 pin 只固定了**身份**，采集索引还是**未实测**（capture_index 为空）。"
              "\n  按角色名启动前先跑一次：python apps/tools/cameras.py identify"
              f"\n  或已知编号时：python apps/tools/cameras.py pin {role} capture-index:<N>")
    return 0


# --------------------------------------------------------------------------- #
# ignore / unignore / ignored ——「无关」清单
# --------------------------------------------------------------------------- #
def cmd_ignore(args) -> int:
    devices = cr.list_devices()
    entry, index = _resolve_device_value(args.value, devices)
    if index is None:
        print(f"没有匹配 {args.value} 的相机。\n{_VALUE_HINT}")
        if devices:
            print(f"检测到的相机：\n{cr.format_device_table(devices)}")
        return 1

    reg = cr.load_registry()
    verified = bool(entry and entry.identity)
    old_role = cr.role_of_device(reg, entry) if entry else None
    cr.mark_ignored(reg, entry=entry, index=index, verified=verified)
    try:
        path = cr.save_registry(reg)
    except OSError as exc:
        print(f"[错误] 写配置失败：{exc}")
        return 1

    where = f"#{index} {entry.name}" if entry else f"#{index}"
    print(f"[无关] <- {where}  已写入 {path}")
    if old_role:
        print(f"（它原来是「{old_role}」，已一并摘掉）")
    print("自动挑相机（--auto-cameras / 默认）以后会跳过它。")
    if not verified:
        print("提醒：这台拿不到设备身份，只记了索引；重插 USB 后标记可能失效。")
    return 0


def cmd_unignore(args) -> int:
    reg = cr.load_registry()
    if args.all:
        n = cr.clear_ignored(reg)
        if not n:
            print("「无关」清单本来就是空的，不用清。")
            return 0
        try:
            path = cr.save_registry(reg)
        except OSError as exc:
            print(f"[错误] 写配置失败：{exc}")
            return 1
        print(f"已清空「无关」清单（{n} 条），写入 {path}")
        return 0

    if not args.value:
        print("要么给一个取值，要么用 --all 清空整份清单。\n" + _VALUE_HINT)
        return 1

    devices = cr.list_devices()
    entry, index = _resolve_device_value(args.value, devices)
    if index is None:
        print(f"没有匹配 {args.value} 的相机。\n{_VALUE_HINT}")
        return 1
    n = cr.unmark_ignored(reg, entry=entry, index=index)
    if not n:
        print(f"#{index} 本来就不在「无关」清单里，没改动。")
        return 0
    try:
        path = cr.save_registry(reg)
    except OSError as exc:
        print(f"[错误] 写配置失败：{exc}")
        return 1
    where = f"#{index} {entry.name}" if entry else f"#{index}"
    print(f"已取消「无关」标记：{where}（{n} 条），写入 {path}")
    print("现在自动挑相机又可以选它了。要固定角色请跑 identify。")
    return 0


def cmd_ignored(args) -> int:
    """打印「无关」清单，并标注每台当前在不在线。"""
    reg = cr.load_registry()
    if not reg.ignored:
        print("「无关」清单是空的 —— 没有任何相机被排除在自动挑选之外。")
        return 0
    devices = cr.list_devices()
    print(f"「无关」清单（{len(reg.ignored)} 台）—— 自动挑相机会跳过它们：")
    for i, spec in enumerate(reg.ignored, 1):
        who = spec.name or spec.identity or spec.port or "(没记名字)"
        # 当前是否在线：用**严格匹配**（不按名字），否则两台同型号会互相认错
        entry = cr.find_ignored_device(spec, devices)
        if entry is not None:
            state = f"在线 #{entry.order}"
        elif not spec.verified and spec.index is not None:
            now = next((d for d in devices if d.order == spec.index), None)
            state = (f"按索引 #{spec.index}（未确认身份，可能是「{now.name}」）"
                     if now is not None else f"离线（原索引 #{spec.index}）")
        else:
            state = "离线（没插 / 换过口）"
        print(f"  {i}. {who:<24} {state}")
    print("\n取消某一台：python apps/tools/cameras.py unignore <编号>")
    print("全部取消：  python apps/tools/cameras.py unignore --all")
    return 0


# --------------------------------------------------------------------------- #
# check
# --------------------------------------------------------------------------- #
def _pin_value_of(entry: cr.DeviceEntry | None, spec: cr.RoleSpec) -> str:
    """给 `pin` 命令用的取值：优先 port（每台唯一），其次 id，最后 name。

    为什么不首选 `name:`：本机两台同型号，`identify` 记下的名字可能**完全一样**
    （2026-10-31 的现状就是 left 与 right 都记成 "aoni webcam A25 left"），
    而 `pin name:` 的匹配是"子串命中的第一台" —— 拿同一个名字 pin 两个角色，
    只会**又绑回同一台**。port 才是每台唯一的那个。
    """
    if entry is not None:
        if entry.port:
            return f"port:{entry.port}"
        if entry.identity:
            return f"id:{entry.identity}"
    if spec.port:
        return f"port:{spec.port}"
    if spec.identity:
        return f"id:{spec.identity}"
    if spec.name:
        return f'name:"{spec.name}"'
    return "<这台的 port，见 list>"


def _role_collision_lines(
    reg: cr.Registry, devices: list[cr.DeviceEntry]
) -> tuple[bool, list[str]]:
    """「两个角色解析到同一台相机」的判定与说明。返回 (是否危险, 输出行)。

    ## 判据只调一次 `camera_registry.resolve_roles()`

    它才是"两个角色不许落到同一台相机"的**唯一实现**（按角色依次解析，把已认领的
    索引排除掉，撞车就抛 RuntimeError）。这里刻意**不**自己比 identity/index ——
    那是第二份判据，迟早与它漂移。

    而漂移的代价已经发生过一次（2026-10-31，用户被卡在死循环里）：

        `pair_source.py` 报「左右解析到同一个相机」→ 用户照报错跑 `check`
        → `check` **逐角色**比对，两个角色各自都"一致" →
        输出「未发现危险项」、**退出码 0** → 用户被弹回原点，且被告知"没事"。

    ## 危险由 resolve_roles 发起，是否"撞车"按**索引事实**复核

    撞车后逐个角色**单独**解析一次（单个角色之间不存在撞车），拿到"谁落在哪台、
    另一台是哪一个"。这不是第二份判据，而是**唯一一处**把异常翻译成结论的地方：
    只要有两个角色落在同一个索引，就是撞车。

    ⚠ 判据**不许看异常文案**。上一版写的是 `if "冲突" not in str(exc): return False`
    —— 那么 `camera_registry` 里那句话改一个字，`check` 就静默退回
    「未发现危险项 / EXIT 0」，**今天这个 bug 原样复发，而且没有测试会红**。
    所以这里按事实复核；也不碰任何相机。

    ⚠ 这里传 `require_capture_index=False`：「两个角色指着同一台物理相机」是
    **配置层面的事实**（按 identity/port 就能判），与"采集索引有没有实测过"无关。
    要求它反而会让"撞车 + 未实测"这种最该报的组合退化成"某一路解析失败"，
    把最要紧的那条结论吞掉（check 的逐角色循环会另外报 `[危险] 采集索引未实测`）。
    """
    roles = [r for r in ("left", "right", "main") if r in reg.roles]
    if len(roles) < 2:
        return False, []
    try:
        cr.resolve_roles(roles, reg=reg, devices=devices, interactive=False,
                         require_capture_index=False)
    except RuntimeError:
        # 可能撞车，也可能只是某一路解析失败 —— 下面按索引事实区分，
        # 不看异常文本（文案一改就静默变绿，那正是要防的）。
        pass
    else:
        return False, []

    landed: dict[int, list[str]] = {}
    entries: dict[int, cr.DeviceEntry | None] = {}
    for role in roles:
        try:
            res = cr.resolve_role(role, reg=reg, devices=devices, interactive=False,
                                  require_capture_index=False)
        except RuntimeError:
            continue
        if res.index is None:
            continue
        landed.setdefault(int(res.index), []).append(role)
        entries.setdefault(int(res.index), res.entry)

    ignored = cr.ignored_orders(reg, devices)
    lines: list[str] = []
    for index, group in landed.items():
        if len(group) < 2:
            continue
        entry = entries.get(index)
        who = f"#{index} {entry.name}" if entry is not None and entry.name else f"#{index}"
        lines.append(f"[危险] {' 与 '.join(group)} 解析到同一台相机（{who}）")
        lines.append("       两台相机是双目的前提；请分别 pin（**不用开相机**）：")
        # 另一半的候选：在线、不是「无关」、不是撞车的这一台；内置/红外排后面
        others = [d for d in devices
                  if d.present and d.order not in ignored
                  and (entry is None or d.identity.upper() != entry.identity.upper())]
        # 排序：**先排除虚拟摄像头**（它不是物理设备，拿来当"另一台"的候选等于
        # 把人往坑里推），再让内置/红外排后面。
        others.sort(key=lambda d: (cr.is_virtual(d.name, reg.settings),
                                  cr.is_avoided(d.name, reg.settings)))
        others = [d for d in others if not cr.is_virtual(d.name, reg.settings)] or others
        if len(group) == 2:
            a, b = group
            lines.append(f"         python apps/tools/cameras.py pin {a:<5} "
                         f"{_pin_value_of(entry, reg.roles[a])}")
            lines.append(f"         python apps/tools/cameras.py pin {b:<5} "
                         + (_pin_value_of(others[0], reg.roles[b]) if others
                            else "<另一台的 port，见 list>"))
        else:
            for role in group:
                lines.append(f"         python apps/tools/cameras.py pin {role:<5} "
                             f"{_pin_value_of(entry, reg.roles[role])}")
        if others:
            cand = others[0]
            lines.append(f"       另一台现在在线：#{cand.order} {cand.name or '(无名字)'}"
                         f"（端口 {cand.port or '-'}）")
            lines.append("       ⚠ 名字区分不了两台（本机同型号、可能连名字都一样），"
                         "所以用 port；")
            lines.append("         哪台是左、哪台是右只能你**目视**决定 —— "
                         "反了就把两条 pin 的取值对调。")
        elif not devices:
            lines.append("       （当前枚举不到任何相机设备，给不出候选 —— 先跑 list 看看）")
        else:
            lines.append("       除这一台外**没有别的在线相机**（没插好/没上电/被标成「无关」），")
            lines.append("       所以现在无论怎么 pin 都凑不出两台 —— 先把另一台插好。")
    if not lines:
        # 没有两个角色落在同一个索引 -> **不是撞车**（例如某一路只是解析失败，
        # 那条由下面的逐角色循环报成 [危险]）。这里必须返回"不危险"，
        # 否则每个解析失败都会被当成撞车，判据就失去意义。
        return False, []
    return True, lines


def cmd_check(args) -> int:
    reg = cr.load_registry()
    if not reg.roles and not reg.ignored:
        print("还没有固定任何相机（config/cameras.json 为空）。")
        print("第一次使用请先跑：python apps/tools/cameras.py identify")
        return 0

    devices = cr.list_devices()
    by_order = {d.order: d for d in devices}
    if not devices:
        print("（当前枚举不到任何相机设备；非 Windows 或系统枚举不可用 —— 只能按索引用）")

    danger = False

    # ---- 先判「左右撞车」：它比任何单台问题都根本 ----
    #
    # 放在逐角色循环**之前**，因为逐角色看每台都"一致"（它们各自确实解析成功），
    # 而问题恰恰是"两台角色指向同一台" —— 不说在前面，用户读完一堆「[一致]」
    # 只会以为没事。
    collide, collision_lines = _role_collision_lines(reg, devices)
    if collision_lines:
        for line in collision_lines:
            print(line)
        print("       （下面每个角色**单看**都是「一致」—— 问题不在某一台，"
              "而在这两个角色指向同一台。）")
        print()
        danger = True

    for role in sorted(reg.roles):
        spec = reg.roles[role]
        tag = "已确认" if spec.verified else "未确认"
        if spec.backend == "gentl":
            h = cr.role_health(role, reg=reg, devices=devices)
            if h.status == "ok":
                print(f"[一致] 「{role}」({tag}) GenTL serial={spec.serial} 在线")
            else:
                danger = True
                print(f"[危险] 「{role}」({tag}) GenTL serial={spec.serial} "
                      f"{h.detail or '不在线'}")
                print("        先确认 MVS 驱动/线缆，重跑 cameras.py check；"
                      "不要改回 OpenCV 编号")
            continue
        cap_missing = spec.capture_index is None
        try:
            res = cr.resolve_role(role, reg, devices, interactive=False)
        except cr.CaptureIndexNotVerified as exc:
            # 🚨 2026-11-12：这条**必须**在这里接住 —— 它是"程序显示的相机 ≠ 真实
            # 相机"的根因（把 PnP 枚举位次当采集索引）。`check` 的职责是把危险
            # **说出来**并给下一步，不是崩一个 traceback 给用户看。
            # 接住之后**仍然**按"只认设备身份"的口径解析一次（require=False），
            # 好让下面照旧报「一致 / 漂移」—— 两件事都要看得见：
            # ① 采集索引没实测（这行）；② 配置里记的身份还对得上吗。
            danger = True
            print(f"[危险] 「{role}」({tag}) 采集索引未实测 —— "
                  f"程序**不会**拿 PnP 位次替你猜着开相机")
            for line in str(exc).splitlines():
                if ("下一步" in line or "identify" in line or " pin " in line
                        or "这台设备" in line):
                    print(f"        {line.strip()}")
            try:
                res = cr.resolve_role(role, reg, devices, interactive=False,
                                      require_capture_index=False)
            except RuntimeError:
                continue
        except RuntimeError as exc:
            # ⚠️ **解析失败必须算危险项**（2026-10-15 修）。
            # 这里原来只 `continue`，**没有置 danger** —— 于是"角色解析失败"
            # 却返回退出码 0，而本文档与用户手册都承诺「有 [危险] 项时退出码为 2」。
            # 用户 2026-10-15 换 USB 口后跑 check 就是这样：报了一行失败、退出码 0，
            # 看起来像"没事"。
            danger = True
            print(f"[危险] 「{role}」({tag}) **解析失败**：{_first_line(exc)}")
            # 光说"不在线"没用 —— 换 USB 口也会这样，而那是本工具最容易让人困惑的一步。
            # 补一句"当前有没有同名的设备"（**只报告，不自动改绑**）。
            hint = cr.describe_moved_device(spec, devices, role)
            if hint:
                for line in hint.splitlines():
                    print(line)
            continue

        # ⚠ 比较的**必须是同一个口径**：`spec.index` 记的是 PnP 位次，所以拿
        # `res.entry.order`（PnP 位次）跟它比；`res.index` 是**采集索引**，
        # 两者只有在"恰好一致"时相等。旧写法拿 res.index 比 spec.index，
        # 一旦 capture_index 与位次不同（本机就可能），check 会误报「漂移」。
        pnp = int(res.entry.order) if res.entry is not None else int(res.index)
        cap_txt = (f"采集 #{res.index}" if res.capture_index_verified
                   else "采集索引**未实测**")
        if res.how == "identity":
            status = ("一致" if pnp == spec.index
                      else f"漂移 -> 按身份定位到 PnP #{pnp}")
        elif res.how == "port":
            status = ("一致（按端口）" if pnp == spec.index
                      else f"漂移 -> 按端口定位到 PnP #{pnp}")
        elif res.how == "index-fallback":
            status = f"索引兜底 #{res.index}（未确认身份，可能用错）"
        else:
            status = f"手动指定 #{res.index}"
        print(f"[{'一致' if pnp == spec.index else '漂移'}] 「{role}」({tag}) "
              f"{status}（PnP #{pnp}；{cap_txt}）")
        if cap_missing:
            # 索引兜底那条尤其危险：它**本身就是**拿 PnP 位次当采集索引
            # （虽然身份对不上时才会走到，但照样会开错相机）。统一在这里点出来。
            danger = True
            print(f"        [危险] 采集索引未实测（capture_index 为空）："
                  f"按角色名启动会拒绝，不会猜。")
            print(f"        修：python apps/tools/cameras.py identify"
                  f"（或 pin {role} capture-index:<已确认的编号>）")

        for w in res.warnings:
            print(f"        [警告] {w}")

        if cr.is_virtual(spec.name, reg.settings):
            danger = True
            print(f"        [危险] 这个角色绑的是**虚拟摄像头**「{spec.name}」—— "
                  f"它不参与绑定（不是物理设备），请换成真实相机。")

        # 危险：配置里记的那个索引，现在正被**另一台**设备占着
        if spec.identity and spec.index is not None:
            now = by_order.get(spec.index)
            if now is not None and now.identity and now.identity.upper() != spec.identity.upper():
                danger = True
                print(f"        [危险] 索引 #{spec.index} 现在指向的是「{now.name or now.identity}」，"
                      f"不是「{role}」原来那台！若用死索引启动就会用错相机。")
        # 危险：身份对上但设备名不符（同型号换了一台 / 记录过期）
        if spec.name and res.entry is not None and res.entry.name \
                and spec.name.lower() not in res.entry.name.lower():
            danger = True
            print(f"        [危险] 期望设备名「{spec.name}」，实际是「{res.entry.name}」。")

    # 「无关」清单：正常是信息，但"角色和无关指向同一台"属于配置自相矛盾
    if reg.ignored:
        print()
        for spec in reg.ignored:
            who = spec.name or spec.identity or spec.port or "(没记名字)"
            entry = cr.find_ignored_device(spec, devices)
            if entry is not None:
                print(f"[无关] 「{who}」在线 #{entry.order}（自动挑相机会跳过它）")
                clash = cr.role_of_device(reg, entry)
                if clash:
                    danger = True
                    print(f"        [危险] 它同时又是角色「{clash}」—— 配置自相矛盾，"
                          f"请重跑 identify 重新确认。")
            else:
                print(f"[无关] 「{who}」不在线（没插 / 换过口）—— 记录保留，插回来仍然生效")

    if danger:
        if collide:
            print("\n存在 [危险] 项：按上面的 pin 命令把左右分开（不用开相机）；"
                  "或重跑 python apps/tools/cameras.py identify 逐台目视确认。")
        else:
            print("\n存在 [危险] 项：请重跑 python apps/tools/cameras.py identify 重新确认。")
        return 2
    print("\n未发现危险项。若要每次开机都安心，可把这条命令放进启动脚本。")
    return 0


# --------------------------------------------------------------------------- #
# doctor：一次把"能不能跑双目"全查完
# --------------------------------------------------------------------------- #
# 为什么要有它（2026-08 ~ 10 的教训都指向同一件事）：
#
# 这台机器上"相机能不能用"是**浮动**的，而且失败时会以**五六种不同的面孔**出现：
# 打不开 / 能打开但无帧 / 出帧但恒为纯黑 / 只有某个后端行 / 两路分辨率不一致 /
# 配置指向已换口的旧身份。这些我这几轮**一条一条手跑命令去查**，
# 每次都写一段临时 Python —— 按项目规矩（重复 3 遍就固化）该收进工具里。
#
# 与 `check` 的分工：
#   `check`  = 配置 vs 设备（**不开相机**，秒级）—— 查"配置还对不对"
#   `doctor` = **真开相机**，查"现在到底能不能出图、能不能凑成一对"
# 两者都**只报告不改配置**。


# 「双路**同时**取帧」检查（S5，2026-10-31）的默认值。
#
# 为什么单列一组常量：双目是**两台同时**开的工况，与 `identify` 的**逐台串行**
# 不是一回事 —— 这里要同时持有两台相机句柄、各自读若干帧，耗时可以与单台预览叠加。
PAIR_FIRST_FRAME_S = 25.0    # 每台等首帧的上限（慢相机实测 ~24 s 才给第一帧）
PAIR_FRAMES = 15             # 每台读多少帧（够判断"有没有画面"+估帧率，不无限等）
PAIR_READ_BUDGET_S = 8.0     # 每台读帧的**总**预算，到点即收（把十几分钟级卡顿截断）
PAIR_SEARCH_BUDGET_S = 25.0  # 打开时的搜索总预算（坏相机到这里就如实收场）


def _simultaneous_grab_check(
    left_index: int, right_index: int, backend: int, *,
    width: int, height: int,
    frames: int = PAIR_FRAMES,
    first_frame_timeout: float = PAIR_FIRST_FRAME_S,
) -> bool:
    """两台**同时**打开、各自读若干帧 —— 与双目同工况（同一后端 + 同一分辨率）。

    返回 True = 双路同时取帧**失败或分辨率不一致**（调用方据此判 fail）；
    False = 两台能同时出图且实际分辨率一致。全程打印进度与可判定结论。

    ## 为什么必须与 `identify` 分开做（这是本段存在的唯一理由）
    `identify` 是**逐台串行**的：开一台、读完就在 `finally` 里 `release()`，
    同一时刻只有一台相机活着。而双目要的是两台**同时**开着。
    设备级失效（`MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED`）在串行下测不出来，
    只有"两台同时"才复现 —— 这就是 2026-10-31「identify 说两台都好、标定却说
    取不到成对帧」那个"自相矛盾"的来源。详见
    docs/planbooks/2026-10-31_双目标定取帧失败与分辨率档.md §2 / §4.1。
    """
    from sphere_tracker.sources import backend_name, explain_grab_error

    frames = max(1, int(frames))
    bname = backend_name(backend)
    print("\n双路**同时**取帧（双目同工况：同一后端 + 同一分辨率）：")

    if left_index == right_index:
        print(f"    ✘ 左右解析到**同一台**（都是 #{left_index}）—— 配置自相矛盾，"
              f"双目标定必然失败。")
        print("      改法：重跑 `python apps/tools/cameras.py identify`（两台各按一次），"
              "或用 `pin` 按名字绑。")
        return True

    print(f"    正在同时打开 left(#{left_index}) 与 right(#{right_index})…")
    print(f"    （后端 {bname}，请求 {width}x{height}；每台最坏等 ~{first_frame_timeout:.0f}s "
          f"首帧，再各读 {frames} 帧 / {PAIR_READ_BUDGET_S:.0f}s 超时）")

    srcs: dict[str, object] = {}
    stats: dict[str, dict] = {}
    # 两台**同时存活**：先把左开出来（构造里含"等首帧"）并**不释放**，
    # 右紧接着打开 —— 于是右打开期间左仍占着设备句柄，与双目启动一致。
    for role, idx in (("left", left_index), ("right", right_index)):
        t0 = time.perf_counter()
        try:
            srcs[role] = CameraSource(
                index=idx, width=width, height=height, backend=backend,
                optimize=False, search_budget_s=PAIR_SEARCH_BUDGET_S,
                first_frame_timeout_s=first_frame_timeout)
            print(f"      ✔ {role}(#{idx}) 已打开（{time.perf_counter() - t0:.1f}s）")
        except Exception as exc:                          # noqa: BLE001
            stats[role] = {"opened": False, "frames": 0, "w": 0, "h": 0, "fps": 0.0}
            print(f"      ✘ {role}(#{idx}) **打不开**（{time.perf_counter() - t0:.1f}s）："
                  f"{_first_line(exc)}")

    # 各自读帧（**两路都还开着**的时候读）。
    for role in ("left", "right"):
        src = srcs.get(role)
        if src is None:
            continue
        n_ok = 0
        t0 = time.perf_counter()
        for _ in range(frames):
            try:
                ok, frame, _t = src.read()
            except Exception:                             # noqa: BLE001
                ok, frame = False, None
            if ok and frame is not None:
                n_ok += 1
            if time.perf_counter() - t0 > PAIR_READ_BUDGET_S:
                break
        took = time.perf_counter() - t0
        info = getattr(src, "info", None)
        info_fps = float(getattr(info, "fps", 0.0) or 0.0)
        fps = (n_ok / took) if (n_ok and took > 0) else info_fps
        stats[role] = {
            "opened": True, "frames": n_ok,
            "w": int(getattr(info, "width", 0) or 0),
            "h": int(getattr(info, "height", 0) or 0), "fps": fps,
        }

    # 收尾：两台一起释放（无论成败都不留悬空相机）。同样走带超时的版本 ——
    # MSMF 下 release 可能几十秒，诊断命令也不该卡在那儿。
    for src in srcs.values():
        _release_with_timeout(src)

    lstat, rstat = stats["left"], stats["right"]
    print(f"    实读：left(#{left_index}) {lstat['frames']}/{frames} 帧，"
          f"right(#{right_index}) {rstat['frames']}/{frames} 帧")

    if lstat["frames"] > 0 and rstat["frames"] > 0:
        same = (lstat["w"], lstat["h"]) == (rstat["w"], rstat["h"])
        note = (f"左 {lstat['w']}x{lstat['h']} @ {lstat['fps']:.1f} fps，"
                f"右 {rstat['w']}x{rstat['h']} @ {rstat['fps']:.1f} fps")
        if same:
            print(f"    ✅ 两台可同时取帧（{note}，后端 {bname}）")
            return False
        print(f"    ⚠ 两台分辨率不一致（{note}）→ 双目标定会失败，需同一档")
        return True

    # 至少一路 0 帧或打不开 → 失败。
    print("    ❌ 双路同时取帧失败：")
    for role, idx in (("left", left_index), ("right", right_index)):
        st = stats[role]
        if st["frames"] > 0:
            continue
        if not st["opened"]:
            print(f"       · {role}(#{idx}) 在 {bname}@请求{width}x{height} 下**打不开**"
                  f"（构造即失败，内部已按硬件能力档尝试打开，无能力表时逐档回退）")
        else:
            print(f"       · {role}(#{idx}) 在 {bname}@请求{width}x{height} 下 **0 帧**"
                  f"（实读 {st['frames']}/{frames}，实际 {st['w']}x{st['h']}）")
    print("       （两路同时取帧失败最常见的错误码及含义：）")
    for ln in explain_grab_error().splitlines():
        print(f"       {ln}")
    # ⚠ 上面那条「下一步（只做这一条）：拔插」是**单路**场景的建议。
    # 双路同时开失败是另一回事：拔插能重建会话、恢复"单开"，但一双开又失效
    # （2026-11-05 实测：拔插后 bench 单开 1.2–1.6 s 正常，一跑本命令 right 立刻
    # 又报同一个码，且之后单开也一直坏）。所以这里必须**先换口**，否则用户会
    # 陷入"拔插 → 能单开 → 一录双目又死"的循环，永远走不到正解。
    print("       → 双路同时开失败，按这个顺序（**别急着拔插**）：")
    print("         ① 先确认请求的档不高于录制档。本命令默认已用标定里的采集档；")
    print("            若你手动加了 --width/--height，先降回 1920x1080 复测。")
    print("            更高档双开会超出控制器的可用带宽，把会话踢成**持久失效** ——")
    print("            2026-11-05 实测：2560x1440 双开时 right 立刻失效，之后连单开")
    print("            都坏、必须拔插；而同一时刻 1920x1080 双开两台都 1.0-1.1 s 出图。")
    print("         ② 档位已一致仍失败，才换口：换到机身另一个 USB 口（优先后置，")
    print("            别经 HUB / 扩展坞）；换完用 cameras.py list 核对端口号真变了。")
    print("         ③ 最后才物理拔插（它只重建会话，治不了并发/带宽问题）。")
    print("         ④ 若总是同一台坏、另一台一直好：把**两根相机线对调**再测一次。")
    print("            坏的那路跟着相机走 → 相机（固件/线材）的问题；")
    print("            跟着端口走 → 这个 USB 口/链路的问题。这是唯一能定性的实验，")
    print("            比继续拔插或换程序都直接。")
    print("         注：同型号两台同时开是可行的 —— 本机 2026-11-04 14:05 曾以")
    print("            1920x1080 + MSMF 双路录成 302/303 帧，所以别怀疑型号。")
    return True


def cmd_doctor(args) -> int:
    """打开每台相机实测一遍，回答"现在能不能跑双目"。"""
    import tempfile

    from sphere_tracker import camera_registry as cr
    from sphere_tracker.sources import backend_name

    reg = cr.load_registry()
    devices = cr.list_devices()
    want_w, want_h = (args.width, args.height)

    # GenTL 角色**不会**出现在 PnP 枚举里（那是 OpenCV/MSMF 的编号空间），
    # 所以"枚举到 0 台"根本不等于"没插相机"：只接工业相机的机器上，
    # `devices` 恰好永远是空的。以前这里直接 return 1（归因错误），
    # 只有工业相机时整条命令在当前这一行就被判死。
    gentl_roles = [role for role in ("left", "right")
                   if reg.roles.get(role) is not None
                   and reg.roles[role].backend == "gentl"]
    gentl_pair = len(gentl_roles) == 2
    mixed = 0 < len(gentl_roles) < 2

    print("=" * 68)
    print("相机体检（真开相机；只报告，不改配置）")
    print("=" * 68)
    print(f"目标采集档：{want_w}x{want_h}（来自 video_profiles.DEFAULT）")
    if not devices and not gentl_roles:
        print("枚举不到任何相机设备（非 Windows / 注册表不可读 / 真的没插），")
        print("配置里也没有任何 GenTL 角色（config/cameras.json 的 backend=gentl）。")
        print("→ 插好相机后重跑本命令；工业相机要先在「相机设备」里按 serial 绑定。")
        return 1
    if not devices:
        print("OpenCV/PnP 枚举到 0 台 —— 但配置里有 GenTL 角色，下面按 serial 检查。")
        print("（GenTL 设备本来就不在 PnP 表里；别把这一行读成「没插相机」。）")

    exe = Path(sys.executable)
    print(f"\nPython：{exe}")
    if exe.drive.upper() not in ("", "C:"):
        print("    ⚠ 这个 Python 不在 C: 盘。Windows 相机权限在部分机器上会拒绝"
              "非系统盘进程，MSMF/DSHOW 都会报 can't capture by index；"
              "安装器已把内嵌运行时固定到 %LOCALAPPDATA%\\SphereMotion\\runtime。")

    privacy, privacy_text = cr.camera_privacy_status()
    print(f"\n相机隐私：{privacy_text}")
    if privacy == "denied":
        print("    ⚠ 这是系统级拦截，任何相机（含内置）都可能打不开；先修这一项再拔插。")

    # ---- 采集管线级拦截（Frame Server / 平台 DMFT，2026-12-14）----
    # 隐私 Allow、PnP OK 却「任何程序都打不开」时先排除这一项：带 Windows Hello /
    # Studio Effects 的相机被强制走 Frame Server + 平台 DMFT，在虚拟机里常初始化
    # 失败（0x80070490 / 服务超时）。只读报告 + 指路，不在这里改系统。
    pipeline_hits = []
    for d in devices:
        if not d.present or not d.identity:
            continue
        st = cr.camera_uvc_pipeline_status(d.identity)
        if st.platform_dmft:
            pipeline_hits.append((d, st))
    if pipeline_hits:
        print("\n采集管线（Frame Server / 平台 DMFT）：")
        for d, st in pipeline_hits:
            print(f"    #{d.order} {d.name or '(无名字)'}：")
            for line in cr.describe_uvc_pipeline(st):
                print(f"      {line}")

    # 权限状态：判定唯一产地是 apps/privilege.py（完整性级别，不是 whoami 文本）。
    # 工业相机在普通权限下偶发打不开，用户需要一眼看到"是不是这个原因"。
    from apps import privilege

    priv = privilege.current_status()
    print(f"\n权限状态：{priv.summary()}")
    if not priv.is_admin:
        print("    提示：当前为普通权限；如遇工业相机/高权限设备打开异常，"
              "建议用 `run.bat doctor` 或在界面点「管理员重启」。")

    # ---- ① 枚举 ----
    print(f"\n① 枚举到 {len(devices)} 台：")
    for d in devices:
        if cr.is_device_ignored(d, reg):
            mark = "  [无关]"
        elif cr.is_virtual(d.name, reg.settings):
            mark = "  [虚拟,不参与绑定]"
        elif cr.is_avoided(d.name, reg.settings):
            mark = "  [内置/红外,不推荐]"
        else:
            mark = ""
        print(f"    #{d.order}  {d.name or '(无名字)':22} 端口 {d.port or '-'}{mark}")

    # ---- ② 角色解析（不开相机）----
    print("\n② 角色解析：")
    resolved: dict[str, int | None] = {}
    #: GenTL 角色**不走** `resolve_role`（它在 camera_registry.py 里对
    #: backend=gentl **直接抛 RuntimeError**，那条消息是给"想把它当 OpenCV
    #: 编号用"的人看的，不是故障），而是走 `role_health` 按 serial 查在线。
    gentl_state: dict[str, bool] = {}
    fail = False
    for role in ("left", "right"):
        spec = reg.roles.get(role)
        if spec is None:
            print(f"    「{role}」：配置里没有这个角色 → 先跑 identify")
            resolved[role] = None
            fail = True
            continue
        if spec.backend == "gentl":
            # ⚠ 这里**必须**先分流：GenTL 相机没有 OpenCV 采集索引，
            # `resolve_role()` 会抛「不能解析成 OpenCV/MSMF 采集索引」，
            # 然后被下面的 `except RuntimeError` 套上 `describe_moved_device()`
            # 那套"换 USB 口了"的 PnP 文案 —— 工业相机就此被报成"解析失败"。
            resolved[role] = None
            h = cr.role_health(role, reg=reg, devices=devices)
            gentl_state[role] = h.status == "ok"
            if h.status == "ok":
                print(f"    [一致] {role} GenTL serial={spec.serial}  在线"
                      f"（{h.current_name or spec.name or '按 serial 打开'}）")
            else:
                fail = True
                print(f"    [危险] {role} GenTL serial={spec.serial or '(空)'} "
                      f"{h.detail or '不在线'}")
                print("        GenTL 不走 OpenCV 编号：查 MVS 驱动/USB3 线/供电，"
                      "再跑 `python apps/tools/cameras.py check`。")
            continue
        try:
            r = cr.resolve_role(role, reg, devices, interactive=False)
            resolved[role] = r.index
            print(f"    「{role}」-> 采集 #{r.index}（how={r.how}，"
                  f"PnP 位次 #{spec.index}）")
        except cr.CaptureIndexNotVerified as exc:
            # **不拿 PnP 位次去开相机**：这条命令会真的开设备，而猜测的编号
            # 会开到另一台（内置 / 虚拟 / 红外），测出来的结论整个失真。
            # 所以只报告 + 指路，**跳过**这一路的实测。
            resolved[role] = None
            fail = True
            print(f"    「{role}」-> **采集索引未实测**（capture_index 为空），跳过实测：")
            for line in str(exc).splitlines():
                if ("下一步" in line or "identify" in line or " pin " in line
                        or "这台设备" in line):
                    print(f"        {line.strip()}")
        except RuntimeError as exc:
            resolved[role] = None
            fail = True
            print(f"    「{role}」-> **解析失败**：{_first_line(exc)}")
            for line in cr.describe_moved_device(spec, devices, role).splitlines():
                print(line)

    # GenTL 通路的"双路同时取帧"要真开两台工业相机 —— 那不属于本命令
    # 已实现的 OpenCV 实测路径。**明确说"跳过 ≠ 验证过"**，不许让结论
    # 读起来像"已经验过双路了"。
    if mixed:
        print("\n⚠ left/right 只有一路是 GenTL、另一路仍是 OpenCV —— 双目要求")
        print("  两路走**同一套**采集通路（混用会被 pair_source 明确拒绝）。")
        print("  先用「相机设备」把另一路也绑成 gentl（或两路都改回 OpenCV）。")

    # ---- ③ 每台实测：**在唯一可信的后端上**真能出图吗 ----
    #
    # ⚠️ 2026-10-18 修：原来用 `pick_backend_for_device()` 给每个索引单独挑后端 ——
    # 那是错的。`resolved[role]` 是 **PnP 位次**，只有 MSMF 与它一致；
    # 换成 DSHOW 后同一个编号指向**另一台物理相机**（实测 #1=内置、#2=aoni），
    # 于是"实测这一路"其实测的是别的相机，结论整个失真。
    # 现在：**整场只用一个后端**，与 `identify` 同一条纪律。
    from sphere_tracker.sources import INDEX_BACKEND, INDEX_BACKEND_NAME

    probe_backend = INDEX_BACKEND
    if any(resolved.values()):
        print(f"\n③ 逐台实测（后端固定为 **{INDEX_BACKEND_NAME}** —— "
              f"唯一与设备位次一致的后端；判据是「真能出图」）：")
    else:
        print(f"\n③ 逐台实测（{INDEX_BACKEND_NAME}）：没有可实测的 OpenCV 角色 → 跳过")
    usable: dict[str, tuple[int, int, int]] = {}      # role -> (index, api, std)
    for role in ("left", "right"):
        idx = resolved.get(role)
        if idx is None:
            continue
        probe = cr.probe_index(idx, width=want_w, height=want_h,
                               fps=30.0, backend=probe_backend)
        if not probe.ok:
            fail = True
            print(f"    「{role}」#{idx}：**出不了图** —— {probe.error}")
            print(f"       （不换后端试：换后端后 #{idx} 会指到**另一台**相机，"
                  f"测出来的不是这一台）")
            continue
        usable[role] = (idx, probe_backend, int(probe.std))
        print(f"    「{role}」#{idx}：{probe.width}x{probe.height}，"
              f"std {probe.std:.1f} ✅")

    # ---- ④ 两路能不能凑成一对（同后端 + 同分辨率）----
    print(f"\n④ 两路一致性（双目硬要求：**同一个后端 + 同一个分辨率**）：")
    if gentl_pair:
        # 纯 GenTL 配置：分辨率由相机自身 *Max 决定，不归 OpenCV 管 ——
        # 这里**不能**因为 `usable` 空就判 fail（那是把"没走这条路"读成"坏了"）。
        print("    走 GenTL 通路 → OpenCV 分辨率一致性检查**不适用**（跳过）。")
        print("    GenTL 的分辨率一致性在打开后由 stereo/pair_source.py 核对；"
              "本次体检**没有**验证它。")
    elif len(usable) < 2:
        fail = True
        print("    ✘ 不足两路可用，没法组双目。")
    else:
        (li, la, _), (ri, ra, _) = usable["left"], usable["right"]
        if la != ra:
            fail = True
            print(f"    ✘ 两路**后端不同**（left={backend_name(la)} / "
                  f"right={backend_name(ra)}）—— 同一进程混用会挂一路。")
        else:
            print(f"    ✓ 两路同后端（{backend_name(la)}）")
        # 用**临时缓存**做一致性测试，绝不污染真缓存（"缓存把分辨率钉死"
        # 正是踩过的坑：`config/camera_modes.json` 里记着 640x480，
        # 于是显式请求 1920x1080 也被盖过）。
        import sphere_tracker.sources as _src

        saved_cache = _src._MODE_CACHE
        res: dict[str, tuple[int, int] | None] = {}
        try:
            with tempfile.TemporaryDirectory() as td:
                _src._MODE_CACHE = Path(td) / "probe_modes.json"
                for role in ("left", "right"):
                    # ⚠️ 这里也**只测同一个后端**（同一条纪律），不按索引换后端。
                    probe = cr.probe_index(usable[role][0], width=want_w,
                                           height=want_h, fps=30.0,
                                           backend=usable[role][1])
                    res[role] = (probe.width, probe.height) if probe.ok else None
        finally:
            _src._MODE_CACHE = saved_cache
        print(f"    实测分辨率：left={res.get('left')}  right={res.get('right')}")
        if res.get("left") and res.get("left") == res.get("right"):
            print(f"    ✓ 两路一致 {res['left']} —— 满足标定要求")
        else:
            fail = True
            print(f"    ✘ 两路**不一致** —— 标定会直接失败。"
                  f"旧版按请求开流时实测：两台外接相机对请求档不做响应、回报 2560x1440"
                  f"（现在优先按硬件能力直选档位，能力查询不可用才回退逐档）；"
                  f"不一致先查是不是混进了内置/红外。")

    # ---- 双路**同时**取帧（双目同工况；S5，2026-10-31）----
    #
    # 与上面 ③/④ 的区别：③/④ 走 `probe_index`，是**逐台**试开（开一台、读一帧、
    # 立刻 release），同一时刻只有一台相机活着；而双目要的是**两台同时**开着、
    # 同一后端同一分辨率同时取帧。设备级失效（-2147483638 / DEVICE_INVALIDATED）
    # **逐台串行测不出来**，只有"两台同时"才暴露 —— 这就是「identify 说两台都好、
    # 标定却取不到成对帧」那个"自相矛盾"的来源（planbook §2/§4.1）。故补这一段。
    if gentl_pair:
        print("\n双路**同时**取帧（双目同工况）：")
        print("    左右都是 GenTL 角色 → 本命令的 OpenCV 实测路径**不适用**，跳过。")
        print("    ⚠ **跳过 ≠ 验证过**：GenTL 的「两路同时取帧」需要真开两台工业")
        print("      相机，这里没有做。要验它请跑 `run.bat run`（实时）或标定前的")
        print("      取帧实测 —— 它们才会真的同时持有两台相机句柄。")
    elif resolved.get("left") is None or resolved.get("right") is None:
        print("\n双路**同时**取帧（双目同工况）：")
        print("    未配置 left/right 角色（缺一个或没解析出来）→ **跳过**双路同时检查。")
        print("    先跑 `python apps/tools/cameras.py identify` 把左右固定下来。")
    elif _simultaneous_grab_check(
            resolved["left"], resolved["right"], probe_backend,
            width=want_w, height=want_h,
            frames=args.pair_frames, first_frame_timeout=args.pair_timeout):
        fail = True

    # ---- ⑤ 结论（三种，不许混成一句）----
    print("\n" + "=" * 68)
    # 判定顺序：先看"有没有硬件/解析层面的硬故障"（fail），再按**实际可走的
    # 通路**分档。以前只有两句（还能 / 可以），于是"只有工业相机"会被报成
    # 「还不能跑双目」，而真正的原因是它压根不走 OpenCV。
    if fail:
        print("结论：**还不能跑双目。** 按上面 ✘ 那几行的指引处理；")
        if gentl_state:
            print("     GenTL 角色的下一步：查 MVS 驱动 / USB3 线 / 供电，"
                  "再跑 `python apps/tools/cameras.py check`。")
        else:
            print("     换过 USB 口先跑 `identify` 重新确认（InstanceId 里编着端口号）。")
        return 2
    if gentl_pair:
        print("结论：**GenTL 通路可用**（两台工业相机都按 serial 在线）。")
        print("     ⚠ 只验证了「在线」：双路同时取帧**没有**在本次体检里跑过。")
        print("     下一步：`run.bat run` 真开一次，确认真能同时出图；")
        print("             两路分辨率一致后再 `run.bat calibrate`。")
        return 0
    print("结论：**OpenCV 通路可用。** 下一步：")
    print(f"    run.bat precheck      （举棋盘确认两路都看得到）")
    print(f"    run.bat calibrate     （标定；基线核对记得填你量到的中心距）")
    if gentl_state:
        print("     （另有 GenTL 角色在线，但那一路本次**没有**做双路取帧验证。）")
    return 0


def cmd_disable_platform_dmft(args) -> int:
    """显式关闭某台 UVC 相机的「平台 Device-MFT」（Studio Effects / Windows Hello）。

    这是**系统级修改**（写 HKLM 设备注册表 + 重新枚举设备）：需管理员、由用户主动
    运行，`doctor` 只报告不会自动做。适用场景：相机 PnP OK、隐私 Allow，却因
    Frame Server / 平台 DMFT 初始化失败而**任何程序都打不开**（虚拟机常见，
    2026-12-14 真机实测）。可逆：把 `UVC-EnablePlatformDmft` 置回 1 再重新枚举即可。
    """
    from apps import privilege
    from sphere_tracker import camera_registry as cr

    priv = privilege.current_status()
    if not priv.is_admin:
        print("✘ 需要管理员权限（写 HKLM 设备注册表 + 重新枚举设备）。")
        print("  请在管理员终端运行，或走 `run.bat` 的管理员入口。")
        return 1

    devices = cr.list_devices()
    targets = []
    for d in devices:
        if not d.present or not d.identity:
            continue
        if args.index is not None and d.order != args.index:
            continue
        st = cr.camera_uvc_pipeline_status(d.identity)
        if not st.readable:
            continue
        if not st.platform_dmft and not args.force:
            continue
        targets.append((d, st))
    if not targets:
        print("没有可处理的相机：指定编号不存在，或没有启用平台 DMFT 的在线相机。")
        print("（先用 `cameras.py list` 看编号；确需强制处理可加 --force。）")
        return 0

    ok_all = True
    for d, st in targets:
        print(f"\n#{d.order} {d.name or '(无名字)'}：UVC-EnablePlatformDmft 1 -> 0")
        safe = d.identity.replace("'", "''")
        script = (
            "$ErrorActionPreference='Stop';"
            "$dp='HKLM:\\SYSTEM\\CurrentControlSet\\Enum\\" + safe + "\\Device Parameters';"
            "Set-ItemProperty -Path $dp -Name 'UVC-EnablePlatformDmft' -Value 0 -Type DWord;"
            "Write-Output 'set-ok'"
        )
        raw = cr._run_powershell(script, timeout=20.0)
        if not raw or "set-ok" not in raw:
            print(f"    ✘ 写注册表失败：{(raw or '(无输出)').strip()}")
            ok_all = False
            continue
        # 重新枚举**所有在线相机**（彩色 + 红外等同组设备一起），让 usbvideo 重读参数。
        ids = [x.identity for x in devices if x.present and x.identity]
        parts = ["$ErrorActionPreference='SilentlyContinue';"]
        for ident in ids:
            parts.append("Disable-PnpDevice -InstanceId '" + ident.replace("'", "''")
                         + "' -Confirm:$false;")
        parts.append("Start-Sleep -Seconds 2;")
        for ident in ids:
            parts.append("Enable-PnpDevice -InstanceId '" + ident.replace("'", "''")
                         + "' -Confirm:$false;")
        parts.append("Write-Output 'reenum-ok'")
        raw2 = cr._run_powershell("".join(parts), timeout=60.0)
        if raw2 and "reenum-ok" in raw2:
            print("    ✔ 已置 0 并重新枚举设备；现在重试打开相机（doctor / 实时）。")
        else:
            print("    ⚠ 已置 0，但重新枚举可能未完成：请手动禁用再启用该设备或重新插拔。")
        print("    还原：同一路径把 UVC-EnablePlatformDmft 置回 1，再重新枚举设备。")
    return 0 if ok_all else 2


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="摄像头设备管理（列表 / 确认 / 固定 / 标无关 / 检查）",
        epilog="「无关」= 明确标记这台不要用；自动挑相机时会跳过它。",
    )
    sub = p.add_subparsers(dest="cmd")

    pl = sub.add_parser("list", help="列出摄像头设备（默认不开相机）")
    pl.add_argument("--probe", action="store_true", help="真的开一下，报实际分辨率/是否全黑")
    pl.add_argument("--json", action="store_true", help="以 JSON 输出（供脚本消费）")
    pl.add_argument("--max-index", type=int, default=6, help="探测的最大索引（默认 6）")
    pl.set_defaults(func=cmd_list)

    pi = sub.add_parser("identify", help="逐个索引显示画面，确认哪个是左/右/无关")
    pi.add_argument("--indices", default=None, help="只识别这些索引，如 0,2")
    pi.add_argument("--max-index", type=int, default=6, help="没给 --indices 时补探到第几个索引")
    pi.add_argument(
        "--first-frame-timeout", type=positive_seconds, default=PREVIEW_FIRST_FRAME_S,
        help="每台相机等第一帧的上限（秒，默认 30）。"
             "**实测慢相机 ~24s 才有画面，调小会让它在界面上消失**")
    pi.add_argument(
        "--backend", choices=("msmf", "dshow"), default=None,
        help="整场用哪个后端。**默认 msmf** —— 只有它与系统设备列表的顺序一致；"
             "dshow 会整体错位，用它识别可能把标签贴到别的相机上")
    pi.set_defaults(func=cmd_identify)

    pp = sub.add_parser("pin", help="非交互地把某角色固定到某设备")
    pp.add_argument("role", help="角色名，如 left / right / main")
    pp.add_argument("value",
                    help="0 | port:Port_#0001.Hub_#0003 | id:USB\\... | name:<名字片段> "
                         "| serial:DB0448677（GenTL/Hikrobot 相机按序列号绑定，"
                         "没有 OpenCV 编号，用 list 的 GenTL 段查 serial） "
                         "| capture-index:N（已确认的采集索引，只对已有角色生效；"
                         "PnP 位次与采集索引不是一回事）")
    pp.set_defaults(func=cmd_pin)

    pig = sub.add_parser("ignore", help="把某台相机标为「无关」（自动挑相机时跳过）")
    pig.add_argument("value", help="0 | port:Port_#0001.Hub_#0003 | id:USB\\... | name:<名字片段>")
    pig.set_defaults(func=cmd_ignore)

    pu = sub.add_parser("unignore", help="取消「无关」标记（单台，或 --all 清空整份清单）")
    pu.add_argument("value", nargs="?", default=None, help="同 ignore 的取值；与 --all 二选一")
    pu.add_argument("--all", action="store_true", help="清空整份「无关」清单")
    pu.set_defaults(func=cmd_unignore)

    pg = sub.add_parser("ignored", help="列出当前「无关」清单（并标注在不在线）")
    pg.set_defaults(func=cmd_ignored)

    pc = sub.add_parser("check", help="比对配置与当前设备：有没有漂移/被占用")
    pc.set_defaults(func=cmd_check)

    ppr = sub.add_parser(
        "probe", help="真的开一次：逐后端 × 逐编号报「能不能出图」（只诊断，不绑角色）")
    ppr.add_argument("--max-index", type=int, default=3, help="探测到第几个编号（默认 3）")
    ppr.add_argument("--backends", choices=("both", "msmf", "dshow"), default="both",
                     help="探测哪些后端（默认 both）")
    ppr.set_defaults(func=cmd_probe)

    pm = sub.add_parser(
        "modes",
        help="默认只读硬件原生能力（秒级）；--probe 才逐档真开实测帧率"
             "（都只报告，不写 config 与 camera_modes.json）")
    pm.add_argument("--probe", action="store_true",
                    help="显式逐档真开测实际分辨率/帧率（旧行为，慢相机每档 6-24s）")
    pm.add_argument("--left", default="left",
                    help="左角色名（默认 left；按 capture_index 打开，未实测会拒绝）")
    pm.add_argument("--right", default="right",
                    help="右角色名（默认 right；给空串可只测左）")
    pm.add_argument("--indices", default=None,
                    help="显式采集编号，如 0,1（覆盖 --left/--right；编号是**后端自己的**）")
    pm.add_argument("--max-index", type=int, default=6,
                    help="--indices 没给时补探到第几个编号（默认 6）")
    pm.add_argument("--modes", default=None,
                    help="请求档，如 2560x1440,1920x1080；默认 video_profiles.probe_order(None)")
    pm.add_argument("--fps", default=None,
                    help="请求帧率，如 24,30；默认不限定（按 30 请求并实测实际值）")
    pm.add_argument("--backend", choices=("msmf", "dshow"), default="msmf",
                    help="整场用哪个后端（默认 msmf；不按索引换后端）")
    pm.add_argument("--sample", type=positive_seconds, default=0.6,
                    help="每档测帧率的采样窗口（秒，默认 0.6）")
    pm.add_argument("--first-frame-timeout", type=positive_seconds,
                    default=PREVIEW_FIRST_FRAME_S,
                    help=f"每档等首帧上限（秒，默认 {PREVIEW_FIRST_FRAME_S:.0f}）")
    pm.add_argument("--json", action="store_true",
                    help="以 JSON 输出（最后一行；供界面解析）")
    pm.set_defaults(func=cmd_modes)

    pa = sub.add_parser(
        "autobind",
        help="自动绑定左右：serial 锚点 + 排除法 + 画面指纹映射 OpenCV 索引"
             "（成功才写 config/cameras.json）")
    pa.add_argument("--left-serial", default="",
                    help="left 的 USB 父设备序列号（默认读配置/自动取唯一带 serial 的那台）")
    pa.add_argument("--right-serial", default="",
                    help="right 的序列号（可选；默认用排除法）")
    pa.add_argument("--width", type=int, default=1920, help="参考/扫描宽度（默认 1920）")
    pa.add_argument("--height", type=int, default=1080, help="参考/扫描高度（默认 1080）")
    pa.add_argument("--max-index", type=int, default=4,
                    help="扫描 OpenCV 索引 0..N（默认 4）")
    pa.add_argument("--no-opencv", action="store_true",
                    help="只做 serial 角色绑定，不打开相机扫 OpenCV 索引")
    pa.add_argument("--dry-run", action="store_true", help="只报告，不写配置")
    pa.add_argument("--json", action="store_true", help="最后一行输出 JSON")
    pa.set_defaults(func=cmd_autobind)

    pb = sub.add_parser(
        "bench",
        help="**逐台单独**打开计时：判断「某台慢」是它自己慢还是被前一台拖累")
    pb.add_argument("--indices", default=None,
                    help="只测这些编号，如 0,1；默认测枚举到的全部")
    pb.add_argument("--max-index", type=int, default=3,
                    help="没给 --indices 时补探到第几个编号（默认 3）")
    pb.add_argument("--repeat", type=int, default=2,
                    help="每台重复几次（默认 2，取中位）")
    pb.add_argument("--timeout", type=positive_seconds,
                    default=PREVIEW_FIRST_FRAME_S,
                    help=f"单次等首帧上限（秒，默认 {PREVIEW_FIRST_FRAME_S:.0f}）")
    pb.add_argument("--slow", type=float, default=8.0,
                    help="超过这么多秒就算「明显慢」（默认 8）")
    pb.add_argument("--backend", choices=("msmf", "dshow"), default="msmf",
                    help="用哪个后端（默认 msmf：只有它与系统设备列表顺序一致）")
    pb.set_defaults(func=cmd_bench)

    pd = sub.add_parser(
        "doctor", help="**真开相机**体检一遍：现在能不能跑双目（只报告，不改配置）")
    # ⚠ 默认档必须是「这套装置实际会用的档」，不是相机最高档 2560x1440。
    #
    # 2560x1440 双开失败会把那一路的 MSMF 会话踢成持久失效，用户必须先
    # 物理拔插才能继续（2026-11-05 实测）；1920x1080 才是稳定档。
    #
    # 采集档是**装置档案的属性**（RigProfile.width/height），不是标定文件里
    # capture_size 的属性：档案配了 calibration_path 但还没标定时，那份标定
    # json 尚不存在，从标定读会读不到、然后静默回落到 2560，正好踩上面的坑。
    # 所以这里从激活装置档案取宽高，没填就用 apps/_common 的 1080 安全档，
    # 并把来源写进 --help 的说明，不谎称"标定记录 / 与录制同档 / 相机最高档"。
    from apps._common import capture_size_from_profile
    from stereo.profiles import get_active

    try:
        _prof = get_active()
    except Exception as exc:                             # noqa: BLE001 —— 档案坏了不许让 CLI 起不来
        _prof = None
        _why = f"（装置档案读不了：{exc}；已用安全档）"
    else:
        _why = ""
    dflt_w, dflt_h, dflt_note = capture_size_from_profile(_prof)
    dflt_note += _why

    pd.add_argument("--width", type=int, default=dflt_w,
                    help=f"目标宽度（默认{dflt_note}）")
    pd.add_argument("--height", type=int, default=dflt_h,
                    help=f"目标高度（默认{dflt_note}）")
    pd.add_argument(
        "--pair-timeout", type=positive_seconds, default=PAIR_FIRST_FRAME_S,
        help=f"双路同时取帧检查里每台等首帧的上限（秒，默认 {PAIR_FIRST_FRAME_S:.0f}）")
    pd.add_argument(
        "--pair-frames", type=int, default=PAIR_FRAMES,
        help=f"双路同时取帧检查里每台读多少帧（默认 {PAIR_FRAMES}）")
    pd.set_defaults(func=cmd_doctor)

    pf = sub.add_parser(
        "disable-platform-dmft",
        help="显式关闭某相机的平台 Device-MFT（Studio Effects/Hello）：虚拟机里它常导致"
             "任何程序都打不开相机。系统级修改，需管理员，可逆")
    pf.add_argument("--index", type=int, default=None,
                    help="只处理这个编号（cameras.py list 的 #N）；缺省处理所有启用平台 DMFT 的在线相机")
    pf.add_argument("--force", action="store_true",
                    help="即使未检测到平台 DMFT 也强制置 0（谨慎）")
    pf.set_defaults(func=cmd_disable_platform_dmft)
    return p


def main() -> int:
    from apps._common import ensure_utf8_stdio
    ensure_utf8_stdio()
    quiet_repeated_grab_warnings()
    p = build_parser()
    args = p.parse_args()
    if not getattr(args, "cmd", None):
        p.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
