"""Hikrobot / USB3 Vision 相机源 —— 通过 Harvesters + GenTL producer。

这不是 OpenCV 的 ``VideoCapture`` 后端：相机按 **serial** 打开，绝不把
GenTL 设备伪装成 PnP/SMF 编号。缺少 Harvesters 或 MVS GenTL 时只影响
这个后端，UVC 路径保持原样。
"""

from __future__ import annotations

import ctypes
import os
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .sources import SourceInfo, VideoSource

__all__ = [
    "BACKEND_NAME",
    "DEFAULT_CTI_PATH",
    "GentlDevice",
    "HarvesterError",
    "HarvesterSource",
    "default_cti_paths",
    "find_device",
    "list_devices",
    "resolve_cti_path",
]

BACKEND_NAME = "Harvester/GenTL"
DEFAULT_CTI_PATH = Path(
    r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64\MvProducerU3V.cti")

#: ``PixelFormat`` → OpenCV Bayer 转换码。只列本项目会遇到的 8-bit 格式；
#: 其它格式明确报错，不拿一个近似转换糊过去。
#:
#: 注意：OpenCV 的两字母常量按 Bayer 第二行命名，与 GenICam SFNC 按左上 2×2
#: 首行命名正好相反。以前用 ``COLOR_BayerRG2BGR`` 处理 ``BayerRG8`` 会把 R/B
#: 通道完全对调（红色变蓝色）。这里统一用无歧义的四字母 GenICam 同名常量。
_BAYER_TO_BGR = {
    "BayerRG8": cv2.COLOR_BayerRGGB2BGR,  # GenICam RGGB（等价于 OpenCV 旧常量 COLOR_BayerBG2BGR）
    "BayerGB8": cv2.COLOR_BayerGBRG2BGR,  # GenICam GBRG（等价于 OpenCV 旧常量 COLOR_BayerGR2BGR）
    "BayerGR8": cv2.COLOR_BayerGRBG2BGR,  # GenICam GRBG（等价于 OpenCV 旧常量 COLOR_BayerGB2BGR）
    "BayerBG8": cv2.COLOR_BayerBGGR2BGR,  # GenICam BGGR（等价于 OpenCV 旧常量 COLOR_BayerRG2BGR）
}


class HarvesterError(RuntimeError):
    """Harvesters/GenTL 相机不可用的明确错误。"""


@dataclass(frozen=True)
class GentlDevice:
    """一台 GenTL 相机。``index`` 只是本轮枚举位次，不拿去开相机。"""

    index: int
    serial: str = ""
    model: str = ""
    vendor: str = ""
    display_name: str = ""
    tl_type: str = ""
    cti_path: str = ""


def default_cti_paths() -> list[Path]:
    """MVS GenTL producer 的候选路径（只读，不猜设备）。"""
    paths: list[Path] = []
    env = str(os.environ.get("MVS_GENTL_CTI") or "").strip()
    if env:
        paths.append(Path(env))
    paths += [
        DEFAULT_CTI_PATH,
        Path(r"C:\Program Files\MVS\Runtime\Win64_x64\MvProducerU3V.cti"),
        Path(r"C:\Program Files (x86)\MVS\Runtime\Win64_x64\MvProducerU3V.cti"),
    ]
    for folder in str(os.environ.get("GENICAM_GENTL64_PATH") or "").split(os.pathsep):
        folder = folder.strip()
        if folder:
            paths.append(Path(folder) / "MvProducerU3V.cti")
    seen: set[str] = set()
    out: list[Path] = []
    for path in paths:
        key = str(path).lower()
        if key not in seen:
            seen.add(key)
            out.append(path)
    return out


def resolve_cti_path(path: str | Path = "") -> Path:
    """显式路径优先；否则找 MVS 标准安装位置。找不到就明确报错。"""
    candidates = [Path(path)] if str(path or "").strip() else default_cti_paths()
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    where = "\n".join(f"  - {p}" for p in candidates)
    raise HarvesterError(
        "找不到 USB3 Vision 的 GenTL producer（MvProducerU3V.cti）。\n"
        "  先安装 Hikrobot MVS，或用环境变量 MVS_GENTL_CTI 指向 .cti。\n"
        f"  已检查：\n{where}")


def _import_harvester():
    # harvesters/_version.py 在 import 时会 spawn `git rev-parse`，漏了
    # CREATE_NO_WINDOW 就会在 GUI 进程里闪一次黑色终端（sys.modules 缓存后只闪
    # 第一次）。必须在 import harvesters.core **之前**装好兜底 hook。
    # 延迟导入 camera_registry：它在 role_health() 里反过来惰性 import 本模块。
    from .camera_registry import install_no_window_subprocess_default
    install_no_window_subprocess_default()
    try:
        from harvesters.core import Harvester
    except Exception as exc:                                # noqa: BLE001
        raise HarvesterError(
            "缺少 Harvesters/genicam。请先运行：\n"
            "  python -m pip install harvesters\n"
            "还需要安装 Hikrobot MVS 提供 USB3 Vision 驱动与 GenTL producer。"
        ) from exc
    return Harvester


def _patch_genicam_events() -> None:
    """Hikrobot 的 GenTL producer 的 event id 不是 UTF-8，genICam Python
    绑定会在注册事件时抛 UnicodeDecodeError。事件对本项目不是必需的；
    把这类事件降级为 NotImplementedException，Harvester 会按“无事件”继续。
    """
    try:
        import genicam.gentl as g
        from genicam.gentl import NotImplementedException
    except Exception:                                       # noqa: BLE001
        return
    for cls in (g.System, g.Interface, g.Device):
        orig = getattr(cls, "register_event", None)
        if orig is None or getattr(orig, "_sphere_safe", False):
            continue

        def _safe(self, event_id, _orig=orig):
            try:
                return _orig(self, event_id)
            except UnicodeDecodeError as exc:
                raise NotImplementedException(
                    "Hikrobot GenTL event id is not UTF-8; skipped") from exc

        _safe._sphere_safe = True
        try:
            cls.register_event = _safe
        except Exception:                                   # noqa: BLE001
            pass

    # Hikrobot 的 Port.name 也可能是非 UTF-8；XML 已经由 MVS 导出，端口名
    # 只用于 NodeMap 的标识，不应因为编码问题阻断打开。
    try:
        port_cls = g.Port
        orig_name = port_cls.name.fget
        if not getattr(orig_name, "_sphere_safe_name", False):
            def _safe_name(self, _orig=orig_name):
                try:
                    return _orig(self)
                except Exception:                           # noqa: BLE001
                    return "hikrobot-port"

            _safe_name._sphere_safe_name = True
            port_cls.name = property(_safe_name)
    except Exception:                                       # noqa: BLE001
        pass

    # 取帧时 producer 还会在 EventManager.update_event_data 里转换非 UTF-8
    # 元数据；把它当作一次“本次无事件”，让 Harvester 正常重试，而不是
    # 每 3 帧丢 1 帧（实测 526 fps 下会随机 UnicodeDecodeError）。
    try:
        from genicam.gentl import TimeoutException
        for cls in (g.EventManagerNewBuffer, g.EventManagerModule,
                    g.EventManagerRemoteDevice):
            orig = getattr(cls, "update_event_data", None)
            if orig is None or getattr(orig, "_sphere_safe_event", False):
                continue

            def _safe_event(self, timeout, _orig=orig):
                try:
                    return _orig(self, timeout)
                except UnicodeDecodeError as exc:
                    raise TimeoutException(
                        "Hikrobot GenTL event metadata is not UTF-8") from exc

            _safe_event._sphere_safe_event = True
            try:
                cls.update_event_data = _safe_event
            except Exception:                           # noqa: BLE001
                pass
    except Exception:                                   # noqa: BLE001
        pass


_XML_LOCK = threading.Lock()
_XML_OVERRIDE = ""
_XML_PATCHED = False
_SHARED_LOCK = threading.RLock()
_SHARED_H = None
_SHARED_CTI = ""
_SHARED_REFS = 0


def _acquire_harvester(cti_path: str | Path = ""):
    """同一个进程只保留一个 GenTL producer/Harvester。

    Hikrobot MVS producer 不允许在同一个进程里再建第二个 producer 去开另一台
    相机（实测第二台会 ResourceExhausted）。一个 Harvester 可以 create 多个
    ImageAcquirer，所以这里按引用计数共享。
    """
    global _SHARED_H, _SHARED_CTI, _SHARED_REFS
    with _SHARED_LOCK:
        if _SHARED_H is None:
            h, cti = _open_harvester(cti_path)
            _SHARED_H, _SHARED_CTI = h, str(cti)
        _SHARED_REFS += 1
        return _SHARED_H, _SHARED_CTI


def _release_harvester() -> None:
    global _SHARED_H, _SHARED_CTI, _SHARED_REFS
    with _SHARED_LOCK:
        if _SHARED_REFS <= 0:
            return
        _SHARED_REFS -= 1
        if _SHARED_REFS == 0 and _SHARED_H is not None:
            try:
                _SHARED_H.reset()
            except Exception:                               # noqa: BLE001
                pass
            _SHARED_H = None
            _SHARED_CTI = ""


def _patch_harvester_xml() -> None:
    """让 Harvesters 的 Device/RemoteDevice 直接加载 MVS 导出的 XML。

    Hikrobot producer 在 ``Port.url_info_list`` 里返回非 UTF-8 内容，
    genICam 绑定在 Harvester 读取该字段时就抛错；XML 文件可以绕过这一步。
    """
    global _XML_PATCHED
    if _XML_PATCHED:
        return
    try:
        from harvesters.core import Module
    except Exception:                                       # noqa: BLE001
        return
    orig = Module._retrieve_file_path

    def _retrieve(*args, **kwargs):
        if _XML_OVERRIDE and kwargs.get("file_path_to_load") is None:
            return False, _XML_OVERRIDE
        return orig(*args, **kwargs)

    Module._retrieve_file_path = staticmethod(_retrieve)
    _XML_PATCHED = True


_XML_CACHE: dict[str, str] = {}


def _mvs_xml_path(serial: str) -> str:
    """用 MVS SDK 导出相机 XML，绕过 Hikrobot GenTL 的 URL 编码问题。

    Hikrobot 的 ``MvProducerU3V.cti`` 在某些版本里返回的 XML URL 不是 UTF-8，
    genICam Python 绑定读取时会直接 UnicodeDecodeError。MVS SDK 的
    ``MV_XML_GetGenICamXML`` 能稳定拿到原始 XML；把它交给 Harvesters 的
    ``REMOTE_DEVICE_SOURCE_XML_FILE_PATH``，取帧仍然由 Harvesters 完成。
    """
    serial = str(serial or "").strip()
    if serial in _XML_CACHE and Path(_XML_CACHE[serial]).is_file():
        return _XML_CACHE[serial]
    roots = (
        Path(r"C:\Program Files (x86)\MVS\Development\Samples\Python\MvImport"),
        Path(r"C:\Program Files\MVS\Development\Samples\Python\MvImport"),
    )
    imp = next((p for p in roots if p.is_dir()), None)
    if imp is None:
        raise HarvesterError(
            "找不到 MVS Python SDK（MvImport）；需要安装完整 MVS，"
            "不能用 Harvesters 读取该相机的 XML。")
    if str(imp) not in sys.path:
        sys.path.insert(0, str(imp))
    try:
        from MvCameraControl_class import (  # type: ignore
            MV_ACCESS_Exclusive, MV_CC_DEVICE_INFO,
            MV_CC_DEVICE_INFO_LIST, MV_USB_DEVICE, MvCamera)
    except Exception as exc:                                # noqa: BLE001
        raise HarvesterError(f"MVS Python SDK 加载失败：{exc}") from exc

    def text(ch) -> str:
        raw = memoryview(ch).tobytes().split(b"\0", 1)[0]
        for enc in ("utf-8", "gbk", "latin-1"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
        return raw.decode("latin-1", "replace")

    MvCamera.MV_CC_Initialize()
    lst = MV_CC_DEVICE_INFO_LIST()
    ret = MvCamera.MV_CC_EnumDevices(MV_USB_DEVICE, lst)
    if ret != 0:
        raise HarvesterError(f"MVS SDK 枚举失败：0x{ret & 0xffffffff:08x}")
    selected = None
    seen: list[str] = []
    for i in range(lst.nDeviceNum):
        info = ctypes.cast(lst.pDeviceInfo[i],
                           ctypes.POINTER(MV_CC_DEVICE_INFO)).contents
        serial_i = text(info.SpecialInfo.stUsb3VInfo.chSerialNumber)
        if serial_i:
            seen.append(serial_i)
        if serial_i == serial:
            selected = info
            break
    if selected is None:
        # 把**当前枚举到的 serial** 一并说出来（2026-12-02）：只说"找不到
        # serial=DB0448677"分不清三种情况 —— 相机没插 / 插的是另一台 /
        # serial 抄错了。用户看到"0 台"就知道该去查线，看到"有别的号"
        # 就知道该重新绑定。这是照着 `logs/tasks/` 里那条只剩第一行的
        # 报错改的：它让人无从下手。
        if seen:
            listing = "、".join(seen)
            hint = (f"当前枚举到 {len(seen)} 台：{listing}\n"
                    f"  如果那不是你要的那台，去「相机设备」重新按 serial 绑定；"
                    f"如果两台都插着，确认设备档案里的 serial 抄的是对的")
        else:
            hint = ("当前一台 GenTL 设备都没枚举到 ——\n"
                    "  ① 相机 USB 线是否插好、指示灯是否亮（USB3 口优先，别用延长线）；\n"
                    "  ② 是否被别的程序占着（MVS 客户端 / 上一次没退干净的进程）；\n"
                    "  ③ 拔插一次再试（部分机型枚举不到时只能物理重插）")
        raise HarvesterError(
            f"MVS SDK 也找不到 serial={serial}\n  {hint}")
    cam = MvCamera()
    try:
        ret = cam.MV_CC_CreateHandle(selected)
        if ret != 0:
            raise HarvesterError(f"MVS SDK CreateHandle 失败：0x{ret & 0xffffffff:08x}")
        ret = cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
        if ret != 0:
            raise HarvesterError(f"MVS SDK OpenDevice 失败：0x{ret & 0xffffffff:08x}")
        size = ctypes.c_uint(0)
        cam.MV_XML_GetGenICamXML(None, 0, size)
        if size.value <= 0:
            raise HarvesterError(f"MVS SDK 没有返回 XML：serial={serial}")
        buf = (ctypes.c_ubyte * size.value)()
        ret = cam.MV_XML_GetGenICamXML(buf, size.value, size)
        if ret != 0 and not size.value:
            raise HarvesterError(f"MVS SDK 读取 XML 失败：0x{ret & 0xffffffff:08x}")
        out_dir = Path(tempfile.gettempdir()) / "sphere_motion_mvs_xml"
        out_dir.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in serial)
        path = out_dir / f"{safe}.xml"
        path.write_bytes(bytes(buf[:size.value]))
        _XML_CACHE[serial] = str(path)
        return str(path)
    finally:
        try:
            cam.MV_CC_CloseDevice()
        except Exception:                                   # noqa: BLE001
            pass
        try:
            cam.MV_CC_DestroyHandle()
        except Exception:                                   # noqa: BLE001
            pass


def _attr(obj: Any, name: str, default: str = "") -> str:
    try:
        value = getattr(obj, name, None)
        return default if value is None else str(value)
    except Exception:                                       # noqa: BLE001
        return default


def _open_harvester(cti_path: str | Path = ""):
    Harvester = _import_harvester()
    cti = resolve_cti_path(cti_path)
    # MVS 的 GenTL producer 依赖 MVS 运行目录；只 add_file 而不设这个环境变量时，
    # Harvester.update() 会**成功但枚举到 0 台**（实测 2026-11-25）。
    # 这里必须在 add_file 之前设置，并且不改用户已有的值。
    runtime = cti.parent
    common = runtime
    while common.name.casefold() != "mvs" and common.parent != common:
        common = common.parent
    if common.name.casefold() == "mvs":
        os.environ.setdefault("MVCAM_COMMON_RUNENV", str(common))
        cur_path = os.environ.get("PATH", "")
        if str(runtime) not in cur_path.split(os.pathsep):
            os.environ["PATH"] = str(runtime) + os.pathsep + cur_path
    h = Harvester()
    _patch_genicam_events()
    _patch_harvester_xml()
    try:
        h.add_file(str(cti))
        h.update()
    except Exception as exc:                                # noqa: BLE001
        try:
            h.reset()
        except Exception:                                   # noqa: BLE001
            pass
        raise HarvesterError(
            f"MVS GenTL producer 加载失败：{cti}\n"
            f"  {type(exc).__name__}: {exc}") from exc
    return h, cti


def list_devices(cti_path: str | Path = "") -> list[GentlDevice]:
    """枚举 GenTL 相机。没有相机返回空列表；producer/SDK 缺失则抛错。

    若已有共享 Harvester（预览/采集开着），必须复用它：再建第二个 producer
    会让 MVS 的第二台相机枚举失败，设备表就会“刷新一下又消失”。
    """
    global _SHARED_H
    with _SHARED_LOCK:
        if _SHARED_H is not None:
            h, cti, own = _SHARED_H, _SHARED_CTI, False
        else:
            h, cti = _open_harvester(cti_path)
            own = True
    try:
        out: list[GentlDevice] = []
        for i, info in enumerate(list(h.device_info_list)):
            out.append(GentlDevice(
                index=i,
                serial=_attr(info, "serial_number"),
                model=_attr(info, "model"),
                vendor=_attr(info, "vendor"),
                display_name=_attr(info, "display_name"),
                tl_type=_attr(info, "tl_type"),
                cti_path=str(cti),
            ))
        return out
    finally:
        if own:
            try:
                h.reset()
            except Exception:                               # noqa: BLE001
                pass


def find_device(*, serial: str = "", model: str = "", index: int | None = None,
                cti_path: str | Path = "") -> GentlDevice:
    """按 serial（优先）或完整 model 找一台；0/多台都拒绝猜。"""
    devices = list_devices(cti_path)
    if index is not None:
        try:
            return devices[int(index)]
        except (IndexError, TypeError, ValueError) as exc:
            raise HarvesterError(f"没有第 {index} 台 GenTL 相机（共 {len(devices)} 台）") from exc
    serial = str(serial or "").strip()
    model = str(model or "").strip()
    if serial:
        hits = [d for d in devices if d.serial and d.serial.casefold() == serial.casefold()]
    elif model:
        hits = [d for d in devices if d.model and d.model.casefold() == model.casefold()]
    else:
        raise HarvesterError("按 GenTL 找相机必须给 serial（或完整 model）；不允许猜第一台")
    if not hits:
        raise HarvesterError(
            f"GenTL 相机不在线：serial={serial or '-'} model={model or '-'}\n"
            "  检查 USB3 线/供电、MVS 驱动，随后重新识别。")
    if len(hits) > 1:
        names = ", ".join(f"{d.serial or d.model}@{d.index}" for d in hits)
        raise HarvesterError(f"匹配到多台 GenTL 相机，拒绝猜：{names}")
    return hits[0]


def _convert_frame(data: np.ndarray, data_format: str) -> np.ndarray:
    """把 Harvesters component 的数组转成 BGR；未知格式直接报错。"""
    fmt = str(data_format or "")
    arr = np.asarray(data)
    if fmt in _BAYER_TO_BGR:
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        if arr.ndim != 2:
            raise HarvesterError(f"Bayer 帧维度异常：{fmt} shape={arr.shape}")
        return cv2.cvtColor(arr, _BAYER_TO_BGR[fmt])
    if fmt == "Mono8":
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        if arr.ndim != 2:
            raise HarvesterError(f"Mono8 帧维度异常：shape={arr.shape}")
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if fmt == "RGB8":
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise HarvesterError(f"RGB8 帧维度异常：shape={arr.shape}")
        return cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
    if fmt in ("BGR8", "BGR8_Packed"):
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise HarvesterError(f"BGR8 帧维度异常：shape={arr.shape}")
        # buffer 在 with 结束时会被 queue 回驱动，必须 copy 出来再用。
        return np.array(arr[:, :, :3], copy=True)
    raise HarvesterError(
        f"不支持的 GenTL 像素格式 {fmt!r}；请把相机 PixelFormat 设为 "
        "BayerRG8 / Mono8 / RGB8 / BGR8 之一")


#: `_convert_frame()` 真正能转的格式。报错正文与"打开阶段就校验"共用这一份 ——
#: 两处各写一遍必然漂移（一处加了格式、另一处还在老清单里）。
_SUPPORTED_FORMATS: tuple[str, ...] = (
    *sorted(_BAYER_TO_BGR), "Mono8", "RGB8", "BGR8", "BGR8_Packed")


def _format_supported(fmt: str) -> bool:
    """这个 ``PixelFormat`` 我们能转成 BGR 吗？"""
    return str(fmt or "") in _SUPPORTED_FORMATS


def _unsupported_format_note(fmt: str) -> str:
    """"像素格式不支持"的统一说法：**为什么会失败 + 下一步改哪个节点**。

    同一句话有两个用处：`HarvesterSource.rejected`（打开阶段就能看到）与
    `read()` 失败后的 `last_error`。原先它只在 `read()` 的 `except` 里生成、
    然后被吞进一个全仓库无人读的 `last_error` —— 相机配错格式时用户只看到
    "一帧都取不到"，没有任何线索。

    与 ``rejected`` 里其它条目同一风格：**值以节点名开头**（``"PixelFormat: …"``），
    与 ``"Width: 请求 720，相机给 2448…"`` 对齐。
    """
    return (f"PixelFormat: 相机给的是 {fmt or '(读不到)'}，本程序只转 "
            f"{' / '.join(_SUPPORTED_FORMATS)} —— read() 会一直失败；"
            f"先把相机的 PixelFormat 改成其中之一")


class HarvesterSource(VideoSource):
    """一台按 serial 打开的 GenTL 相机。"""

    resolution_fallback = False

    def __init__(
        self,
        serial: str,
        *,
        model: str = "",
        width: int = 0,
        height: int = 0,
        fps: float = 0.0,
        exposure_us: float = 0.0,
        cti_path: str | Path = "",
        timeout_s: float = 1.0,
    ) -> None:
        serial = str(serial or "").strip()
        if not serial:
            raise HarvesterError("GenTL 相机必须给 serial；不允许按枚举序号猜")
        self.serial = serial
        self.model = str(model or "").strip()
        self.cti_path = ""
        self._timeout_s = max(float(timeout_s), 0.1)
        self._exposure_us = max(float(exposure_us or 0.0), 0.0)
        self._h = None
        self._ia = None
        self._closed = False
        self.last_error = ""
        #: 打开阶段**真正设上**的节点：``{"Width": "720", ...}``（节点名→值）。
        self.applied: dict[str, str] = {}
        #: 打开阶段**设不上**的节点：``{"Width": "请求 720，相机给 2448…"}``。
        #:
        #: 为什么必须记：`_node_set()` 失败一律 `return False`，而 6 处调用点
        #: **全部不看返回值** —— "设了 720x300 却拿到全幅"、"设了 100 us 曝光
        #: 却还是 5000 us" 在真机上没有任何提示。这不是日志多不多的问题：
        #: 高帧率（526 fps）完全建立在 ROI + 曝光真的生效之上，静默失效会让
        #: 用户以为"相机就只能这么慢"。
        self.rejected: dict[str, str] = {}
        self.camera_limits: dict[str, Any] = {}
        self.info = SourceInfo(
            kind="camera", width=0, height=0, fps=0.0,
            backend=BACKEND_NAME, path=serial)
        self._open(width=int(width or 0), height=int(height or 0),
                   fps=float(fps or 0.0), cti_path=cti_path)

    # ------------------------------------------------------------------
    def _node(self, name: str):
        try:
            return getattr(self._ia.remote_device.node_map, name)
        except Exception:                                   # noqa: BLE001
            return None

    def _node_get(self, name: str, default: float = 0.0) -> float:
        node = self._node(name)
        if node is None:
            return float(default)
        try:
            return float(node.value)
        except Exception:                                   # noqa: BLE001
            return float(default)

    def _node_set(self, name: str, value: Any) -> bool:
        """写一个相机节点；**返回值语义不变**（bool），只是内部多记一份。

        成功 → ``applied[name] = 值``；失败（节点不存在 / 只读 / 档位不支持）
        → ``rejected[name] = 原因``。调用点照旧可以不看返回值，但
        ``applied``/``rejected`` 会如实反映到底哪些设置真的生效了 ——
        "静默失败"变成"打开后马上能查到"。
        """
        node = self._node(name)
        if node is None:
            self.rejected[name] = (f"{name}: 相机没有这个节点"
                                   "（固件/SFNC 未启用？）—— 该项设置未生效")
            return False
        try:
            node.value = value
        except Exception as exc:                            # noqa: BLE001
            self.rejected[name] = (
                f"{name}: 写入 {value!r} 被相机拒绝（{type(exc).__name__}: {exc}）"
                " —— 该项设置未生效")
            return False
        self.applied[name] = str(value)
        return True

    def _note_rejected(self, name: str, text: str) -> None:
        """追加一条"这项没生效"的说明，**不覆盖** `_node_set()` 已记的原因。"""
        prev = self.rejected.get(name, "")
        self.rejected[name] = f"{prev}；{text}" if prev else text

    def _node_step(self, name: str, default: int = 2) -> int:
        """这个整数节点的步进（``inc``）。

        BayerRG8 的 Width/Height/OffsetX/OffsetY 在 SFNC 里通常是 **2 的倍数**
        （每像素两个字节）。写 719 这种值会被相机以
        ``OutOfRangeException`` 拒绝，而 `_node_set()` 只记一笔 ——
        于是"设了宽高却仍是上一档"又回到静默失效。
        """
        node = self._node(name)
        if node is None:
            return max(1, int(default))
        for attr in ("inc", "increment"):
            try:
                step = int(getattr(node, attr))
            except Exception:                               # noqa: BLE001
                continue
            if step > 0:
                return step
        return max(1, int(default))

    def _align_down(self, value: int, name: str) -> int:
        """向下对齐到节点步进；0 保持 0（偏移的清零是合法请求）。"""
        value = int(value)
        if value <= 0:
            return 0
        step = self._node_step(name)
        return int(value // step * step)

    def _apply_roi(self, *, width: int, height: int) -> tuple[int, int]:
        """按 SFNC 顺序写 ROI，返回实际请求的 ``(宽, 高)``（0 = 用相机最大档）。

        ## 为什么顺序不能改（2026-12-02 用户报"相机锁死在 720×300"）

        GenICam SFNC 要求 ``OffsetX + Width <= WidthMax``、
        ``OffsetY + Height <= HeightMax``；而工业相机的寄存器**在机身 RAM 里
        持久保留**。先开高速档（720×300 / OffsetY=120）再切回全幅时：

        * 旧代码先写 ``Height=540`` —— 此刻 ``OffsetY`` 还是 120，
          ``Height.max`` 只有 420 → `OutOfRangeException`；
        * 异常被 `_node_set()` 吞成一条 rejected，相机**静默留在 720×300**。

        所以顺序固定为：
        ① 先把 ``OffsetX = 0``、``OffsetY = 0``（清掉上一轮的位移）；
        ② 再写 ``Width`` / ``Height``（超出 WidthMax/HeightMax 时钳到最大可读值）；
        ③ 最后写**居中**的 ``OffsetX`` / ``OffsetY``。
        宽高与偏移都按节点步进对齐（BayerRG8 下是偶数）。
        """
        max_w = int(self._node_get("WidthMax", 0))
        max_h = int(self._node_get("HeightMax", 0))
        req_w = max(int(width or 0), 0)
        req_h = max(int(height or 0), 0)
        want_w = req_w if req_w > 0 else max_w
        want_h = req_h if req_h > 0 else max_h

        notes: list[tuple[str, str]] = []
        if max_w > 0 and want_w > max_w:
            notes.append(("Width",
                          f"Width: 请求 {req_w} 超过相机 WidthMax={max_w} —— "
                          f"已钳位到 {max_w}"
                          f"（工业相机按自身能力开，没有 UVC 的 1920×1080 安全档）"))
            want_w = max_w
        if max_h > 0 and want_h > max_h:
            notes.append(("Height",
                          f"Height: 请求 {req_h} 超过相机 HeightMax={max_h} —— "
                          f"已钳位到 {max_h}"))
            want_h = max_h

        step_w = self._node_step("Width")
        step_h = self._node_step("Height")
        if want_w > 0:
            want_w = max(step_w, self._align_down(want_w, "Width"))
        if want_h > 0:
            want_h = max(step_h, self._align_down(want_h, "Height"))
        # 钳位后再对齐一次，保证 ① 步进 ② 不超过上限（上限一般本来就是步进倍数）。
        if max_w > 0:
            want_w = min(want_w, max_w)
        if max_h > 0:
            want_h = min(want_h, max_h)

        # ① 先清零偏移 —— 不清的话 Height.max 会被上一轮的 OffsetY 压小。
        self._node_set("OffsetX", 0)
        self._node_set("OffsetY", 0)
        # ② 再写宽高。
        if want_w > 0:
            self._node_set("Width", want_w)
        if want_h > 0:
            self._node_set("Height", want_h)
        # ③ 最后写居中的偏移（同样按步进对齐，并保证 offset + size <= max）。
        off_x = 0
        off_y = 0
        if max_w > 0 and want_w > 0:
            off_x = max(0, (max_w - want_w) // 2)
            off_x = min(off_x, max(0, max_w - want_w))
            off_x = self._align_down(off_x, "OffsetX")
        if max_h > 0 and want_h > 0:
            off_y = max(0, (max_h - want_h) // 2)
            off_y = min(off_y, max(0, max_h - want_h))
            off_y = self._align_down(off_y, "OffsetY")
        self._node_set("OffsetX", off_x)
        self._node_set("OffsetY", off_y)

        for name, text in notes:
            self._note_rejected(name, text)
        return want_w, want_h

    def _open(self, *, width: int, height: int, fps: float,
              cti_path: str | Path) -> None:
        h, cti = _acquire_harvester(cti_path)
        self._h = h
        self.cti_path = str(cti)
        # 不要再调用 find_device()：它会再建一个 Harvester/GenTL producer；
        # 同一进程里同时挂两个 producer 时 MVS 的第 2 个枚举会返回 0 台。
        # h.create(dict) 本身做 serial 精确匹配，0/多台都会抛错。
        try:
            from harvesters.core import ParameterKey, ParameterSet
            global _XML_OVERRIDE
            with _SHARED_LOCK, _XML_LOCK:
                xml_path = _mvs_xml_path(self.serial)
                cfg = ParameterSet({
                    ParameterKey.REMOTE_DEVICE_SOURCE_XML_FILE_PATH: xml_path,
                })
                previous = _XML_OVERRIDE
                _XML_OVERRIDE = xml_path
                try:
                    self._ia = h.create(
                        {"serial_number": self.serial}, config=cfg)
                finally:
                    _XML_OVERRIDE = previous
        except Exception as exc:                            # noqa: BLE001
            self._h = None
            _release_harvester()
            raise HarvesterError(
                f"打开 GenTL 相机失败：serial={self.serial}\n"
                f"  {type(exc).__name__}: {exc}") from exc

        # 先固定 8-bit Bayer/Mono 的像素格式；不支持就保留相机默认值。
        self._node_set("PixelFormat", "BayerRG8")

        max_w = int(self._node_get("WidthMax", 0))
        max_h = int(self._node_get("HeightMax", 0))
        # ROI 的顺序、钳位与步进对齐都在 `_apply_roi()` 里（含 SFNC 的
        # OffsetY + Height <= HeightMax 约束）—— 这里不再各写一份。
        self._apply_roi(width=width, height=height)

        # 高帧率必须同时满足"帧率上限"和"曝光时间"：720x540 下 5000 us
        # 曝光只能到约 195 fps，显式给 100 us 才能到约 526 fps。
        if self._exposure_us > 0:
            self._node_set("ExposureAuto", "Off")
            self._node_set("ExposureTime", float(self._exposure_us))

        # 0/负 fps = 相机最高帧率；正数 = 上限，但仍不能超过相机 max。
        # MVS 5.1.1 没有可读的 `AcquisitionFrameRateMax`；`AcquisitionFrameRate`
        # 的当前值就是相机当前配置的上限。不要用节点 `.max`（它是 100000 的
        # 通用上限，写进去反而会让相机回落）。
        max_fps = self._node_get("AcquisitionFrameRateMax", 0.0)
        if max_fps <= 0:
            max_fps = self._node_get("AcquisitionFrameRate", 0.0)
        if fps > 0:
            target = min(float(fps), max_fps) if max_fps > 0 else float(fps)
            self._node_set("AcquisitionFrameRateEnable", True)
            self._node_set("AcquisitionFrameRate", target)
        elif max_fps > 0:
            # 不关 enable（关掉会回到相机固件的自由跑默认值，实测只有约
            # 195 fps）；显式设到最大值，720x540 实测可到约 526 fps。
            self._node_set("AcquisitionFrameRateEnable", True)
            self._node_set("AcquisitionFrameRate", max_fps)
        else:
            self._node_set("AcquisitionFrameRateEnable", False)

        try:
            self._ia.start()
        except Exception as exc:                            # noqa: BLE001
            self.release()
            raise HarvesterError(
                f"GenTL 相机启动取流失败：serial={self.serial}\n"
                f"  {type(exc).__name__}: {exc}") from exc

        w = int(self._node_get("Width", max_w))
        hgt = int(self._node_get("Height", max_h))
        actual_fps = self._node_get("ResultingFrameRate",
                                    self._node_get("AcquisitionFrameRate", max_fps))
        pixel_format = ""
        node = self._node("PixelFormat")
        if node is not None:
            try:
                pixel_format = str(node.value)
            except Exception:                               # noqa: BLE001
                pixel_format = ""
        # 打开成功后再自查一遍"用户要求的到底生效了没有"：`_node_set()`
        # 失败不影响打开，于是"设了 720x300 却拿到全幅"以前完全无声。
        self._audit_open(req_w=int(width or 0), req_h=int(height or 0),
                         actual_w=w, actual_h=hgt,
                         pixel_format=pixel_format, req_fps=float(fps or 0.0))
        self.camera_limits = {
            "width_max": max_w,
            "height_max": max_h,
            "fps_max": max_fps,
            "actual_fps": actual_fps,
            "pixel_format": pixel_format,
            "exposure_us": self._exposure_us,
            "cti_path": self.cti_path,
            # 设置生效情况的摘要：`applied` 是真正写进去的，`rejected` 是没生效的
            # （含"请求了 ROI 但相机给了另一档"这种**没有异常**的失效）。
            "applied": dict(self.applied),
            "rejected": dict(self.rejected),
        }
        self.info = SourceInfo(
            kind="camera", width=w, height=hgt, fps=actual_fps,
            backend=BACKEND_NAME, path=self.serial)
        if w <= 0 or hgt <= 0:
            # 取流已经 start()，必须先把 acquirer/producer 释放掉再抛：
            # 构造器抛异常后调用方拿不到这个对象，没有第二次机会 release()，
            # 相机（和 _SHARED_REFS）会一直挂到进程退出，重试也打不开。
            self.release()
            raise HarvesterError(
                f"GenTL 相机没有报告有效尺寸：serial={self.serial} "
                f"{w}x{hgt}")

    # ------------------------------------------------------------------
    def _audit_open(self, *, req_w: int, req_h: int,
                    actual_w: int, actual_h: int, pixel_format: str,
                    req_fps: float) -> None:
        """把"请求 ≠ 实际"逐项写进 ``rejected``（**打开阶段就可见**）。

        这些失效都**不会抛异常**，所以只能在打开后比对：
        * 显式要了 ROI（宽高都 > 0）而相机给了另一档 —— 典型是相机不支持
          720x300 这种裁剪档，于是"设了 720x300 却拿到全幅"，记住这句才查得动；
        * 要了曝光时间而 ``ExposureTime`` 没写进去（自动曝光没关/节点只读）；
        * 相机当前像素格式在本程序里转不了 —— 那时 ``read()`` 会一直失败，
          必须现在就说，不能等用户盯着一片黑画面猜。
        """
        def _note(name: str, text: str) -> None:
            """保留 `_node_set()` 已经记下的原因，再补上"实际拿到了什么"。"""
            prev = self.rejected.get(name, "")
            self.rejected[name] = f"{prev}；{text}" if prev else text

        roi_asked = req_w > 0 and req_h > 0
        if roi_asked and actual_w != req_w:
            _note("Width", f"Width: 请求 {req_w}，相机给 {actual_w}"
                           "（相机可能不支持该档）")
        if roi_asked and actual_h != req_h:
            _note("Height", f"Height: 请求 {req_h}，相机给 {actual_h}"
                            "（相机可能不支持该档）")
        if self._exposure_us > 0 and "ExposureTime" not in self.applied:
            actual_us = self._node_get("ExposureTime", 0.0)
            _note("ExposureTime",
                  f"ExposureTime: 请求 {self._exposure_us:g} us，相机当前 "
                  f"{actual_us:g} us —— 曝光没设上（检查 ExposureAuto 是否仍为 On）；"
                  "高帧率会因此上不去")
        if req_fps > 0 and "AcquisitionFrameRate" not in self.applied:
            _note("AcquisitionFrameRate",
                  f"AcquisitionFrameRate: 请求 {req_fps:g} fps 未写入 —— "
                  "相机按自身档位跑")
        if pixel_format and not _format_supported(pixel_format):
            _note("PixelFormat", _unsupported_format_note(pixel_format))

    # ------------------------------------------------------------------
    def read(self) -> tuple[bool, np.ndarray | None, float]:
        """取一帧。失败时**原因一定同时写进** ``last_error``（可读一句话）。

        ⚠️ `read()` 失败的原因过去只落在 `last_error` 里，而全仓库没人读它 ——
        等于"相机一帧都取不到"没有任何解释。调用方（尤其是诊断工具）在拿到
        ``ok is False`` 时必须读 ``last_error``；像素格式不支持这类**配置型**
        失败还会额外记进 `rejected`，好在打开阶段就被看见。
        """
        if self._closed or self._ia is None:
            return False, None, time.perf_counter()
        try:
            with self._ia.fetch(timeout=self._timeout_s) as buffer:
                component = buffer.payload.components[0]
                data = np.asarray(component.data)
                # Harvesters 对 BayerRG8 / Mono8 或展开后的 RGB8/BGR8 可能给一维
                # 数组；用 component 的宽高恢复成 (h, w) 或 (h, w, 3)，再交给 _convert_frame。
                if data.ndim == 1 and component.width > 0 and component.height > 0:
                    h, w = int(component.height), int(component.width)
                    if data.size == h * w * 3:
                        data = data.reshape(h, w, 3)
                    elif data.size == h * w:
                        data = data.reshape(h, w)
                fmt = str(component.data_format or "")
                try:
                    frame = _convert_frame(data, fmt)
                except HarvesterError:
                    # 配置型失败（不是这一帧的抖动）：记进 rejected，
                    # 让打开阶段/`camera_limits` 也能看到，而不是只吞进 last_error。
                    if not _format_supported(fmt):
                        self.rejected["PixelFormat"] = _unsupported_format_note(fmt)
                    raise
                self.last_error = ""
                return True, frame, time.perf_counter()
        except Exception as exc:                           # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False, None, time.perf_counter()

    def release(self) -> None:
        if self._closed:
            return
        self._closed = True
        ia = self._ia
        had_h = self._h is not None
        self._ia = None
        self._h = None
        if ia is not None:
            try:
                ia.stop()
            except Exception:                               # noqa: BLE001
                pass
            try:
                ia.destroy()
            except Exception:                               # noqa: BLE001
                pass
        if had_h:
            _release_harvester()

    def control_report(self) -> dict[str, Any]:
        """与 CameraSource / MFCameraSource 完全同构的 9 键控制报告。"""
        return {
            "width": int(self.info.width),
            "height": int(self.info.height),
            "fps": float(self.info.fps),
            "pixel_format": str(self.applied.get("PixelFormat") or ""),
            "exposure_us": float(self._exposure_us or 0.0),
            "backend": BACKEND_NAME,
            "capability_source": "gentl",
            "applied": dict(self.applied),
            "rejected": dict(self.rejected),
        }

    @property
    def is_live(self) -> bool:
        return True
