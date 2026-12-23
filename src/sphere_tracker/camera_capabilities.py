"""相机「能力参数驱动」只读查询 + 确定性选档。

## 为什么要有它

旧路径打开/切档相机靠盲目枚举 `CANDIDATE_MODES` / `video_profiles.probe_order`，
每个候选都 `cv2.VideoCapture` 重开一次。MSMF 实测单次 6–24 s，全轮 10–150 s，
而且绝大多数候选是硬件根本不支持的档位 —— 慢，且慢得没有理由。

硬件其实知道自己支持什么：Windows UVC 的 ``MF GetNativeMediaType``、
工业相机的 GenICam ``NodeMap`` 都能**只读**问出来（毫秒级，不开流、不等首帧）。
本模块先把能力查出来，再用纯函数 ``choose_best_mode`` 一次选定档位；
只有「硬件虚报帧率」或「非 Windows / 无能力查询」时才回旧路径做受控兜底。

## 边界

- 查询失败**不炸主链**：一律返回 `None`，调用方（``sources.CameraSource``）
  保留原有 `probe_order` 队列语义；
- 只匹配**一个**设备才查；0 台 / 多台 / 非 Windows 都返回 `None`，绝不猜设备；
- 纯函数 ``choose_best_mode`` / ``fallback_modes_below`` 不 import cv2 / MF /
  Harvesters，可在无相机环境里单测；重依赖全部**延迟导入**（也避开
  ``sources → camera_capabilities → mf_camera → sources`` 的循环导入）。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Sequence

from .video_profiles import DEFAULT_FPS

__all__ = [
    "AUTO_MIN_PAIR_FPS",
    "CameraCapabilities",
    "NativeMode",
    "choose_best_mode",
    "clear_capability_cache",
    "fallback_modes_below",
    "query_gentl_capabilities",
    "query_usb_capabilities",
    "shared_hardware_modes",
]

#: 成对帧率下限（DEFAULT_FPS * 0.6）。**单点**在这里：双目 `pair_source` 也
#: 从这里 import，不再各自写一遍同一个数（一个事实只写一处）。
AUTO_MIN_PAIR_FPS = DEFAULT_FPS * 0.6


@dataclass(frozen=True)
class NativeMode:
    """硬件真实存在的一个档位（不是猜出来的候选）。"""

    width: int
    height: int
    fps: float
    pixel_format: str
    compressed: bool

    def label(self) -> str:
        """``"1920x1080@30 MJPG"`` —— 日志/界面统一用这一种格式。"""
        return (f"{int(self.width)}x{int(self.height)}@{self.fps:g} "
                f"{self.pixel_format}")


@dataclass(frozen=True)
class CameraCapabilities:
    """一台相机的只读能力快照。

    ``source`` 是能力来源（``"mf"`` / ``"gentl"``），``backend`` 是打开它时
    该用的后端名（``"MSMF"`` / ``"GenTL"``）；``device_id`` 用于写进模式缓存
    做身份校验，避免换相机后沿用上一台的档位。
    """

    device_id: str
    name: str
    backend: str
    modes: tuple[NativeMode, ...]
    source: str
    exposure_range: tuple[float, float] | None = None
    gain_range: tuple[float, float] | None = None


#: 压缩优先序：MJPG > NV12 > YUY2 > RGB32（保护 USB 2.0 带宽）。
#: 与 ``mf_camera._SUBTYPE_PRIORITY`` 同源，但这里用 FourCC 文本，
#: 这样 GenTL 和 MF 两条链走同一套判据，不各写一份。
_FORMAT_PRIORITY = {"MJPG": 0, "NV12": 1, "YUY2": 2, "RGB32": 3}
_UNKNOWN_PRIORITY = 4

#: 判定「高带宽、需要优先压缩」的分辨率阈值（720p）。
_COMPRESSION_PIXELS = 1280 * 720


def _fmt_rank(mode: NativeMode) -> int:
    fmt = str(mode.pixel_format or "").strip().upper()
    if mode.compressed or fmt == "MJPG":
        return 0
    return _FORMAT_PRIORITY.get(fmt, _UNKNOWN_PRIORITY)


def choose_best_mode(
    modes: Sequence[NativeMode],
    req_w: int,
    req_h: int,
    target_fps: float = 30.0,
    *,
    dual_usb: bool = False,
    prefer_compressed: bool = True,
) -> NativeMode | None:
    """从**硬件真实档位**里一次选最合适的，纯函数、无玄学、可预测。

    判据严格按下面的顺序收敛；每一步都是「过滤」而不是「打分」，所以
    同样输入永远给同样输出，也不会出现"分数接近就随便挑"的漂移。

    1. 过滤非法档（宽/高/帧率非正）；空列表返回 ``None``；
    2. 有精确 ``(req_w, req_h)`` 就只在精确档里选；否则按像素面积、再按
       长宽比找最接近的候选集合；``req_w<=0 or req_h<=0`` 时取最高分辨率；
    3. 达到 ``fps >= target_fps * 0.9`` 的优先（不达标靠后）；
    4. ``prefer_compressed`` 为真且（``dual_usb`` 或 分辨率 ≥ 1280×720）时，
       按 ``MJPG > NV12 > YUY2 > RGB32`` 优先压缩格式，保护 USB 带宽；
    5. 最后取帧率更高者（同级再按像素大、格式名排序，保证确定性）。

    ``dual_usb=True`` 是给双目共用一条 USB 总线的场景：即使分辨率不到
    720p，也要严格优先压缩格式，否则两路一起掉帧。
    """
    valid = [m for m in modes
             if m.width > 0 and m.height > 0 and float(m.fps) > 0]
    if not valid:
        return None

    rw, rh = int(req_w), int(req_h)
    if rw > 0 and rh > 0:
        exact = [m for m in valid if (m.width, m.height) == (rw, rh)]
        if exact:
            pool = exact
        else:
            target_px = rw * rh
            best_dpx = min(abs(m.width * m.height - target_px) for m in valid)
            pool = [m for m in valid
                    if abs(m.width * m.height - target_px) == best_dpx]
            if len(pool) > 1:
                target_ar = rw / rh
                best_dar = min(abs(m.width / m.height - target_ar)
                               for m in pool)
                pool = [m for m in pool
                        if abs(m.width / m.height - target_ar) == best_dar]
    else:
        # 用户没指定档：按"高分辨率优先"理解，不给一个写死的默认档限制死。
        max_px = max(m.width * m.height for m in valid)
        pool = [m for m in valid if m.width * m.height == max_px]

    tgt = float(target_fps or 0.0)
    if tgt > 0:
        meets = [m for m in pool if float(m.fps) >= tgt * 0.9]
        if meets:
            pool = meets

    if prefer_compressed and (
            dual_usb
            or any(m.width * m.height >= _COMPRESSION_PIXELS for m in pool)):
        best_rank = min(_fmt_rank(m) for m in pool)
        pool = [m for m in pool if _fmt_rank(m) == best_rank]

    pool.sort(key=lambda m: (-float(m.fps), -(m.width * m.height),
                             m.pixel_format, m.width, m.height))
    return pool[0]


def fallback_modes_below(
    modes: Sequence[NativeMode],
    current: tuple[int, int],
    *,
    target_fps: float = 30.0,
) -> list[NativeMode]:
    """按分辨率由大到小给出**硬件真实存在**的下一档列表。

    取代盲目试 ``CANDIDATE_MODES``：只返回确实比当前档小、且硬件报告过的
    档位。``target_fps`` 只用于同分辨率时的排序（达标档排前），不用于过滤
    —— 真机可能虚报帧率，过滤掉会让兜底无档可退。
    """
    cw, ch = int(current[0]), int(current[1])
    cur_px = cw * ch
    tgt = float(target_fps or 0.0)
    below = [m for m in modes
             if m.width > 0 and m.height > 0 and m.width * m.height < cur_px]
    below.sort(key=lambda m: (-(m.width * m.height),
                              -min(float(m.fps), tgt),
                              -float(m.fps),
                              m.pixel_format, m.width, m.height))
    return below


def shared_hardware_modes(
    left_modes: Sequence[NativeMode],
    right_modes: Sequence[NativeMode],
    *,
    target_fps: float = AUTO_MIN_PAIR_FPS,
    max_pixels: int = 1920 * 1080,
) -> list[tuple[int, int]]:
    """左右两路**硬件共同支持**的档位交集（纯函数，不开流、不猜档）。

    供双目自适应协商取代盲目的 `video_profiles.probe_order(None)`：那串候选
    从 4K 一路降到原生档，每一档都要成对开关两次流、短测帧率，MSMF 实测
    6–24 s/次。硬件其实已经把"自己支持什么"告诉了我们，这里只做交集。

    判据（全部是过滤/排序，无玄学、可预测）：

    1. 先按 `(w, h)` 去重，每一路每档各挑一个代表模式（`choose_best_mode`
       的精确档语义：压缩格式优先、帧率达标优先）；
    2. 只保留**两路都存在**的 `(w, h)`；任一路为空 → 返回 `[]`；
    3. 双 USB 场景避开 "> 1080p 且不是两路都压缩"的卡死档（`max_pixels`）；
    4. 达标帧率优先，再按像素由高到低排序（同像素时压缩档排前）。

    返回的列表直接喂给 `CameraPairReader._negotiate()` 当候选队列；空列表
    由调用方平滑回退到原 `probe_order(None)`（例如单测 `_StubReader`）。
    """
    def _by_size(modes: Sequence[NativeMode]) -> dict[tuple[int, int], NativeMode]:
        out: dict[tuple[int, int], NativeMode] = {}
        for m in modes:
            if m.width <= 0 or m.height <= 0 or float(m.fps) <= 0:
                continue
            key = (int(m.width), int(m.height))
            best = out.get(key)
            if best is None:
                out[key] = m
                continue
            # 同档选"更像双 USB 推荐档"的那个：压缩优先，再比帧率。
            better = (bool(m.compressed) or str(m.pixel_format).upper() == "MJPG",
                      float(m.fps))
            cur = (bool(best.compressed) or str(best.pixel_format).upper() == "MJPG",
                   float(best.fps))
            if better > cur:
                out[key] = m
        return out

    left = _by_size(left_modes)
    right = _by_size(right_modes)
    if not left or not right:
        return []

    tgt = float(target_fps or 0.0)
    shared: list[tuple[tuple[int, int], NativeMode, NativeMode]] = []
    for key in left.keys() & right.keys():
        lm, rm = left[key], right[key]
        pixels = key[0] * key[1]
        if pixels > int(max_pixels) and not (lm.compressed and rm.compressed):
            continue
        shared.append((key, lm, rm))

    def _order(item):
        _key, lm, rm = item
        meets = (float(lm.fps) >= tgt * 0.9 and float(rm.fps) >= tgt * 0.9) if tgt > 0 else True
        compressed = lm.compressed or rm.compressed
        # 先滤"达不到帧率下限"的档（试了也必被 A2 拒，白开两次流），
        # 再按分辨率由高到低；同像素时压缩档排前（双 USB 带宽）。
        return (-int(meets), -(_key[0] * _key[1]), -int(compressed), _key)

    shared.sort(key=_order)
    return [key for key, _lm, _rm in shared]


#: 能力查询进程内缓存 TTL（秒）。查询本身是只读的（MF `GetNativeMediaType`），
#: 但单次 ~0.4–0.6 s；双目协商查完紧接着 `CameraSource.__init__` 又查一遍，
#: 8 秒足够覆盖"协商 → 并行打开"这一段，又不会把换相机/拔插拖太久。
_CAPABILITY_CACHE_TTL_S = 8.0
#: 缓存最多保留多少台设备的结果（防止长时间运行时无限增长）。
_CAPABILITY_CACHE_MAX = 32

_capability_cache_lock = threading.Lock()
#: key -> (expire_monotonic_s, CameraCapabilities)
_capability_cache: dict[tuple, tuple[float, CameraCapabilities]] = {}


def clear_capability_cache() -> None:
    """清空进程内能力查询缓存（单测改桩 / 拔插设备后可立即重新查询）。"""
    with _capability_cache_lock:
        _capability_cache.clear()


def _capability_cache_fingerprint(mf_module, registry_module) -> tuple:
    """把查询所用 helper 的**可调用对象身份**编进缓存 key。

    单测经常直接 monkeypatch `mf_camera.list_native_modes` /
    `camera_registry.list_devices` 等内部函数；如果只按参数缓存，改桩后仍会
    命中旧结果。把模块对象 id 与这些函数的 id 纳入 key，换桩自动失效；
    还原后 id 回到原值，原结果仍可复用（不依赖测试记得清缓存）。
    """
    def _ids(module, names: tuple[str, ...]) -> tuple:
        if module is None:
            return (None,) * len(names)
        return tuple(id(getattr(module, name, None)) for name in names)

    return (
        id(mf_module),
        _ids(mf_module, ("list_native_modes", "find_device", "_enumerate",
                         "list_devices", "_co_init_thread",
                         "parse_symbolic_link")),
        id(registry_module),
        _ids(registry_module, ("list_devices", "windows_devices",
                               "current_platform", "read_windows_pnputil",
                               "device_properties")),
    )


def _prune_capability_cache_locked(now: float) -> None:
    expired = [k for k, (exp, _v) in _capability_cache.items() if exp <= now]
    for key in expired:
        _capability_cache.pop(key, None)


def query_usb_capabilities(
    *, identity: str = "", port: str = "", symbolic_link: str = "",
    index: int | None = None,
) -> CameraCapabilities | None:
    """只读查询 UVC 相机的原生档位；拿不到就返回 `None`（不炸主链）。

    给了 ``index`` 而没给身份时，借助 ``camera_registry.list_devices()`` 按
    ``order == index`` 找对应设备。**只读匹配**：0 台 / 多台 / 不在线 /
    非 Windows 一律返回 `None`，绝不按名字或"第一台"猜设备。

    成功结果带线程安全的短 TTL 进程内缓存（``_CAPABILITY_CACHE_TTL_S``），
    同一 `(index, identity, port, symbolic_link)` 在 TTL 内直接返回同一快照；
    key 还包含内部查询函数的对象 id，monkeypatch 内部 helper 不会拿到旧结果。
    查询失败（None）**不缓存**，避免一次瞬时枚举失败把相机钉死 8 秒。
    """
    ident = str(identity or "").strip()
    prt = str(port or "").strip()
    link = str(symbolic_link or "").strip()
    if not (ident or prt or link) and index is None:
        return None

    try:
        from . import mf_camera
    except Exception:                                        # noqa: BLE001
        return None
    try:
        from . import camera_registry as cr
    except Exception:                                        # noqa: BLE001
        cr = None

    key = (
        int(index) if index is not None else None,
        ident, prt, link,
        _capability_cache_fingerprint(mf_camera, cr),
    )
    ttl = float(_CAPABILITY_CACHE_TTL_S)
    now = time.monotonic()
    with _capability_cache_lock:
        _prune_capability_cache_locked(now)
        hit = _capability_cache.get(key)
        if hit is not None and hit[0] > now:
            return hit[1]

    name = ""
    if not (ident or prt or link):
        if index is None or cr is None:
            return None
        try:
            devs = cr.list_devices()
        except Exception:                                    # noqa: BLE001
            return None
        hits = [d for d in devs if int(d.order) == int(index)]
        # 单设备场景：只有**索引就是 0** 时才允许兜底。注释一直这么写，代码却
        # 漏了 `index == 0` —— 任何幽灵编号（比如已拔掉的 #5）都会拿到唯一那台
        # 真机的能力表，于是诊断把"不存在的相机"描述成成 1080p。
        if len(hits) == 0 and len(devs) == 1 and int(index) == 0:
            hits = list(devs)
        if len(hits) != 1 or not hits[0].present:
            return None
        dev = hits[0]
        ident = str(dev.identity or "").strip()
        prt = str(dev.port or "").strip()
        name = str(dev.name or "").strip()
        if not (ident or prt):
            return None

    try:
        native = mf_camera.list_native_modes(
            identity=ident, port=prt, symbolic_link=link)
    except Exception:                                        # noqa: BLE001
        return None
    if not native:
        return None

    modes = tuple(
        NativeMode(
            width=int(mt.width), height=int(mt.height),
            fps=float(mt.fps),
            pixel_format=str(mt.fourcc or "UNKNOWN"),
            compressed=bool(mt.is_compressed),
        )
        for mt in native
    )
    caps = CameraCapabilities(
        device_id=ident or link or prt
        or (f"index:{index}" if index is not None else ""),
        name=name,
        backend="MSMF",
        modes=modes,
        source="mf",
    )
    if ttl > 0:
        now_saved = time.monotonic()
        with _capability_cache_lock:
            _prune_capability_cache_locked(now_saved)
            _capability_cache[key] = (now_saved + ttl, caps)
            while len(_capability_cache) > _CAPABILITY_CACHE_MAX:
                _capability_cache.pop(next(iter(_capability_cache)))
    return caps


def query_gentl_capabilities(serial: str,
                             cti_path: str = "") -> CameraCapabilities | None:
    """只读查询 GenTL 相机能力（Width/Height/FPS/曝光/增益/PixelFormat）。

    用 ``harvester_camera`` 的 producer/NodeMap 基础设施，但**不调用
    ``ia.start()``**：读完节点就在 `finally` 里 `destroy()` + `reset()`，
    不留持久开启的相机句柄。缺 Harvesters / MVS / 相机未连时优雅返回 `None`。
    """
    serial = str(serial or "").strip()
    if not serial:
        return None

    harvester = None
    ia = None
    try:
        from . import harvester_camera as hc

        harvester, _cti = hc._open_harvester(cti_path)
        try:
            from harvesters.core import ParameterKey, ParameterSet

            xml_path = hc._mvs_xml_path(serial)
            cfg = ParameterSet({
                ParameterKey.REMOTE_DEVICE_SOURCE_XML_FILE_PATH: xml_path,
            })
            with hc._SHARED_LOCK, hc._XML_LOCK:
                previous = hc._XML_OVERRIDE
                hc._XML_OVERRIDE = xml_path
                try:
                    ia = harvester.create(
                        {"serial_number": serial}, config=cfg)
                finally:
                    hc._XML_OVERRIDE = previous
        except Exception:                                    # noqa: BLE001
            return None

        node_map = getattr(getattr(ia, "remote_device", None),
                           "node_map", None)
        if node_map is None:
            return None

        def _node(name: str):
            try:
                return getattr(node_map, name)
            except Exception:                                # noqa: BLE001
                return None

        def _val(name: str, default: float = 0.0) -> float:
            node = _node(name)
            if node is None:
                return float(default)
            try:
                return float(node.value)
            except Exception:                                # noqa: BLE001
                return float(default)

        def _bounds(name: str) -> tuple[float, float, float]:
            node = _node(name)
            if node is None:
                return 0.0, 0.0, 0.0

            def attr(*names: str) -> float:
                for attr_name in names:
                    try:
                        return float(getattr(node, attr_name))
                    except Exception:                        # noqa: BLE001
                        continue
                return 0.0

            return attr("min"), attr("max"), attr("inc", "increment")

        wlo, whi, _winc = _bounds("Width")
        hlo, hhi, _hinc = _bounds("Height")
        flo, fhi, _finc = _bounds("AcquisitionFrameRate")
        cur_fps = _val("AcquisitionFrameRate")
        if flo <= 0:
            flo = cur_fps
        if fhi <= 0:
            fhi = flo or _val("AcquisitionFrameRateMax")
        fps = max(fhi, flo, cur_fps,
                  _val("ResultingFrameRate", cur_fps))
        if fps <= 0:
            fps = 30.0

        pixel_format = ""
        pnode = _node("PixelFormat")
        if pnode is not None:
            try:
                pixel_format = str(pnode.value)
            except Exception:                                # noqa: BLE001
                pass

        modes: list[NativeMode] = []
        if whi > 0 and hhi > 0:
            for w, h in ((int(whi), int(hhi)),
                         (int(wlo or whi), int(hlo or hhi))):
                if w <= 0 or h <= 0:
                    continue
                if any(m.width == w and m.height == h for m in modes):
                    continue
                modes.append(NativeMode(
                    width=w, height=h, fps=fps,
                    pixel_format=pixel_format or "UNKNOWN",
                    compressed=False))
        if not modes:
            return None

        ex_lo, ex_hi, _ = _bounds("ExposureTime")
        gn_lo, gn_hi, _ = _bounds("Gain")
        return CameraCapabilities(
            device_id=f"gentl:{serial}",
            name=serial,
            backend="GenTL",
            modes=tuple(modes),
            source="gentl",
            exposure_range=(ex_lo, ex_hi) if ex_hi > ex_lo else None,
            gain_range=(gn_lo, gn_hi) if gn_hi > gn_lo else None,
        )
    except Exception:                                        # noqa: BLE001
        return None
    finally:
        if ia is not None:
            try:
                ia.destroy()
            except Exception:                                # noqa: BLE001
                pass
        if harvester is not None:
            try:
                harvester.reset()
            except Exception:                                # noqa: BLE001
                pass
