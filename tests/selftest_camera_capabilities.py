"""能力查询缓存 / 模式缓存按设备身份命中 自测。

守的两件事
----------
1. **`query_usb_capabilities()` 短 TTL 进程内缓存**：
   - 同一参数 8 秒内第二次调用不重新问后端（MF 只读查询单次 ~0.4–0.6 s，
     双目协商后紧接着 `CameraSource.__init__` 会再查一次，白等 ~1 s）；
   - `clear_capability_cache()` 能显式清空；
   - key 纳入内部 helper 的对象 id：单测 monkeypatch `mf_camera.list_native_modes`
     / `camera_registry.list_devices` 后**不会**拿到旧缓存；
   - TTL 到期后重新查询；失败（None）不缓存。

2. **`config/camera_modes.json` 按稳定 `device_id` 命中**：
   - 保存时同时写 `device:<id>` 与旧 `str(index)`；
   - 相机在 USB 枚举里换号（#0 → #1）后，同一 `device_id` 仍直接命中缓存，
     不重新探测；
   - 旧编号键里带另一个 `device_id` 时仍拒绝沿用（不静默套错相机）；
   - `_drop_mode_cache()` 把编号键与设备键一起作废；
   - 硬件能力直选档打开且实测帧率 ≥ 目标 80% 时，构造阶段就写缓存，
     不走 `optimize_mode()` 的多档降档 sweep。

全程不依赖真相机：monkeypatch 能力查询与 `cv2.VideoCapture`，模式缓存路径
指向临时目录。

    python tests/selftest_camera_capabilities.py
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _check(checks: list[tuple[str, bool]], name: str, ok: bool) -> None:
    checks.append((name, bool(ok)))
    print(f"  [{'通过' if ok else '不达标'}] {name}")


# --------------------------------------------------------------------------
def test_query_cache_ttl_and_invalidation() -> bool:
    """第 1 节：query_usb_capabilities 的 TTL 缓存 + monkeypatch 失效。"""
    print("----- 1. 能力查询：TTL 缓存 / 清空 / 换桩失效 / 到期失效 -----")
    import sphere_tracker.camera_capabilities as cc
    from sphere_tracker import camera_registry as cr
    from sphere_tracker import mf_camera

    checks: list[tuple[str, bool]] = []
    cc.clear_capability_cache()
    _check(checks, "clear_capability_cache 导出在 __all__",
           "clear_capability_cache" in getattr(cc, "__all__", []))

    def _mt(w: int, h: int, fps: float, fourcc: str) -> SimpleNamespace:
        return SimpleNamespace(width=w, height=h, fps=fps,
                               fourcc=fourcc, is_compressed=fourcc == "MJPG")

    modes_a = [_mt(1920, 1080, 30.0, "MJPG"), _mt(1280, 720, 30.0, "NV12")]
    modes_b = [_mt(640, 480, 30.0, "MJPG")]
    calls: list[dict] = []

    def fake_a(**kw):
        calls.append(kw)
        return list(modes_a)

    calls_b: list[dict] = []

    def fake_b(**kw):
        calls_b.append(kw)
        return list(modes_b)

    orig_native = mf_camera.list_native_modes
    orig_ttl = cc._CAPABILITY_CACHE_TTL_S
    try:
        mf_camera.list_native_modes = fake_a
        r1 = cc.query_usb_capabilities(identity=r"USB\FAKE_A")
        r2 = cc.query_usb_capabilities(identity=r"USB\FAKE_A")
        _check(checks, "首次查询解析出能力表（2 档 / device_id）",
               r1 is not None and len(r1.modes) == 2
               and r1.device_id == r"USB\FAKE_A" and r1.backend == "MSMF")
        _check(checks, "TTL 内第二次同参数查询不重新调后端（1 次）",
               len(calls) == 1 and r2 is r1)

        cc.query_usb_capabilities(identity=r"USB\FAKE_B")
        _check(checks, "不同 identity 各占一个缓存键（后端被调 2 次）",
               len(calls) == 2)

        cc.clear_capability_cache()
        cc.query_usb_capabilities(identity=r"USB\FAKE_A")
        _check(checks, "clear_capability_cache() 后重新查询（3 次）",
               len(calls) == 3)

        # 换桩（新的函数对象）→ key 里的 helper id 变了 → 绝不能命中旧结果。
        mf_camera.list_native_modes = fake_b
        rb = cc.query_usb_capabilities(identity=r"USB\FAKE_A")
        _check(checks, "monkeypatch 内部 helper → 自动失效并拿到新结果",
               rb is not None and len(rb.modes) == 1
               and rb.modes[0].width == 640 and len(calls_b) == 1)

        # TTL 到期 → 重新查询。
        cc._CAPABILITY_CACHE_TTL_S = 0.05
        cc.clear_capability_cache()
        cc.query_usb_capabilities(identity=r"USB\FAKE_A")
        time.sleep(0.09)
        cc.query_usb_capabilities(identity=r"USB\FAKE_A")
        _check(checks, "TTL 到期后重新查询（3 次）", len(calls_b) == 3)

        # 失败（空列表 -> None）不缓存：瞬时的失败不该把相机钉住。
        empty_calls = {"n": 0}

        def fake_empty(**kw):
            empty_calls["n"] += 1
            return []

        mf_camera.list_native_modes = fake_empty
        cc.clear_capability_cache()
        cc._CAPABILITY_CACHE_TTL_S = orig_ttl
        e1 = cc.query_usb_capabilities(identity=r"USB\FAKE_EMPTY")
        e2 = cc.query_usb_capabilities(identity=r"USB\FAKE_EMPTY")
        _check(checks, "失败（None）不缓存：两次都重新问后端",
               e1 is None and e2 is None and empty_calls["n"] == 2)

        # index 解析路径：缓存命中时连 list_devices 枚举都省掉。
        dev = SimpleNamespace(order=7, identity=r"USB\IDX7", port="Port_7",
                              name="fake idx cam", present=True)
        dev_calls = {"n": 0}
        native_calls = {"n": 0}

        def fake_devs():
            dev_calls["n"] += 1
            return [dev]

        def fake_native_idx(**kw):
            native_calls["n"] += 1
            return list(modes_a)

        orig_devs = cr.list_devices
        try:
            cr.list_devices = fake_devs
            mf_camera.list_native_modes = fake_native_idx
            cc.clear_capability_cache()
            i1 = cc.query_usb_capabilities(index=7)
            i2 = cc.query_usb_capabilities(index=7)
            _check(checks, "按 index 查询：缓存命中时 list_devices 只调 1 次",
                   i1 is not None and i1.device_id == r"USB\IDX7"
                   and i2 is i1 and dev_calls["n"] == 1
                   and native_calls["n"] == 1)

            # 设备枚举 helper 换桩 → key 变化 → 重新查询。
            def fake_devs2():
                dev_calls["n"] += 1
                return [dev]

            cr.list_devices = fake_devs2
            i3 = cc.query_usb_capabilities(index=7)
            _check(checks, "list_devices 换桩后重新枚举并查询",
                   i3 is not None and dev_calls["n"] == 2
                   and native_calls["n"] == 2)
        finally:
            cr.list_devices = orig_devs
    finally:
        mf_camera.list_native_modes = orig_native
        cc._CAPABILITY_CACHE_TTL_S = orig_ttl
        cc.clear_capability_cache()

    return all(ok for _n, ok in checks)


# --------------------------------------------------------------------------
def test_mode_cache_device_id_and_index_swap() -> bool:
    """第 2 节：camera_modes.json 按 device_id 命中（换索引不失效）+ 快存。"""
    print("----- 2. 模式缓存：device_id 键跨索引命中 / 旧键兼容 / 作废 -----")
    import cv2
    import numpy as np

    import sphere_tracker.camera_capabilities as cc
    from sphere_tracker import sources as src

    checks: list[tuple[str, bool]] = []
    device_id = r"USB\VID_TEST&PID_SWAP\A"
    caps = cc.CameraCapabilities(
        device_id=device_id, name="fake swap cam", backend="MSMF",
        modes=(cc.NativeMode(1920, 1080, 30.0, "MJPG", True),
               cc.NativeMode(1280, 720, 30.0, "MJPG", True)),
        source="mf")

    # 噪声帧：_raw_open / 搜索路径都要求 std > BLACK_FRAME_STD。
    _frame = np.full((48, 64, 3), 128, np.uint8)
    _frame[::4] = 255
    made: list[object] = []

    class _FakeCap:
        def __init__(self, *args) -> None:
            self._wh = (0, 0)
            made.append(self)

        def isOpened(self) -> bool:
            return True

        def set(self, prop, val=None):                       # noqa: ANN001
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                self._wh = (int(val), self._wh[1])
            elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
                self._wh = (self._wh[0], int(val))
            return True

        def get(self, prop):                                 # noqa: ANN001
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return self._wh[0] or 1920
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return self._wh[1] or 1080
            if prop == cv2.CAP_PROP_FPS:
                return 30.0
            return 0.0

        def read(self):
            time.sleep(0.002)            # ~500 fps：远超 target_fps*0.8
            return True, _frame

        def release(self) -> None:
            pass

    def _factory(*args, **_kw):                              # noqa: ANN002, ANN003
        return _FakeCap(*args)

    class _CountingSource(src.CameraSource):
        def __init__(self, *a, **k) -> None:
            self.raw_calls: list[tuple[int, int]] = []
            super().__init__(*a, **k)

        def _raw_open(self, api, width, height):
            self.raw_calls.append((int(width), int(height)))
            return super()._raw_open(api, width, height)

    orig_query = cc.query_usb_capabilities
    orig_vc = src.cv2.VideoCapture
    orig_cache = src._MODE_CACHE
    try:
        with tempfile.TemporaryDirectory(prefix="caps_mode_cache_") as td:
            cache_path = Path(td) / "camera_modes.json"
            src._MODE_CACHE = cache_path
            cc.query_usb_capabilities = (lambda **_k: caps)   # type: ignore[assignment]
            src.cv2.VideoCapture = _factory                   # type: ignore[assignment]
            cc.clear_capability_cache()

            # ---- ① 首次在 #0 打开：能力直选档达标 → 构造阶段直接写缓存 ----
            s0 = _CountingSource(index=0, width=1920, height=1080, fps=30.0,
                                 optimize=True, target_fps=25.0)
            saved = (json.loads(cache_path.read_text(encoding="utf-8"))
                     if cache_path.exists() else {})
            dev_key = src._device_mode_key(device_id)
            e0 = saved.get("0", {})
            ed0 = saved.get(dev_key, {})
            _check(checks, "硬件直选档达标 → 构造阶段直接写缓存（不走 sweep）",
                   s0._cached_hit is False and s0.raw_calls == []
                   and s0.mode_probed is True
                   and float(s0.mode_fps or 0.0) >= 25.0 * 0.8)
            _check(checks, "保存同时写 device:<id> 与旧 str(index) 两个键",
                   path_and_entry_ok(e0, device_id, 1920, 1080)
                   and path_and_entry_ok(ed0, device_id, 1920, 1080))
            s0.release()

            # ---- ② 相机在 USB 枚举里换到 #1：按 device_id 仍命中缓存 ----
            s1 = _CountingSource(index=1, width=1920, height=1080, fps=30.0,
                                 optimize=True, target_fps=25.0)
            _check(checks, "索引从 0 换到 1：同 device_id 仍命中缓存",
                   s1._cached_hit is True
                   and s1.raw_calls == [(1920, 1080)]
                   and int(s1.info.width) == 1920
                   and int(s1.info.height) == 1080)
            s1.release()

            # ---- ③ 旧缓存只有编号键（带匹配 device_id）：仍兼容命中 ----
            cache_path.write_text(json.dumps({
                "5": {"v": 2, "backend": "MSMF", "width": 1920, "height": 1080,
                      "actual_width": 1920, "actual_height": 1080, "fps": 30.0,
                      "device_id": device_id},
            }), encoding="utf-8")
            s5 = _CountingSource(index=5, width=1920, height=1080, fps=30.0,
                                 optimize=True, target_fps=25.0)
            _check(checks, "旧编号键（device_id 一致）回退命中",
                   s5._cached_hit is True
                   and s5.raw_calls == [(1920, 1080)])
            s5.release()

            # ---- ④ 旧编号键属于另一台设备：拒绝沿用 ----
            cache_path.write_text(json.dumps({
                "6": {"v": 2, "backend": "MSMF", "width": 1920, "height": 1080,
                      "actual_width": 1920, "actual_height": 1080, "fps": 30.0,
                      "device_id": r"USB\OTHER_DEVICE"},
            }), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                s6 = _CountingSource(index=6, width=1920, height=1080, fps=30.0,
                                     optimize=True, target_fps=25.0)
            out6 = buf.getvalue()
            _check(checks, "旧编号键属于另一台设备 → 跳过缓存并提示",
                   s6._cached_hit is False and "缓存属于另一台设备" in out6)
            s6.release()

            # ---- ⑤ 作废：编号键与设备键一起删，重复调用幂等 False ----
            cache_path.write_text(json.dumps({
                "1": {"v": 2, "backend": "MSMF", "width": 1920, "height": 1080,
                      "actual_width": 1920, "actual_height": 1080, "fps": 30.0,
                      "device_id": device_id},
                dev_key: {"v": 2, "backend": "MSMF", "width": 1920, "height": 1080,
                          "actual_width": 1920, "actual_height": 1080, "fps": 30.0,
                          "device_id": device_id},
            }), encoding="utf-8")
            dropped = src._drop_mode_cache(1, device_id=device_id)
            left = json.loads(cache_path.read_text(encoding="utf-8"))
            dropped_again = src._drop_mode_cache(1, device_id=device_id)
            _check(checks, "_drop_mode_cache 同时删除编号键与 device 键",
                   dropped is True and "1" not in left and dev_key not in left
                   and dropped_again is False)
    finally:
        cc.query_usb_capabilities = orig_query            # type: ignore[assignment]
        src.cv2.VideoCapture = orig_vc                    # type: ignore[assignment]
        src._MODE_CACHE = orig_cache
        cc.clear_capability_cache()

    return all(ok for _n, ok in checks)


def test_open_latency_invariants() -> bool:
    """第 3 节：首帧预取 / self._fourcc / 无幽灵 640x480 / 2 参数回退 / 阻塞早停。"""
    print("----- 3. 打开延迟与首帧预取不变量（全替身，不开真相机） -----")
    import cv2
    import numpy as np

    import sphere_tracker.camera_capabilities as cc
    from sphere_tracker import sources as src

    checks: list[tuple[str, bool]] = []

    def ck(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))
        print(f"  [{'通过' if ok else '不达标'}] {name}")

    device_id = r"USB\VID_TEST&PID_LAT\1"
    caps = cc.CameraCapabilities(
        device_id=device_id, name="fake latency cam", backend="MSMF",
        modes=(cc.NativeMode(1920, 1080, 30.0, "NV12", False),),
        source="mf")
    noise = np.zeros((48, 64, 3), np.uint8)
    noise[::3] = 255
    orig_query = cc.query_usb_capabilities
    orig_vc = src.cv2.VideoCapture
    orig_cache = src._MODE_CACHE
    try:
        with tempfile.TemporaryDirectory(prefix="caps_latency_") as td:
            src._MODE_CACHE = Path(td) / "camera_modes.json"
            cc.query_usb_capabilities = (lambda **_k: caps)  # type: ignore[assignment]
            cc.clear_capability_cache()

            # ---- ① 3 参数打开带超时 + NV12 写入 + 首帧预取 0 额外 read ----
            made: list[object] = []

            class _Cap:
                def __init__(self, *args) -> None:
                    self.args = args
                    self.sets: list[tuple[int, float]] = []
                    self.reads = 0
                    self._wh = (0, 0)
                    made.append(self)

                def isOpened(self) -> bool:
                    return True

                def set(self, prop, val=None):               # noqa: ANN001
                    self.sets.append((prop, val))
                    if prop == cv2.CAP_PROP_FRAME_WIDTH:
                        self._wh = (int(val), self._wh[1])
                    elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
                        self._wh = (self._wh[0], int(val))
                    return True

                def get(self, prop):                         # noqa: ANN001
                    if prop == cv2.CAP_PROP_FRAME_WIDTH:
                        return self._wh[0] or 1920
                    if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                        return self._wh[1] or 1080
                    if prop == cv2.CAP_PROP_FPS:
                        return 30.0
                    return 0.0

                def read(self):
                    self.reads += 1
                    return True, noise.copy()

                def release(self) -> None:
                    pass

            def _factory(*a, **k):                           # noqa: ANN002, ANN003
                return _Cap(*a)

            src.cv2.VideoCapture = _factory                  # type: ignore[assignment]
            s = src.CameraSource(
                index=0, width=1920, height=1080, fps=30.0,
                backend=cv2.CAP_MSMF, optimize=False,
                first_frame_timeout_s=0.5)
            cap = made[-1]                                   # type: ignore[assignment]
            reads_after_open = int(cap.reads)
            ok1, frame1, _ts1 = s.read()
            ck("构造期校验过的首帧被预取：首次 read() 不再多等一帧 cap.read",
               ok1 and frame1 is not None and int(cap.reads) == reads_after_open)
            ok2, _frame2, _ts2 = s.read()
            ck("预取帧只消费一次（第二次 read() 才真正读设备）",
               ok2 and int(cap.reads) == reads_after_open + 1)
            # 参数 / 属性检查
            vc_args = cap.args
            params = vc_args[2] if len(vc_args) >= 3 else []
            pairs = dict(zip(params[0::2], params[1::2]))
            ck("MSMF 3 参数打开带 OPEN/READ timeout（2000..7000ms）",
               cv2.CAP_PROP_OPEN_TIMEOUT_MSEC in pairs
               and cv2.CAP_PROP_READ_TIMEOUT_MSEC in pairs
               and 2000 <= int(pairs[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC]) <= 7000
               and 2000 <= int(pairs[cv2.CAP_PROP_READ_TIMEOUT_MSEC]) <= 7000)
            set_map = dict(cap.sets)
            ck("硬件能力选档的 NV12 真正写进 FOURCC（不再用局部默认 MJPG）",
               set_map.get(cv2.CAP_PROP_FOURCC)
               == cv2.VideoWriter.fourcc(*"NV12")
               and pairs.get(cv2.CAP_PROP_FOURCC)
               == cv2.VideoWriter.fourcc(*"NV12"))
            ck("宽高 / FPS / BUFFERSIZE 也一并下发",
               set_map.get(cv2.CAP_PROP_FRAME_WIDTH) == 1920
               and set_map.get(cv2.CAP_PROP_FRAME_HEIGHT) == 1080
               and set_map.get(cv2.CAP_PROP_BUFFERSIZE) == 1)
            s.release()
            s._prefetched_frame = noise.copy()
            s._prefetched_ts = 123.0
            s.release()
            ck("release() 清空预取帧（不残留旧帧）",
               s._prefetched_frame is None and s._prefetched_ts == 0.0)

            # ---- ② 2 参数 VideoCapture 回退（旧版 OpenCV / 2 参数替身）----
            made.clear()

            def _two_arg_factory(index, api):                # 故意只收 2 个参数
                return _Cap(index, api)

            src.cv2.VideoCapture = _two_arg_factory          # type: ignore[assignment]
            s2 = src.CameraSource(
                index=0, width=1920, height=1080, fps=30.0,
                backend=cv2.CAP_MSMF, optimize=False,
                first_frame_timeout_s=0.5)
            cap2 = made[-1]                                  # type: ignore[assignment]
            set_map2 = dict(cap2.sets)
            ok_read2, frame2, _t2 = s2.read()
            ck("VideoCapture 3 参数抛 TypeError 时回退 2 参数 + cap.set",
               ok_read2 and frame2 is not None
               and set_map2.get(cv2.CAP_PROP_FOURCC)
               == cv2.VideoWriter.fourcc(*"NV12")
               and set_map2.get(cv2.CAP_PROP_FRAME_WIDTH) == 1920)
            s2.release()

            # ---- ③ 硬件只有 1920x1080：绝不凭空补试 640x480 ----
            made.clear()

            class _NoFrameCap:
                def __init__(self, *args) -> None:
                    self.seen: list[tuple[int, int]] = []
                    self._w = 0
                    self._h = 0
                    self.reads = 0
                    made.append(self)

                def isOpened(self) -> bool:
                    return True

                def set(self, prop, val=None):               # noqa: ANN001
                    if prop == cv2.CAP_PROP_FRAME_WIDTH:
                        self._w = int(val)
                    elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
                        self._h = int(val)
                        self.seen.append((self._w, self._h))
                    return True

                def get(self, prop):                         # noqa: ANN001
                    if prop == cv2.CAP_PROP_FRAME_WIDTH:
                        return self._w or 1920
                    if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                        return self._h or 1080
                    return 30.0

                def read(self):
                    self.reads += 1
                    return False, None

                def release(self) -> None:
                    pass

            src.cv2.VideoCapture = (lambda *a, **k: _NoFrameCap(*a))  # type: ignore[assignment]
            raised = False
            msg_err = ""
            try:
                src.CameraSource(
                    index=0, width=1920, height=1080, fps=30.0,
                    backend=cv2.CAP_MSMF, optimize=False,
                    search_budget_s=5.0, first_frame_timeout_s=0.12)
            except RuntimeError as exc:
                raised = True
                msg_err = str(exc)
            tries = [wh for c in made for wh in c.seen]
            ck("硬件能力表只有 1920x1080 时不再凭空试 640x480",
               raised and len(made) == 1
               and tries == [(1920, 1080)]
               and (640, 480) not in tries)
            ck("retried_mode=None 时错误文案不再谎称试过 640x480",
               "640x480" not in msg_err
               and "硬件能力表无更低原生档" in msg_err
               and "已跳过盲试降档" in msg_err
               and "一帧都拿不到" in msg_err)

            # ---- ③b 能力表有更低原生档（1280x720）：补试并在报错里如实写明 ----
            made.clear()
            caps_low = cc.CameraCapabilities(
                device_id=device_id, name="fake latency cam", backend="MSMF",
                modes=(cc.NativeMode(1920, 1080, 30.0, "NV12", False),
                       cc.NativeMode(1280, 720, 30.0, "NV12", False)),
                source="mf")
            cc.query_usb_capabilities = (lambda **_k: caps_low)  # type: ignore[assignment]
            raised_low = False
            msg_low = ""
            try:
                src.CameraSource(
                    index=0, width=1920, height=1080, fps=30.0,
                    backend=cv2.CAP_MSMF, optimize=False,
                    search_budget_s=5.0, first_frame_timeout_s=0.12)
            except RuntimeError as exc:
                raised_low = True
                msg_low = str(exc)
            low_tries = [wh for c in made for wh in c.seen]
            ck("能力表有更低原生档时补试 1280x720，并在报错里写明该档",
               raised_low and (1280, 720) in low_tries
               and "读 12 次全空，含 1280x720 这一档" in msg_low
               and "640x480" not in msg_low)
            cc.query_usb_capabilities = (lambda **_k: caps)  # type: ignore[assignment]

            # ---- ④ 单次 read 阻塞吃满预算 -> 立即停止冗余读取 ----
            made.clear()

            class _BlockingCap(_NoFrameCap):
                def read(self):
                    self.reads += 1
                    time.sleep(0.22)
                    return False, None

            src.cv2.VideoCapture = (lambda *a, **k: _BlockingCap(*a))  # type: ignore[assignment]
            raised_b = False
            try:
                src.CameraSource(
                    index=0, width=1920, height=1080, fps=30.0,
                    backend=cv2.CAP_MSMF, optimize=False,
                    search_budget_s=5.0, first_frame_timeout_s=0.15)
            except RuntimeError:
                raised_b = True
            ck("单次 cap.read() 阻塞 >= 首帧预算后不再重复空读（只读 1 次）",
               raised_b and len(made) == 1 and made[0].reads == 1)
    finally:
        cc.query_usb_capabilities = orig_query              # type: ignore[assignment]
        src.cv2.VideoCapture = orig_vc                      # type: ignore[assignment]
        src._MODE_CACHE = orig_cache
        cc.clear_capability_cache()

    return all(ok for _n, ok in checks)


def test_mf_read_timeout_watchdog() -> bool:
    """第 4 节：MFCameraSource 看门狗（ReadSample 永久阻塞 -> Shutdown 解阻）。

    用假 `_vt` 模拟真实故障链：ReadSample 一直阻塞，只有
    IMFMediaSource::Shutdown（vtable 12）被调用才返回失败。
    """
    print("----- 4. MFCameraSource read_timeout 看门狗 / Shutdown vtable 12 -----")
    import ctypes
    import threading

    import sphere_tracker.mf_camera as mf
    from sphere_tracker import sources as src

    checks: list[tuple[str, bool]] = []
    fake_dev = mf.MFDevice(0, "fake hang", "link", r"USB\HANG", "port")

    orig_find = mf.find_device
    mf.find_device = lambda **kw: fake_dev                    # type: ignore[assignment]
    try:
        clamped: list[float] = []
        for bad in (-1.0, 0.0, float("nan"), "bad", None):
            s_bad = mf.MFCameraSource(
                identity=r"USB\HANG", read_timeout_s=bad)  # type: ignore[arg-type]
            clamped.append(float(s_bad._read_timeout_s))
        s_good = mf.MFCameraSource(identity=r"USB\HANG", read_timeout_s=0.3)
        ok_clamp = (all(abs(v - 3.0) < 1e-9 for v in clamped)
                    and abs(float(s_good._read_timeout_s) - 0.3) < 1e-9)
    finally:
        mf.find_device = orig_find                            # type: ignore[assignment]
    _check(checks, "read_timeout_s 非法/负数/NaN 回落 3.0，正常值保留", ok_clamp)

    # open_camera_source 把 first_frame_timeout_s 透传成 read_timeout_s。
    orig_mf_cls = mf.MFCameraSource
    seen_kw: dict[str, object] = {}

    class _DummyMF:
        def __init__(self, **kw):                             # noqa: ANN003
            seen_kw.clear()
            seen_kw.update(kw)

    try:
        mf.MFCameraSource = _DummyMF                          # type: ignore[assignment]
        src.open_camera_source(identity=r"USB\FAKE", capture_api="mf",
                               first_frame_timeout_s=0.75)
        forwarded = seen_kw.get("read_timeout_s")
        src.open_camera_source(identity=r"USB\FAKE", capture_api="mf")
        defaulted = seen_kw.get("read_timeout_s")
    finally:
        mf.MFCameraSource = orig_mf_cls                       # type: ignore[assignment]
    _check(checks,
           "open_camera_source 把 first_frame_timeout_s 传给 read_timeout_s"
           "（默认 3.0）",
           forwarded == 0.75 and defaulted == 3.0)

    # ---- 模拟永久阻塞的 ReadSample：只有 Shutdown(vtable 12) 能解阻 ----
    shutdown_evt = threading.Event()
    mf_e_shutdown = ctypes.c_int32(0xC00D3E85).value
    state: dict[str, object] = {
        "reads": 0, "shutdown_calls": 0, "shutdown_this": 0}
    release_counts: dict[int, int] = {}

    def _fake_vt(ptr, index, restype, *argtypes):             # noqa: ANN001, ANN002
        def _call(this, *args):                               # noqa: ANN002
            if index == 33:            # IMFActivate::ActivateObject
                args[1]._obj.value = 0x11
                return 0
            if index == 21:            # SetUINT32
                return 0
            if index == 5:             # GetNativeMediaType
                if int(args[1]) != 0:
                    return -1
                args[2]._obj.value = 0x22
                return 0
            if index == 7:             # SetCurrentMediaType
                return 0
            if index == 9:             # ReadSample：卡住直到 Shutdown 被调用
                state["reads"] = int(state["reads"]) + 1
                shutdown_evt.wait(5.0)
                return mf_e_shutdown
            if index == 12:            # IMFMediaSource::Shutdown
                state["shutdown_calls"] = int(state["shutdown_calls"]) + 1
                state["shutdown_this"] = int(getattr(this, "value", this) or 0)
                shutdown_evt.set()
                return 0
            return 0
        return _call

    def _fake_release(ptr) -> None:                            # noqa: ANN001
        key = int(getattr(ptr, "value", ptr) or 0)
        if key:
            release_counts[key] = release_counts.get(key, 0) + 1

    saved_mf = {name: getattr(mf, name) for name in (
        "find_device", "_vt", "_enumerate", "_co_init_thread",
        "_mfplat", "_mfreadwrite", "_attr_u64", "_attr_guid",
        "_release", "decode_frame")}
    try:
        mf.find_device = lambda **kw: fake_dev                # type: ignore[assignment]
        mf._vt = _fake_vt                                     # type: ignore[assignment]
        mf._enumerate = lambda: [                             # type: ignore[assignment]
            (fake_dev, ctypes.c_void_p(0xAA))]
        mf._co_init_thread = lambda: None                     # type: ignore[assignment]
        mf._mfplat = SimpleNamespace(                         # type: ignore[assignment]
            MFCreateAttributes=lambda out, n: (
                setattr(out._obj, "value", 0x66) or 0))
        mf._mfreadwrite = SimpleNamespace(                    # type: ignore[assignment]
            MFCreateSourceReaderFromMediaSource=lambda _s, _a, o: (
                setattr(o._obj, "value", 0x77) or 0))
        mf._attr_u64 = lambda ptr, key: (                     # type: ignore[assignment]
            (1920 << 32) | 1080) if key == mf.G_FRAME_SIZE else ((30 << 32) | 1)
        mf._attr_guid = lambda ptr, key: mf.SUBTYPE_NV12      # type: ignore[assignment]
        mf._release = _fake_release                           # type: ignore[assignment]
        mf.decode_frame = (                                   # type: ignore[assignment]
            lambda raw, subtype, w, h: None)
        with contextlib.redirect_stdout(io.StringIO()):
            src_hang = mf.MFCameraSource(
                identity=r"USB\HANG", read_timeout_s=0.3)
            t0 = time.perf_counter()
            ok_hang, frame_hang, ts_hang = src_hang.read()
            elapsed = time.perf_counter() - t0
        err = src_hang.last_error
        _check(checks,
               "ReadSample 永久阻塞 -> read_timeout_s=0.3 在 <1.0 s 内返回失败",
               ok_hang is False and frame_hang is None
               and isinstance(ts_hang, float) and elapsed < 1.0)
        _check(checks,
               "超时后 _failed=True 且 last_error 说明超时 + 设备失效 + USB 拔插",
               src_hang._failed is True and "超时" in err
               and "MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED" in err
               and "拔插" in err and "USB" in err
               and "ReadSample" in err)
        _check(checks,
               "看门狗对 IMFMediaSource 恰好调用一次 Shutdown（vtable 12）",
               state["shutdown_calls"] == 1 and state["reads"] == 1
               and state["shutdown_this"] == 0x11
               and shutdown_evt.is_set())
        _check(checks,
               "超时路径已释放 reader/attrs/source 且各只 Release 一次、无残留",
               release_counts.get(0x77, 0) == 1
               and release_counts.get(0x66, 0) == 1
               and release_counts.get(0x11, 0) == 1
               and src_hang._reader is None
               and src_hang._reader_attrs is None
               and src_hang._source is None)
        src_hang.release()
        ok_after, frame_after, _ts_after = src_hang.read()
        _check(checks,
               "超时后 release()/read() 幂等：不二次 Release/Shutdown，也不再重开",
               release_counts.get(0x77, 0) == 1
               and release_counts.get(0x66, 0) == 1
               and release_counts.get(0x11, 0) == 1
               and state["shutdown_calls"] == 1
               and ok_after is False and frame_after is None)
    finally:
        for name, value in saved_mf.items():
            setattr(mf, name, value)

    return all(ok for _n, ok in checks)


class _MFStub:
    """可编排的 MF COM 最小替身（只服务 MFCameraSource 测试，绝不碰真设备）。

    记录每枚模拟 COM 句柄的分配与释放：`live` 在释放后必须为空，
    `bad_releases` 必须为空（防重复释放/UAF），`allocated == 释放总数`
    （防漏释放）。`script` 按顺序决定每次 ReadSample 返回什么：
    `tick` / `empty` / `frame` / `slow_tick`（睡 `tick_sleep` 后按 tick 返回）。
    """

    def __init__(self, *, frame_w: int = 64, frame_h: int = 48,
                 fps_num: int = 30, fps_den: int = 1,
                 script: list[str] | None = None,
                 tick_sleep: float = 0.0) -> None:
        self.frame_w = int(frame_w)
        self.frame_h = int(frame_h)
        self.fps_num = int(fps_num)
        self.fps_den = int(fps_den)
        self.script = list(script or ["frame"])
        self.script_pos = 0
        self.tick_sleep = float(tick_sleep)
        self._next_id = 0x100
        self.live: set[int] = set()
        self.allocated = 0
        self.release_counts: dict[int, int] = {}
        self.bad_releases: list[int] = []
        self.activates = 0
        self.shutdown_calls = 0
        self.read_samples = 0
        self.decoded: list[tuple[int, int, int]] = []
        self._raw = None
        self._raw_addr = 0

    def _alloc(self) -> int:
        self.allocated += 1
        value = self._next_id
        self._next_id += 0x10
        self.live.add(value)
        return value

    def release(self, ptr) -> None:                           # noqa: ANN001
        key = int(getattr(ptr, "value", ptr) or 0)
        if not key:
            return
        if key not in self.live:
            self.bad_releases.append(key)
            return
        self.live.remove(key)
        self.release_counts[key] = self.release_counts.get(key, 0) + 1

    def _next_read_kind(self) -> str:
        if self.script_pos < len(self.script):
            kind = self.script[self.script_pos]
            self.script_pos += 1
            return kind
        return self.script[-1]

    def install(self, mf) -> dict[str, object]:               # noqa: ANN001
        import ctypes

        import numpy as np

        self._raw = ctypes.create_string_buffer(16)
        self._raw_addr = ctypes.addressof(self._raw)
        dev_init = mf.MFDevice(7, "fake init", "link", r"USB\FAKE", "port")
        dev_open = mf.MFDevice(5, "fake open", "link", r"USB\FAKE", "port")

        def fake_find_device(**kw):                           # noqa: ANN003
            devs = kw.get("devices")
            if devs is not None:
                return list(devs)[0]
            return dev_init

        def fake_enumerate():
            return [(dev_open, ctypes.c_void_p(self._alloc()))]

        def fake_vt(ptr, index, restype, *argtypes):          # noqa: ANN001
            def _call(this, *args):                           # noqa: ANN002
                if index == 33:            # IMFActivate::ActivateObject
                    self.activates += 1
                    args[1]._obj.value = self._alloc()
                    return 0
                if index == 21:            # SetUINT32
                    return 0
                if index == 5:             # GetNativeMediaType
                    if int(args[1]) != 0:
                        return -1
                    args[2]._obj.value = self._alloc()
                    return 0
                if index == 7:             # SetCurrentMediaType
                    return 0
                if index == 9:             # IMFSourceReader::ReadSample
                    self.read_samples += 1
                    kind = self._next_read_kind()
                    if kind == "slow_tick":
                        time.sleep(self.tick_sleep)
                        kind = "tick"
                    if kind == "tick":
                        args[3]._obj.value = mf.MF_SOURCE_READERF_STREAMTICK
                        args[5]._obj.value = 0
                        return 0
                    if kind == "empty":
                        args[3]._obj.value = 0
                        args[5]._obj.value = 0
                        return 0
                    args[3]._obj.value = 0
                    args[5]._obj.value = self._alloc()
                    return 0
                if index == 41:            # ConvertToContiguousBuffer
                    args[0]._obj.value = self._alloc()
                    return 0
                if index == 3:             # IMFMediaBuffer::Lock
                    ctypes.memmove(
                        ctypes.byref(args[0]._obj),
                        ctypes.byref(ctypes.c_void_p(self._raw_addr)),
                        ctypes.sizeof(ctypes.c_void_p))
                    args[2]._obj.value = 16
                    return 0
                if index == 12:            # IMFMediaSource::Shutdown
                    self.shutdown_calls += 1
                    return 0
                return 0                   # Unlock / Release / ...
            return _call

        def fake_decode(raw, subtype, w, h):                  # noqa: ANN001
            self.decoded.append((int(w), int(h), int(len(raw))))
            return np.zeros((int(h), int(w), 3), np.uint8)

        saved = {name: getattr(mf, name) for name in (
            "find_device", "_vt", "_enumerate", "_co_init_thread",
            "_mfplat", "_mfreadwrite", "_attr_u64", "_attr_guid",
            "_release", "decode_frame")}
        mf.find_device = fake_find_device                     # type: ignore[assignment]
        mf._vt = fake_vt                                      # type: ignore[assignment]
        mf._enumerate = fake_enumerate                        # type: ignore[assignment]
        mf._co_init_thread = lambda: None                     # type: ignore[assignment]
        mf._mfplat = SimpleNamespace(                         # type: ignore[assignment]
            MFCreateAttributes=lambda out, n: (
                setattr(out._obj, "value", self._alloc()) or 0))
        mf._mfreadwrite = SimpleNamespace(                    # type: ignore[assignment]
            MFCreateSourceReaderFromMediaSource=lambda _s, _a, o: (
                setattr(o._obj, "value", self._alloc()) or 0))
        mf._attr_u64 = (                                      # type: ignore[assignment]
            lambda ptr, key: (((self.frame_w << 32) | self.frame_h)
                              if key == mf.G_FRAME_SIZE
                              else ((self.fps_num << 32) | self.fps_den)))
        mf._attr_guid = lambda ptr, key: mf.SUBTYPE_NV12      # type: ignore[assignment]
        mf._release = self.release                            # type: ignore[assignment]
        mf.decode_frame = fake_decode                         # type: ignore[assignment]
        return saved

    @staticmethod
    def restore(mf, saved) -> None:                           # noqa: ANN001
        for name, value in saved.items():
            setattr(mf, name, value)


# --------------------------------------------------------------------------
def test_mf_continuous_stream_release_reopen() -> bool:
    """第 5 节：MFCameraSource 连续取帧 / release / 同设备重开（假 MFCOM）。

    守的是连续交互式预览（相机管理 / 拍标板）最依赖的三件事：
    1. 连续多帧后 `info` / `applied` / `rejected` 与**真实选中的媒体类型**
       一致，`resolution_fallback` 不误报；
    2. `release()` 快速、幂等，释放全部 COM 句柄（零泄漏、零重复释放），
       且不残留 `MFReadSample` / Timer 线程；
    3. 同一设备立刻重建 `MFCameraSource` 能干净重开并再出帧。
    """
    print("----- 5. MFCameraSource 连续取帧 / release / 同设备重开（假 MFCOM） -----")
    import threading

    import numpy as np

    import sphere_tracker.mf_camera as mf

    checks: list[tuple[str, bool]] = []
    baseline_threads = len(threading.enumerate())

    def _threads_drained(timeout: float = 2.0) -> bool:
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            names = [t.name for t in threading.enumerate()]
            if "MFReadSample" not in names and len(names) <= baseline_threads:
                return True
            time.sleep(0.01)
        return False

    env = _MFStub(frame_w=64, frame_h=48, fps_num=30, fps_den=1,
                  script=["frame"])
    saved = env.install(mf)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            src = mf.MFCameraSource(
                identity=r"USB\FAKE", width=1920, height=1080, fps=30.0,
                read_timeout_s=1.0)
            init_ok = (src.info.width == 1920 and src.info.height == 1080
                       and src.mf_index == 7)
            t0 = time.perf_counter()
            got = [src.read() for _ in range(5)]
            t1 = time.perf_counter()
            info = (int(src.info.width), int(src.info.height),
                    float(src.info.fps), src.info.backend)
            mf_index = src.mf_index
            healthy_ok = src.is_healthy
            fallback_note = (src.applied.get("Width") == "64"
                             and src.applied.get("Height") == "48"
                             and "Resolution" in src.rejected
                             and src.resolution_fallback is True)
            rel_t0 = time.perf_counter()
            src.release()
            rel_dt = time.perf_counter() - rel_t0
            released_clean = (not src._opened and src._reader is None
                              and src._reader_attrs is None
                              and src._source is None)
            snap = dict(env.release_counts)
            shutdown_snap = env.shutdown_calls
            src.release()                       # 幂等
            idempotent = (dict(env.release_counts) == snap
                          and env.shutdown_calls == shutdown_snap)

        checks.append(("构造期暂记请求档/枚举序号，read 后 _open 更新为真实档/mf_index",
                       init_ok and info == (64, 48, 30.0, "MF")
                       and mf_index == 5))
        checks.append(("fallback 记账干净（applied/rejected 与 _open 一致）",
                       fallback_note))
        shapes_ok = all(
            ok and frame is not None and tuple(frame.shape) == (48, 64, 3)
            and frame.dtype == np.uint8 for ok, frame, _ts in got)
        ts_list = [ts for _ok, _f, ts in got]
        ts_ok = (len(ts_list) == 5
                 and all(isinstance(v, float) for v in ts_list)
                 and all(ts_list[i] <= ts_list[i + 1] for i in range(4))
                 and t0 <= ts_list[0] and ts_list[-1] <= t1)
        checks.append(("连续 5 帧形状正确、时间戳单调且落在读取区间内",
                       shapes_ok and ts_ok))
        checks.append(("连续取帧成功后 is_healthy=True", healthy_ok is True))
        checks.append((f"release 干净且快（{rel_dt:.3f}s < 0.5s）",
                       released_clean and rel_dt < 0.5))
        checks.append(("release 释放全部 COM 句柄且无重复/错误释放",
                       not env.live and env.bad_releases == []
                       and sum(env.release_counts.values()) == env.allocated))
        checks.append(("release 幂等：二次 release 不二次 Shutdown/Release",
                       idempotent and env.shutdown_calls == 1))
        checks.append(("连续取帧后没有残留 MFReadSample / Timer 线程",
                       _threads_drained()))

        # ---- 同一设备立即重开（新实例，请求 0x0 自动档） ----
        with contextlib.redirect_stdout(io.StringIO()):
            src2 = mf.MFCameraSource(
                identity=r"USB\FAKE", width=0, height=0, fps=30.0,
                read_timeout_s=0.5)
            got2 = [src2.read() for _ in range(2)]
            info2 = (int(src2.info.width), int(src2.info.height),
                     src2.info.backend, src2.mf_index)
            healthy2 = src2.is_healthy
            src2.release()
            clean2 = (not src2._opened and src2._reader is None
                      and src2._reader_attrs is None
                      and src2._source is None)
        checks.append(("同设备立即重开：2 帧形状正确且 info 更新为真实档",
                       all(ok and f is not None and f.shape == (48, 64, 3)
                           for ok, f, _t in got2)
                       and info2 == (64, 48, "MF", 5) and healthy2 is True))
        checks.append(("两轮打开/释放后零句柄泄漏、无错误释放",
                       clean2 and not env.live and env.bad_releases == []
                       and env.activates == 2
                       and sum(env.release_counts.values()) == env.allocated))
        checks.append(("重开释放后同样没有残留 MFReadSample / Timer 线程",
                       _threads_drained()))
        checks.append(("两轮各 Shutdown 一次（vtable 12）",
                       env.shutdown_calls == 2))
    finally:
        _MFStub.restore(mf, saved)

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


# --------------------------------------------------------------------------
def test_mf_streamtick_warmup_timeout() -> bool:
    """第 6 节：STREAMTICK / 空 sample 预热尊重 read_timeout_s。

    ① 恢复：2 次 STREAMTICK 后拿到真帧 -> ok=True；
    ② 超时：`read_timeout_s=0.3` 时持续 STREAMTICK 必须在有界时间内
       失败，且 `last_error` 报的是 0.3 s（不再是硬编码的 2.0 s）。
    """
    print("----- 6. MFCameraSource STREAMTICK 预热：恢复 + read_timeout_s 超时 -----")
    import sphere_tracker.mf_camera as mf

    checks: list[tuple[str, bool]] = []
    # ① 两个 STREAMTICK 后真帧 -> 成功恢复
    env = _MFStub(script=["tick", "tick", "frame"])
    saved = env.install(mf)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            src = mf.MFCameraSource(identity=r"USB\FAKE", width=64, height=48,
                                    fps=30.0, read_timeout_s=0.5)
            ok, frame, ts = src.read()
            healthy = src.is_healthy
            err = src.last_error
            src.release()
        checks.append(("2 次 STREAMTICK 后重试拿到真帧（ok=True）",
                       ok is True and frame is not None
                       and frame.shape == (48, 64, 3)
                       and isinstance(ts, float)))
        checks.append(("预热消耗恰好 3 次 ReadSample（2 tick + 1 frame）",
                       env.read_samples == 3))
        checks.append(("成功后 last_error 清空且 is_healthy=True",
                       err == "" and healthy is True))
    finally:
        _MFStub.restore(mf, saved)

    # ② 一直 STREAMTICK：read_timeout_s=0.3 应在 ~0.3s 内失败，而非 2.0s
    env2 = _MFStub(script=["slow_tick"], tick_sleep=0.08)
    saved2 = env2.install(mf)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            src2 = mf.MFCameraSource(identity=r"USB\FAKE", width=64, height=48,
                                     fps=30.0, read_timeout_s=0.3)
            t0 = time.perf_counter()
            ok2, frame2, ts2 = src2.read()
            elapsed = time.perf_counter() - t0
            err2 = src2.last_error
            healthy2 = src2.is_healthy
            reads2 = env2.read_samples
            src2.release()
        checks.append((f"持续 STREAMTICK 在 read_timeout_s=0.3 内失败"
                       f"（{elapsed:.3f}s < 1.0s）",
                       ok2 is False and frame2 is None
                       and isinstance(ts2, float) and elapsed < 1.0))
        checks.append((f"预热截止时间遵守 read_timeout_s（错误={err2!r}）",
                       "0.3 s" in err2 and "STREAMTICK" in err2
                       and "2.0 s" not in err2))
        checks.append((f"未拖到 10 次上限（只读了 {reads2} 次）", reads2 <= 5))
        checks.append(("超时失败后 is_healthy=False", healthy2 is False))
        checks.append(("超时 release 后句柄也全部释放",
                       not env2.live and env2.bad_releases == []))
    finally:
        _MFStub.restore(mf, saved2)

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_mf_com_init_signed_hresult_and_open_lock() -> bool:
    """第 7 节：COM 初始化 HRESULT 有符号/无符号比较 + `_MF_OPEN_LOCK`。

    `CoInitializeEx` 在 STA 线程返回有符号 `-2147417850`（即无符号
    `RPC_E_CHANGED_MODE = 0x80010106`）；旧比较 `hr != 0x80010106` 因符号
    扩展永远为真，直接误报 MFError。这里同时守真错误码仍必须抛错（反向自证）。
    """
    print("----- 7. MF COM：RPC_E_CHANGED_MODE 有符号/无符号 + _MF_OPEN_LOCK -----")
    import ctypes
    import threading

    import sphere_tracker.mf_camera as mf

    checks: list[tuple[str, bool]] = []
    changed = ctypes.c_int32(-2147417850)
    _check(checks, "前置：-2147417850 的无符号 32 位 == 0x80010106",
           (int(changed.value) & 0xFFFFFFFF) == mf.RPC_E_CHANGED_MODE
           and mf.RPC_E_CHANGED_MODE == 0x80010106)

    saved = {name: getattr(mf, name) for name in (
        "_ole32", "_mfplat", "_mf_ready", "_mf_shutdown_registered")}
    try:
        # ① _co_init_thread：有符号 RPC_E_CHANGED_MODE 不得抛错
        mf._ole32 = SimpleNamespace(
            CoInitializeEx=lambda *_a: ctypes.c_int32(-2147417850))
        co_ok = True
        try:
            mf._co_init_thread()
        except mf.MFError:
            co_ok = False
        _check(checks, "_co_init_thread 对 RPC_E_CHANGED_MODE（有符号 "
                       "-2147417850）不抛 MFError", co_ok)

        # ② 反向自证：真错误 E_ACCESSDENIED 0x80070005 = -2147024891 仍抛
        mf._ole32 = SimpleNamespace(
            CoInitializeEx=lambda *_a: ctypes.c_int32(-2147024891))
        co_err = None
        try:
            mf._co_init_thread()
        except mf.MFError as exc:
            co_err = str(exc)
        _check(checks, "_co_init_thread 对 E_ACCESSDENIED(-2147024891) 仍抛 "
                       "MFError（含 0x80070005）",
               co_err is not None and "80070005" in co_err)

        # ③ _ensure_mf：同样不能把 RPC_E_CHANGED_MODE 当成失败
        mf._mf_ready = False
        mf._mf_shutdown_registered = True          # 不注册伪造的 atexit
        mf._ole32 = SimpleNamespace(
            CoInitializeEx=lambda *_a: ctypes.c_int32(-2147417850))
        mf._mfplat = SimpleNamespace(
            MFStartup=lambda *_a: 0, MFShutdown=lambda: 0)
        ensure_ok = True
        try:
            mf._ensure_mf()
        except mf.MFError:
            ensure_ok = False
        _check(checks, "_ensure_mf 对 RPC_E_CHANGED_MODE（有符号 -2147417850）"
                       "不抛 MFError 且完成初始化",
               ensure_ok and mf._mf_ready is True)

        # ④ 反向自证：_ensure_mf 遇到真错误仍抛且保持未就绪
        mf._mf_ready = False
        mf._ole32 = SimpleNamespace(
            CoInitializeEx=lambda *_a: ctypes.c_int32(-2147024891))
        ensure_err = None
        try:
            mf._ensure_mf()
        except mf.MFError as exc:
            ensure_err = str(exc)
        _check(checks, "_ensure_mf 对 E_ACCESSDENIED(-2147024891) 仍抛 "
                       "MFError（含 0x80070005）且 _mf_ready=False",
               ensure_err is not None and "80070005" in ensure_err
               and mf._mf_ready is False)

        # ⑤ 打开阶段串行锁存在且能作为上下文锁使用
        lock = getattr(mf, "_MF_OPEN_LOCK", None)
        lock_ok = False
        try:
            with lock:                             # type: ignore[union-attr]
                lock_ok = bool(lock.locked())      # type: ignore[union-attr]
        except Exception:                          # noqa: BLE001
            lock_ok = False
        _check(checks, "_MF_OPEN_LOCK 存在且可作为上下文锁使用",
               isinstance(lock, type(threading.Lock()))
               and lock_ok and not lock.locked())
    finally:
        for name, value in saved.items():
            setattr(mf, name, value)

    return all(ok for _n, ok in checks)


def path_and_entry_ok(entry: dict, device_id: str, width: int,
                      height: int) -> bool:
    return (isinstance(entry, dict) and entry.get("v") == 2
            and entry.get("backend") == "MSMF"
            and entry.get("device_id") == device_id
            and int(entry.get("width", 0)) == width
            and int(entry.get("height", 0)) == height
            and float(entry.get("fps", 0.0)) > 0.0)


# --------------------------------------------------------------------------
def main() -> int:
    print("=" * 62)
    print("能力查询缓存 / 模式缓存 device_id 命中 自测（不依赖真相机）")
    print("=" * 62)
    results = [
        test_query_cache_ttl_and_invalidation(),
        test_mode_cache_device_id_and_index_swap(),
        test_open_latency_invariants(),
        test_mf_read_timeout_watchdog(),
        test_mf_continuous_stream_release_reopen(),
        test_mf_streamtick_warmup_timeout(),
        test_mf_com_init_signed_hresult_and_open_lock(),
    ]
    ok = all(results)
    print()
    print("判定结果：" + ("全部通过" if ok else "有不达标项"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
