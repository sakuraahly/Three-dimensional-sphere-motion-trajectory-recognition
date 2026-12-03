"""工业相机链的**纯逻辑**判据（不需要真相机、不需要 MVS 驱动）。

## 为什么必须有不依赖硬件的判据

`HarvesterSource` 的一切都要开真相机才能验，而本项目在 CI / 无相机机器上
永远跑不到它。结果是这条链的 bug（"设了 720×300 拿到全幅"、
"非高速档丢弃 --width/--height"）只能靠人肉在真机上发现。

本测试守三层：
1. `sphere_tracker/gentl_modes.py` 的档位决策（纯函数，本次新增）；
2. `stereo/pair_source.py` 的 gentl 分支**真的**把档位传下去了
   （以前非高速档传 0/0，等于把用户的 `--width/--height` 丢掉）；
3. `open_camera_source` 的 gentl 分支**真的**把 `exposure_us` 传下去了
   （以前签名里根本没这个参数）。

`harvester_camera` 在模块顶层不碰 SDK（惰性导入），所以可以安全 import。
"""
import ast
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sphere_tracker import gentl_modes as gm

ok_all = True
checks: list[tuple[str, bool]] = []


def ck(label: str, ok: bool, detail: str = "") -> None:
    global ok_all
    checks.append((label, ok))
    ok_all = ok_all and ok
    print(f"  [{'通过' if ok else '不达标'}] {label}"
          + (f"（{detail}）" if detail else ""))


# ----------------------------------------------------------------------
print("----- 1. 档位决策：优先级 -----")

r = gm.resolve_request(high_speed=True)
ck("高速预设优先于一切", (r.width, r.height, r.fps) == (720, 300, 526.0),
   f"{r.width}x{r.height}@{r.fps}")
ck("高速预设的曝光是 100 us", r.exposure_us == 100.0, str(r.exposure_us))
ck("高速预设的来源可辨识", r.source == gm.SOURCE_HIGH_SPEED, r.source)

r = gm.resolve_request(cli_width=1920, cli_height=1080, high_speed=True)
ck("高速预设覆盖命令行宽高（预设是一整套）",
   (r.width, r.height) == (720, 300), f"{r.width}x{r.height}")

r = gm.resolve_request(cli_width=1920, cli_height=1080)
ck("显式宽高被采纳（这正是以前被丢弃的情况）",
   (r.width, r.height) == (1920, 1080), f"{r.width}x{r.height}")
ck("来源标为 cli", r.source == gm.SOURCE_CLI, r.source)
ck("显式宽高时 is_native=False", not r.is_native)

r = gm.resolve_request(cli_width=1920)
ck("只给宽不给高 → 视为没给（不瞎猜宽高比）",
   r.is_native and r.source == gm.SOURCE_NATIVE,
   f"{r.width}x{r.height} {r.source}")

r = gm.resolve_request(calibration_size=(1280, 720))
ck("标定档自动生效（不用用户再手传 --width/--height）",
   (r.width, r.height) == (1280, 720), f"{r.width}x{r.height}")
ck("标定档的来源标为 profile", r.source == gm.SOURCE_PROFILE, r.source)

r = gm.resolve_request(calibration_size=(1280, 720), cli_width=640, cli_height=480)
ck("显式宽高 > 标定档（用户当次说了算）",
   (r.width, r.height) == (640, 480), f"{r.width}x{r.height}")

r = gm.resolve_request(profile_size=(2560, 1440))
ck("只有档案档时用档案", (r.width, r.height) == (2560, 1440))

r = gm.resolve_request()
ck("什么都没给 → 相机最大档（0 是哨兵）",
   r.is_native and r.width == 0 and r.height == 0, f"{r.width}x{r.height}")
ck("0 档位的 describe 说人话", "最高分辨率" in r.describe(), r.describe())

# ----------------------------------------------------------------------
print("\n----- 2. 一致性检查给的是**可执行**修法 -----")

req = gm.resolve_request(cli_width=720, cli_height=300)
notes = gm.check_consistency(request=req, calibration_size=(1920, 1080))
ck("档位与标定不符 → 报出来", len(notes) == 1, str(notes))
if notes:
    txt = notes[0]
    ck("说明了两边的具体数字", "720×300" in txt and "1920×1080" in txt, txt[:90])
    ck("给了两条可执行的修法", "①" in txt and "②" in txt, txt[:90])

notes = gm.check_consistency(request=req, calibration_size=(720, 300))
ck("档位与标定一致 → 不报", notes == [], str(notes))

notes = gm.check_consistency(request=gm.resolve_request(),
                             calibration_size=(1920, 1080))
ck("相机最大档时不臆测尺寸（无法比较就不报）", notes == [], str(notes))

notes = gm.check_consistency(request=gm.resolve_request(),
                             calibration_size=(1920, 1080),
                             profile_size=(2560, 1440))
ck("档案尺寸 ≠ 标定尺寸 → 报出来", len(notes) == 1, str(notes))
if notes:
    ck("指出了是档案还是标定的问题",
       "档案" in notes[0] and "标定" in notes[0], notes[0][:90])

# ----------------------------------------------------------------------
print("\n----- 3. pair_source 的 gentl 分支真的把档位传下去了 -----")

src = (ROOT / "src" / "stereo" / "pair_source.py").read_text(encoding="utf-8")
ck("pair_source 用 gentl_modes 决策（不再自己写 if high_speed）",
   "gentl_modes.resolve_request" in src)
ck("gentl_roi 由 is_native 决定（不再只看 high_speed）",
   "gentl_roi=not req.is_native" in src)
ck("旧写法已删除（非高速档丢宽高的那三行）",
   'if getattr(args, "high_speed", False) else 0)' not in src)

# 用 AST 精确验证：把 args 喂给 from_args，看 PairSource 收到的 width/height
from stereo import pair_source as ps  # noqa: E402


class _Args:
    """最小 argparse 替身（只带 from_args 会读到的字段）。"""

    def __init__(self, **kw):
        self.left = kw.get("left", "left")
        self.right = kw.get("right", "right")
        self.capture_api = kw.get("capture_api", "gentl")
        self.high_speed = kw.get("high_speed", False)
        self.width = kw.get("width", 0)
        self.height = kw.get("height", 0)
        self.fps = kw.get("fps", 0.0)
        self.exposure_us = kw.get("exposure_us", 0.0)
        self.pairing = kw.get("pairing", "canary")
        self.auto_cameras = False
        self.video = None
        self.video_left = None
        self.video_right = None
        self.sync = None


def _gentl_spec(serial: str):
    from sphere_tracker import camera_registry as cr
    return cr.RoleSpec(backend="gentl", serial=serial, name="MV-CS004-10UC",
                       identity="", port="", index=None,
                       capture_index=None, verified=True)


captured: dict = {}
real_spec_of_role = ps._spec_of_role
real_pair = ps.PairSource


def fake_spec_of_role(value):
    v = str(value or "")
    if v == "left":
        return _gentl_spec("DB0448677")
    if v == "right":
        return _gentl_spec("DB0448843")
    return real_spec_of_role(value)


class _SpyPair:
    def __init__(self, **kw):
        captured.clear()
        captured.update(kw)


ps._spec_of_role = fake_spec_of_role
ps.PairSource = _SpyPair          # type: ignore[assignment]
try:
    ps.from_args(_Args(width=800, height=600))
    ck("非高速档 + 显式宽高 → PairSource 真的收到 800x600",
       (captured.get("width"), captured.get("height")) == (800, 600),
       f"{captured.get('width')}x{captured.get('height')}")
    ck("gentl_roi=True（决定用请求尺寸）", captured.get("gentl_roi") is True,
       str(captured.get("gentl_roi")))

    ps.from_args(_Args())
    ck("什么都没给 → 传 0/0（相机最大档）",
       (captured.get("width"), captured.get("height")) == (0, 0),
       f"{captured.get('width')}x{captured.get('height')}")
    ck("gentl_roi=False", captured.get("gentl_roi") is False,
       str(captured.get("gentl_roi")))

    ps.from_args(_Args(high_speed=True))
    ck("高速档 → 720x300",
       (captured.get("width"), captured.get("height")) == (720, 300),
       f"{captured.get('width')}x{captured.get('height')}")
    ck("高速档曝光 100 us", captured.get("exposure_us") == 100.0,
       str(captured.get("exposure_us")))
finally:
    ps._spec_of_role = real_spec_of_role
    ps.PairSource = real_pair      # type: ignore[assignment]

# ----------------------------------------------------------------------
print("\n----- 4. open_camera_source 真的透传 exposure_us -----")

from sphere_tracker import sources as sm  # noqa: E402

sig = inspect.signature(sm.open_camera_source)
ck("open_camera_source 有 exposure_us 参数", "exposure_us" in sig.parameters,
   str(list(sig.parameters)))

src_txt = inspect.getsource(sm.open_camera_source)
ck("gentl 分支把 exposure_us 传给 HarvesterSource",
   "exposure_us=float(exposure_us or 0.0)" in src_txt)

# 用替身验证真的传到了（不碰 SDK）
real_hs = None
try:
    from sphere_tracker import harvester_camera as hc
    real_hs = hc.HarvesterSource
    got: dict = {}

    class _SpyHS:
        def __init__(self, serial, **kw):
            got.update(kw)
            got["serial"] = serial

    hc.HarvesterSource = _SpyHS        # type: ignore[assignment]
    sm.open_camera_source(capture_api="gentl", serial="S1",
                          exposure_us=123.0, width=640, height=480)
    ck("HarvesterSource 真的收到 exposure_us=123", got.get("exposure_us") == 123.0,
       str(got.get("exposure_us")))
    ck("宽高也传了", (got.get("width"), got.get("height")) == (640, 480),
       f"{got.get('width')}x{got.get('height')}")
finally:
    if real_hs is not None:
        hc.HarvesterSource = real_hs    # type: ignore[assignment]

# ----------------------------------------------------------------------
print("\n----- 5. 常量与 pair_source 保持一致（两处不能各写一份）-----")
ck("gentl_modes 与 pair_source 的高速预设逐项相同",
   (gm.HIGH_SPEED_WIDTH, gm.HIGH_SPEED_HEIGHT,
    gm.HIGH_SPEED_EXPOSURE_US, gm.HIGH_SPEED_FPS)
   == (ps.HIGH_SPEED_WIDTH, ps.HIGH_SPEED_HEIGHT,
       ps.HIGH_SPEED_EXPOSURE_US, ps.HIGH_SPEED_FPS),
   f"{gm.HIGH_SPEED_WIDTH}x{gm.HIGH_SPEED_HEIGHT}@{gm.HIGH_SPEED_FPS}")

# ----------------------------------------------------------------------
print("\n----- 6. rejected 的消费：三处调用点 + 口径一致 -----")

# `HarvesterSource.rejected` 记录着"哪些节点没写进去"，但 2026-11-29 之前
# **没有任何消费点读取它** —— 于是"设了 720×300 拿到全幅"完全静默。
# 现在录制 / 拍标定图 / 双目实时三处都要读，且口径一致。
from apps import _gentl_report as rep  # noqa: E402

ps_src = (ROOT / "src" / "stereo" / "pair_source.py").read_text(encoding="utf-8")
rb_src = (ROOT / "apps" / "record_stereo.py").read_text(encoding="utf-8")
cb_src = (ROOT / "apps" / "tools" / "capture_board.py").read_text(encoding="utf-8")

ck("双目实时读 rejected（pair_source 有 _print_rejected）",
   "_print_rejected" in ps_src and "_print_rejected(src, side)" in ps_src)
ck("录制读 rejected", "report_rejected" in rb_src)
ck("拍标定图读 rejected", "report_rejected" in cb_src)

# 库层不能 import apps（依赖方向），所以 pair_source 自带一份节点清单；
# 两处必须逐项相同，否则"影响数据正确性"的判定会在两条路径上不一致。
ck("pair_source 与 apps/_gentl_report 的 critical 节点清单一致",
   tuple(ps._GENTL_CRITICAL_NODES) == tuple(rep._CRITICAL),
   f"{ps._GENTL_CRITICAL_NODES} vs {rep._CRITICAL}")


class _FakeSrc:
    def __init__(self, rejected):
        self.rejected = rejected


import io  # noqa: E402
from contextlib import redirect_stdout  # noqa: E402

buf = io.StringIO()
with redirect_stdout(buf):
    out = rep.report_rejected(_FakeSrc({"Width": "Width: 请求 720，相机给 2448"}),
                              tag="left")
txt = buf.getvalue()
ck("critical 节点失效 → 说成「警告」", "警告" in txt, txt.splitlines()[0] if txt else "")
ck("说明了后果（标定/录制按实际尺寸）", "实际" in txt)
ck("给了下一步", "下一步" in txt)
ck("返回了打印过的行（便于测试/界面复用）", len(out) >= 3, str(len(out)))
ck("has_critical 能识别 critical", rep.has_critical(_FakeSrc({"Width": "x"})))
ck("非 critical 不算 critical", not rep.has_critical(_FakeSrc({"Gain": "x"})))

buf = io.StringIO()
with redirect_stdout(buf):
    rep.report_rejected(_FakeSrc({"Gain": "Gain: 不支持"}), tag="left")
ck("非 critical 只说「提示」，不吓人", "提示" in buf.getvalue(),
   buf.getvalue().splitlines()[0] if buf.getvalue() else "")

buf = io.StringIO()
with redirect_stdout(buf):
    empty = rep.report_rejected(_FakeSrc({}), tag="left")
ck("没有失效项时什么都不打（不刷屏）", buf.getvalue() == "" and empty == [])

print("\n----- 7. 结构纪律 -----")
gm_src = (ROOT / "src" / "sphere_tracker" / "gentl_modes.py").read_text(encoding="utf-8")
tree = ast.parse(gm_src)
has_print = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id == "print" for n in ast.walk(tree))
ck("gentl_modes 里没有 print（库层不许直接输出）", not has_print)
ck("gentl_modes 不 import SDK（纯逻辑，可离线测）",
   "harvesters" not in gm_src and "genicam" not in gm_src)
ck("gentl_modes 不 import apps（依赖方向）", "import apps" not in gm_src)

print("\n----- 8. GenICam ROI 清零顺序（SFNC 约束 + 反向自证）-----")
from sphere_tracker.harvester_camera import HarvesterSource  # noqa: E402


class _SfncNode:
    def __init__(self, value, inc=2, on_set=None):
        self._value = value
        self.inc = inc
        self._on_set = on_set

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, v):
        if self._on_set is not None:
            self._on_set(v)
        self._value = v


class _SfncNodeMap:
    """模拟真机 SFNC 约束：OffsetX+Width <= WidthMax、OffsetY+Height <= HeightMax。"""

    def __init__(self, width=720, height=300, offset_x=0, offset_y=120,
                 max_w=720, max_h=540):
        self.WidthMax = _SfncNode(max_w)
        self.HeightMax = _SfncNode(max_h)
        self.Width = _SfncNode(width, on_set=self._check_w)
        self.Height = _SfncNode(height, on_set=self._check_h)
        self.OffsetX = _SfncNode(offset_x, on_set=self._check_ox)
        self.OffsetY = _SfncNode(offset_y, on_set=self._check_oy)
        self.writes: list[tuple[str, int]] = []

    def _check_w(self, v):
        if v % 2 != 0 or self.OffsetX.value + v > self.WidthMax.value:
            raise ValueError(f"OutOfRange Width={v} with OffsetX={self.OffsetX.value}")
        self.writes.append(("Width", v))

    def _check_h(self, v):
        if v % 2 != 0 or self.OffsetY.value + v > self.HeightMax.value:
            raise ValueError(f"OutOfRange Height={v} with OffsetY={self.OffsetY.value}")
        self.writes.append(("Height", v))

    def _check_ox(self, v):
        if v % 2 != 0 or v + self.Width.value > self.WidthMax.value:
            raise ValueError(f"OutOfRange OffsetX={v} with Width={self.Width.value}")
        self.writes.append(("OffsetX", v))

    def _check_oy(self, v):
        if v % 2 != 0 or v + self.Height.value > self.HeightMax.value:
            raise ValueError(f"OutOfRange OffsetY={v} with Height={self.Height.value}")
        self.writes.append(("OffsetY", v))


class _FakeIA:
    def __init__(self, nm):
        self.remote_device = type("RD", (), {"node_map": nm})()


hs_roi = HarvesterSource.__new__(HarvesterSource)
nm = _SfncNodeMap(width=720, height=300, offset_x=0, offset_y=120, max_w=720, max_h=540)
hs_roi._ia = _FakeIA(nm)
hs_roi.applied = {}
hs_roi.rejected = {}
w_res, h_res = hs_roi._apply_roi(width=0, height=0)
ck("高速 720×300 (OffsetY=120) 切回全幅 720×540 成功",
   (w_res, h_res) == (720, 540) and nm.Height.value == 540 and nm.OffsetY.value == 0,
   f"{nm.Width.value}x{nm.Height.value} off=({nm.OffsetX.value},{nm.OffsetY.value})")
ck("无 rejected 告警", not hs_roi.rejected, str(hs_roi.rejected))

# 反向自证：如果不清 OffsetY 直接写 Height=540，SFNC 替身必抛异常
nm_bad = _SfncNodeMap(width=720, height=300, offset_x=0, offset_y=120, max_w=720, max_h=540)
bad_raised = False
try:
    nm_bad.Height.value = 540
except ValueError:
    bad_raised = True
ck("反向自证：先写 Height=540 后清 OffsetY 必触发 SFNC OutOfRange", bad_raised)

# 超限请求（如误传 1920×1080）钳位到 720×540 并记录 rejected
hs_clamp = HarvesterSource.__new__(HarvesterSource)
nm_clamp = _SfncNodeMap(width=720, height=540, offset_x=0, offset_y=0, max_w=720, max_h=540)
hs_clamp._ia = _FakeIA(nm_clamp)
hs_clamp.applied = {}
hs_clamp.rejected = {}
hs_clamp._apply_roi(width=1920, height=1080)
ck("超限 1920×1080 钳位到 720×540 且记入 rejected",
   nm_clamp.Width.value == 720 and nm_clamp.Height.value == 540
   and "Width" in hs_clamp.rejected and "Height" in hs_clamp.rejected,
   str(list(hs_clamp.rejected.keys())))

print("\n----- 9. 526 fps 高帧率停稳门时间域换算（30 fps 不变 + 526 fps 防误收）-----")
from calib.capture import still_px_limit, stillness_gate  # noqa: E402

g30 = stillness_gate(30.0)
ck("30 fps 逐项沿用老默认（3.0 px / 6 帧 / scaled=False）",
   g30.max_px_per_frame == 3.0 and g30.hold_frames == 6 and not g30.scaled,
   str(g30))
ck("30 fps still_px_limit 不依赖 dt", still_px_limit(g30, 0.002) == 3.0)

g526 = stillness_gate(526.0)
ck("526 fps 启用时间域换算（scaled=True）", g526.scaled, str(g526))
ck("526 fps 连续稳态帧数覆盖 ~0.2 s（>= 100 帧，不再是 6 帧 = 11 ms）",
   g526.hold_frames >= 100 and g526.window_s >= 0.19,
   f"hold={g526.hold_frames} win={g526.window_s:.3f}s")
ck("526 fps 单帧位移上限收紧到 < 0.25 px（不再放行 1578 px/s 甩手）",
   g526.max_px_per_frame < 0.25, f"{g526.max_px_per_frame:.4f} px/frame")
ck("526 fps 下按实际观测间隔 dt 换算（5 Hz 检测 0.2 s -> 18 px）",
   abs(still_px_limit(g526, 0.2) - 18.0) < 0.1, f"{still_px_limit(g526, 0.2):.2f}")

print(f"\n共 {len(checks)} 项，不达标 {len(checks) - sum(1 for _, o in checks if o)} 项")
print(f"判定结果：{'全部通过' if ok_all else '有不达标项'}")
raise SystemExit(0 if ok_all else 1)
