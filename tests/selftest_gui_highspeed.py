"""判据：GUI 能进高速双目档（B-217）。

## 为什么需要它

`--high-speed` 会展开成 100 µs / 720×300 / 526 fps 一整套（预设定义在
`stereo/pair_source.py` 的 `HIGH_SPEED_*`）。但它此前**只有命令行能传** ——
`apps/_actions.py` 的 `record_args` / `stereo_realtime_args` 都不拼它，
于是界面上的录制与实时**根本进不去高速档**。用户只能手敲命令行，
而那就绕开了界面里的前置检查（相机绑定/标定档对不上）。

本判据守三件事：
1. 两个 argv 产地都接受 `high_speed` 开关，且**只传开关、不展开数字**
   （预设只有一份；两处各写 720/300/526/100 迟早漂）；
2. 默认（不传）时 argv 逐字回到改造前 —— 不能因为"加了功能"就悄悄改变旧路径；
3. `exposure_us` 空串时不拼参数（"不改曝光" ≠ "设为 0"）。

另记一条事实：`apps/calibrate_stereo.py` **没有** `--high-speed`（它是离线读图，
不开相机），所以 B-217 里"标定也要透传"那半条不成立 —— 这里断言它确实没有，
防止有人照着待办描述给一个离线工具加一个无意义的开关。
"""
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

from apps import _actions  # noqa: E402

ok_all = True
checks: list[tuple[str, bool]] = []


def ck(label: str, ok: bool, detail: str = "") -> None:
    global ok_all
    checks.append((label, ok))
    ok_all = ok_all and ok
    print(f"  [{'通过' if ok else '不达标'}] {label}"
          + (f"（{detail}）" if detail else ""))


# ----------------------------------------------------------------------
print("----- 1. 实时：--high-speed 开关 -----")

base_rt = _actions.stereo_realtime_args(left="left", right="right")
ck("默认不带 --high-speed（旧 argv 逐字不变）",
   "--high-speed" not in base_rt, " ".join(base_rt[-3:]))

hs_rt = _actions.stereo_realtime_args(left="left", right="right",
                                      high_speed=True)
ck("high_speed=True 时带 --high-speed", "--high-speed" in hs_rt)
ck("high_speed=True 且未填 max_skew_ms/fps 时不硬拼 --max-skew-ms 60（F-M04）",
   "--max-skew-ms" not in hs_rt, " ".join(hs_rt))
ck("只加一个开关，没把 720/300/526/100 抄进来",
   not any(x in hs_rt for x in ("720", "300", "526", "100")),
   " ".join(x for x in hs_rt if x.isdigit()) or "（无数字）")
# 除 --high-speed 与省略的默认 --max-skew-ms 60 外，其余参数逐项相同
base_no_skew = [x for i, x in enumerate(base_rt)
                if x != "--max-skew-ms" and (i == 0 or base_rt[i - 1] != "--max-skew-ms")]
diff = [x for x in hs_rt if x not in base_no_skew] + \
       [x for x in base_no_skew if x not in hs_rt]
ck("除 --high-speed 外其余参数逐项相同", diff == ["--high-speed"], str(diff))
hs_rt_explicit = _actions.stereo_realtime_args(
    left="left", right="right", high_speed=True, max_skew_ms="5")
ck("high_speed=True 且显式给 max_skew_ms 时保留 --max-skew-ms 5",
   "--max-skew-ms" in hs_rt_explicit and "5" in hs_rt_explicit,
   " ".join(hs_rt_explicit))

print("\n----- 2. 实时：--exposure-us 空串不拼 -----")
ck("空串不拼 --exposure-us", "--exposure-us" not in base_rt)
rt_exp = _actions.stereo_realtime_args(left="left", right="right",
                                       exposure_us="250")
ck("给了就拼 --exposure-us 250",
   "--exposure-us" in rt_exp and "250" in rt_exp,
   " ".join(rt_exp[-2:]))

# ----------------------------------------------------------------------
print("\n----- 3. 录制：--high-speed 开关 -----")

base_rec = _actions.record_args(out=str(ROOT / "outputs" / "probe"))
ck("默认不带 --high-speed", "--high-speed" not in base_rec)
hs_rec = _actions.record_args(out=str(ROOT / "outputs" / "probe"),
                              high_speed=True)
ck("high_speed=True 时带 --high-speed", "--high-speed" in hs_rec)
ck("录制也只加开关、不抄数字",
   not any(x in hs_rec for x in ("720", "300", "526", "100")),
   " ".join(x for x in hs_rec if x.isdigit()) or "（无数字）")
diff = [x for x in hs_rec if x not in base_rec] + \
       [x for x in base_rec if x not in hs_rec]
ck("录制：除 --high-speed 外其余参数逐项相同", diff == ["--high-speed"], str(diff))

ck("录制：空串不拼 --exposure-us", "--exposure-us" not in base_rec)
rec_exp = _actions.record_args(out=str(ROOT / "outputs" / "probe"),
                               exposure_us="100")
ck("录制：给了就拼 --exposure-us 100", "100" in rec_exp)

# ----------------------------------------------------------------------
print("\n----- 4. 这两个入口真的认这两个参数（否则 argv 是空转） -----")
# ⚠ 关键：`--high-speed` / `--exposure-us` 是在**共享参数块**
# `apps/_common.add_stereo_source_args()` 里声明的，不是各脚本自己写。
# 所以判据必须查那个函数 + 确认每个入口真的调了它 ——
# 只 grep 脚本正文会得到"没声明"的假红（本轮第一版就踩了）。
common_src = (ROOT / "apps" / "_common.py").read_text(encoding="utf-8")
block = common_src.split("def add_stereo_source_args")[1].split("\ndef ")[0]
ck("共享参数块声明了 --high-speed", '"--high-speed"' in block)
ck("共享参数块声明了 --exposure-us", '"--exposure-us"' in block)

for script in ("apps/run_realtime_stereo.py", "apps/record_stereo.py"):
    src = (ROOT / script).read_text(encoding="utf-8")
    ck(f"{script} 调用了 add_stereo_source_args（否则它没有这两个参数）",
       "add_stereo_source_args" in src)

# 反向自证：如果一个入口**不**调共享块，它就不该被 argv 传 --high-speed。
# 这里用 calibrate_stereo 做对照（它离线读图，但确实也调了共享块取 --left/--right，
# 所以只用"脚本正文是否自己又写了一份 --high-speed"来判，见第 5 节）。

# ----------------------------------------------------------------------
print("\n----- 5. 标定与拍板图的高速档口径（实时 joint / 拍板图透传，离线 chain 不传） -----")
# 2026-12-02 修正：
#   * `calibrate_stereo.py --method joint` 是**实时开相机**做双目标定，必须接收
#     `--high-speed` / `--exposure-us`，否则用户在 GUI 勾了「高速档（须按该档重标）」
#     却永远按全幅重标；
#   * `chain` / `chain_dual` 是**离线读图**，不开相机，传了也不拼；
#   * `capture_chain_frames` / `capture_pair_frame` 拍标定板图时真开相机，必须透传。
from pathlib import Path as _P  # noqa: E402

_joint_hs = _actions.calibrate_args(
    "joint", {}, "left", "right", "parallel", high_speed=True, exposure_us="100")
ck("实时 joint 标定勾高速档 → 透传 --high-speed 与 --exposure-us",
   "--high-speed" in _joint_hs and "--exposure-us" in _joint_hs and "100" in _joint_hs,
   " ".join(_joint_hs))

_joint_def = _actions.calibrate_args("joint", {}, "left", "right", "parallel")
ck("实时 joint 标定不勾高速档 → 不传 --high-speed / --exposure-us",
   "--high-speed" not in _joint_def and "--exposure-us" not in _joint_def,
   " ".join(_joint_def))

_fake_dirs = {k: _P("x") / k for k in (
    "left", "right", "ref_left", "ref_right", "board_b",
    "ref_pair_left", "ref_pair_right", "pair")}
for _offline_m in ("chain", "chain_dual"):
    _off_hs = _actions.calibrate_args(
        _offline_m, {}, "left", "right", "angled", dirs=_fake_dirs,
        high_speed=True, exposure_us="100")
    ck(f"离线 {_offline_m} 标定即使传 high_speed=True 也不拼 --high-speed",
       "--high-speed" not in _off_hs and "--exposure-us" not in _off_hs,
       " ".join(_off_hs))

_cap_hs = _actions.capture_chain_frames(
    stage="left", left="left", right="right", dirs=_fake_dirs,
    cols="8", rows="5", square="25", target="5",
    high_speed=True, exposure_us="100")
ck("拍标定板图（capture_chain_frames）勾高速档 → 透传 --high-speed 与 --exposure-us",
   "--high-speed" in _cap_hs and "--exposure-us" in _cap_hs and "100" in _cap_hs,
   " ".join(_cap_hs))

_pair_hs = _actions.capture_pair_frame(
    camera="left", dirs=_fake_dirs, cols="8", rows="5", square="25",
    high_speed=True, exposure_us="100")
ck("拍同框图（capture_pair_frame）勾高速档 → 透传 --high-speed 与 --exposure-us",
   "--high-speed" in _pair_hs and "--exposure-us" in _pair_hs and "100" in _pair_hs,
   " ".join(_pair_hs))

# ----------------------------------------------------------------------
print("\n----- 6. 预设只有一份（不许在 _actions 里再写一遍数字） -----")
act_src = (ROOT / "apps" / "_actions.py").read_text(encoding="utf-8")
ck("_actions 里没有 HIGH_SPEED_ 常量（预设只在 pair_source）",
   "HIGH_SPEED_WIDTH" not in act_src
   and "HIGH_SPEED_FPS" not in act_src)
from stereo import pair_source as ps  # noqa: E402
ck("pair_source 仍是预设的唯一定义处",
   hasattr(ps, "HIGH_SPEED_WIDTH") and hasattr(ps, "HIGH_SPEED_FPS"),
   f"{ps.HIGH_SPEED_WIDTH}x{ps.HIGH_SPEED_HEIGHT}@{ps.HIGH_SPEED_FPS}")

# ----------------------------------------------------------------------
print("\n----- 7. daemon RPC stereo.realtime.start 端到端传参（§6.8 第 2 卡） -----")
# 守的是"桥没有吞参数"：渲染层 → RPC → _actions.stereo_realtime_args → argv。
# 2026-12-13 审计发现 RPC 只透传 method/宽/高/fps/曝光，preset / detect_width /
# display_width / max_skew_ms / calib 全部丢失，而 dev 目标就是补这条通路。
from apps.daemon import server as _dserver  # noqa: E402

_captured: dict[str, object] = {}
_releases: list[str] = []


def _fake_launch(argv, title, **_kw):
    _captured["argv"] = list(argv)
    _captured["title"] = title
    return {"key": "k", "pid": 1, "log_path": "logs/tasks/k.log", "argv": list(argv)}


def _fake_release(reason):
    _releases.append(reason)
    return 0


_orig_launch = _dserver._launch_detached_task
_orig_release = _dserver._release_previews
_dserver._launch_detached_task = _fake_launch
_dserver._release_previews = _fake_release
try:
    _out = _dserver._rpc_stereo_realtime_start({
        "method": "color", "width": 1280, "height": 720, "fps": 30,
        "preset": "white_ball", "detect_width": 960, "display_width": 1600,
        "max_skew_ms": 45, "calib": "config/calib/x",
    })
finally:
    _dserver._launch_detached_task = _orig_launch
    _dserver._release_previews = _orig_release

_argv = _captured.get("argv") or []
_text = " ".join(str(x) for x in _argv)


def _has(flag: str, value: object | None = None) -> bool:
    if flag not in _argv:
        return False
    if value is None:
        return True
    idx = _argv.index(flag)
    return idx + 1 < len(_argv) and str(_argv[idx + 1]) == str(value)


ck("RPC 启动的是 run_realtime_stereo（argv 来源仍是 _actions）",
   any(str(x).endswith("run_realtime_stereo.py") for x in _argv), _text)
ck("RPC 透传 --preset", _has("--preset", "white_ball"), _text)
ck("RPC 透传 --detect-width", _has("--detect-width", 960), _text)
ck("RPC 透传 --display-width", _has("--display-width", 1600), _text)
ck("RPC 透传 --max-skew-ms", _has("--max-skew-ms", 45), _text)
ck("RPC 透传 --calib", _has("--calib", "config/calib/x"), _text)
ck("RPC 透传 width/height/fps", _has("--width", 1280) and _has("--height", 720)
   and _has("--fps", 30), _text)
ck("启动前释放**守护进程侧**预览源", _releases == ["stereo.realtime.start"],
   str(_releases))
ck("返回值带上实际释放数量（供界面说真话）", _out.get("released_previews") == 0,
   str(_out))

# 反向自证：UI 没给的字段绝不能凭空出现（"空控件 = 后端默认"）。
_captured.clear(); _releases.clear()
_dserver._launch_detached_task = _fake_launch
_dserver._release_previews = _fake_release
try:
    _dserver._rpc_stereo_realtime_start({"method": "motion"})
finally:
    _dserver._launch_detached_task = _orig_launch
    _dserver._release_previews = _orig_release
_argv2 = _captured.get("argv") or []
ck("只给 method 时不虚构 --preset/--calib/--width（空=后端默认）",
   "--preset" not in _argv2 and "--calib" not in _argv2
   and "--width" not in _argv2 and "--height" not in _argv2, " ".join(map(str, _argv2)))
ck("即使全空也按帧率派生 --max-skew-ms（默认 60）",
   "--max-skew-ms" in _argv2 and _argv2[_argv2.index("--max-skew-ms") + 1] == "60",
   " ".join(map(str, _argv2)))
_rejected = False
try:
    _dserver._rpc_stereo_realtime_start({"method": "hough"})
except ValueError:
    _rejected = True
ck("method 非法时直接拒绝（不 spawn）", _rejected)

# ----------------------------------------------------------------------
print("\n----- 8. F-M01 / F-M04 / F-M06 回归：METHOD_PLASTIC 与高速档传参 -----")
import tempfile  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402
from apps import _gui_stereo as _gs  # noqa: E402

ck("apps._gui_stereo 导入了 METHOD_PLASTIC（F-M01）",
   hasattr(_gs, "METHOD_PLASTIC") and _gs.METHOD_PLASTIC == "color")


class _Var:
    def __init__(self, v):
        self._v = v

    def get(self):
        return self._v

    def set(self, v):
        self._v = v


class _Status:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def set_status(self, text, level="info"):
        self.calls.append((text, level))


def _make_stub_stereo(*, high_speed: str = "1", method: str = "color"):
    win = object.__new__(_gs.StereoWindow)
    win.mode = "angled"
    win.task_owner = "stereo_angled"
    win._closed = False
    win.status = _Status()
    win.var_left = _Var("left")
    win.var_right = _Var("right")
    win.var_seconds = _Var("5")
    win.var_label = _Var("")
    win.var_container = _Var("mkv")
    win.var_cap_width = _Var("1920")
    win.var_cap_height = _Var("1080")
    win.var_cap_fps = _Var("30")
    win.var_high_speed = _Var(high_speed)
    win.var_exposure_us = _Var("120")
    win.var_no_save_session = _Var(False)
    win.var_cols = _Var("8")
    win.var_rows = _Var("5")
    win.var_square = _Var("25")
    win.var_target = _Var("40")
    win.var_stationary = _Var("3")
    win.var_sharpness = _Var("800")
    win.var_relaxed = _Var(False)
    win.var_pair_camera = _Var("left")
    win.var_method = _Var(_gs.METHODS["chain_dual"][0])
    win.ball = SimpleNamespace(method=lambda: method, preset=lambda: "")
    started: list[list[str]] = []
    win.app = SimpleNamespace(
        state=SimpleNamespace(
            profile=SimpleNamespace(name="p", width=1920, height=1080, fps=30),
            rig=SimpleNamespace(image_size=(720, 300)),
            _stereo_calib_path=lambda: Path("nonexistent.npz"),
        ),
        tasks=SimpleNamespace(
            start=lambda cmd, title, **_kw: started.append(list(cmd))
        ),
    )
    win._record_gate = lambda: (True, "")
    return win, started


# F-M01: 空 method 回退 METHOD_PLASTIC 不抛 NameError
_w_fm01, _st_fm01 = _make_stub_stereo(high_speed="", method="")
_w_fm01.var_cap_width = _Var("")
_w_fm01.var_cap_height = _Var("")
_w_fm01.var_cap_fps = _Var("")
with patch("apps._common.current_calibration", return_value=("calib", "")):
    _w_fm01._start_realtime_3d()
ck("F-M01：ball.method() 为空时回落 METHOD_PLASTIC 启动实时 3D",
   bool(_st_fm01) and "--method" in _st_fm01[0]
   and _st_fm01[0][_st_fm01[0].index("--method") + 1] == _gs.METHOD_PLASTIC,
   str(_st_fm01))

# F-M04: _start_record 在 high_speed=True 时不传残留宽/高/fps
_w_rec, _st_rec = _make_stub_stereo(high_speed="1")
_w_rec._start_record()
_rec_cmd = _st_rec[0] if _st_rec else []
ck("F-M04：_start_record 高速档不传 --width/--height/--fps",
   "--high-speed" in _rec_cmd and "--width" not in _rec_cmd
   and "--height" not in _rec_cmd and "--fps" not in _rec_cmd,
   " ".join(_rec_cmd))

# F-M04: _start_realtime_3d 在 high_speed=True 且局部残缺采集档时不拦截、不传 --width/--height/--fps/--max-skew-ms
_w_rt, _st_rt = _make_stub_stereo(high_speed="1")
_w_rt.var_cap_height = _Var("")  # 单边残留不应阻塞高速档
with patch("apps._common.current_calibration", return_value=("calib", "")):
    _w_rt._start_realtime_3d()
_rt_cmd = _st_rt[0] if _st_rt else []
ck("F-M04：_start_realtime_3d 高速档跳过 _cap_mode_fields 且省略 width/height/fps/max-skew-ms",
   "--high-speed" in _rt_cmd and "--width" not in _rt_cmd
   and "--height" not in _rt_cmd and "--fps" not in _rt_cmd
   and "--max-skew-ms" not in _rt_cmd,
   " ".join(_rt_cmd))

# F-M04: _chain_common + _chain_steps -> capture_pair_frame 透传 high_speed 与 exposure_us，不传宽/高/fps
_w_ch, _ = _make_stub_stereo(high_speed="1")
_common = _w_ch._chain_common()
with tempfile.TemporaryDirectory() as _td:
    _dirs = _actions.chain_dirs(Path(_td))
    _steps = _w_ch._chain_steps(
        _dirs, left=_common["left"], right=_common["right"],
        board_base=_common["board_base"], cap_kw=_common["cap_kw"],
        relax_after=_common["relax_after"])
_pair_cmd = _steps[-1][2]
ck("F-M04：_chain_common → capture_pair_frame 透传 --high-speed 与 --exposure-us，且不传宽/高/fps",
   "--high-speed" in _pair_cmd and "--exposure-us" in _pair_cmd and "120" in _pair_cmd
   and "--width" not in _pair_cmd and "--height" not in _pair_cmd and "--fps" not in _pair_cmd,
   " ".join(_pair_cmd))

# F-M06: _closed=True 时 7 个 on_done 回调均直接 return、不碰 status
_w_closed, _ = _make_stub_stereo(high_speed="")
_w_closed._closed = True
_dummy_task = SimpleNamespace(exit_code=0, stop_reason="", tail=[], log_path=None)
_w_closed._on_realtime_done(_dummy_task)
_w_closed._on_checked(_dummy_task)
_w_closed._on_verified(_dummy_task)
_w_closed._on_chain_checked(_dummy_task)
_w_closed._on_calibrated(_dummy_task)
_w_closed._on_record_done(_dummy_task, True)
_w_closed._on_offline_done(_dummy_task, "x")
ck("F-M06：_closed=True 时 7 个 on_done 回调安全跳过不改状态条",
   _w_closed.status.calls == [], str(_w_closed.status.calls))

print(f"\n共 {len(checks)} 项，不达标 {len(checks) - sum(1 for _, o in checks if o)} 项")
print(f"判定结果：{'全部通过' if ok_all else '有不达标项'}")
raise SystemExit(0 if ok_all else 1)
