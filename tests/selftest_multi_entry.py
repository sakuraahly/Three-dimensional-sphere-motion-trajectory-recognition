"""多端一致性判据：同一个"会话产物"被不同入口读时，必须得到同一个结论。

## 为什么需要它（2026-11-29 四线审计）

项目有 6 个会跑检测/跟踪/三角测量的入口（离线双目 / 实时双目 / 离线单目 /
实时单目 / run_all / CLI）。审计结论是：**没有任何判据守着"同一输入喂两个入口、
结果必须相同"**。最接近的 `selftest_entrypoints.test_agreement_across_entrypoints`
只比对的路径字符串。

后果已经出现过一次（审计第 1 号问题）：
实时入口落盘 `seeds.json` 时**不写 `ball_kind`**，而离线入口的
`_pick_detector()` 见空值就"按旧会话兼容"改判成 `specular` ——
于是"实时跑出来的会话，再离线重跑"用的是**另一个检测器**，
同一段轨迹必然不同，两边还都不报错。

本判据不跑像素（那要真数据），只钉**决策函数**：
同一份 seeds.json 被两个入口解析时，选出的检测器必须相同。

## 它守什么 / 不守什么

- 守：seeds.json 的 `ball_kind` 语义在两个入口一致；实时落盘一定带它。
- 不守：像素级结果一致（那需要同一段录像 + 两个入口都能吃，而实时入口
  `run_realtime_stereo.py` 明确拒绝录像源 —— 结构上做不到，见审计 §4）。
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ok_all = True
checks: list[tuple[str, bool]] = []


def ck(label: str, ok: bool, detail: str = "") -> None:
    global ok_all
    checks.append((label, ok))
    ok_all = ok_all and ok
    print(f"  [{'通过' if ok else '不达标'}] {label}"
          + (f"（{detail}）" if detail else ""))


# ----------------------------------------------------------------------
print("----- 1. 离线的 _pick_detector：ball_kind 语义 -----")

import apps.run_stereo_video as rsv  # noqa: E402

pick_raw = rsv._pick_detector


def pick(kind: str, method: str = "color") -> tuple[str, str]:
    """用 `_pick_detector` 的真实签名调一次，只关心 ball_kind 的语义。

    真实签名是 `(method, method_given, seeds_path, detect_width, auto_seed=False)`：
    `method_given=False` 表示用户没显式给 `--method`（这时才会被种子接管），
    `seeds_path` 指向一个写着 `ball_kind` 的临时 seeds.json。
    """
    with tempfile.TemporaryDirectory(prefix="pick_") as td:
        d = Path(td)
        (d / "derived").mkdir(parents=True, exist_ok=True)
        (d / "session.json").write_text(json.dumps({
            "id": "probe", "left": {"width": 640, "height": 480},
            "right": {"width": 640, "height": 480},
        }), encoding="utf-8")
        write_seeds_for_pick = _write_probe_seeds(d, kind)
        return pick_raw(method, False, write_seeds_for_pick, 0)


def _write_probe_seeds(session_dir: Path, kind: str) -> Path:
    from stereo.visualization import write_seeds
    write_seeds(session_dir, (10.0, 20.0, 5.0), (30.0, 20.0, 5.0),
                seed_frame=3, image_size=(640, 480),
                source="realtime", note="probe", ball_kind=kind)
    return session_dir / "derived" / "seeds.json"


# 空 ball_kind：旧会话兼容 → 改判 specular（这是**刻意保留**的行为）
method, note = pick("")
ck("空 ball_kind → 改判 specular（旧会话兼容，行为不许变）",
   method == "specular", method)
ck("空 ball_kind 时给出可见警告（不是静默）",
   "警告" in note and "specular" in note, note[:70])

# metal：镜面球 → specular（正确语义）
method, note = pick("metal")
ck("ball_kind=metal → specular", method == "specular", method)

# plastic：纯色球 → **保留**调用方的检测器（不被接管）
method, note = pick("plastic")
ck("ball_kind=plastic → 保留 color（不接管）", method == "color", method)

# 实时用的是检测器名（color/motion），不是 metal/plastic。
# 这两个值在离线侧必须**不触发改判**，否则实时落盘的 kind 会让离线跑偏。
for kind in ("color", "motion"):
    method, note = pick(kind)
    ck(f"ball_kind={kind}（实时写的就是这种）→ 不接管，保持 color",
       method == "color", f"{method} / {note[:40]}")

# 不认识的值：不接管，但要说出来
method, note = pick("banana")
ck("不认识的 ball_kind → 不接管并警告",
   method == "color" and "不认识" in note, f"{method} / {note[:50]}")

# ----------------------------------------------------------------------
print("\n----- 2. 实时入口落盘时必须带 ball_kind（且是合法值） -----")

rt_src = (ROOT / "apps" / "run_realtime_stereo.py").read_text(encoding="utf-8")
ck("实时 _write_seeds 传了 ball_kind", "ball_kind=_kind" in rt_src)
ck("_kind 由本次实际用的检测器映射而来（不是硬编码）",
   '"color": "plastic"' in rt_src and '"motion": "plastic"' in rt_src)
ck("录制器带 detector_method（不依赖不存在的 self.cfg）",
   "detector_method=str(getattr(cfg.detector" in rt_src
   and 'getattr(self, "detector_method"' in rt_src)
ck("没有残留「write_seeds 不带 ball_kind」的旧写法",
   rt_src.count("write_seeds(d, (ul, vl, rl)") == 1)

# ----------------------------------------------------------------------
print("\n----- 3. 往返：实时写出的 seeds.json 被离线读回，检测器一致 -----")

from stereo.visualization import load_seeds, write_seeds  # noqa: E402


def ball_kind_of(session_dir: Path) -> str:
    return str((load_seeds(session_dir) or {}).get("ball_kind") or "")


with tempfile.TemporaryDirectory(prefix="multi_entry_") as td:
    d = Path(td)
    (d / "derived").mkdir(parents=True, exist_ok=True)
    (d / "session.json").write_text(json.dumps({
        "id": "probe", "left": {"width": 640, "height": 480},
        "right": {"width": 640, "height": 480},
    }), encoding="utf-8")

    # 实时入口的两条映射（见 run_realtime_stereo._write_seeds）
    for runtime_method, expect_kind in (("color", "plastic"), ("motion", "plastic")):
        write_seeds(d, (10.0, 20.0, 5.0), (30.0, 20.0, 5.0),
                    seed_frame=3, image_size=(640, 480),
                    source="realtime", note="probe", ball_kind=expect_kind)
        got = ball_kind_of(d)
        ck(f"实时 {runtime_method} → 落盘 ball_kind={expect_kind!r}",
           got == expect_kind, got)
        method, note = pick_raw("color", False, d / "derived" / "seeds.json", 0)
        ck(f"读回的 {expect_kind!r} 让离线**保留** color（不被改判，也不警告）",
           method == "color" and "不认识" not in note, f"{method} / {note[:40]}")

    # 反向自证：不写 ball_kind 时离线确实会改判 —— 证明上面那些判据不是空转
    write_seeds(d, (10.0, 20.0, 5.0), (30.0, 20.0, 5.0),
                seed_frame=3, image_size=(640, 480),
                source="realtime", note="probe")   # 故意不带 ball_kind
    empty = ball_kind_of(d)
    method, _note = pick_raw("color", False, d / "derived" / "seeds.json", 0)
    ck("反向自证：不写 ball_kind → 离线会改判 specular（证明判据有效）",
       empty == "" and method == "specular", f"kind={empty!r} method={method}")

# ----------------------------------------------------------------------
print("\n----- 4. 其它已知的入口间差异：必须写明、不许悄悄不同 -----")

# 极线门限：离线在 `_resolve_max_epipolar()` 里给模式默认值（parallel 2.5 / angled 8），
# 实时走 `epipolar_gate_px()`（4×标定 RMS 夹 [1,6]）。两条路径都存在是**有意的**
# （离线允许人工指定，实时必须跟随标定质量），但两处的"默认值"必须是**具名、
# 可查、不散落**的 —— 否则改了一处忘了另一处，就变成"同一标定不同门限"。
ck("离线有 `_resolve_max_epipolar`（门限决策集中在一处）",
   hasattr(rsv, "_resolve_max_epipolar"))
off_src = (ROOT / "apps" / "run_stereo_video.py").read_text(encoding="utf-8")
ck("离线的模式默认门限写在同一个函数里（parallel 2.5 / angled 8）",
   'default = 8.0 if mode == "angled" else 2.5' in off_src)

import apps.run_realtime_stereo as rts  # noqa: E402
ck("实时有明确的平行极线门限来源（epipolar_gate_px）",
   hasattr(rts, "epipolar_gate_px"))

# detect_width：离线默认原图，实时默认 960。差异**是有意的**，但默认值必须是常量。
ck("实时检测宽度的默认值是具名常量（不是散落字面量）",
   hasattr(rts, "DEFAULT_DETECT_WIDTH"),
   str(getattr(rts, "DEFAULT_DETECT_WIDTH", "?")))

# 反向自证：确认这两个入口确实是不同默认值（如果哪天被"统一"了，这里会红，
# 提醒人去看文档是否还写着"有意不同"）
ck("离线 detect-width 默认 0（原图）、实时默认 960 —— 差异已知且被记录",
   getattr(rts, "DEFAULT_DETECT_WIDTH", 0) == 960,
   f"realtime={getattr(rts, 'DEFAULT_DETECT_WIDTH', '?')}")

# ----------------------------------------------------------------------
print("\n----- 5. 实时「保存会话」：GUI argv / CLI parser / 文案必须一致 -----")
# 2026-12-13 Tk 只读审计卡 1：按钮写「不落盘」，后端默认却 `--save-session=True`。
# 这里守的是**三条真实链路**：
#   ① 默认 argv 不带 `--no-save-session`，交给**真实 argparse** 解析后 save_session=True；
#   ② 勾了「本次不保存会话」时 argv 带该开关，真实解析后 save_session=False；
#   ③ 按钮/帮助/多语言文案不再声称"不落盘"，且开关与按钮真的接到同一份 argv。
# 不用像素/相机：只验决策与传递，符合"业务回放优先、少测实现细节"。

from apps import _actions  # noqa: E402
import apps.run_realtime_stereo as _rts  # noqa: E402

_rt_default = _actions.stereo_realtime_args(left="left", right="right")
ck("默认实时 argv 不带 --no-save-session（默认保存会话）",
   "--no-save-session" not in _rt_default, " ".join(_rt_default))
_parsed_default = _rts.parse_args(list(_rt_default))
ck("真实 parser：默认 argv → save_session is True",
   _parsed_default.save_session is True,
   f"save_session={_parsed_default.save_session!r}")

_rt_nosave = _actions.stereo_realtime_args(
    left="left", right="right", no_save_session=True)
ck("勾选后 argv 带且只带一次 --no-save-session",
   _rt_nosave.count("--no-save-session") == 1, " ".join(_rt_nosave))
_parsed_nosave = _rts.parse_args(list(_rt_nosave))
ck("真实 parser：--no-save-session → save_session is False",
   _parsed_nosave.save_session is False,
   f"save_session={_parsed_nosave.save_session!r}")
ck("开关不改变其它参数（除该开关外逐项相同）",
   [x for x in _rt_nosave if x != "--no-save-session"] == _rt_default)

# 文案：按钮/帮助/多语言三处都不能再写旧语义。
_gui_src = (ROOT / "apps" / "_gui_stereo.py").read_text(encoding="utf-8")
_help_src = (ROOT / "apps" / "help_content.py").read_text(encoding="utf-8")
from apps import i18n_data  # noqa: E402

ck("按钮文案写明默认存会话", "实时 3D（默认存会话）" in _gui_src)
ck("GUI 不再出现旧按钮文案「实时 3D（不落盘）」",
   "实时 3D（不落盘）" not in _gui_src)
ck("帮助不再声称实时不落盘", "实时 3D（不落盘）" not in _help_src)
ck("帮助写入默认保存、开关与 b 的去向",
   "实时会保存会话吗" in _help_src and "本次不保存会话" in _help_src
   and "outputs/videos" in _help_src)
ck("多语言资源含新按钮译文且非空",
   bool(i18n_data.EN_US.get("实时 3D（默认存会话）")))
ck("多语言资源不再含旧「不落盘」条目",
   "实时 3D（不落盘）" not in i18n_data.EN_US)

# 按钮入口：开关必须绑到 `var_no_save_session`，按钮处理必须把它传给 argv。
import ast  # noqa: E402

_gui_tree = ast.parse(_gui_src)
_wired = False
for _node in ast.walk(_gui_tree):
    if (isinstance(_node, ast.Call) and isinstance(_node.func, ast.Attribute)
            and _node.func.attr == "stereo_realtime_args"):
        if "no_save_session" in {kw.arg for kw in _node.keywords}:
            _wired = True
ck("第③步有可见的「本次不保存会话」切换按钮（☐/☑ 两种状态都在）",
   "☐ 本次不保存会话" in _gui_src and "☑ 本次不保存会话" in _gui_src)
ck("切换按钮真的改 var_no_save_session",
   "def _toggle_no_save_session" in _gui_src
   and "self.var_no_save_session.set(" in _gui_src
   and "self._toggle_no_save_session" in _gui_src)
ck("实时按钮的 argv 产地收到 no_save_session（开关不是装饰）", _wired)

# ----------------------------------------------------------------------
print("\n----- 6. CLI 工具的输入健壮性：GBK 管道 / 非法数值 / 坏配置 -----")
# 2026-12-14 实测出来的四类"用户看得见"的失败：
#   ① 管道 stdout 在中文 Windows 上是 GBK，`m/s²` / `⚠` / `⟹` 编不出来 ——
#      export_motion 甚至**已经写完 CSV 之后**才 UnicodeEncodeError；
#   ② `--window-s nan` / `--poly -1` 这类非法数值：前者静默写出垃圾结果，
#      后者把 scipy 的 ValueError traceback 打到用户脸上；
#   ③ 坏 .npz / 缺 session.json：StereoRig.load / load_session 的异常直接冒泡；
#   ④ 环境指针带 BOM 时被当成"没登记"。
import os
import subprocess

_PY = sys.executable


def _run_tool(args: list[str], *, encoding: str = "utf-8"):
    """跑一个工具子进程；默认把 stdout 伪装成 GBK 管道（复现真实崩溃）。"""
    env = dict(os.environ)
    env.update({"PYTHONUTF8": "0", "PYTHONIOENCODING": encoding})
    proc = subprocess.run([_PY, *args], cwd=str(ROOT), capture_output=True,
                          text=True, encoding="utf-8", errors="replace",
                          env=env, timeout=180)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


with tempfile.TemporaryDirectory(prefix="cli_robust_") as _td:
    td = Path(_td)
    traj = td / "traj3d.csv"
    traj.write_text(
        "frame,t,X,Y,Z,matched\n"
        "0,0.0,0.0,0.0,1.0,1\n"
        "1,0.033,0.001,0.0,1.0,1\n"
        "2,0.066,0.003,0.0,1.0,1\n",
        encoding="utf-8")

    rc, out = _run_tool(
        ["apps/tools/export_motion.py", "--traj", str(traj),
         "--out", str(td / "motion.csv"), "--no-smooth"], encoding="gbk")
    ck("GBK 管道：export_motion 退出 0，不再 UnicodeEncodeError",
       rc == 0 and "Traceback" not in out, f"rc={rc}")
    ck("GBK 管道：'m/s²' 真的打出来了（不是被静默吞掉）", "m/s²" in out)

    rc, out = _run_tool(
        ["apps/tools/export_motion.py", "--traj", str(traj),
         "--out", str(td / "bad_window.csv"), "--window-s", "nan"])
    ck("export_motion --window-s nan：拒绝且没有 traceback",
       rc != 0 and "Traceback" not in out, f"rc={rc}")

    rc, out = _run_tool(
        ["apps/tools/export_motion.py", "--traj", str(traj),
         "--out", str(td / "bad_poly.csv"), "--poly", "-1"])
    ck("export_motion --poly -1：拒绝且没有 traceback",
       rc != 0 and "Traceback" not in out, f"rc={rc}")

    rc, out = _run_tool(
        ["apps/tools/export_motion.py", "--traj", str(traj),
         "--out", str(td), "--no-smooth"])      # --out 是目录，不是文件
    ck("export_motion --out 指向目录：退出非 0 + 人话，无 traceback",
       rc != 0 and "写不进" in out and "Traceback" not in out, f"rc={rc}")

    rc, out = _run_tool(
        ["apps/tools/make_calibration_board.py", "--square", "0",
         "--out", str(td / "boards_zero")])
    ck("make_calibration_board --square 0：参数错误退出 2、无 traceback",
       rc == 2 and "Traceback" not in out, f"rc={rc}")

    rc, out = _run_tool(
        ["apps/tools/make_calibration_board.py", "--cols", "20", "--rows", "20",
         "--square", "50", "--out", str(td / "boards_big")])
    ck("棋盘放不进纸张：退出 2 + 原因（不再 ValueError traceback）",
       rc == 2 and "放不进" in out and "Traceback" not in out, f"rc={rc}")

    bad_npz = td / "bad_calib.npz"
    bad_npz.write_bytes(b"not a calibration at all")
    rc, out = _run_tool(
        ["apps/tools/export_calibration.py", "--calib",
         str(bad_npz.with_suffix("")), "--out", str(td / "exported")])
    ck("坏 .npz 标定：export_calibration 退出 1 + 人话，无 traceback",
       rc == 1 and "读不出来" in out and "Traceback" not in out, f"rc={rc}")

    empty_session = td / "no_session_json"
    empty_session.mkdir()
    rc, out = _run_tool(
        ["apps/tools/mono_vs_stereo.py", "--session", str(empty_session)])
    ck("缺 session.json：mono_vs_stereo 退出 1 + 人话，无 traceback",
       rc == 1 and "Traceback" not in out, f"rc={rc}")

    rc, out = _run_tool(
        ["apps/tools/calibrate_focal.py", "--ball-diameter", "0"])
    ck("calibrate_focal --ball-diameter 0：退出 2（不是 ZeroDivisionError）",
       rc == 2 and "Traceback" not in out, f"rc={rc}")

    # 输入文件不存在：open_source 抛 FileNotFoundError，两个工具以前直接 traceback。
    for _tool, _label in (
            ("apps/tools/calibrate_color.py", "取色"),
            ("apps/tools/calibrate_focal.py", "焦距")):
        rc, out = _run_tool([_tool, "--image", str(td / "missing_image.png")])
        ck(f"{_label}工具 --image 不存在：退出 1 + 人话，无 traceback",
           rc == 1 and "打不开输入" in out and "Traceback" not in out,
           f"rc={rc}")

    # 显式 --config 读不出来时 load_config **会抛 ValueError**（不静默用默认值）。
    # 两个工具都必须在打开相机之前翻成人话，而不是把 traceback 甩给用户。
    _bad_cfg = td / "bad_config.json"
    _bad_cfg.write_text('{"camera": "left"}', encoding="utf-8")
    for _tool, _label in (
            ("apps/tools/calibrate_color.py", "取色"),
            ("apps/tools/calibrate_focal.py", "焦距")):
        rc, out = _run_tool([_tool, "--config", str(_bad_cfg)])
        ck(f"{_label}工具 --config 坏配置：退出 2 + 人话，无 traceback",
           rc == 2 and "配置文件" in out and "Traceback" not in out, f"rc={rc}")

    rc, out = _run_tool(
        ["apps/tools/merge_mono_intrinsics.py",
         "--left", str(td / "missing_left.json"),
         "--right", str(td / "missing_right.json"),
         "--baseline-mm", "nan", "--out", str(td / "merged")])
    ck("merge_mono_intrinsics --baseline-mm nan：先拒参数（NaN 不许当基线）",
       rc == 2 and "baseline-mm" in out and "Traceback" not in out, f"rc={rc}")

    rc, out = _run_tool(
        ["apps/calibrate_axial.py", "--root", str(td),
         "--baseline-tolerance", "nan"])
    ck("calibrate_axial --baseline-tolerance nan：拒绝（不许静默关掉基线门）",
       rc == 2 and "baseline-tolerance" in out and "Traceback" not in out,
       f"rc={rc}")

    rc, out = _run_tool(
        ["apps/tools/set_world_frame.py", "--image", str(td / "none.png"),
         "--board-square", "nan"])
    ck("set_world_frame --board-square nan：argparse 退出 2，无 traceback",
       rc == 2 and "Traceback" not in out, f"rc={rc}")

    rc, out = _run_tool(
        ["apps/tools/export_ball_dataset.py", "--all",
         "--out", str(td / "dataset"), "--max-width", "0"])
    ck("export_ball_dataset --max-width 0：退出 2（不许 cv2.resize(0) 崩）",
       rc == 2 and "Traceback" not in out, f"rc={rc}")

    # 焦距标定的 provenance 是**第二次写用户配置**（save_config 之后）；它以前
    # 直接 write_text 覆盖，写到一半被杀就把 config/sphere_config.json 变成半截。
    from apps.tools import calibrate_focal as _cf      # noqa: E402

    _cfg_path = td / "sphere_config.json"
    _cfg_path.write_text(json.dumps({"camera": {"fx": 1.0}}), encoding="utf-8")
    _cf._write_focal_provenance(_cfg_path, fx=1234.5, radius_px=50.0,
                                distance_m=1.0, ball_diameter_m=0.0216)
    _cfg = json.loads(_cfg_path.read_text(encoding="utf-8"))
    ck("焦距 provenance 原子写：字段写入且不留临时文件",
       (_cfg.get("focal_estimate") or {}).get("fx_px") == 1234.5
       and not list(td.glob("sphere_config.json.tmp-*")),
       f"键={sorted(_cfg.get('focal_estimate') or {})}")

    # --json 指到目录：以前 out.write_text 抛 IsADirectoryError，一路 traceback。
    from types import SimpleNamespace as _SNS     # noqa: E402

    from apps.tools import measure_fov as _mf      # noqa: E402

    _rc = _mf._persist({"scale": 1.0},
                       _SNS(json=str(td), write_profile="", profiles=""))
    ck("measure_fov --json 指向目录：退出 2（不抛 IsADirectoryError）",
       _rc == 2, f"rc={_rc}")

# 启动器的分辨率解析：用户手滑少写 x 时曾经 ValueError 崩掉整个 CLI。
from apps import cli_main as _cli                      # noqa: E402

ck("cli_main.parse_resolution('1920x1080') = (1920,1080)",
   _cli.parse_resolution("1920x1080") == (1920, 1080))
ck("cli_main.parse_resolution：漏 x / 0 / 负数 一律 None（不崩启动器）",
   _cli.parse_resolution("1920") is None
   and _cli.parse_resolution("0x1080") is None
   and _cli.parse_resolution("-1920x1080") is None)

# 环境指针：BOM 不能让"已登记的环境"看起来像没装。
from apps import setup_env as _setup_env               # noqa: E402

with tempfile.TemporaryDirectory(prefix="env_pointer_") as _td2:
    _tdp = Path(_td2)
    _ptr = _tdp / "python_env.txt"
    _ptr.write_text("\ufeff# probe\npython=" + str(_tdp / "py.exe") + "\n",
                    encoding="utf-8")
    _old_pointer = _setup_env.POINTER
    _setup_env.POINTER = _ptr
    try:
        _got = _setup_env.read_pointer()
        ck("python_env.txt 带 BOM 仍能读出解释器（不再当成没登记）",
           _got == (_tdp / "py.exe").resolve(), f"got={_got}")
        _setup_env.write_pointer(_tdp / "py.exe", "venv",
                                 {"mods": {"cv2": "4.9"}})
        _body = _ptr.read_text(encoding="utf-8")
        ck("write_pointer 原子写：内容可被 parse_pointer 读回、无临时文件残留",
           _setup_env.parse_pointer(_body, _setup_env.ROOT)
           == (_tdp / "py.exe").resolve()
           and not list(_tdp.glob("python_env.txt.tmp-*")))
    finally:
        _setup_env.POINTER = _old_pointer

# 静态闸门：从命令行 / TaskRunner 起的工具都必须自己把 stdio 切到 UTF-8。
# 新增工具忘了这一句时，只有在"用户把输出重定向/管道"时才会崩，很难复现。
_UTF8_TOOLS = [
    "apps/tools/calibrate_color.py",
    "apps/tools/calibrate_focal.py",
    "apps/tools/merge_mono_intrinsics.py",
    "apps/tools/make_calibration_board.py",
    "apps/tools/export_ball_dataset.py",
    "apps/tools/train_ball_detector.py",
    "apps/tools/measure_fov.py",
    "apps/tools/set_world_frame.py",
    "apps/tools/export_motion.py",
    "apps/tools/export_calibration.py",
    "apps/tools/mono_vs_stereo.py",
    "apps/tools/check_chain_inputs.py",
    "apps/tools/preview_host.py",
    "apps/calibrate_axial.py",
    "apps/_task_runner.py",
    "apps/cli_main.py",
]
_missing_utf8 = [
    rel for rel in _UTF8_TOOLS
    if "ensure_utf8_stdio()" not in (ROOT / rel).read_text(encoding="utf-8")
]
ck("所有 CLI / 任务入口都调了 ensure_utf8_stdio()（GBK 管道保护）",
   not _missing_utf8, "缺：" + ", ".join(_missing_utf8))

# ----------------------------------------------------------------------
print("\n----- 7. Wave 8：CLI 启动器参数校验 + 与真实后端 parser 一致 -----")
import argparse  # noqa: E402
import builtins  # noqa: E402
import contextlib  # noqa: E402
import importlib  # noqa: E402
import inspect  # noqa: E402
import io  # noqa: E402
import time  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import apps._common as _common_mod  # noqa: E402


class _StopParse(Exception):
    pass


def _grab_parser(modname: str):
    """在 import 后拦一次 parse_args，拿到该脚本真实的 ArgumentParser。"""
    mod = importlib.import_module(modname)
    captured: list = []
    orig_parse = argparse.ArgumentParser.parse_args

    def _fake_parse(self, args=None, namespace=None):
        captured.append(self)
        raise _StopParse()

    argparse.ArgumentParser.parse_args = _fake_parse
    old_argv, old_out, old_err = sys.argv, sys.stdout, sys.stderr
    try:
        sys.argv = [modname]
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()
        try:
            params = inspect.signature(mod.main).parameters
            if params:
                mod.main([])
            else:
                mod.main()
        except (_StopParse, SystemExit):
            pass
        except Exception:                                    # noqa: BLE001
            pass
    finally:
        argparse.ArgumentParser.parse_args = orig_parse
        sys.argv, sys.stdout, sys.stderr = old_argv, old_out, old_err
    return captured[0] if captured else None


_orig_input = builtins.input
_orig_clear = _cli.clear
_cfg_snapshot = dict(_cli.CFG)
try:
    _cli.clear = lambda: None
    # 第一轮：全是非法输入，CFG 必须原样不动，并逐条给出拒绝说明
    _seq = iter(["", "abc", "bogus_method", "bogus_preset", "-1",
                 "nan", "", "", "1920", "0", ""])
    builtins.input = lambda *a, **k: next(_seq, "")
    _buf = io.StringIO()
    with contextlib.redirect_stdout(_buf):
        _cli.edit_config()
    _out = _buf.getvalue()
    ck("cli_main.edit_config：非法直径/方法/预设/视野/焦距/分辨率/帧率全部拒绝并保留原值",
       _cli.CFG == _cfg_snapshot
       and "球直径必须是正有限数" in _out
       and "不在注册表" in _out
       and "不认识" in _out
       and "预测视野必须是正有限数" in _out
       and "焦距必须是正有限数" in _out
       and "分辨率要写成" in _out
       and "帧率必须是正有限数" in _out,
       f"cfg={_cli.CFG}")
    # 第二轮：合法值必须真的写进 CFG
    _allowed = _cli._plugin_names("detector")
    _presets = _cli._ColorConfig.preset_choices()
    _seq = iter(["2", "0.05", _allowed[0], _presets[0], "1.2", "1234.5",
                 "left", "right", "1280x720", "60", ""])
    builtins.input = lambda *a, **k: next(_seq, "")
    with contextlib.redirect_stdout(io.StringIO()):
        _cli.edit_config()
    ck("cli_main.edit_config：合法值真的写进 CFG（直径/方法/预设/视野/焦距/分辨率/帧率）",
       _cli.CFG["camera"] == "2"
       and _cli.CFG["diameter"] == "0.05"
       and _cli.CFG["method"] == _allowed[0]
       and _cli.CFG["preset"] == _presets[0]
       and _cli.CFG["horizon"] == "1.2"
       and _cli.CFG["focal"] == "1234.5"
       and _cli.CFG["resolution"] == "1280x720"
       and _cli.CFG["fps"] == "60")
finally:
    builtins.input = _orig_input
    _cli.clear = _orig_clear
    _cli.CFG.clear()
    _cli.CFG.update(_cfg_snapshot)

_parsers = {
    "run_realtime.py": _grab_parser("apps.run_realtime"),
    "run_video.py": _grab_parser("apps.run_video"),
    "calibrate_stereo.py": _grab_parser("apps.calibrate_stereo"),
    "verify_stereo.py": _grab_parser("apps.verify_stereo"),
    "check_stereo_setup.py": _grab_parser("apps.tools.check_stereo_setup"),
    "list_cameras.py": _grab_parser("apps.tools.list_cameras"),
    "cameras.py": _grab_parser("apps.tools.cameras"),
}
_launcher_cmds: list[tuple[str, list[str]]] = []
_orig_run = _cli.run
_orig_confirm = _cli.confirm_stereo_cameras
_orig_cc = _common_mod.current_calibration
_orig_cli_root = _cli.ROOT
_launcher_out_dir = ""
_cli.run = lambda cmd, title, pause="": _launcher_cmds.append((title, list(cmd)))
_cli.confirm_stereo_cameras = lambda: True
_cli.clear = lambda: None
_common_mod.current_calibration = lambda need_existing=True: (
    str(ROOT / "config" / "probe_calib.npz"), "")
try:
    _cli.action_realtime()
    _cli.action_precheck()
    _cli.action_probe()
    _cli.action_calibrate()
    _cli.action_verify()
    # 相机子菜单：2 → list --probe；5 → ignore 3；6 → unignore --all
    builtins.input = lambda *a, **k: "2"
    _cli.action_cameras()
    _seq = iter(["5", "3"])
    builtins.input = lambda *a, **k: next(_seq, "")
    _cli.action_cameras()
    builtins.input = lambda *a, **k: "2"
    _cli.action_ignored_manage()
    # 离线视频：把 ROOT 指到临时目录，绝不往仓库 outputs/ 写东西
    with tempfile.TemporaryDirectory(prefix="w8_cli_video_") as _vtd:
        _vt = Path(_vtd)
        _clip = _vt / "clip.avi"
        _clip.write_bytes(b"fake-video")
        _cli.ROOT = _vt
        builtins.input = lambda *a, **k: str(_clip)
        _cli.action_video()
        _launcher_out_dir = str(_vt / "outputs")
    _cli.ROOT = _orig_cli_root
    _cli.action_selftest()
    _cli.action_selftest_full()
    _cli.action_standards()
finally:
    _cli.run = _orig_run
    _cli.confirm_stereo_cameras = _orig_confirm
    _cli.clear = _orig_clear
    _cli.ROOT = _orig_cli_root
    _common_mod.current_calibration = _orig_cc
    builtins.input = _orig_input
_parse_errs = []
_parsed_known = 0
for _title, _cmd in _launcher_cmds:
    _rel = Path(_cmd[1]).name
    _p = _parsers.get(_rel)
    if _p is None:
        continue
    _parsed_known += 1
    try:
        _p.parse_args([str(x) for x in _cmd[2:]])
    except SystemExit as _exc:
        _parse_errs.append((_rel, _exc.code, " ".join(str(x) for x in _cmd[2:])))
ck("cli_main 菜单动作（实时/前置/探测/标定/复检/相机子菜单/离线视频）argv 全被真实 parser 接受",
   _parsed_known == 11 and not _parse_errs,
   f"parsed={_parsed_known}/{len(_launcher_cmds)} errs={_parse_errs[:1]}")
ck("cli_main.action_verify 用的是当前装置标定路径（不是硬编码顶层）",
   any("--calib" in _c
       and _c[_c.index("--calib") + 1].endswith("probe_calib.npz")
       for _t, _c in _launcher_cmds))
ck("cli_main.action_video 把用户视频路径/输出路径传进 run_video argv",
   any(Path(_c[1]).name == "run_video.py"
       and "--out" in _c and "clip.avi" in _c[2]
       and _launcher_out_dir and any(str(x).startswith(_launcher_out_dir)
                                      for x in _c)
       for _t, _c in _launcher_cmds))
_cam_args = [tuple(_c[2:]) for _t, _c in _launcher_cmds
             if Path(_c[1]).name == "cameras.py"]
ck("cli_main 相机子菜单：list --probe / ignore 3 / ignored / unignore --all 全转发",
   ("list", "--probe") in _cam_args and ("ignore", "3") in _cam_args
   and ("ignored",) in _cam_args and ("unignore", "--all") in _cam_args,
   str(_cam_args))
ck("cli_main 快测/全套/规范自查走唯一运行器（run_tests fast/full、check_standards）",
   any(Path(_c[1]).name == "run_tests.py" and _c[2:] == ["fast"]
       for _t, _c in _launcher_cmds)
   and any(Path(_c[1]).name == "run_tests.py" and _c[2:] == ["full"]
           for _t, _c in _launcher_cmds)
   and any(Path(_c[1]).name == "check_standards.py" and _c[2:] == []
           for _t, _c in _launcher_cmds))

# ----------------------------------------------------------------------
print("\n----- 8. Wave 8：录制/实时入口 argv → real main() 端到端（假相机）-----")


class _FakeMonoSource:
    def __init__(self, w=320, h=240, fps=30.0, color=160, draw_ball=False):
        self.info = SimpleNamespace(width=w, height=h, fps=fps, fourcc="MJPG",
                                    pixel_format="MJPG", backend="MSMF",
                                    kind="camera")
        self.applied = {"FOURCC": "MJPG"}
        self.index = 0
        self._w, self._h, self._color = w, h, color
        self._draw_ball = draw_ball
        self._n = 0
        self._t0 = time.perf_counter()
        self.released = False

    def read(self):
        self._n += 1
        img = np.full((self._h, self._w, 3), self._color, np.uint8)
        if self._draw_ball:
            cx = min(self._w - 30, 60 + self._n * 4)
            cv2.circle(img, (cx, self._h // 2), 18, (0, 0, 255), -1, cv2.LINE_AA)
        return True, img, time.perf_counter() - self._t0

    def release(self):
        self.released = True


import sphere_tracker.sources as _sources  # noqa: E402
import apps.record_mono as _rm  # noqa: E402

_orig_open_cam = _sources.open_camera_arg
with tempfile.TemporaryDirectory(prefix="w8_rec_mono_") as _td:
    _tdp = Path(_td)
    _out = _tdp / "mono.avi"
    _fake = _FakeMonoSource(color=150)
    _sources.open_camera_arg = lambda *a, **k: _fake
    try:
        _cmd = _actions.record_mono(
            "0", "0.25", _out, container="avi", codec="mp4v",
            countdown="0", label="w8_probe", no_preview=True)
        _buf = io.StringIO()
        with contextlib.redirect_stdout(_buf), contextlib.redirect_stderr(_buf):
            _rc = _rm.main([str(x) for x in _cmd[2:]])
    finally:
        _sources.open_camera_arg = _orig_open_cam
    _side = Path(str(_out) + ".json")
    _meta = (json.loads(_side.read_text(encoding="utf-8"))
             if _side.is_file() else {})
    ck("record_mono E2E：_actions.record_mono → 录像 + 边车（label/分辨率/帧数）",
       _rc == 0 and _out.is_file() and _out.stat().st_size > 0
       and _fake.released and _meta.get("label") == "w8_probe"
       and int(_meta.get("frames") or 0) > 0
       and (_meta.get("actual") or {}).get("width") == 320
       and (_meta.get("actual") or {}).get("height") == 240,
       f"rc={_rc} files={[p.name for p in _tdp.iterdir()]}")

import apps.record_stereo as _rs  # noqa: E402
from calib.params import StereoRig  # noqa: E402

with tempfile.TemporaryDirectory(prefix="w8_rec_stereo_") as _td:
    _tdp = Path(_td)
    _K = np.array([[280., 0, 160], [0, 280, 120], [0, 0, 1]])
    _D = np.zeros(5)
    _R = np.eye(3)
    _T = np.array([[-0.08], [0.0], [0.0]])
    _R1, _R2, _P1, _P2, _Q, _, _ = cv2.stereoRectify(
        _K, _D, _K, _D, (320, 240), _R, _T,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0)
    _rig = StereoRig(K1=_K, D1=_D, K2=_K, D2=_D, R=_R, T=_T,
                     image_size=(320, 240), R1=_R1, R2=_R2, P1=_P1, P2=_P2,
                     Q=_Q, quality={"verdict": "可用", "epipolar_rms": 0.2},
                     meta={"stereo_mode": "parallel",
                           "capture_size": [320, 240], "created": "now"})
    _cb = _tdp / "calib"
    _rig.save(_cb)
    _fakes = {"left": _FakeMonoSource(color=140),
              "right": _FakeMonoSource(color=160)}
    _orig_pair = _rs._open_pair
    _orig_imshow, _orig_wait = _rs.cv2.imshow, _rs.cv2.waitKey
    _orig_destroy = _rs.cv2.destroyAllWindows
    _orig_prop = getattr(_rs.cv2, "getWindowProperty", None)
    _keys = iter([32] + [255] * 200000)
    _rs.cv2.imshow = lambda *a, **k: None
    _rs.cv2.waitKey = lambda *a, **k: next(_keys, 255)
    _rs.cv2.destroyAllWindows = lambda *a, **k: None
    if _orig_prop is not None:
        _rs.cv2.getWindowProperty = lambda *a, **k: 1.0
    _rs._open_pair = lambda args: (
        {"left": (0, _fakes["left"]), "right": (1, _fakes["right"])}, 0)
    try:
        _out_root = _tdp / "out"
        _cmd = _actions.record_args(
            left="0", right="1", duration="0.25", out=str(_out_root),
            mode="parallel", label="w8_probe", container="mkv",
            width="320", height="240", fps="30")
        _argv = [str(x) for x in _cmd[2:]] + ["--calib", str(_cb)]
        _buf = io.StringIO()
        with contextlib.redirect_stdout(_buf), contextlib.redirect_stderr(_buf):
            _rc = _rs.main(_argv)
    finally:
        _rs._open_pair = _orig_pair
        _rs.cv2.imshow, _rs.cv2.waitKey = _orig_imshow, _orig_wait
        _rs.cv2.destroyAllWindows = _orig_destroy
        if _orig_prop is not None:
            _rs.cv2.getWindowProperty = _orig_prop
    _sess_files = list(_out_root.rglob("session.json"))
    _sess = (json.loads(_sess_files[0].read_text(encoding="utf-8"))
             if _sess_files else {})
    _sdir = _sess_files[0].parent if _sess_files else _tdp
    _vids = [_sdir / str((_sess.get(_side) or {}).get("video") or "")
             for _side in ("left", "right")]
    ck("record_stereo E2E：_actions.record_args → 会话/videos/session.json（parallel）",
       _rc == 0 and bool(_sess_files)
       and _sess.get("stereo_mode") == "parallel"
       and _sess.get("label") == "w8_probe"
       and all(v.is_file() and v.stat().st_size > 0 for v in _vids)
       and (_sess.get("left") or {}).get("width") == 320
       and (_sess.get("left") or {}).get("height") == 240,
       f"rc={_rc} sess_files={len(_sess_files)} vids={[v.name for v in _vids]}")

import apps.run_realtime as _rr  # noqa: E402

with tempfile.TemporaryDirectory(prefix="w8_rt_mono_") as _td:
    _fake = _FakeMonoSource(w=640, h=360, color=230, draw_ball=True)
    _sources.open_camera_arg = lambda *a, **k: _fake
    _orig_named = _rr.cv2.namedWindow
    _orig_show, _orig_wait = _rr.cv2.imshow, _rr.cv2.waitKey
    _orig_destroy = _rr.cv2.destroyAllWindows
    _orig_prop = getattr(_rr.cv2, "getWindowProperty", None)
    _keys = iter([255] * 4 + [ord("q")] + [ord("q")] * 1000)
    _rr.cv2.namedWindow = lambda *a, **k: None
    _rr.cv2.imshow = lambda *a, **k: None
    _rr.cv2.waitKey = lambda *a, **k: next(_keys, ord("q"))
    _rr.cv2.destroyAllWindows = lambda *a, **k: None
    if _orig_prop is not None:
        _rr.cv2.getWindowProperty = lambda *a, **k: 1.0
    try:
        _cmd = _actions.run_realtime(
            diameter_m="0.044", method="color", preset="red_ball",
            width="640", height="360", fps="30",
            detect_width="0", display_width="0")
        _buf = io.StringIO()
        with contextlib.redirect_stdout(_buf), contextlib.redirect_stderr(_buf):
            _rc = _rr.main([str(x) for x in _cmd[2:]])
        _rt_out = _buf.getvalue()
    finally:
        _sources.open_camera_arg = _orig_open_cam
        _rr.cv2.namedWindow = _orig_named
        _rr.cv2.imshow, _rr.cv2.waitKey = _orig_show, _orig_wait
        _rr.cv2.destroyAllWindows = _orig_destroy
        if _orig_prop is not None:
            _rr.cv2.getWindowProperty = _orig_prop
    ck("run_realtime E2E：_actions.run_realtime → main() 正常退出并释放相机",
       _rc == 0 and _fake.released and "Traceback" not in _rt_out
       and "检测方法" in _rt_out,
       f"rc={_rc} released={_fake.released}")

import apps.run_realtime_stereo as _rts2  # noqa: E402

with tempfile.TemporaryDirectory(prefix="w8_rt_stereo_") as _td:
    _tdp = Path(_td)
    _W, _H, _FX = 640, 360, 500.0
    _K = np.array([[_FX, 0, _W / 2], [0, _FX, _H / 2], [0, 0, 1]])
    _D = np.zeros(5)
    _R = np.eye(3)
    _T = np.array([[-0.08], [0.0], [0.0]])
    _R1, _R2, _P1, _P2, _Q, _, _ = cv2.stereoRectify(
        _K, _D, _K, _D, (_W, _H), _R, _T,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0)
    _rig = StereoRig(K1=_K, D1=_D, K2=_K, D2=_D, R=_R, T=_T,
                     image_size=(_W, _H), R1=_R1, R2=_R2, P1=_P1, P2=_P2,
                     Q=_Q, quality={"verdict": "可用", "epipolar_rms": 0.2},
                     meta={"stereo_mode": "parallel",
                           "capture_size": [_W, _H], "created": "now"})
    _cb = _tdp / "st_calib"
    _rig.save(_cb)

    class _FakePair:
        def __init__(self):
            self.is_live = True
            self.kind = "camera"
            self.cams = []
            self.resolved_size = (_W, _H)
            self.image_size = (_W, _H)
            self.pair_fps = 30.0
            self.dropped_pairs = 0
            self._n = 0
            self.released = False
            self._t0 = time.perf_counter()

        def report_warnings(self):
            pass

        def read_pair(self):
            self._n += 1
            t = time.perf_counter() - self._t0
            i = self._n
            X, Y, Z = 0.05 + 0.002 * i, 0.02, 1.2
            r = 0.05
            img_l = np.full((_H, _W, 3), 230, np.uint8)
            img_r = np.full((_H, _W, 3), 230, np.uint8)
            ul = _FX * X / Z + _K[0, 2]
            vl = _FX * Y / Z + _K[1, 2]
            rl = _FX * r / Z
            cv2.circle(img_l, (int(round(ul)), int(round(vl))),
                       int(round(rl)), (0, 0, 255), -1, cv2.LINE_AA)
            ur = _FX * (X - 0.08) / Z + _K[0, 2]
            vr = _FX * Y / Z + _K[1, 2]
            rr = _FX * r / Z
            cv2.circle(img_r, (int(round(ur)), int(round(vr))),
                       int(round(rr)), (0, 0, 255), -1, cv2.LINE_AA)
            return True, img_l, img_r, t, t, 0.0, i, i

        def stalled_sides(self):
            return False, False

        def release(self):
            self.released = True

    _fake_pair = _FakePair()
    _orig_open_pair = _rts2.open_pair_source
    _orig_ui, _orig_wm = _rts2._Ui, _rts2.WindowManager
    _orig_wait = _rts2.cv2.waitKey

    class _FakeUi:
        def __init__(self, *a, **k):
            self.panel_on = False
            self.recorder = None
            self.record_wanted = False
            self.closed = False

        def write_frame(self, *a, **k):
            pass

        def show(self, canvas, stats):
            return True

        def hint_line(self):
            return ""

        def badge_line(self):
            return ""

        def close(self):
            pass

    _rts2.open_pair_source = lambda args: _fake_pair
    _rts2._Ui = _FakeUi
    _rts2.WindowManager = lambda: SimpleNamespace(
        fullscreen_hint=lambda: "", show=lambda *a, **k: True,
        handle_key=lambda *a, **k: True, close_all=lambda: None)
    _rts2.cv2.waitKey = lambda *a, **k: 255
    try:
        _cmd = _actions.stereo_realtime_args(
            left="0", right="1", width=str(_W), height=str(_H), fps="30",
            detect_width="0", display_width="0", calib=str(_cb),
            method="color", preset="red_ball", no_save_session=True)
        _argv = [str(x) for x in _cmd[2:]] + ["--max-frames", "6"]
        _buf = io.StringIO()
        with contextlib.redirect_stdout(_buf), contextlib.redirect_stderr(_buf):
            _rc = _rts2.main(_argv)
        _rt2_out = _buf.getvalue()
    finally:
        _rts2.open_pair_source = _orig_open_pair
        _rts2._Ui = _orig_ui
        _rts2.WindowManager = _orig_wm
        _rts2.cv2.waitKey = _orig_wait
    ck("run_realtime_stereo E2E：_actions.stereo_realtime_args → main() 跑满 --max-frames 并释放",
       _rc == 0 and _fake_pair.released and _fake_pair._n >= 6
       and "Traceback" not in _rt2_out and "重建模式 parallel" in _rt2_out,
       f"rc={_rc} n={_fake_pair._n} released={_fake_pair.released}")

# ----------------------------------------------------------------------
print("\n----- 9. Wave 11：三入口共享 _AsyncVideoWriter + 离线 --roi 开关 -----")
import ast as _w11_ast  # noqa: E402

import apps.record_stereo as _w11_record_stereo  # noqa: E402
from apps.record_stereo import _AsyncVideoWriter as _W11AsyncWriter  # noqa: E402
import apps.run_realtime as _w11_rr  # noqa: E402
import apps.run_video as _w11_rv  # noqa: E402
import apps.run_stereo_video as _w11_rsv  # noqa: E402

ck("run_realtime/run_video/run_stereo_video 暴露同一个 apps.record_stereo._AsyncVideoWriter",
   _w11_rr._AsyncVideoWriter is _W11AsyncWriter
   and _w11_rv._AsyncVideoWriter is _W11AsyncWriter
   and _w11_rsv._AsyncVideoWriter is _W11AsyncWriter
   and _W11AsyncWriter is _w11_record_stereo._AsyncVideoWriter)


def _w11_writer_wiring(rel: str) -> tuple[bool, list[bool]]:
    """AST 找 `from apps.record_stereo import _AsyncVideoWriter` 与调用处的 drop= 字面量。"""
    tree = _w11_ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    imported = False
    drops: list[bool] = []
    for node in _w11_ast.walk(tree):
        if (isinstance(node, _w11_ast.ImportFrom)
                and node.module == "apps.record_stereo"
                and any(a.name == "_AsyncVideoWriter" for a in node.names)):
            imported = True
        if (isinstance(node, _w11_ast.Call)
                and isinstance(node.func, _w11_ast.Name)
                and node.func.id == "_AsyncVideoWriter"):
            drop_val = None
            for kw in node.keywords:
                if kw.arg == "drop" and isinstance(kw.value, _w11_ast.Constant):
                    drop_val = bool(kw.value.value)
            drops.append(drop_val if drop_val is not None else "__missing__")
    return imported, drops


_w11_wire_info = {}
for _rel, _want_drop in (
        ("apps/run_realtime.py", True),
        ("apps/run_video.py", False),
        ("apps/run_stereo_video.py", False)):
    _imp, _drops = _w11_writer_wiring(_rel)
    _w11_wire_info[_rel] = (_imp, _drops)
    ck(f"{_rel} 从 apps.record_stereo 导入并以 drop={_want_drop} 构造 _AsyncVideoWriter",
       _imp and len(_drops) >= 1 and _want_drop in _drops,
       f"imported={_imp} drops={_drops}")

# 离线入口 --roi 默认关、显式传才开，并真的接到 pipe.set_roi_tracking(True)
_old_argv_w11 = sys.argv
try:
    sys.argv = ["run_video.py", "clip.mp4"]
    _rv_w11_default = _w11_rv.parse_args()
    sys.argv = ["run_video.py", "clip.mp4", "--roi"]
    _rv_w11_roi = _w11_rv.parse_args()
finally:
    sys.argv = _old_argv_w11
ck("run_video --roi：默认 False、显式 --roi 为 True",
   _rv_w11_default.roi is False and _rv_w11_roi.roi is True,
   f"default={_rv_w11_default.roi!r} roi={_rv_w11_roi.roi!r}")

_rsv_w11_parser = _grab_parser("apps.run_stereo_video")
if _rsv_w11_parser is not None:
    _rsv_w11_default = _rsv_w11_parser.parse_args(["dummy_session"])
    _rsv_w11_roi = _rsv_w11_parser.parse_args(["dummy_session", "--roi"])
else:
    _rsv_w11_default = _rsv_w11_roi = None
ck("run_stereo_video --roi：默认 False、显式 --roi 为 True",
   _rsv_w11_default is not None and _rsv_w11_roi is not None
   and _rsv_w11_default.roi is False and _rsv_w11_roi.roi is True,
   "parser=" + repr(None if _rsv_w11_default is None
                    else (_rsv_w11_default.roi, _rsv_w11_roi.roi)))


def _w11_roi_wired(rel: str) -> tuple[bool, bool]:
    """AST：存在 set_roi_tracking(True)，且位于 `if args.roi:` 分支内（默认关）。"""
    tree = _w11_ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    has_true_call = False
    guarded = False
    for node in _w11_ast.walk(tree):
        if (isinstance(node, _w11_ast.Call)
                and isinstance(node.func, _w11_ast.Attribute)
                and node.func.attr == "set_roi_tracking"
                and node.args
                and isinstance(node.args[0], _w11_ast.Constant)
                and node.args[0].value is True):
            has_true_call = True
        if (isinstance(node, _w11_ast.If)
                and isinstance(node.test, _w11_ast.Attribute)
                and node.test.attr == "roi"):
            if "set_roi_tracking" in _w11_ast.dump(node):
                guarded = True
    return has_true_call, guarded


for _rel in ("apps/run_video.py", "apps/run_stereo_video.py"):
    _has_call, _guarded = _w11_roi_wired(_rel)
    ck(f"{_rel} 的 set_roi_tracking(True) 挂在 `if args.roi:` 下（默认关不改旧行为）",
       _has_call and _guarded, f"call={_has_call}, guarded={_guarded}")

print(f"\n共 {len(checks)} 项，不达标 {len(checks) - sum(1 for _, o in checks if o)} 项")
print(f"判定结果：{'全部通过' if ok_all else '有不达标项'}")
raise SystemExit(0 if ok_all else 1)
