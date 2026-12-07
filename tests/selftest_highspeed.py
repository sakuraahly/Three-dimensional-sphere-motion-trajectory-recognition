"""高帧率 / 高分辨率档位扩容自测：把 2026-11-18 那两包建立的不变量钉死。

为什么需要它
------------
这一轮给"以后要接 >=500 fps、4K 以上分辨率相机"做铺垫，动了四类**默认值**：
档位表、默认档、帧率类型、三个"按帧说话"的门限。它们的共同点是
**改错了不会报错**，只会让录制/标定静默换一个档、或让门限变成形同虚设：

- 在 ``PROFILES`` 顶部加两档，``PROFILES[1]`` 就从 2560x1440 静默漂成 5120x2880，
  而默认档漂移**不会报错**，只会让所有录制/标定静默换分辨率（已踩过）；
- 自动协商若跟着档位表从 8K 起试，每多试一档就多一次相机打开尝试
  （个别后端单次 20 s+），所有**现有**相机都会变慢；
- ``--fps`` 用 ``int`` 会把 29.97 截成 29，录 1 分钟少 1.8 帧；
- 30 fps 下调出来的 60 ms / 180 帧门限，在 500 fps 下分别是"30 帧"和"0.36 秒" ——
  一个是形同不设防，一个是搜索窗窄到必然失配。反过来，**24/30 fps 必须逐项不变**，
  否则就是拿现有相机的行为去换一个还没接上的高帧率能力。

所以本文件守的不是"新功能能用"，而是"**扩了档，老行为一个字节都没动**"。

九组判据
--------
① ``probe_order(None)`` 与扩容前**逐项相同**（7 项，不含 5K/8K），显式档不受上限限制；
② ``DEFAULT`` / ``RECORD_DEFAULT`` 是**对象引用**（不是下标），且源码里不许出现
   ``PROFILES[数字]``；
③ ``fps_type`` 保留小数、非法输入抛 ``ArgumentTypeError`` 且带原文；
④ 5 个 CLI 入口的 ``--fps`` 真的收小数（``_common`` 功能验证，其余源码扫描）；
⑤ ``default_max_skew_ms``：24/30 fps 恒 60 ms，31 fps 起收紧，下限 2 ms；
⑥ ``config_for_fps``：24/30 fps 必须等于旧硬编码的 180/30；
⑦ ``stream_bandwidth`` 的估算值与告警判据（按**单路**判，不是两路合计）;
⑧ ``timestamp_tolerance_s`` 固定 0.033，**不**按帧率派生；
⑨ ``fps: int`` 注解已清（帧率全链是浮点）；
⑩ ``capture_board.py`` 与录制/实时**同档**：``--high-speed`` 真落
   100 µs / 720×300 / 526 fps，显式参数优先，且 GenTL 分支把曝光传下去
   （以前只改尺寸不压曝光，拍板图仍被 5000 µs 拖到 195 fps）。

反向自证（改了就会红，2026-11-18 实测）
------------------------------------
1. 自动协商跟着档位表从 8K 起试（``if profile.pixels <= ceiling.pixels:`` -> ``if True:``）
   -> ① 里 5 项变红：逐项比较（拿到 9 项、8K 打头）、长度 9 项、含 5K、含 8K、首项不是 4K。
2. 30 fps 边界抬到 100（``f <= 30.0`` -> ``f <= 100.0``）
   -> ⑤ 里 2 项变红：「31 fps 起才开始收紧」（实测 60.0000 ms）、
   「31 fps == 60*30/31」（实测 60.0）。
3. 闪光搜索窗下限去掉（``max(180, ...)`` -> ``max(0, ...)``）
   -> ⑥ 里 1 项变红：「24 fps -> 180/30」（实测 144/30）。
   **30 fps 那条不会红**（6s*30 本来就是 180）—— 所以 24 fps 这一条是唯一守门人。
4. 默认档退回下标（``DEFAULT = P1440`` -> ``PROFILES[1]``）
   -> ② 里 4 项变红：``DEFAULT is P1440``、``DEFAULT is RECORD_DEFAULT``、
   本应 2560x1440 实测 5120x2880、源码扫描报 ``video_profiles.py:129``。

每次变异后都已还原（三个文件的 sha256 与改前逐字节相同），本文件不修改任何源码。

用法::

    python tests/selftest_highspeed.py
"""

from __future__ import annotations

import argparse
import inspect
import io
import re
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sphere_tracker import video_profiles as vp        # noqa: E402


# ---------------------------------------------------------------------------
# 源码扫描的小工具（三条判据靠它，不是靠"读一眼代码"）
# ---------------------------------------------------------------------------
def _src(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _line_offsets(src: str) -> list[int]:
    """每一行起始字符的绝对偏移（tokenize 给的是 (行,列)，换算成切片要用）。"""
    offs = [0]
    for line in src.splitlines(keepends=True):
        offs.append(offs[-1] + len(line))
    return offs


def _code_only(src: str) -> str:
    """把注释与字符串字面量**挖成空格**，其余原样保留（行号、列号都不变）。

    为什么不能只做 `grep`：本轮源码里**故意**留着 ``PROFILES[1]`` 与 ``0.020``
    的注释，解释"为什么不能这么写"。只看原始文本会把解释当成违规（假红），
    而删掉解释又等于把踩过的坑抹掉。所以判据只看**代码**：
    注释、docstring、字符串里的同名字样都不算数。

    用 tokenize 而不是"跳过以 # 开头的行"：后者漏掉行尾注释，
    也分不清 ``"...#..."`` 这种字符串。3.12+ 的 f-string 是
    FSTRING_START/MIDDLE/END 三个 token，MIDDLE 才是字面量部分，一并挖掉。
    """
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    offs = _line_offsets(src)
    blank_types = {tokenize.COMMENT, tokenize.STRING,
                   getattr(tokenize, "FSTRING_MIDDLE", -1)}

    def pos(p: tuple[int, int]) -> int:
        return offs[p[0] - 1] + p[1]

    chars = list(src)
    for tok in toks:
        if tok.type not in blank_types:
            continue
        for i in range(pos(tok.start), pos(tok.end)):
            if chars[i] not in "\r\n":
                chars[i] = " "
    return "".join(chars)


def _add_argument_slices(src: str) -> list[tuple[int, str]]:
    """每个 ``add_argument(...)`` 调用的 ``(起始行, 原文)``（括号按 token 配对）。

    为什么要"整段"而不是逐行：``--fps`` 的 ``type=`` 与它常在**不同行**
    （多行 help 会把它挤下去），逐行 grep 会漏；而"文件里同时出现 --fps 和
    type=int"又会误报（别的参数用 int）。按调用切段才问得准。
    """
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    offs = _line_offsets(src)

    def pos(p: tuple[int, int]) -> int:
        return offs[p[0] - 1] + p[1]

    out: list[tuple[int, str]] = []
    for i, tok in enumerate(toks):
        if tok.type != tokenize.NAME or tok.string != "add_argument":
            continue
        j = i + 1
        while j < len(toks) and not (toks[j].type == tokenize.OP
                                     and toks[j].string == "("):
            j += 1
        if j >= len(toks):
            continue
        depth = 0
        for k in range(j, len(toks)):
            tk = toks[k]
            if tk.type != tokenize.OP:
                continue
            if tk.string in "([{":
                depth += 1
            elif tk.string in ")]}":
                depth -= 1
                if depth == 0:
                    out.append((tok.start[0], src[pos(tok.start):pos(tk.end)]))
                    break
    return out


def _ck(checks: list[tuple[str, bool]], label: str, ok: bool,
        detail: str = "") -> None:
    print(f"  [{'通过' if ok else '不达标'}] {label}"
          + (f"（{detail}）" if detail else ""))
    checks.append((label, ok))


def _flat(text: str, limit: int = 220) -> str:
    """把多行片段压成一行打印（失败时给人看"它实际长什么样"）。"""
    one = " ".join(text.split())
    return one if len(one) <= limit else one[:limit] + "…"


# ---------------------------------------------------------------------------
# ① 自动协商的梯子不许被加档改变
# ---------------------------------------------------------------------------
def test_probe_ladder_unchanged() -> bool:
    """``probe_order(None)`` 必须与扩容前**逐项相同**。

    这不是"差不多"：每多一项就是多一次相机打开尝试，个别后端单次 20 s+。
    现有相机全是 1080p/1440p，从 8K 起试对它们只有代价、没有任何收益。
    """
    print("----- ① 自动协商仍从 4K 起、仍只 7 项（5K/8K 只在显式选择时生效） -----")
    checks: list[tuple[str, bool]] = []
    expected = [(3840, 2160), (2560, 1440), (1920, 1080),
                (1280, 720), (960, 540), (640, 480), (0, 0)]

    got = vp.probe_order(None)
    _ck(checks, "probe_order(None) 逐项与扩容前相同", got == expected, str(got))
    _ck(checks, "长度仍是 7", len(got) == 7, f"{len(got)} 项")
    _ck(checks, "自动协商不含 5120x2880", (5120, 2880) not in got)
    _ck(checks, "自动协商不含 7680x4320", (7680, 4320) not in got)
    _ck(checks, "PROBE_CEILING 是 P4K 这个对象", vp.PROBE_CEILING is vp.P4K)
    _ck(checks, "自动协商首项仍是 4K（不是 8K）", got[0] == (3840, 2160), str(got[0]))

    o8 = vp.probe_order(vp.P8K)
    _ck(checks, "显式 8K：首项是 8K 自身（不受 ceiling 限制）", o8[0] == (7680, 4320),
        str(o8[:2]))
    _ck(checks, "显式 8K：次项是 5K（往下走，不跳档）", o8[1] == (5120, 2880),
        str(o8[:2]))
    _ck(checks, "显式 8K：仍含 4K 与 1080p（降档链没断）",
        (3840, 2160) in o8 and (1920, 1080) in o8)

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ② 默认档不许被新档挤走
# ---------------------------------------------------------------------------
def test_default_is_object_reference() -> bool:
    """默认档必须是 ``P1440`` 这个**对象**，且源码里不许按下标取。

    对象同一性（``is``）而不是相等（``==``）：按值相等的话，
    "两个 2560x1440 的实例"也能过，而那种写法正是下一次加档漂移的温床。
    """
    print("----- ② 默认档是对象引用（不是 PROFILES[下标]） -----")
    checks: list[tuple[str, bool]] = []

    _ck(checks, "DEFAULT is P1440", vp.DEFAULT is vp.P1440)
    _ck(checks, "RECORD_DEFAULT is P1440", vp.RECORD_DEFAULT is vp.P1440)
    _ck(checks, "DEFAULT is RECORD_DEFAULT（仍是同一个对象）",
        vp.DEFAULT is vp.RECORD_DEFAULT)
    _ck(checks, 'DEFAULT.label == "2560x1440"', vp.DEFAULT.label == "2560x1440",
        vp.DEFAULT.label)
    _ck(checks, "P1440 在档位表里", vp.P1440 in vp.PROFILES)

    # 源码扫描：加档只改 PROFILES 那张表，别碰对象引用（否则下一次加档又漂）。
    pattern = re.compile(r"PROFILES\s*\[\s*\d")
    hits: list[str] = []
    files = sorted((ROOT / "src" / "sphere_tracker").rglob("*.py")) + \
        sorted((ROOT / "apps").rglob("*.py"))
    for path in files:
        code = _code_only(path.read_text(encoding="utf-8"))
        for lineno, line in enumerate(code.splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{path.relative_to(ROOT).as_posix()}:{lineno}: "
                            f"{line.strip()}")
    _ck(checks, "sphere_tracker/ 与 apps/ 的**代码**里没有 PROFILES[数字下标]",
        not hits,
        "; ".join(hits[:4]) if hits else f"扫描 {len(files)} 个 .py，0 命中")

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ③ 帧率小数不许被截断
# ---------------------------------------------------------------------------
def test_fps_type_keeps_fraction() -> bool:
    """``29.97`` 必须原样保留：截成 29 会以"录 1 分钟少 1.8 帧"的形式累积。"""
    print("----- ③ fps_type 保留小数、非法输入变用法错误 -----")
    checks: list[tuple[str, bool]] = []

    got = vp.fps_type("29.97")
    _ck(checks, 'fps_type("29.97") == 29.97', got == 29.97, repr(got))
    _ck(checks, 'fps_type("29.97") 的类型是 float', type(got) is float,
        type(got).__name__)
    _ck(checks, 'fps_type("29.97") != 29（没被截断）', got != 29)
    _ck(checks, 'fps_type("500") == 500.0', vp.fps_type("500") == 500.0)

    for bad in ("abc", "", "0", "-1", "1001"):
        raised = False
        msg = ""
        try:
            vp.fps_type(bad)
        except argparse.ArgumentTypeError as exc:
            raised = True
            msg = str(exc)
        except Exception as exc:                              # noqa: BLE001
            msg = f"{type(exc).__name__}: {exc}"
        # 异常文本必须带**收到的原文**：argparse 会把这句话原样打给用户，
        # 不带原文的话"我明明填了 1001 为什么不行"就没法自查。
        _ck(checks, f"fps_type({bad!r}) 抛 ArgumentTypeError 且带原文",
            raised and repr(bad) in msg, msg[:80])

    _ck(checks, "FPS_MAX 仍是 1000（1001 越界）", vp.FPS_MAX == 1000.0, repr(vp.FPS_MAX))
    _ck(checks, "FPS_TIERS 仍是 7 档建议值（只做下拉，不限制输入）",
        vp.FPS_TIERS == (24, 30, 60, 120, 240, 500, 1000), str(vp.FPS_TIERS))

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ④ 5 个 CLI 入口的 --fps 真的能收小数
# ---------------------------------------------------------------------------
CLI_FPS_FILES = (
    "apps/record_stereo.py",
    "apps/_common.py",
    "apps/run_realtime.py",
    "apps/tools/capture_board.py",
    "apps/tools/list_cameras.py",
)


def test_cli_fps_accepts_fraction() -> bool:
    """``_common`` 真调一次；其余 4 个的 parser 在 ``main()`` 里造，取不到就扫源码。

    为什么不全靠源码扫描：``type=fps_type`` 写在文件里不等于它挂在 ``--fps`` 上
    （可能是别的参数），所以能真跑的那一个必须真跑。
    """
    print("----- ④ 5 个 CLI 入口的 --fps 收小数 -----")
    checks: list[tuple[str, bool]] = []

    from apps._common import add_stereo_source_args

    ap = argparse.ArgumentParser()
    add_stereo_source_args(ap)
    args = ap.parse_args(["--fps", "29.97"])
    _ck(checks, "_common: --fps 29.97 -> 29.97", args.fps == 29.97, repr(args.fps))
    _ck(checks, "_common: --fps 29.97 的类型是 float", type(args.fps) is float,
        type(args.fps).__name__)
    _ck(checks, "_common: 不给 --fps 时默认仍是 24（老行为不变）",
        ap.parse_args([]).fps == 24, repr(ap.parse_args([]).fps))

    for rel in CLI_FPS_FILES:
        src = _src(rel)
        slices = [text for _line, text in _add_argument_slices(src)
                  if '"--fps"' in text]
        ok = (len(slices) == 1
              and ("type=fps_type" in slices[0]
                   or "type=video_profiles.fps_type" in slices[0])
              and "type=int" not in slices[0])
        detail = (_flat(slices[0]) if slices
                  else f"没找到 --fps 的 add_argument（共 {len(slices)} 段）")
        _ck(checks, f"{rel}: --fps 用 fps_type、不是 type=int", ok, detail)

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ⑤ 24/30 fps 的现有行为逐字节不变
# ---------------------------------------------------------------------------
def test_max_skew_derivation() -> bool:
    """``default_max_skew_ms``：30 fps 及以下恒 60 ms，更高按 60*30/fps 收紧。

    浮点比较一律用 ``abs(a-b) < 1e-9``：``60*30/500`` 的实际结果是
    3.5999999999999996，直接 ``== 3.6`` 会假红。
    """
    print("----- ⑤ 两路时间差门限：24/30 fps 不变，高帧率收紧 -----")
    checks: list[tuple[str, bool]] = []

    from apps import run_realtime_stereo as rrs

    cases = ((24, 60.0), (30, 60.0), (500, 3.6), (1000, 2.0), (2000, 2.0),
             (0, 60.0), (-5, 60.0))
    for fps, want in cases:
        got = rrs.default_max_skew_ms(fps)
        _ck(checks, f"default_max_skew_ms({fps}) == {want:g}", abs(got - want) < 1e-9,
            f"{got!r}")

    at31 = rrs.default_max_skew_ms(31)
    _ck(checks, "31 fps 起才开始收紧（< 60）", at31 < 60.0, f"{at31:.4f} ms")
    _ck(checks, "31 fps == 60*30/31", abs(at31 - 60.0 * 30.0 / 31.0) < 1e-9,
        f"{at31!r}")
    _ck(checks, "DEFAULT_MAX_SKEW_MS 常量本身仍是 60.0",
        abs(rrs.DEFAULT_MAX_SKEW_MS - 60.0) < 1e-9, repr(rrs.DEFAULT_MAX_SKEW_MS))

    # `None` 在 should_drop() 里是"不设门限"，绝不能漏进主循环 ——
    # 所以 parse_args() 之后必须是**数字**。
    a_default = rrs.parse_args([])
    _ck(checks, "parse_args([]) 的 max_skew_ms 已是数字 60（None 不许漏进去）",
        a_default.max_skew_ms is not None
        and abs(a_default.max_skew_ms - 60.0) < 1e-9, repr(a_default.max_skew_ms))
    a500 = rrs.parse_args(["--fps", "500"])
    _ck(checks, "--fps 500 -> max_skew_ms 派生为 3.6",
        abs(a500.max_skew_ms - 3.6) < 1e-9, repr(a500.max_skew_ms))
    a_set = rrs.parse_args(["--fps", "500", "--max-skew-ms", "10"])
    _ck(checks, "显式 --max-skew-ms 10 覆盖派生值",
        abs(a_set.max_skew_ms - 10.0) < 1e-9, repr(a_set.max_skew_ms))

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ⑥ 闪光同步搜索窗
# ---------------------------------------------------------------------------
def test_sync_window_derivation() -> bool:
    """24/30 fps 下必须**等于旧硬编码的 180/30** —— 否则就是改了现有相机行为。"""
    print("----- ⑥ 闪光同步搜索窗：24/30 fps 与旧常量 180/30 一致 -----")
    checks: list[tuple[str, bool]] = []

    from stereo.sync import SyncConfig, config_for_fps

    c24 = config_for_fps(24)
    _ck(checks, "24 fps -> max_offset=180 / min_overlap=30（旧硬编码）",
        c24.max_offset == 180 and c24.min_overlap == 30,
        f"{c24.max_offset}/{c24.min_overlap}")
    c30 = config_for_fps(30)
    _ck(checks, "30 fps -> max_offset=180 / min_overlap=30（旧硬编码）",
        c30.max_offset == 180 and c30.min_overlap == 30,
        f"{c30.max_offset}/{c30.min_overlap}")
    c500 = config_for_fps(500)
    _ck(checks, "500 fps -> 6 秒/1 秒 = 3000/500",
        c500.max_offset == 3000 and c500.min_overlap == 500,
        f"{c500.max_offset}/{c500.min_overlap}")
    c1000 = config_for_fps(1000)
    _ck(checks, "1000 fps -> max_offset=6000", c1000.max_offset == 6000,
        f"{c1000.max_offset}")

    over = config_for_fps(30, smooth=3)
    _ck(checks, "overrides 能覆盖 smooth，且不动搜索窗（30 fps 仍 180/30）",
        over.smooth == 3 and over.max_offset == 180 and over.min_overlap == 30,
        f"smooth={over.smooth} {over.max_offset}/{over.min_overlap}")

    # 类默认值本身也是 180/30：直接构造 SyncConfig() 的老代码不受影响。
    d = SyncConfig()
    _ck(checks, "SyncConfig() 的默认仍是 180/30（直接构造的老调用点不变）",
        d.max_offset == 180 and d.min_overlap == 30,
        f"{d.max_offset}/{d.min_overlap}")

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ⑦ 带宽估算
# ---------------------------------------------------------------------------
def test_stream_bandwidth() -> bool:
    """告警按**单路** 0.5 GB/s 判 —— 两台相机各占一个 USB3 口、各吃自己的链路。

    按两路合计判会把本机**已实测跑通**的 2560x1440@24（单路 0.265）也报成告警，
    那就变成每天一条假警报，最后没人看它。
    """
    print("----- ⑦ 录制启动期带宽估算（BGR24 裸流） -----")
    checks: list[tuple[str, bool]] = []

    from apps.record_stereo import USB3_EFFECTIVE_GBPS, stream_bandwidth

    _ck(checks, "USB3_EFFECTIVE_GBPS == 0.5（单路有效带宽）",
        abs(USB3_EFFECTIVE_GBPS - 0.5) < 1e-12, repr(USB3_EFFECTIVE_GBPS))

    cases = (
        (2560, 1440, 24, 0.265, False),
        (1920, 1080, 60, 0.373, False),
        (3840, 2160, 24, 0.597, True),
        (7680, 4320, 24, 2.389, True),
        (5120, 2880, 30, 1.327, True),
    )
    for w, h, fps, per, alarmed in cases:
        frame_mb, per_cam, total = stream_bandwidth(w, h, fps)
        expect_per = w * h * fps * 3 / 1e9
        _ck(checks, f"{w}x{h}@{fps}: 单路 {round(per_cam, 3)} GB/s、"
                    f"告警={alarmed}",
            round(per_cam, 3) == per
            and (per_cam > USB3_EFFECTIVE_GBPS) is alarmed,
            f"实测 {per_cam:.6f}（公式 {expect_per:.6f}）")
        _ck(checks, f"{w}x{h}@{fps}: 单帧 {frame_mb:.3f} MB、合计 == 单路 × 2",
            abs(total - per_cam * 2.0) < 1e-12
            and abs(frame_mb - w * h * 3 / 1e6) < 1e-12,
            f"{frame_mb:.4f} MB / {total:.6f} GB/s")

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ⑧ 容差不许被按帧率派生（曾经改错过）
# ---------------------------------------------------------------------------
def test_timestamp_tolerance_fixed() -> bool:
    """``timestamp_tolerance_s`` 只用于**视频文件**的时间戳 sidecar 配对。

    帧周期来自**容器**；构造函数的 ``fps=`` 是**相机请求帧率**（视频路径下默认 60，
    与视频真实帧率毫无关系）。按 ``1/fps`` 派生会得到 0.0167 —— 比原值紧一倍，
    是对 ``--left-video/--right-video`` 老入口的行为变更，且对高帧率相机零收益
    （相机路径根本不走这条）。这一条上一包专门试过又撤回，所以要钉死。
    """
    print("----- ⑧ 视频时间戳容差固定 0.033（不按帧率派生） -----")
    checks: list[tuple[str, bool]] = []

    import stereo.pair_source as ps
    from stereo import PairSource

    default = inspect.signature(
        PairSource.__init__).parameters["timestamp_tolerance_s"].default
    _ck(checks, "PairSource.__init__ 的 timestamp_tolerance_s 默认 0.033",
        default == 0.033, repr(default))

    whole = inspect.getsource(ps)
    _ck(checks, "模块里不存在 _resolve_timestamp_tolerance 这类派生实现",
        "_resolve_timestamp_tolerance" not in whole)

    src = _src("src/stereo/pair_source.py")
    _ck(checks, 'from_args 视频分支的兜底是 0.033（与类默认一致）',
        'getattr(args, "timestamp_tolerance", 0.033)' in src)

    code = _code_only(src)
    hits = [f"第 {i} 行：{line.strip()}"
            for i, line in enumerate(code.splitlines(), 1) if "0.020" in line]
    _ck(checks, "0.020（旧 fallback）只出现在注释里，代码里没有", not hits,
        "; ".join(hits) if hits else "注释已剥除，代码 0 命中")

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ⑨ 帧率类型注解不再说谎
# ---------------------------------------------------------------------------
def test_fps_annotations() -> bool:
    """帧率全链是浮点：注解写 ``fps: int`` 而实参是 float，会把后来人带沟里。"""
    print("----- ⑨ fps 类型注解与实现一致（不再是 int） -----")
    checks: list[tuple[str, bool]] = []

    pattern = re.compile(r"fps\s*:\s*int\b")
    for rel in ("src/stereo/pair_source.py", "src/sphere_tracker/sources.py",
                "apps/_common.py"):
        code = _code_only(_src(rel))
        hits = [f"第 {i} 行：{line.strip()}"
                for i, line in enumerate(code.splitlines(), 1)
                if pattern.search(line)]
        _ck(checks, f"{rel} 里没有 fps: int 注解", not hits,
            "; ".join(hits) if hits else "0 命中")

    pair_code = _code_only(_src("src/stereo/pair_source.py"))
    _ck(checks, "pair_source 的帧率是 float(fps)（不是 int(fps) 截断）",
        "self._fps = float(fps)" in pair_code)

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ⑩ capture_board 的高速档必须与录制/实时同口径
# ---------------------------------------------------------------------------
def test_capture_board_high_speed() -> bool:
    """收标定板图是标定链的入口；它若只裁 ROI 不压曝光，整条高速链就断在这里。"""
    print("----- ⑩ capture_board 高速预设与曝光传递 -----")
    checks: list[tuple[str, bool]] = []

    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "capture_board_probe", ROOT / "apps" / "tools" / "capture_board.py")
    cb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cb)

    ap = cb._build_parser()
    fast = ap.parse_args(["--out", "x", "--high-speed"])
    cb._check_args(ap, fast)
    got = (fast.width, fast.height, fast.fps, fast.exposure_us)
    _ck(checks, "capture_board --high-speed -> 720x300 / 526fps / 100us",
        got == (720, 300, 526.0, 100.0), repr(got))

    explicit = ap.parse_args([
        "--out", "x", "--high-speed", "--width", "800", "--height", "400",
        "--fps", "123", "--exposure-us", "50"])
    cb._check_args(ap, explicit)
    got = (explicit.width, explicit.height, explicit.fps, explicit.exposure_us)
    _ck(checks, "显式给的宽高/帧率/曝光优先于预设",
        got == (800, 400, 123.0, 50.0), repr(got))

    normal = ap.parse_args(["--out", "x"])
    cb._check_args(ap, normal)
    got = (normal.width, normal.height, normal.fps, normal.exposure_us)
    _ck(checks, "不给 --high-speed 时旧默认逐项不变",
        got == (2560, 1440, 30.0, 0.0), repr(got))

    # GenTL 分支必须**经过 gentl_modes 决策**再传曝光 —— 2026-12-02 起
    # `_open_source` 不再读 `args.exposure_us`（那是 `_check_args` 补的默认值），
    # 而是读 `_explicit_exposure_us` 并交给 `resolve_request()`，最终传
    # `exposure_us=float(req.exposure_us)`。只查旧子串会放过"绕过决策层"的回归。
    src = _src("apps/tools/capture_board.py")
    _ck(checks, "GenTL 分支经 gentl_modes.resolve_request 决定档位/曝光",
        re.search(r"gentl_modes\.resolve_request\((?:[^()]|\([^()]*\))*\)",
                  src, re.S) is not None)
    _ck(checks, "曝光从决策结果 req 传下去（不是 args 的默认值）",
        "exposure_us=float(req.exposure_us)" in src)
    _ck(checks, "HarvesterSource 收到的是 req 的档位与曝光",
        re.search(r"HarvesterSource\((?:[^()]|\([^()]*\))*"
                  r"width=int\(req\.width\),\s*height=int\(req\.height\)"
                  r"(?:[^()]|\([^()]*\))*", src, re.S) is not None)
    _ck(checks, "旧写法（直接 getattr(args, \"exposure_us\") 传下去）已删除",
        'exposure_us=float(getattr(args, "exposure_us", 0.0) or 0.0)' not in src)

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ⑪ 热路径快赢：局部 ROI Sobel + 双目采集事件驱动唤醒
# ---------------------------------------------------------------------------
def test_hotpath_roi_sobel_and_event_wakeup() -> bool:
    """验证 1080p 下 ROI Sobel 耗时与精度，以及 CameraPairReader 事件唤醒延迟。"""
    print("----- ⑪ 热路径优化：ROI Sobel（1080p）+ 双目事件驱动唤醒 -----")
    checks: list[tuple[str, bool]] = []

    import threading
    import time
    import cv2
    import numpy as np

    from sphere_tracker.geometry import (
        circle_radial_gradient_stats,
        refine_circle_subpixel_checked,
    )
    from stereo.pair_source import (
        CAMERA_ALIGN_STEPS,
        CameraPairReader,
        _NotifyingLatestFrameCamera,
    )

    # (a) 1920x1080 合成圆：耗时 < 5 ms 且精度达标（含贴边圆 + 越界圆）
    img = np.full((1080, 1920), 40, dtype=np.uint8)
    cv2.circle(img, (960, 540), 45, 220, -1, lineType=cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (3, 3), 0.8)

    # 预热一次
    refine_circle_subpixel_checked(img, 960.5, 539.7, 44.6)
    circle_radial_gradient_stats(img, 960.0, 540.0, 45.0)

    n_iter = 20
    t0 = time.perf_counter()
    for _ in range(n_iter):
        fx, fy, fr, ok_ref = refine_circle_subpixel_checked(img, 960.5, 539.7, 44.6)
    refine_ms = (time.perf_counter() - t0) * 1000.0 / n_iter

    t1 = time.perf_counter()
    for _ in range(n_iter):
        supp, cons = circle_radial_gradient_stats(img, 960.0, 540.0, 45.0)
    stats_ms = (time.perf_counter() - t1) * 1000.0 / n_iter

    _ck(checks, "1080p refine_circle_subpixel_checked 耗时 < 5 ms",
        refine_ms < 5.0, f"{refine_ms:.3f} ms/次")
    _ck(checks, "1080p circle_radial_gradient_stats 耗时 < 5 ms",
        stats_ms < 5.0, f"{stats_ms:.3f} ms/次")
    _ck(checks, "1080p 中心圆亚像素细化成功且圆心误差 < 0.2 px",
        ok_ref and abs(fx - 960.0) < 0.2 and abs(fy - 540.0) < 0.2 and abs(fr - 45.0) < 1.0,
        f"({fx:.3f}, {fy:.3f}, r={fr:.3f}, ok={ok_ref})")
    _ck(checks, "1080p 中心圆径向梯度支持度与一致性 >= 0.95",
        supp >= 0.95 and cons >= 0.95, f"support={supp:.3f}, consistency={cons:.3f}")

    # 贴边圆（圆弧超出左上角与右下角边界）与完全越界圆
    img_edge = np.full((1080, 1920), 40, dtype=np.uint8)
    cv2.circle(img_edge, (12, 14), 20, 220, -1, lineType=cv2.LINE_AA)
    cv2.circle(img_edge, (1908, 1066), 20, 220, -1, lineType=cv2.LINE_AA)
    img_edge = cv2.GaussianBlur(img_edge, (3, 3), 0.8)

    efx, efy, efr, eok = refine_circle_subpixel_checked(img_edge, 12.3, 13.8, 19.8)
    esupp, econs = circle_radial_gradient_stats(img_edge, 12.0, 14.0, 20.0)
    _ck(checks, "贴边圆（左上角）细化与梯度统计均安全且准确",
        eok and abs(efx - 12.0) < 0.3 and abs(efy - 14.0) < 0.3
        and esupp >= 0.9 and econs >= 0.9,
        f"({efx:.2f}, {efy:.2f}, r={efr:.2f}), supp={esupp:.2f}, cons={econs:.2f}")

    bfx, bfy, bfr, bok = refine_circle_subpixel_checked(img_edge, 1907.7, 1066.2, 19.8)
    bsupp, bcons = circle_radial_gradient_stats(img_edge, 1908.0, 1066.0, 20.0)
    _ck(checks, "贴边圆（右下角）细化与梯度统计均安全且准确",
        bok and abs(bfx - 1908.0) < 0.3 and abs(bfy - 1066.0) < 0.3
        and bsupp >= 0.9 and bcons >= 0.9,
        f"({bfx:.2f}, {bfy:.2f}, r={bfr:.2f}), supp={bsupp:.2f}, cons={bcons:.2f}")

    _, _, _, oob_ok = refine_circle_subpixel_checked(img_edge, -100.0, -100.0, 10.0)
    oob_stats = circle_radial_gradient_stats(img_edge, -100.0, -100.0, 10.0)
    _ck(checks, "完全越界圆安全返回 False / (0.0, 0.0)",
        (not oob_ok) and oob_stats == (0.0, 0.0), repr((oob_ok, oob_stats)))

    # (b) CameraPairReader._wait_fresh_pair 事件驱动唤醒（无 time.sleep 轮询）
    wait_code = _code_only(inspect.getsource(CameraPairReader._wait_fresh_pair))
    _ck(checks, "_wait_fresh_pair 代码中不再调用 time.sleep 轮询",
        "time.sleep" not in wait_code)
    _ck(checks, "_wait_fresh_pair 使用 _frame_event.wait 事件驱动等待",
        "_frame_event" in wait_code and ".wait(" in wait_code)

    class _TriggeredSource:
        """受控假相机源：只有收到信号才吐出一帧，便于精确测唤醒延迟。"""

        def __init__(self) -> None:
            self._gate = threading.Semaphore(0)
            self._stopped = False
            self._frame = np.zeros((16, 16, 3), dtype=np.uint8)

        def push(self, count: int = 1) -> None:
            for _ in range(count):
                self._gate.release()

        def read(self):
            # 200 ms 超时远大于 20 ms 预备窗口（不会触发 _run 的 5 ms 退避），
            # 又保证 c.stop() 时线程很快退出、不必等 1.5 s join 超时
            if not self._gate.acquire(timeout=0.2):
                return False, None, time.perf_counter()
            if self._stopped:
                return False, None, time.perf_counter()
            return True, self._frame, time.perf_counter()

        def release(self) -> None:
            self._stopped = True
            self._gate.release()

    reader = object.__new__(CameraPairReader)
    reader._frame_event = threading.Event()
    reader._closed = False
    reader._primed = True
    src_l = _TriggeredSource()
    src_r = _TriggeredSource()
    reader.cams = [
        _NotifyingLatestFrameCamera(src_l, reader._frame_event),
        _NotifyingLatestFrameCamera(src_r, reader._frame_event),
    ]
    try:
        # 先各喂一帧作为初始基线
        src_l.push(1)
        src_r.push(1)
        t_init = time.perf_counter()
        while (reader.cams[0].latest()[0] < 1 or reader.cams[1].latest()[0] < 1) \
                and (time.perf_counter() - t_init < 1.0):
            time.sleep(0.001)

        # 测唤醒延迟：等线程进入 _wait_fresh_pair 阻塞后，再喂帧并计时
        wake_t = [0.0]

        def _waiter() -> None:
            reader._wait_fresh_pair()
            wake_t[0] = time.perf_counter()

        th = threading.Thread(target=_waiter, daemon=True)
        th.start()
        time.sleep(0.02)

        t_push = time.perf_counter()
        src_l.push(1)
        src_r.push(CAMERA_ALIGN_STEPS)
        th.join(timeout=1.0)
        wake_ms = (wake_t[0] - t_push) * 1000.0 if wake_t[0] > 0 else 9999.0
        _ck(checks, "双目事件驱动唤醒延迟 < 5 ms",
            (not th.is_alive()) and wake_ms < 5.0, f"{wake_ms:.3f} ms")

        # 测关闭立即唤醒：不喂帧，调 release() 应立刻退出等待（远小于 5 s 超时）
        close_t = [0.0]

        def _waiter_close() -> None:
            reader._wait_fresh_pair()
            close_t[0] = time.perf_counter()

        th2 = threading.Thread(target=_waiter_close, daemon=True)
        th2.start()
        time.sleep(0.02)
        t_rel = time.perf_counter()
        reader.release()
        th2.join(timeout=1.0)
        rel_ms = (close_t[0] - t_rel) * 1000.0 if close_t[0] > 0 else 9999.0
        _ck(checks, "release() 立刻唤醒等待中的 _wait_fresh_pair（< 50 ms）",
            (not th2.is_alive()) and rel_ms < 50.0, f"{rel_ms:.3f} ms")
    finally:
        if not reader._closed:
            reader.release()

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ⑫ Rust 原生几何核心（sphere_core.dll）：C-ABI 数值一致性 + 射线三角化 + 延迟对比
# ---------------------------------------------------------------------------
def test_rust_native_core() -> bool:
    """验证 Rust 原生核心 DLL 加载、与 Python ROI 数值一致性、射线三角化及耗时对比。"""
    print("----- ⑫ Rust 原生几何核心（sphere_core.dll）-----")
    checks: list[tuple[str, bool]] = []

    import time
    import cv2
    import numpy as np

    from sphere_tracker import _native_core
    from sphere_tracker.geometry import (
        _circle_radial_gradient_stats_py,
        _refine_circle_subpixel_checked_py,
        circle_radial_gradient_stats,
        refine_circle_subpixel_checked,
    )

    avail = _native_core.available()
    ver = _native_core.version()
    _ck(checks, "_native_core.available() 为 True", avail, str(_native_core.dll_path()))
    _ck(checks, "_native_core.version() >= 5", ver >= 5, repr(ver))
    if not avail:
        return False

    # (a) 1080p 合成圆：Rust 与纯 Python ROI 数值一致性
    img = np.full((1080, 1920), 40, dtype=np.uint8)
    cv2.circle(img, (960, 540), 45, 220, -1, lineType=cv2.LINE_AA)
    cv2.circle(img, (12, 14), 20, 220, -1, lineType=cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (3, 3), 0.8)

    cases = (
        ("1080p 中心圆", 960.5, 539.7, 44.6),
        ("1080p 贴边圆", 12.3, 13.8, 19.8),
    )
    for label, cx, cy, rad in cases:
        rx, ry, rr, rok = refine_circle_subpixel_checked(img, cx, cy, rad)
        px, py, pr, pok = _refine_circle_subpixel_checked_py(img, cx, cy, rad)
        dx = abs(rx - px)
        dy = abs(ry - py)
        dr = abs(rr - pr)
        _ck(checks, f"{label} refine Rust vs Python 偏差 < 0.05 px",
            rok and pok and dx < 0.05 and dy < 0.05 and dr < 0.05,
            f"dx={dx:.2e}, dy={dy:.2e}, dr={dr:.2e}")

        rs, rc = circle_radial_gradient_stats(img, cx, cy, rad)
        ps, pc = _circle_radial_gradient_stats_py(img, cx, cy, rad)
        ds = abs(rs - ps)
        dc = abs(rc - pc)
        _ck(checks, f"{label} radial_stats Rust vs Python 偏差 < 1e-3",
            ds < 1e-3 and dc < 1e-3,
            f"ds={ds:.2e}, dc={dc:.2e}")

    # 越界圆与并行退化测试
    oob_ref = _native_core.refine_circle_subpixel(img, -100.0, -100.0, 10.0)
    oob_st = _native_core.circle_radial_gradient_stats(img, -100.0, -100.0, 10.0)
    _ck(checks, "越界圆 Rust 安全返回 False / (0.0, 0.0)",
        oob_ref is not None and (not oob_ref[3]) and oob_st == (0.0, 0.0),
        repr((oob_ref, oob_st)))

    # (b) 3D 射线三角化：90° 正交射线精确交点 + 平行射线拒绝
    tri = _native_core.triangulate_rays(
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
        [3.0, -4.0, 0.0], [0.0, 1.0, 0.0],
    )
    ok_tri = (
        tri is not None
        and float(np.linalg.norm(tri[0] - np.array([3.0, 0.0, 0.0]))) < 1e-9
        and tri[1] < 1e-9
        and abs(tri[2] - 90.0) < 1e-9
    )
    _ck(checks, "triangulate_rays 90° 正交射线精度（dist<1e-9, angle=90°）",
        ok_tri,
        f"pt={tri[0].tolist()}, dist={tri[1]:.2e}, angle={tri[2]:.6f}°" if tri else "None")

    tri_par = _native_core.triangulate_rays(
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], [1.0, 0.0, 0.0],
    )
    _ck(checks, "triangulate_rays 平行射线安全返回 None", tri_par is None, repr(tri_par))

    # (c) 微秒级延迟对比基准（纯 Python ROI vs Rust DLL）
    n_bench = 100
    # 预热
    refine_circle_subpixel_checked(img, 960.5, 539.7, 44.6)
    _refine_circle_subpixel_checked_py(img, 960.5, 539.7, 44.6)
    circle_radial_gradient_stats(img, 960.0, 540.0, 45.0)
    _circle_radial_gradient_stats_py(img, 960.0, 540.0, 45.0)

    t0 = time.perf_counter()
    for _ in range(n_bench):
        _refine_circle_subpixel_checked_py(img, 960.5, 539.7, 44.6)
    py_ref_us = (time.perf_counter() - t0) * 1e6 / n_bench

    t1 = time.perf_counter()
    for _ in range(n_bench):
        refine_circle_subpixel_checked(img, 960.5, 539.7, 44.6)
    rs_ref_us = (time.perf_counter() - t1) * 1e6 / n_bench

    t2 = time.perf_counter()
    for _ in range(n_bench):
        _circle_radial_gradient_stats_py(img, 960.0, 540.0, 45.0)
    py_st_us = (time.perf_counter() - t2) * 1e6 / n_bench

    t3 = time.perf_counter()
    for _ in range(n_bench):
        circle_radial_gradient_stats(img, 960.0, 540.0, 45.0)
    rs_st_us = (time.perf_counter() - t3) * 1e6 / n_bench

    print(f"  [基准] refine_circle_subpixel : Python ROI = {py_ref_us:7.1f} us | "
          f"Rust DLL = {rs_ref_us:6.1f} us (加速 {py_ref_us / max(rs_ref_us, 1e-6):.1f}x)")
    print(f"  [基准] radial_gradient_stats  : Python ROI = {py_st_us:7.1f} us | "
          f"Rust DLL = {rs_st_us:6.1f} us (加速 {py_st_us / max(rs_st_us, 1e-6):.1f}x)")

    _ck(checks, "Rust refine_circle_subpixel 快于 Python ROI",
        rs_ref_us < py_ref_us, f"{rs_ref_us:.1f} us vs {py_ref_us:.1f} us")
    _ck(checks, "Rust circle_radial_gradient_stats 快于 Python ROI",
        rs_st_us < py_st_us, f"{rs_st_us:.1f} us vs {py_st_us:.1f} us")

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ⑬ Rust 原生核心 v2：高速彩色球检测 + 批量 3D 射线三角化 + angled_geometry 一致性
# ---------------------------------------------------------------------------
def test_rust_core_v2_color_and_batch_triangulate() -> bool:
    """验证 Rust v2 彩色球单遍检测、1000 对批量 3D 射线三角化及 angled_geometry 接入一致性。"""
    print("----- ⑬ Rust 原生核心 v2：彩色球检测 + 批量三角化 + angled_geometry 一致性 -----")
    checks: list[tuple[str, bool]] = []

    import time
    import cv2
    import numpy as np

    from sphere_tracker import _native_core
    from stereo import angled_geometry as ag

    avail = _native_core.available()
    ver = _native_core.version()
    _ck(checks, "_native_core.version() >= 5", avail and ver >= 5, repr(ver))
    if not avail or ver < 5:
        return False

    # (a) 720x540 合成红球 (r=28)：精度 + 双色相区间 + 延迟基准 (< 2 ms)
    w, h = 720, 540
    true_cx, true_cy, true_r = 368, 254, 28
    bgr = np.full((h, w, 3), (35, 38, 40), dtype=np.uint8)
    # 加一个蓝色干扰圆与一个非圆形绿色矩形，确认只命中红球
    cv2.circle(bgr, (140, 120), 26, (230, 60, 30), -1)
    cv2.rectangle(bgr, (520, 360), (660, 400), (40, 210, 40), -1)
    # 红色目标球（BGR = (20, 25, 230) -> OpenCV HSV H≈179/0, S≈233, V=230）
    cv2.circle(bgr, (true_cx, true_cy), true_r, (20, 25, 230), -1)

    # 预热
    res = _native_core.color_mask_centroid(
        bgr, h_lo1=0, h_hi1=10, h_lo2=170, h_hi2=179,
        s_min=100, v_min=80, min_r=8.0, max_r=120.0,
    )
    _ck(checks, "color_mask_centroid 720x540 命中红球", res is not None, repr(res))
    if res is not None:
        cx, cy, rad, area, circ = res
        err_c = float(np.hypot(cx - true_cx, cy - true_cy))
        err_r = abs(rad - true_r)
        _ck(checks, "color_mask_centroid 圆心误差 < 0.5 px",
            err_c < 0.5, f"got=({cx:.2f}, {cy:.2f}), err={err_c:.3f} px")
        _ck(checks, "color_mask_centroid 半径误差 < 1.0 px",
            err_r < 1.0, f"got={rad:.2f}, err={err_r:.3f} px, area={area}, circ={circ:.3f}")
        _ck(checks, "color_mask_centroid 圆度 >= 0.85",
            0.85 <= circ <= 1.0, f"circ={circ:.3f}")

        n_color = 50
        t0 = time.perf_counter()
        for _ in range(n_color):
            _native_core.color_mask_centroid(
                bgr, h_lo1=0, h_hi1=10, h_lo2=170, h_hi2=179,
                s_min=100, v_min=80, min_r=8.0, max_r=120.0,
            )
        color_us = (time.perf_counter() - t0) * 1e6 / n_color
        color_fps = 1e6 / max(color_us, 1e-6)
        print(f"  [基准] color_mask_centroid (720x540): {color_us:7.1f} us/帧 ({color_fps:7.1f} fps)")
        _ck(checks, "color_mask_centroid 720x540 单帧耗时 < 2000 us (2 ms)",
            color_us < 2000.0, f"{color_us:.1f} us ({color_fps:.1f} fps)")

    empty_bgr = np.full((h, w, 3), (35, 38, 40), dtype=np.uint8)
    miss = _native_core.color_mask_centroid(
        empty_bgr, h_lo1=0, h_hi1=10, h_lo2=170, h_hi2=179,
        s_min=100, v_min=80, min_r=8.0, max_r=120.0,
    )
    _ck(checks, "color_mask_centroid 无目标帧安全返回 None", miss is None, repr(miss))

    # (b) 1,000 对合成大角度射线批量三角化：精度 < 1e-9 + 总耗时基准
    rng = np.random.default_rng(20261203)
    n_rays = 1000
    pts_gt = np.column_stack([
        rng.uniform(-0.8, 0.8, n_rays),
        rng.uniform(-0.5, 0.5, n_rays),
        rng.uniform(0.8, 3.0, n_rays),
    ])
    o1 = np.zeros((n_rays, 3), dtype=np.float64)
    o2 = np.tile(np.array([0.6, 0.0, 0.0], dtype=np.float64), (n_rays, 1))
    d1 = pts_gt - o1
    d2 = pts_gt - o2

    # 预热 + 精度验证
    batch = _native_core.triangulate_rays_batch(o1, d1, o2, d2)
    _ck(checks, "triangulate_rays_batch 返回有效结果", batch is not None)
    if batch is not None:
        out_pts, out_dists, out_angles, out_ok = batch
        max_err = float(np.max(np.linalg.norm(out_pts - pts_gt, axis=1)))
        max_dist = float(np.max(out_dists))
        _ck(checks, "triangulate_rays_batch 1000 对全部命中且 3D 最大误差 < 1e-9",
            bool(np.all(out_ok)) and max_err < 1e-9 and max_dist < 1e-9
            and bool(np.all(out_angles > 5.0)),
            f"ok={int(out_ok.sum())}/{n_rays}, max_err={max_err:.2e}, max_dist={max_dist:.2e}")

        n_b_iter = 50
        t1 = time.perf_counter()
        for _ in range(n_b_iter):
            _native_core.triangulate_rays_batch(o1, d1, o2, d2)
        batch_us = (time.perf_counter() - t1) * 1e6 / n_b_iter
        batch_pps = n_rays * 1e6 / max(batch_us, 1e-6)
        print(f"  [基准] triangulate_rays_batch (1000对): {batch_us:6.1f} us/批 "
              f"({batch_us / n_rays * 1e3:.1f} ns/对, {batch_pps / 1e6:.2f} M对/s)")

    # 批量退化项（平行射线）单独置 False，其余不受影响
    o1_deg = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    d1_deg = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    o2_deg = np.array([[3.0, -4.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    d2_deg = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    b_deg = _native_core.triangulate_rays_batch(o1_deg, d1_deg, o2_deg, d2_deg)
    _ck(checks, "triangulate_rays_batch 混合有效/平行射线 ok 标志正确",
        b_deg is not None and bool(b_deg[3][0]) and (not bool(b_deg[3][1])),
        repr(b_deg[3].tolist()) if b_deg is not None else "None")

    # (c) angled_geometry.triangulate_pixels 原生 Rust vs 纯 NumPy 回退逐项一致性
    K = np.array([[800.0, 0.0, 360.0], [0.0, 800.0, 270.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)
    R = cv2.Rodrigues(np.array([0.0, np.deg2rad(35.0), 0.0], dtype=np.float64))[0]
    T = np.array([-0.55, 0.02, 0.15], dtype=np.float64)

    max_xyz_diff = 0.0
    max_res_diff = 0.0
    max_ang_diff = 0.0
    parity_ok = True
    test_pts = [
        np.array([0.10, -0.05, 1.20], dtype=np.float64),
        np.array([-0.25, 0.18, 1.85], dtype=np.float64),
        np.array([0.32, 0.04, 2.40], dtype=np.float64),
    ]
    for idx, xyz in enumerate(test_pts):
        p_l = ag._project_pixel(xyz, K, D)
        p_r = ag._project_pixel(R @ xyz + T, K, D)
        # 对第 2/3 个点加微小像素噪声制造非零交错距，检验 residual_m 与加权解一致
        if idx > 0:
            p_r = p_r + np.array([0.4, -0.3], dtype=np.float64)

        for use_w in (False, True):
            kw = {"sigma_left": 0.5, "sigma_right": 1.2} if use_w else {}
            res_rs = ag.triangulate_pixels(K, D, K, D, R, T, p_l, p_r, **kw)
            orig_avail = _native_core.available
            try:
                _native_core.available = lambda: False
                res_np = ag.triangulate_pixels(K, D, K, D, R, T, p_l, p_r, **kw)
            finally:
                _native_core.available = orig_avail
            if res_rs is None or res_np is None:
                parity_ok = False
                continue
            max_xyz_diff = max(max_xyz_diff, float(np.linalg.norm(res_rs.xyz - res_np.xyz)))
            max_res_diff = max(max_res_diff, abs(res_rs.residual_m - res_np.residual_m))
            max_ang_diff = max(max_ang_diff, abs(res_rs.angle_deg - res_np.angle_deg))

    _ck(checks, "angled_geometry 原生 Rust vs 纯 NumPy 回退偏差 < 1e-12",
        parity_ok and max_xyz_diff < 1e-12 and max_res_diff < 1e-12 and max_ang_diff < 1e-12,
        f"xyz={max_xyz_diff:.2e}, res={max_res_diff:.2e}, ang={max_ang_diff:.2e}")

    # 平行射线 / 交会角 < 5° 拒绝一致性
    R_id = np.eye(3, dtype=np.float64)
    T_tiny = np.array([-0.01, 0.0, 0.0], dtype=np.float64)
    p_far = ag._project_pixel(np.array([0.0, 0.0, 10.0]), K, D)
    rej_rs = ag.triangulate_pixels(K, D, K, D, R_id, T_tiny, p_far, p_far)
    orig_avail = _native_core.available
    try:
        _native_core.available = lambda: False
        rej_np = ag.triangulate_pixels(K, D, K, D, R_id, T_tiny, p_far, p_far)
    finally:
        _native_core.available = orig_avail
    _ck(checks, "angled_geometry 平行/小角度射线双路径均返回 None",
        rej_rs is None and rej_np is None, repr((rej_rs, rej_np)))

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
def main() -> int:
    print("=" * 70)
    print("高帧率/高分辨率扩容自测（8K/5K 档不进自动协商、帧率浮点、门限按 fps 派生）")
    print("=" * 70)
    results = []
    for fn in (test_probe_ladder_unchanged,
               test_default_is_object_reference,
               test_fps_type_keeps_fraction,
               test_cli_fps_accepts_fraction,
               test_max_skew_derivation,
               test_sync_window_derivation,
               test_stream_bandwidth,
               test_timestamp_tolerance_fixed,
               test_fps_annotations,
               test_capture_board_high_speed,
               test_hotpath_roi_sobel_and_event_wakeup,
               test_rust_native_core,
               test_rust_core_v2_color_and_batch_triangulate):
        results.append(fn())
        print()
    ok = all(results)
    print("判定结果：" + ("全部通过" if ok else "有不达标项"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
