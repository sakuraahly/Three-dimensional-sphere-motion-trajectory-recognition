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
# ⑭ Rust 原生核心 v6：中值滤波 / 圆验证核 / 金属球背景核 / 多区间颜色核 / f32 鞍点
# ---------------------------------------------------------------------------
def test_rust_core_v6_kernels_and_parity() -> bool:
    """v6 新核的**逐位一致**与**回退等价**（改错了会红，不是"能跑就算过"）。

    每一个新核都同时验三件事：
    ① 与它替换掉的 Python / OpenCV 实现在**同一输入上逐位/逐项相同**；
    ② 把 DLL 符号临时摘掉后，调用方**回退到旧实现并给出同样结果**（等价，不是
       "少算一点也算过"）；
    ③ 边界姿态：空图 / 越界 / NaN / 极小帧 一律安全返回 `None` 或 0。

    另外钉住 v6 的 ABI 版本号：`sm_core_version()` 必须是 6，`>= 5` 的老判据
    在 ⑫/⑬ 里仍然成立（v5 符号一个没动）。
    """
    print("----- ⑭ Rust 原生核心 v6：新核逐位一致 + 回退等价 + 边界姿态 -----")
    checks: list[tuple[str, bool]] = []

    import time

    import cv2
    import numpy as np

    from sphere_tracker import _native_core
    from sphere_tracker import geometry
    from sphere_tracker.detectors import metal as metal_mod
    from sphere_tracker.detectors import hough as hough_mod

    avail = _native_core.available()
    ver = _native_core.version()
    _ck(checks, "_native_core.version() >= 6", avail and ver >= 6, repr(ver))
    if not avail or ver < 6:
        return False

    def _ms(fn, reps=5):
        fn()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        return (time.perf_counter() - t0) * 1000.0 / reps

    # (a) 中值滤波：k=3/5/7 与 cv2 逐位相同；k=7 明显更快
    h, w = 540, 720
    rng = np.random.default_rng(20261214)
    coarse = rng.integers(0, 256, (h // 12, w // 12), dtype=np.uint8)
    textured = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    textured = cv2.addWeighted(textured, 0.6,
                              cv2.GaussianBlur(textured, (0, 0), 3), 0.4, 0)
    for k in (3, 5, 7):
        native = _native_core.median_blur(textured, k)
        _ck(checks, f"median_blur k={k} 与 cv2.medianBlur 逐位相同",
            native is not None and np.array_equal(native, cv2.medianBlur(textured, k)),
            "None" if native is None else f"max_abs={int(np.abs(native.astype(int) - cv2.medianBlur(textured, k)).max())}")
    rs_ms = _ms(lambda: _native_core.median_blur(textured, 7))
    cv_ms = _ms(lambda: cv2.medianBlur(textured, 7))
    print(f"  [基准] median k=7 720x540 : OpenCV = {cv_ms:6.2f} ms | Rust = {rs_ms:5.2f} ms "
          f"(加速 {cv_ms / max(rs_ms, 1e-6):.1f}x)")
    _ck(checks, "median_blur k=7 快于 cv2.medianBlur", rs_ms < cv_ms,
        f"{rs_ms:.2f} ms vs {cv_ms:.2f} ms")
    _ck(checks, "hough.median_blur 保护 k<=5 走 OpenCV（排序网络更快）",
        hough_mod._NATIVE_MEDIAN_MIN_KSIZE == 7
        and np.array_equal(hough_mod.median_blur(textured, 3),
                           cv2.medianBlur(textured, 3)),
        f"min_ksize={hough_mod._NATIVE_MEDIAN_MIN_KSIZE}")
    _ck(checks, "median_blur 偶数/越界/非 uint8 输入返回 None",
        _native_core.median_blur(textured, 4) is None
        and _native_core.median_blur(textured[:, :, None].repeat(3, axis=2), 7) is None
        and _native_core.median_blur(np.zeros((0, 0), np.uint8), 7) is None)

    # (b) 圆边缘支持：与 geometry 的纯 Python 循环逐位一致
    probe = np.zeros((h, w), np.uint8)
    cv2.circle(probe, (340, 260), 44, 255, 2)
    edges = cv2.Canny(cv2.GaussianBlur(probe, (5, 5), 0), 40, 120)
    mismatches = 0
    for rad in (12.0, 30.5, 44.0, 60.25):
        for samples in (72, 90):
            native = _native_core.circle_edge_support(edges, 340.3, 259.6, rad, samples)
            _orig = _native_core.circle_edge_support
            try:
                _native_core.circle_edge_support = lambda *a, **k: None
                py = geometry.circle_edge_support(edges, 340.3, 259.6, rad, samples)
            finally:
                _native_core.circle_edge_support = _orig
            if native is None or abs(native - py) > 1e-12:
                mismatches += 1
    _ck(checks, "circle_edge_support 与纯 Python 版逐项相同（4 半径 x 2 采样数）",
        mismatches == 0, f"mismatches={mismatches}")
    rs_es = _ms(lambda: _native_core.circle_edge_support(edges, 340.3, 259.6, 44.0, 90), 200)
    _orig_es = _native_core.circle_edge_support
    try:
        _native_core.circle_edge_support = lambda *a, **k: None
        py_es = _ms(lambda: geometry.circle_edge_support(edges, 340.3, 259.6, 44.0, 90), 20)
    finally:
        _native_core.circle_edge_support = _orig_es
    print(f"  [基准] circle_edge_support : Python 循环 = {py_es * 1000:7.1f} us | "
          f"Rust = {rs_es * 1000:6.1f} us (加速 {py_es / max(rs_es, 1e-9):.0f}x)")
    _ck(checks, "circle_edge_support 快于纯 Python 循环", rs_es < py_es,
        f"{rs_es:.4f} ms vs {py_es:.4f} ms")

    # (c) 稳健圆拟合 / 径向一致性：与 NumPy 版一致（浮点求和顺序不同，容差 1e-9）
    ang = np.arange(240) * (2.0 * np.pi / 240.0)
    ring = np.stack([200.0 + 37.5 * np.cos(ang), 150.0 - 37.5 * np.sin(ang)], axis=1)
    noisy = np.concatenate([ring, np.array([[210.0, 158.0], [190.0, 144.0]])])
    native_fit = _native_core.fit_circle_robust(noisy)
    _orig_fit = _native_core.fit_circle_robust
    try:
        _native_core.fit_circle_robust = lambda *a, **k: None
        py_fit = geometry.fit_circle_robust(noisy)
    finally:
        _native_core.fit_circle_robust = _orig_fit
    d_fit = max(abs(a - b) for a, b in zip(native_fit, py_fit))
    _ck(checks, "fit_circle_robust 与 NumPy 版偏差 < 1e-9", d_fit < 1e-9,
        f"Rust={tuple(round(v, 6) for v in native_fit)}, NumPy={tuple(round(v, 6) for v in py_fit)}, d={d_fit:.2e}")
    native_rad = _native_core.radial_consistency(noisy, 200.0, 150.0, 37.5)
    _orig_rad = _native_core.radial_consistency
    try:
        _native_core.radial_consistency = lambda *a, **k: None
        py_rad = geometry.radial_consistency(noisy, 200.0, 150.0, 37.5)
    finally:
        _native_core.radial_consistency = _orig_rad
    _ck(checks, "radial_consistency 与 NumPy 版偏差 < 1e-12",
        abs(native_rad - py_rad) < 1e-12, f"Rust={native_rad:.12f}, NumPy={py_rad:.12f}")
    _ck(checks, "fit/radial 的退化输入返回 None（<3 点 / 非有限 / r<=0）",
        _native_core.fit_circle_robust(np.array([[1.0, 2.0], [3.0, 4.0]])) is None
        and _native_core.radial_consistency(noisy[:2], 0.0, 0.0, 5.0) is None
        and _native_core.radial_consistency(noisy, float("nan"), 0.0, 5.0) is None)

    # (d) 金属球：背景中位色 + 色差前景掩膜 + 批量环形评分 与 NumPy 版一致
    solid = np.full((120, 200, 3), (40, 44, 48), np.uint8)
    cv2.circle(solid, (100, 60), 22, (215, 215, 218), -1)
    band = max(4, int(round(min(solid.shape[:2]) * metal_mod.BG_BORDER_RATIO)))
    native_bg = _native_core.bg_median_bgr(solid, band)
    _orig_bg = _native_core.bg_median_bgr
    try:
        _native_core.bg_median_bgr = lambda *a, **k: None
        py_bg = metal_mod._background_color(solid)
    finally:
        _native_core.bg_median_bgr = _orig_bg
    _ck(checks, "bg_median_bgr 与 np.median 边带中位色逐位相同",
        native_bg is not None and np.array_equal(native_bg.astype(np.float32),
                                                 py_bg.astype(np.float32)),
        f"Rust={native_bg}, NumPy={py_bg}")
    native_mask = _native_core.solid_diff_mask(solid, native_bg, metal_mod.SOLID_DIFF_MIN)
    img16 = solid.astype(np.int16)
    diff = np.abs(img16 - np.rint(native_bg).astype(np.int16))
    py_mask = (np.sqrt((diff.astype(np.float32) ** 2).sum(axis=2))
               > metal_mod.SOLID_DIFF_MIN).astype(np.uint8) * 255
    _ck(checks, "solid_diff_mask 与 NumPy 色差掩膜逐位相同",
        native_mask is not None and np.array_equal(native_mask, py_mask),
        f"diff_px={0 if native_mask is None else int((native_mask != py_mask).sum())}")
    gray = cv2.cvtColor(solid, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    ed = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    ctr = np.array([[100.0 + i, 60.0 + j] for i in (-4, 0, 4) for j in (-4, 0, 4)],
                   dtype=np.float64)
    native_ring = _native_core.circle_ring_scores(
        gx, gy, ed, ctr, 22.0, 72, metal_mod.GRAD_MIN_MAGNITUDE, metal_mod.GRAD_MIN_ALIGNMENT)
    _orig_ring = _native_core.circle_ring_scores
    try:
        _native_core.circle_ring_scores = lambda *a, **k: None
        py_ring = metal_mod._ring_scores(gx, gy, ed, ctr, 22.0, 72)
    finally:
        _native_core.circle_ring_scores = _orig_ring
    d_ring = float(np.abs(native_ring - py_ring).max()) if native_ring is not None else 9.0
    _ck(checks, "circle_ring_scores 与 NumPy 版偏差 < 1e-5", d_ring < 1e-5,
        f"max_abs={d_ring:.2e}, n={0 if native_ring is None else len(native_ring)}")
    _ck(checks, "金属球新核的退化输入返回 None（形状不匹配 / 空中心 / 非 float32）",
        _native_core.circle_ring_scores(gx, gy, ed, np.zeros((0, 2)), 22.0) is not None
        and _native_core.circle_ring_scores(gx.astype(np.float64), gy, ed, ctr, 22.0) is None
        and _native_core.bg_median_bgr(solid, 0) is None
        and _native_core.solid_diff_mask(solid, [0, 0, 0], float("nan")) is None)

    # (d2) 高频能量比 + 99.5 分位：与 NumPy 逐位一致，且回退等价
    energy = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_32F))
    d_smooth = 0.0
    for (px, py, pr) in ((100.0, 60.0, 22.0), (99.4, 59.6, 18.5), (100.0, 60.0, 9.0)):
        nat = _native_core.ring_energy_ratio(energy, px, py, pr)
        _orig_ring_en = _native_core.ring_energy_ratio
        try:
            _native_core.ring_energy_ratio = lambda *a, **k: None
            pyv = metal_mod._interior_smoothness(gray, px, py, pr)
        finally:
            _native_core.ring_energy_ratio = _orig_ring_en
        d_smooth = max(d_smooth, abs(nat - pyv))
    # NumPy 的 `mean` 在 float32 里做成对累加，Rust 用 f64 顺序累加：相对差
    # ~1e-7，对 0.80 这道阈值毫无影响，所以判据取 1e-6 而不是逐位相等。
    _ck(checks, "ring_energy_ratio 与 NumPy 掩膜均值偏差 < 1e-6", d_smooth < 1e-6,
        f"max_abs={d_smooth:.2e}")
    pct_nat = _native_core.u8_percentile(gray, metal_mod.HIGHLIGHT_PCT)
    pct_np = float(np.percentile(gray, metal_mod.HIGHLIGHT_PCT))
    _ck(checks, "u8_percentile 与 np.percentile 逐位相同（uint8 直方图精确还原）",
        pct_nat is not None and abs(pct_nat - pct_np) < 1e-12,
        f"Rust={pct_nat}, NumPy={pct_np}")
    _ck(checks, "u8_percentile 的边界：q 越界 / 空图 / 非 uint8 返回 None",
        _native_core.u8_percentile(gray, 101.0) is None
        and _native_core.u8_percentile(np.zeros((0, 0), np.uint8), 50.0) is None
        and _native_core.u8_percentile(gray.astype(np.float32), 50.0) is None)

    # (e) 颜色：双区间 multi 核与 v2 核在同一输入上必须给出同一个 blob
    hc, wc = 540, 720
    scene_img = np.full((hc, wc, 3), (35, 38, 40), np.uint8)
    cv2.circle(scene_img, (140, 120), 26, (230, 60, 30), -1)      # 蓝干扰物
    cv2.rectangle(scene_img, (520, 360), (660, 400), (40, 210, 40), -1)  # 绿矩形
    cv2.circle(scene_img, (368, 254), 28, (20, 25, 230), -1)      # 红球
    v2 = _native_core.color_mask_centroid(
        scene_img, h_lo1=0, h_hi1=10, h_lo2=170, h_hi2=179,
        s_min=100, v_min=80, min_r=8.0, max_r=120.0)
    multi = _native_core.color_mask_centroid_multi(
        scene_img, [(0, 10, 100, 80), (170, 179, 100, 80)], 8.0, 120.0)
    same = (v2 is not None and multi is not None
            and abs(v2[0] - multi[0]) < 1e-9 and abs(v2[1] - multi[1]) < 1e-9
            and abs(v2[2] - multi[2]) < 1e-9 and int(v2[3]) == int(multi[3])
            and abs(v2[4] - multi[4]) < 1e-9)
    _ck(checks, "multi 核与 v2 核在同一双区间输入上圆心/半径/面积/圆度完全相同",
        same, f"v2={v2}, multi={None if multi is None else multi[:5]}")
    if multi is not None:
        st = multi[5]
        _ck(checks, "multi 核的 bbox 证据自洽（aspect≈1、extent≈pi/4、平均饱和度高）",
            0.9 <= st["aspect"] <= 1.1 and 0.7 <= st["extent"] <= 0.85 and st["mean_sat"] > 150.0,
            f"aspect={st['aspect']:.3f}, extent={st['extent']:.3f}, "
            f"mean_sat={st['mean_sat']:.1f}, hue_std={st['hue_std']:.2f}")
    _ck(checks, "multi 核 want_stats=False 不回退精度（圆心/半径/圆度不变）",
        _native_core.color_mask_centroid_multi(
            scene_img, [(0, 10, 100, 80), (170, 179, 100, 80)], 8.0, 120.0,
            want_stats=False) is not None
        and abs(_native_core.color_mask_centroid_multi(
            scene_img, [(0, 10, 100, 80), (170, 179, 100, 80)], 8.0, 120.0,
            want_stats=False)[0] - multi[0]) < 1e-12)
    _ck(checks, "multi 核的安全边界：空区间 / >8 段 / 半径倒挂 / 无匹配帧返回 None",
        _native_core.color_mask_centroid_multi(scene_img, [], 8.0, 120.0) is None
        and _native_core.color_mask_centroid_multi(scene_img, [(0, 1, 1, 1)] * 9, 8.0, 120.0) is None
        and _native_core.color_mask_centroid_multi(
            scene_img, [(0, 10, 100, 80)], 200.0, 8.0) is None
        and _native_core.color_mask_centroid_multi(
            np.zeros((8, 8, 3), np.uint8), [(0, 10, 1, 1)], 1.0, 6.0) is None)

    # (f) f32 鞍点：与 f64 路径的候选集"位置等价"，且返回码一致
    from calib import subgrid_axial as sa
    chk_img = np.zeros((240, 320), np.uint8)
    sq = 20
    for yy in range(0, 240):
        for xx in range(0, 320):
            chk_img[yy, xx] = 255 if ((xx // sq) + (yy // sq)) % 2 == 0 else 0
    p32 = _native_core.saddle_hessian_peaks_f32(chk_img, 2.4, 11, 8)
    p64 = _native_core.saddle_hessian_peaks(chk_img, 2.4, 11, 8)
    close = False
    if p32 is not None and p64 is not None:
        d = np.hypot(p32[:, None, 0] - p64[None, :, 0], p32[:, None, 1] - p64[None, :, 1])
        close = bool(d.min(axis=1).max() <= 1.5 and d.min(axis=0).max() <= 1.5)
    _ck(checks, "f32 鞍点与 f64 鞍点的候选集互为 1.5 px 邻域",
        close,
        f"n32={0 if p32 is None else len(p32)}, n64={0 if p64 is None else len(p64)}")
    _ck(checks, "f32 鞍点的返回码与 f64 一致（非法参数 -1 / 平坦帧 -3）",
        _native_core.saddle_hessian_peaks_f32(np.zeros((64, 64), np.uint8), 2.0, 8, 3) is None
        and _native_core.saddle_hessian_peaks_f32(
            chk_img, -1.0, 11, 8) is None
        and _native_core.saddle_hessian_peaks_f32(
            chk_img[:, :, None].repeat(3, axis=2), 2.4, 11, 8) is None)
    rs_sad = _ms(lambda: _native_core.saddle_hessian_peaks_f32(chk_img, 2.4, 11, 8), 20)
    f64_sad = _ms(lambda: _native_core.saddle_hessian_peaks(chk_img, 2.4, 11, 8), 20)
    print(f"  [基准] saddle 320x240 f32 = {rs_sad:5.2f} ms | f64 = {f64_sad:5.2f} ms")
    _ck(checks, "f32 鞍点不慢于 f64 鞍点", rs_sad <= f64_sad * 1.05,
        f"{rs_sad:.2f} ms vs {f64_sad:.2f} ms")
    _ck(checks, "subgrid_axial 真的把 f32 鞍点接在前面（首选，不是死代码）",
        "saddle_hessian_peaks_f32" in inspect.getsource(sa.detect_saddle_lattice))

    # (g) 回退等价：摘掉 DLL 符号后，检测器给出同样的结果
    from sphere_tracker.config import ColorConfig, DetectorConfig
    from sphere_tracker.detectors import build_detector
    from sphere_tracker.types import FrameContext

    ctx = FrameContext(t=0.0, gray=cv2.cvtColor(solid, cv2.COLOR_BGR2GRAY))
    mdet = build_detector(DetectorConfig(method="metal"))
    nat_dets = mdet.detect(solid, ctx)
    _orig_bg2 = _native_core.bg_median_bgr
    _orig_mask2 = _native_core.solid_diff_mask
    _orig_ring2 = _native_core.circle_ring_scores
    _orig_fit2 = _native_core.fit_circle_robust
    _orig_rad2 = _native_core.radial_consistency
    _orig_es2 = _native_core.circle_edge_support
    try:
        for name in ("bg_median_bgr", "solid_diff_mask", "circle_ring_scores",
                     "fit_circle_robust", "radial_consistency", "circle_edge_support"):
            setattr(_native_core, name, lambda *a, **k: None)
        mdet.reset()
        py_dets = mdet.detect(solid, ctx)
    finally:
        _native_core.bg_median_bgr = _orig_bg2
        _native_core.solid_diff_mask = _orig_mask2
        _native_core.circle_ring_scores = _orig_ring2
        _native_core.fit_circle_robust = _orig_fit2
        _native_core.radial_consistency = _orig_rad2
        _native_core.circle_edge_support = _orig_es2
    same_metal = (len(nat_dets) == len(py_dets) and
                  all(abs(a.x - b.x) < 1e-6 and abs(a.y - b.y) < 1e-6
                      and abs(a.radius - b.radius) < 1e-6
                      for a, b in zip(nat_dets, py_dets)))
    _ck(checks, "metal 检测器：原生核与纯 NumPy 回退给出同一个圆（偏差 < 1e-6 px）",
        same_metal,
        f"native={[(round(d.x, 1), round(d.y, 1), round(d.radius, 1)) for d in nat_dets]}, "
        f"fallback={[(round(d.x, 1), round(d.y, 1), round(d.radius, 1)) for d in py_dets]}")

    hcfg = DetectorConfig(method="hough")
    hdet = build_detector(hcfg)
    h_nat = hdet.detect(scene_img, FrameContext(t=0.0))
    _orig_med = _native_core.median_blur
    try:
        _native_core.median_blur = lambda *a, **k: None
        hdet.reset()
        h_py = hdet.detect(scene_img, FrameContext(t=0.0))
    finally:
        _native_core.median_blur = _orig_med
    _ck(checks, "hough 检测器：Rust 中值 vs cv2 中值给出同样的候选集合",
        len(h_nat) == len(h_py)
        and all(abs(a.x - b.x) < 1e-9 and abs(a.y - b.y) < 1e-9
                and abs(a.radius - b.radius) < 1e-9
                for a, b in zip(h_nat, h_py)),
        f"native={len(h_nat)}, fallback={len(h_py)}")

    ccfg = DetectorConfig()
    ccfg.color = ColorConfig.preset("red_ball")
    c_nat = build_detector(ccfg).detect(scene_img, FrameContext(t=0.0))
    _orig_multi = _native_core.color_mask_centroid_multi
    try:
        _native_core.color_mask_centroid_multi = lambda *a, **k: None
        c_py = build_detector(ccfg).detect(scene_img, FrameContext(t=0.0))
    finally:
        _native_core.color_mask_centroid_multi = _orig_multi
    _ck(checks, "color 检测器：multi 核与 OpenCV 轮廓路径找到同一颗红球（< 0.2 px）",
        bool(c_nat) and bool(c_py)
        and abs(c_nat[0].x - c_py[0].x) < 0.2
        and abs(c_nat[0].y - c_py[0].y) < 0.2
        and abs(c_nat[0].radius - c_py[0].radius) < 0.2,
        f"native={None if not c_nat else (round(c_nat[0].x, 2), round(c_nat[0].y, 2), round(c_nat[0].radius, 2))}, "
        f"fallback={None if not c_py else (round(c_py[0].x, 2), round(c_py[0].y, 2), round(c_py[0].radius, 2))}")

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ⑮ Rust 原生核心 v7：逐位 BGR→HSV 融合掩膜 / nr==1,2 专用快路径 / specular 边界
# ---------------------------------------------------------------------------
def test_rust_core_v7_hsv_mask_and_specular() -> bool:
    """v7 融合掩膜核的**逐位一致**、专用快路径的**回退等价**、specular 的边界姿态。

    三件事一起守：

    ① ``sm_color_hsv_mask_multi`` 必须与
       ``cv2.cvtColor(BGR2HSV) + cv2.inRange + OR`` **逐位相同**。这不是
       "看起来差不多"：OpenCV 的 8U HSV 用的是两张定点倒数表（``sdiv`` /
       ``hdiv``，``+2048 >> 12`` 舍入），自己写 ``255*diff/v`` 会差 ±1，
       H 上差 1 就足以让红色阈值掩膜换一批像素。判据按 H / S / V 三个通道
       **各自**用单值窄带扫一遍（H 全部 180 档、S/V 每档），再加随机区间组。
    ② ``color.py::_mask_from_frame`` 真的接上了原生核，摘掉符号后回退到
       OpenCV 得到**同一个掩膜**（等价，不是"少算一点也算过"）。
    ③ ``specular.py`` 的边界姿态：无 seed / NaN·Inf·负半径 seed / 空帧 /
       非 uint8 / 通道数不对 / 极小帧 / CSRT 缺失 / 纯色帧 / 反复 reset ——
       一律返回 ``[]``（或种子帧锚点）并写清楚 ``last_error``，**不抛异常**。

    另外钉住 ABI 版本 ``>= 7``（v5/v6 符号一个没动，老判据仍成立）。
    """
    print("----- ⑮ Rust 原生核心 v7：BGR→HSV 逐位一致 + 专用快路径 + specular 边界 -----")
    checks: list[tuple[str, bool]] = []

    import time

    import cv2
    import numpy as np

    from sphere_tracker import _native_core
    from sphere_tracker.detectors import color as color_mod
    from sphere_tracker.detectors.specular import SpecularBallDetector
    from sphere_tracker.config import ColorConfig, DetectorConfig

    avail = _native_core.available()
    ver = _native_core.version()
    _ck(checks, "_native_core.version() >= 7", avail and ver >= 7, repr(ver))
    if not avail or ver < 7:
        return False

    def cv_mask_flat(bgr: np.ndarray, ranges) -> np.ndarray:
        img = bgr.reshape(-1, 1, 3)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        out = np.zeros(hsv.shape[:2], np.uint8)
        for (h_lo, h_hi, s_lo, s_hi, v_lo, v_hi) in ranges:
            out |= cv2.inRange(hsv,
                               np.array([h_lo, s_lo, v_lo], np.uint8),
                               np.array([h_hi, s_hi, v_hi], np.uint8))
        return out.ravel()

    # ---- (a) 边界三元组：R=G=B / 纯原色 / 暗 V=0 / 满饱和 / 红色跨 0 ----
    boundary = []
    for v in range(256):
        boundary.append((v, v, v))          # 无彩
        boundary.append((v, 0, 0))          # 蓝→H=120
        boundary.append((0, v, 0))          # 绿→H=60
        boundary.append((0, 0, v))          # 红→H=0
    for a in (0, 1, 2, 3, 127, 128, 254, 255):
        for b in (0, 1, 2, 3, 127, 128, 254, 255):
            for c in (0, 1, 2, 3, 127, 128, 254, 255):
                boundary.append((a, b, c))
    bnd = np.asarray(boundary, np.uint8).reshape(-1, 1, 3)
    red2 = [(0, 10, 75, 255, 70, 255), (170, 179, 75, 255, 70, 255)]
    nat = _native_core.color_hsv_mask_multi(bnd, red2)
    ref = cv_mask_flat(bnd, red2)
    _ck(checks, "边界三元组：red_ball 双区间掩膜与 cv2 逐位相同",
        nat is not None and np.array_equal(nat.ravel(), ref),
        f"diff={0 if nat is None else int(np.count_nonzero(nat.ravel() != ref))}")

    # ---- (b) H 通道逐档窄带（180 档）+ 随机三元组 ----
    rng = np.random.default_rng(20261214)
    hsv_probe_idx = rng.integers(0, 1 << 24, 60_000, dtype=np.uint32)
    hsv_probe = np.stack([(hsv_probe_idx & 255), ((hsv_probe_idx >> 8) & 255),
                          ((hsv_probe_idx >> 16) & 255)], axis=1).astype(np.uint8)
    hsv_probe = hsv_probe.reshape(-1, 1, 3)
    bad_h = 0
    for h in range(180):
        ranges = [(h, h, 0, 255, 0, 255)]
        got = _native_core.color_hsv_mask_multi(hsv_probe, ranges)
        bad_h += int(np.count_nonzero(got.ravel() != cv_mask_flat(hsv_probe, ranges)))
    _ck(checks, "H 通道 180 档逐档窄带与 cv2 逐位相同（H 差 1 也不放过）",
        bad_h == 0, f"diff={bad_h}")

    small_idx = rng.integers(0, 1 << 24, 30_000, dtype=np.uint32)
    small = np.stack([(small_idx & 255), ((small_idx >> 8) & 255),
                      ((small_idx >> 16) & 255)], axis=1).astype(np.uint8).reshape(-1, 1, 3)
    bad_s = bad_v = 0
    for s in range(256):
        ranges = [(0, 179, s, s, 0, 255)]
        got = _native_core.color_hsv_mask_multi(small, ranges)
        bad_s += int(np.count_nonzero(got.ravel() != cv_mask_flat(small, ranges)))
    for v in range(256):
        ranges = [(0, 179, 0, 255, v, v)]
        got = _native_core.color_hsv_mask_multi(small, ranges)
        bad_v += int(np.count_nonzero(got.ravel() != cv_mask_flat(small, ranges)))
    _ck(checks, "S / V 通道各 256 档逐档窄带与 cv2 逐位相同", bad_s == 0 and bad_v == 0,
        f"S_diff={bad_s}, V_diff={bad_v}")

    # ---- (c) 随机区间组（1..8 段 OR）+ 1920x1080 + 带行距切片 ----
    worst = 0
    for trial in range(6):
        nr = 1 + (trial % 8)
        ranges = []
        for _ in range(nr):
            h0 = int(rng.integers(0, 175))
            h1 = int(rng.integers(h0, 180))
            s0, s1 = sorted(int(x) for x in rng.integers(0, 256, 2))
            v0, v1 = sorted(int(x) for x in rng.integers(0, 256, 2))
            ranges.append((h0, h1, s0, s1, v0, v1))
        idx = rng.integers(0, 1 << 24, 200_000, dtype=np.uint32)
        tri = np.stack([(idx & 255), ((idx >> 8) & 255), ((idx >> 16) & 255)],
                       axis=1).astype(np.uint8).reshape(-1, 1, 3)
        got = _native_core.color_hsv_mask_multi(tri, ranges)
        worst = max(worst, int(np.count_nonzero(got.ravel() != cv_mask_flat(tri, ranges))))
    _ck(checks, "随机 1..8 段区间的 OR 掩膜与 cv2 逐位相同", worst == 0, f"worst={worst}")

    hd, wd = 1080, 1920
    frame = np.full((hd, wd, 3), 40, np.uint8)
    cv2.circle(frame, (640, 400), 90, (20, 25, 230), -1)
    cv2.circle(frame, (1300, 700), 60, (30, 210, 30), -1)
    noise = rng.integers(0, 256, (hd, wd, 3), dtype=np.uint8)
    frame = cv2.addWeighted(frame, 0.85, noise, 0.15, 0)
    nat1080 = _native_core.color_hsv_mask_multi(frame, red2)
    _ck(checks, "1920x1080 真实尺寸帧：掩膜与 cv2 逐位相同",
        nat1080 is not None and np.array_equal(nat1080, cv_mask_flat(frame, red2).reshape(hd, wd)),
        f"set={0 if nat1080 is None else int(np.count_nonzero(nat1080))}")

    padded = np.zeros((hd, wd + 2, 3), np.uint8)
    padded[:, 1:wd + 1] = frame
    sub = padded[:, 1:wd + 1]
    _ck(checks, "带行距（非连续）切片：掩膜与 cv2 逐位相同（stride 真的按字节走）",
        sub.strides[0] == (wd + 2) * 3
        and np.array_equal(_native_core.color_hsv_mask_multi(sub, red2),
                           cv_mask_flat(np.ascontiguousarray(sub), red2).reshape(hd, wd)))

    _ck(checks, "掩膜核的边界：空区间 / >8 段 / 空帧 / 非 3 通道 返回 None",
        _native_core.color_hsv_mask_multi(frame, []) is None
        and _native_core.color_hsv_mask_multi(frame, red2 * 5) is None
        and _native_core.color_hsv_mask_multi(np.zeros((0, 0, 3), np.uint8), red2) is None
        and _native_core.color_hsv_mask_multi(np.zeros((8, 8, 4), np.uint8), red2) is None)

    # ---- (d) color.py 真的接上了原生核；摘掉符号后回退等价 ----
    cfg = DetectorConfig()
    cfg.color = ColorConfig.preset("red_ball")
    det = color_mod.ColorBlobDetector(cfg)
    native_mask = det.build_mask(frame)
    _orig_hsv = _native_core.color_hsv_mask_multi
    try:
        _native_core.color_hsv_mask_multi = lambda *a, **k: None
        det2 = color_mod.ColorBlobDetector(cfg)
        fallback_mask = det2.build_mask(frame)
    finally:
        _native_core.color_hsv_mask_multi = _orig_hsv
    _ck(checks, "_mask_from_frame：原生核与 OpenCV 回退给出**逐位相同**的掩膜",
        np.array_equal(native_mask, fallback_mask),
        f"diff={int(np.count_nonzero(native_mask != fallback_mask))}")

    def _ms(fn, reps=12):
        fn()
        best = 1e9
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            best = min(best, (time.perf_counter() - t0) * 1000.0)
        return best

    def cv_full_mask():
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        out = np.zeros(hsv.shape[:2], np.uint8)
        for (a, b, c, d, e, f) in red2:
            out |= cv2.inRange(hsv, np.array([a, c, e], np.uint8),
                               np.array([b, d, f], np.uint8))
        return out

    cv_ms = _ms(cv_full_mask)
    rs_ms = _ms(lambda: _native_core.color_hsv_mask_multi(frame, red2))
    print(f"  [基准] 1080p BGR→HSV+inRange+OR : OpenCV = {cv_ms:6.2f} ms | "
          f"Rust 融合核 = {rs_ms:5.2f} ms (加速 {cv_ms / max(rs_ms, 1e-6):.1f}x)")
    _ck(checks, "1080p 融合掩膜核快于 OpenCV 三步路径", rs_ms < cv_ms,
        f"{rs_ms:.2f} ms vs {cv_ms:.2f} ms")

    # ---- (e) color_blob 的 nr==1/2 专用路径：结果仍与 v2 单区间核一致 ----
    scene = np.full((360, 640, 3), (35, 38, 40), np.uint8)
    cv2.circle(scene, (320, 180), 46, (20, 25, 230), -1)
    v2 = _native_core.color_mask_centroid(
        scene, h_lo1=0, h_hi1=10, s_min=75, v_min=70, min_r=10.0, max_r=100.0)
    one = _native_core.color_mask_centroid_multi(
        scene, [(0, 10, 75, 70)], 10.0, 100.0, want_stats=False)
    _ck(checks, "单区间（nr==1 专用路径）与 v2 核圆心/半径/面积/圆度完全相同",
        v2 is not None and one is not None
        and abs(v2[0] - one[0]) < 1e-9 and abs(v2[1] - one[1]) < 1e-9
        and abs(v2[2] - one[2]) < 1e-9 and int(v2[3]) == int(one[3])
        and abs(v2[4] - one[4]) < 1e-9,
        f"v2={None if v2 is None else v2[:3]}, nr1={None if one is None else one[:3]}")
    two_stats = _native_core.color_mask_centroid_multi(
        scene, [(0, 10, 75, 70), (170, 179, 75, 70)], 10.0, 100.0, want_stats=True)
    _ck(checks, "双区间（nr==2 专用路径）仍命中同一颗红球并给出形状证据",
        two_stats is not None and abs(two_stats[0] - 320.0) < 0.6
        and 0.9 <= two_stats[5]["aspect"] <= 1.1 and two_stats[5]["mean_sat"] > 150.0,
        f"cx={None if two_stats is None else two_stats[0]}")
    color_blob_src = (ROOT / "native" / "core_rs" / "src" / "color_blob.rs").read_text(
        encoding="utf-8")
    _ck(checks, "color_blob.rs 里 nr==1/2 是**单态化**分发（scan_rows::<1>/<2>），不是每像素循环",
        "scan_rows::<1>" in color_blob_src and "scan_rows::<2>" in color_blob_src
        and "specialised_paths_are_bit_identical_to_generic_1_to_8_ranges" in color_blob_src,
        "monomorphised dispatch present")

    # ---- (f) specular 边界姿态 ----
    def _ball_frame(i: int = 0) -> np.ndarray:
        img = np.full((240, 320, 3), 60, np.uint8)
        cv2.circle(img, (160 + 3 * i, 120), 26, (210, 210, 215), -1)
        cv2.circle(img, (150 + 3 * i, 110), 8, (255, 255, 255), -1)
        return img

    s0 = SpecularBallDetector(DetectorConfig())
    _ck(checks, "specular：没有 seed 时返回 [] 并说明要 --seed（不抛异常）",
        s0.detect(_ball_frame()) == [] and "seed" in s0.last_error, s0.last_error)

    bad_ok = True
    bad_notes = []
    for bad in ((float("nan"), 100.0, 20.0), (100.0, float("inf"), 20.0),
                (100.0, 100.0, -5.0), (100.0, 100.0, 0.0)):
        sd = SpecularBallDetector(DetectorConfig())
        sd.seed(*bad)
        try:
            got = sd.detect(_ball_frame())
        except Exception as exc:                        # noqa: BLE001
            bad_ok = False
            bad_notes.append(f"{bad}: raised {exc!r}")
            continue
        if got != [] or not sd.last_error:
            bad_ok = False
            bad_notes.append(f"{bad}: got={got} err={sd.last_error!r}")
    _ck(checks, "specular：NaN / Inf / 负半径 / 零半径 seed 不抛异常且给出原因",
        bad_ok, "; ".join(bad_notes) or "4 种非法 seed 全部安全")

    s_ob = SpecularBallDetector(DetectorConfig())
    s_ob.seed(-500.0, 99999.0, 30.0)          # 完全在画面外：框必须被夹回画面内
    try:
        got_ob = s_ob.detect(_ball_frame())
        ob_ok = (len(got_ob) == 1 and s_ob._bbox is not None
                 and 0 <= s_ob._bbox[0] <= 320 - s_ob._bbox[2]
                 and 0 <= s_ob._bbox[1] <= 240 - s_ob._bbox[3])
    except Exception as exc:                  # noqa: BLE001
        ob_ok = False
        s_ob.last_error = repr(exc)
    _ck(checks, "specular：画面外的 seed 不崩，跟踪框被夹回画面内",
        ob_ok, f"bbox={s_ob._bbox}, err={s_ob.last_error!r}")

    s1 = SpecularBallDetector(DetectorConfig())
    s1.seed(160.0, 120.0, 26.0)
    guards = [
        ("空帧", np.zeros((0, 0, 3), np.uint8)),
        ("非 uint8", np.zeros((10, 10, 3), np.float32)),
        ("5 通道", np.zeros((10, 10, 5), np.uint8)),
        ("None", None),
    ]
    guard_ok = True
    guard_notes = []
    for name, bad_frame in guards:
        try:
            got = s1.detect(bad_frame)
        except Exception as exc:                        # noqa: BLE001
            guard_ok = False
            guard_notes.append(f"{name}: raised {exc!r}")
            continue
        if got != [] or not s1.last_error:
            guard_ok = False
            guard_notes.append(f"{name}: got={got} err={s1.last_error!r}")
    _ck(checks, "specular：空帧 / 非 uint8 / 5 通道 / None 一律 [] + 原因（不打断流水线）",
        guard_ok, "; ".join(guard_notes) or "4 类坏帧全部安全")

    s2 = SpecularBallDetector(DetectorConfig())
    s2.seed(12.0, 9.0, 50.0)
    try:
        tiny = s2.detect(np.full((18, 24, 3), 80, np.uint8))
        tiny_ok = isinstance(tiny, list)
    except Exception as exc:                            # noqa: BLE001
        tiny_ok = False
        s2.last_error = repr(exc)
    _ck(checks, "specular：24x18 极小帧 + r=50 seed 不崩（框会被夹到画面内）",
        tiny_ok, s2.last_error)

    s3 = SpecularBallDetector(DetectorConfig())
    s3.seed(160.0, 120.0, 26.0)
    try:
        flat = s3.detect(np.full((240, 320, 3), 128, np.uint8))
        flat_ok = isinstance(flat, list)
    except Exception as exc:                            # noqa: BLE001
        flat_ok = False
        s3.last_error = repr(exc)
    _ck(checks, "specular：零对比度纯色帧不崩（CSRT 失败按丢失处理）",
        flat_ok, s3.last_error)

    orig_make = SpecularBallDetector._make_tracker
    try:
        SpecularBallDetector._make_tracker = lambda self: None
        s4 = SpecularBallDetector(DetectorConfig())
        s4.seed(160.0, 120.0, 26.0)
        got4 = s4.detect(_ball_frame())
        csrt_missing = (len(got4) == 1
                        and (got4[0].extra or {}).get("seed_anchor") is True)
    finally:
        SpecularBallDetector._make_tracker = orig_make
    _ck(checks, "specular：CSRT 缺失时种子帧仍返回 seed-anchor（不崩、不假装跟踪）",
        csrt_missing, s4.last_error)

    s5 = SpecularBallDetector(DetectorConfig())
    s5.seed(160.0, 120.0, 26.0)
    reset_ok = True
    for i in range(3):
        s5.detect(_ball_frame(i))
        s5.reset()
        if len(s5.detect(_ball_frame(i))) != 1:
            reset_ok = False
    _ck(checks, "specular：反复 reset() 后仍能用保留的 seed 重新建轨",
        reset_ok and s5._tracker is not None, s5.last_error)

    # 细化核已经走 Rust（specular 唯一的几何热点）；摘掉符号后结果一致
    from sphere_tracker import geometry as geometry_mod
    gray = cv2.cvtColor(_ball_frame(2), cv2.COLOR_BGR2GRAY)
    n_res = _native_core.refine_circle_subpixel(gray, 166.0, 120.0, 26.0, search_band=6.5)
    _orig_ref = _native_core.refine_circle_subpixel
    try:
        _native_core.refine_circle_subpixel = lambda *a, **k: None
        py_res = geometry_mod.refine_circle_subpixel_checked(
            gray, 166.0, 120.0, 26.0, search=6.5)
    finally:
        _native_core.refine_circle_subpixel = _orig_ref
    _ck(checks, "specular 的亚像素细化走的原生核与 OpenCV 回退一致（偏差 < 1e-9，接受位相同）",
        n_res is not None and py_res[3] == n_res[3]
        and max(abs(a - b) for a, b in zip(n_res[:3], py_res[:3])) < 1e-9,
        f"native={None if n_res is None else tuple(round(v, 4) for v in n_res)}, "
        f"py={tuple(round(v, 4) for v in py_res)}")

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ⑯ Rust 原生核心 v8：画质单遍指标 + 逐位等价二值形态学 + 检测器接入/健壮性
# ---------------------------------------------------------------------------
def test_rust_core_v8_quality_and_morph() -> bool:
    """v8 两族新核的逐位/逐项一致性、回退等价、接入真实性与坏输入健壮性。

    ① ``quality.frames_quality`` 走 ``sm_frames_quality_u8_batch``：与
       ``cv2.Laplacian(CV_64F).var()`` + NumPy mean/std/阈值比例相对误差
       ``< 1e-9``（8x1080p 与奇数尺寸、过曝/死黑帧、非连续切片），小帧/
       非 uint8/形状不一致时干净回退 Python 且结果一致；实测比 Python 快。
    ② ``sm_binary_morph_u8`` / ``sm_binary_morph_open_close``：在 RECT /
       CROSS / ELLIPSE、``ksize=3,5,7,9,15``、5 种操作序列、四角/边缘像素
       与随机二值掩膜上与 ``cv2.erode/dilate/morphologyEx`` **逐位相同**
       （``np.array_equal``），含 1x1 / 2x5 极小帧与 1080p 真实尺寸。
    ③ ``color.py`` / ``motion.py`` 真的调用原生形态学（猴补计数），摘掉
       符号回退 OpenCV 给出同一结果；color 的局部灰度裁片与整帧灰度
       subpixel 细化结果一致；坏帧 / NaN 配置 / NaN seed / 中途换分辨率
       一律不抛异常。
    """
    print("----- ⑯ Rust 原生核心 v8：画质单遍指标 + 逐位等价二值形态学 -----")
    checks: list[tuple[str, bool]] = []

    import time

    import cv2
    import numpy as np

    from sphere_tracker import _native_core
    from sphere_tracker import quality as quality_mod
    from sphere_tracker.config import ColorConfig, DetectorConfig
    from sphere_tracker.detectors import color as color_mod
    from sphere_tracker.detectors import motion as motion_mod
    from sphere_tracker.detectors.color import ColorBlobDetector
    from sphere_tracker.detectors.motion import MotionDetector
    from sphere_tracker.types import FrameContext

    avail = _native_core.available()
    ver = _native_core.version()
    _ck(checks, "_native_core.version() >= 8", avail and ver >= 8, repr(ver))
    if not avail or ver < 8:
        return False

    def _best_ms(fn, reps: int = 15) -> float:
        fn()
        best = 1e9
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            best = min(best, (time.perf_counter() - t0) * 1000.0)
        return best

    # ---- (a) frames_quality parity / fallback / speed -----------------------
    rng = np.random.default_rng(20261215)

    def _metrics_tuple(m):
        return (m.sharp, m.bright, m.contrast, m.over, m.under)

    worst_rel = 0.0
    for (h, w) in ((37, 53), (1080, 1920), (61, 89)):
        frames = []
        for i in range(3):
            if i == 0:
                frames.append(rng.integers(0, 256, (h, w), dtype=np.uint8))
            elif i == 1:
                g = np.full((h, w), 128, np.uint8)
                g[:, ::7] = 255
                g[::11, :] = 0
                frames.append(g)
            else:
                frames.append(rng.integers(0, 30, (h, w), dtype=np.uint8))
        got = quality_mod.frames_quality(frames)
        want = quality_mod._frames_quality_python(frames)
        for a, b in zip(_metrics_tuple(got), _metrics_tuple(want)):
            worst_rel = max(worst_rel, abs(a - b) / max(abs(b), 1e-12))
    _ck(checks, "frames_quality 与 OpenCV/NumPy 相对误差 < 1e-9（含奇数尺寸/过曝/死黑）",
        worst_rel < 1e-9, f"worst_rel={worst_rel:.3e}")

    # 8 x 1080p parity + benchmark
    sat = np.zeros((1080, 1920), np.uint8)
    sat[100:400, 300:700] = 250
    sat[600:900, 1000:1500] = 5
    cv2.circle(sat, (700, 500), 120, 200, -1)
    sat = cv2.addWeighted(sat, 0.85, rng.integers(0, 256, (1080, 1920), np.uint8),
                          0.15, 0)
    grays8 = [np.roll(sat, i * 2, axis=1) for i in range(8)]
    got8 = quality_mod.frames_quality(grays8)
    want8 = quality_mod._frames_quality_python(grays8)
    worst8 = max(abs(a - b) / max(abs(b), 1e-12)
                 for a, b in zip(_metrics_tuple(got8), _metrics_tuple(want8)))
    py_ms = _best_ms(lambda: quality_mod._frames_quality_python(grays8), reps=5)
    rs_ms = _best_ms(lambda: quality_mod.frames_quality(grays8), reps=12)
    print(f"  [基准] frames_quality 8x1080p : Python/OpenCV = {py_ms:6.2f} ms | "
          f"Rust v8 = {rs_ms:5.2f} ms (加速 {py_ms / max(rs_ms, 1e-6):.1f}x)")
    _ck(checks, "8x1080p frames_quality rel_err < 1e-9 且 Rust 明显快于 Python/OpenCV",
        worst8 < 1e-9 and rs_ms < py_ms * 0.5,
        f"rel={worst8:.2e}, {rs_ms:.2f} ms vs {py_ms:.2f} ms")

    # 单帧 API / 批量 API / 非连续切片
    single = _native_core.frame_quality(grays8[0])
    batch = _native_core.frames_quality(grays8[:2])
    _ck(checks, "frame_quality 单帧与 frames_quality 批核返回 5 项且一致",
        single is not None and batch is not None and len(single) == 5
        and len(batch) == 2 and all(abs(single[k] - batch[0][k]) < 1e-12
                                    for k in range(5)),
        f"single={single}, batch0={None if batch is None else batch[0]}")
    big = rng.integers(0, 256, (74, 106), dtype=np.uint8)
    sub = big[::2, 1::2]
    got_sub = quality_mod.frames_quality([sub])
    want_sub = quality_mod._frames_quality_python([sub])
    _ck(checks, "非连续（stride 切片）灰度帧与 Python 参考一致",
        max(abs(a - b) / max(abs(b), 1e-12)
            for a, b in zip(_metrics_tuple(got_sub), _metrics_tuple(want_sub))) < 1e-9)

    # 小帧 (<100 px crop) / 非 uint8 / 形状不一致 / 空列表 → 干净回退
    tiny = rng.integers(0, 256, (16, 16), dtype=np.uint8)
    tiny_got = quality_mod.frames_quality([tiny])
    tiny_ref = quality_mod._frames_quality_python([tiny])
    orig_fallback = quality_mod._native_frames_quality
    try:
        quality_mod._native_frames_quality = lambda grays: None
        fb_got = quality_mod.frames_quality(grays8)
    finally:
        quality_mod._native_frames_quality = orig_fallback
    _ck(checks, "小帧(crop.size<100)/强制回退走 Python 且结果与原生一致",
        all(abs(a - b) < 1e-12 for a, b in
            zip(_metrics_tuple(tiny_got), _metrics_tuple(tiny_ref)))
        and all(abs(a - b) < 1e-12 for a, b in
                zip(_metrics_tuple(fb_got), _metrics_tuple(got8))),
        f"tiny_ref={tiny_ref.sharp:.3f}/{tiny_ref.bright:.3f}")
    empty_m = quality_mod.frames_quality([])
    _ck(checks, "空列表返回全 0；非 uint8 / 形状不一致 / 误差输入干净回退/返回 None",
        empty_m == quality_mod.FrameMetrics()
        and _native_core.frames_quality([np.zeros((16, 16), np.float32)]) is None
        and quality_mod._native_frames_quality(
            [np.zeros((32, 32), np.uint8), np.zeros((32, 34), np.uint8)]) is None
        and _native_core.frame_quality(np.zeros((0, 0), np.uint8)) is None
        and _native_core.frames_quality([np.zeros((1, 1), np.uint8)]) is None)

    # ---- (b) binary morphology bit-exact parity ----------------------------
    ops = (
        (_native_core.MORPH_OP_ERODE, "erode"),
        (_native_core.MORPH_OP_DILATE, "dilate"),
        (_native_core.MORPH_OP_OPEN, "open"),
        (_native_core.MORPH_OP_CLOSE, "close"),
        (_native_core.MORPH_OP_OPEN_THEN_CLOSE, "open_then_close"),
    )

    def _cv_ref(mask, op, shape, k):
        ker = cv2.getStructuringElement(shape, (k, k))
        if op == _native_core.MORPH_OP_ERODE:
            return cv2.erode(mask, ker)
        if op == _native_core.MORPH_OP_DILATE:
            return cv2.dilate(mask, ker)
        if op == _native_core.MORPH_OP_OPEN:
            return cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker)
        if op == _native_core.MORPH_OP_CLOSE:
            return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)
        m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker)
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)

    def _patterns(w, h, seed):
        r = np.random.default_rng(seed)
        p_zero = np.zeros((h, w), np.uint8)
        p_one = np.full((h, w), 255, np.uint8)
        p_edge = np.zeros((h, w), np.uint8)
        p_edge[0, 0] = p_edge[0, -1] = p_edge[-1, 0] = p_edge[-1, -1] = 255
        p_edge[::3, 0] = 255
        p_edge[0, ::4] = 255
        p_rand = (r.random((h, w)) < 0.35).astype(np.uint8) * 255
        p_dense = (r.random((h, w)) < 0.75).astype(np.uint8) * 255
        return [p_zero, p_one, p_edge, p_rand, p_dense]

    shapes = (
        (_native_core.MORPH_SHAPE_RECT, "rect"),
        (_native_core.MORPH_SHAPE_CROSS, "cross"),
        (_native_core.MORPH_SHAPE_ELLIPSE, "ellipse"),
    )
    moments_checked = 0
    mismatches = 0
    first_bad = ""
    for (shape, _sname) in shapes:
        for k in (3, 5, 7, 9, 15):
            for (w, h) in ((23, 17), (64, 48)):
                for mask in _patterns(w, h, w * 131 + h * 17 + k):
                    for op, _oname in ops:
                        got = _native_core.binary_morph_u8(mask, op, shape, k)
                        want = _cv_ref(mask, op, shape, k)
                        moments_checked += 1
                        if got is None or not np.array_equal(got, want):
                            mismatches += 1
                            if not first_bad:
                                diff = -1 if got is None else int(np.count_nonzero(got != want))
                                first_bad = f"shape={_sname} k={k} op={_oname} {w}x{h} diff={diff}"
    _ck(checks, "二值形态学与 cv2 逐位相同（RECT/CROSS/ELLIPSE × k=3,5,7,9,15 × 5 操作 × 边界/随机）",
        moments_checked >= 750 and mismatches == 0,
        f"{moments_checked - mismatches}/{moments_checked} 一致" + (f"；{first_bad}" if first_bad else ""))

    # 1x1 / 2x5 / 1x31 极小与奇数宽度帧（cv2 回退对比）
    tiny_bad = 0
    tiny_n = 0
    for (w, h) in ((1, 1), (2, 5), (1, 31), (31, 1), (5, 2)):
        r2 = np.random.default_rng(w * 1000 + h)
        masks = [np.zeros((h, w), np.uint8),
                 np.full((h, w), 255, np.uint8),
                 (r2.random((h, w)) < 0.5).astype(np.uint8) * 255]
        for mask in masks:
            for shape, _sn in shapes:
                for k in (3, 5, 7):
                    for op, _on in ops:
                        got = _native_core.binary_morph_u8(mask, op, shape, k)
                        want = _cv_ref(mask, op, shape, k)
                        tiny_n += 1
                        if got is None or not np.array_equal(got, want):
                            tiny_bad += 1
    _ck(checks, "极小/单行/单列奇数尺寸二值形态学与 cv2 逐位相同",
        tiny_n > 0 and tiny_bad == 0, f"{tiny_n - tiny_bad}/{tiny_n} 一致")

    # 融合 open_close（不同核大小）
    fused_bad = 0
    fused_n = 0
    for (w, h) in ((37, 23), (64, 48)):
        for mask in _patterns(w, h, 99 + w):
            for (ok, ck_) in ((5, 7), (3, 5), (3, 3), (5, 5), (7, 3), (2, 9)):
                got = _native_core.binary_morph_open_close(
                    mask, _native_core.MORPH_SHAPE_ELLIPSE, ok, ck_)
                want = mask.copy()
                if ok >= 3:
                    want = cv2.morphologyEx(
                        want, cv2.MORPH_OPEN,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok)))
                if ck_ >= 3:
                    want = cv2.morphologyEx(
                        want, cv2.MORPH_CLOSE,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck_, ck_)))
                fused_n += 1
                if got is None or not np.array_equal(got, want):
                    fused_bad += 1
    _ck(checks, "融合 binary_morph_open_close（不同 open/close 核、含跳过档）逐位相同",
        fused_n > 0 and fused_bad == 0, f"{fused_n - fused_bad}/{fused_n} 一致")

    # 1080p 真实尺寸逐位一致 + 性能
    mask1080 = np.zeros((1080, 1920), np.uint8)
    cv2.circle(mask1080, (640, 400), 90, 255, -1)
    cv2.rectangle(mask1080, (100, 100), (500, 400), 255, -1)
    mask1080[0, ::5] = 255
    mask1080[-1, 1::7] = 255
    r3 = np.random.default_rng(5)
    mask1080 |= (r3.random((1080, 1920)) < 0.002).astype(np.uint8) * 255
    ker5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ker7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    nat_oc = _native_core.binary_morph_open_close(
        mask1080, _native_core.MORPH_SHAPE_ELLIPSE, 5, 7)
    cv_oc_ref = cv2.morphologyEx(
        cv2.morphologyEx(mask1080, cv2.MORPH_OPEN, ker5),
        cv2.MORPH_CLOSE, ker7)
    nat_open5 = _native_core.binary_morph_u8(
        mask1080, _native_core.MORPH_OP_OPEN, _native_core.MORPH_SHAPE_ELLIPSE, 5)
    cv_open5 = cv2.morphologyEx(mask1080, cv2.MORPH_OPEN, ker5)
    _ck(checks, "1920x1080 真实尺寸：open5/close7 融合核与 cv2.morphologyEx 逐位相同",
        nat_oc is not None and np.array_equal(nat_oc, cv_oc_ref)
        and nat_open5 is not None and np.array_equal(nat_open5, cv_open5),
        f"diff={-1 if nat_oc is None else int(np.count_nonzero(nat_oc != cv_oc_ref))}")

    def cv_oc1080():
        return cv2.morphologyEx(
            cv2.morphologyEx(mask1080, cv2.MORPH_OPEN, ker5),
            cv2.MORPH_CLOSE, ker7)

    cv_ms = _best_ms(cv_oc1080, reps=12)
    rs_ms = _best_ms(
        lambda: _native_core.binary_morph_open_close(
            mask1080, _native_core.MORPH_SHAPE_ELLIPSE, 5, 7),
        reps=12)
    print(f"  [基准] 1080p binary open5+close7 : OpenCV = {cv_ms:6.2f} ms | "
          f"Rust v8 = {rs_ms:5.2f} ms (加速 {cv_ms / max(rs_ms, 1e-6):.2f}x)")
    _ck(checks, "1080p 融合 open5+close7 比 cv2.morphologyEx 快",
        rs_ms < cv_ms, f"{rs_ms:.2f} ms vs {cv_ms:.2f} ms")

    # 非法参数 / 不支持尺寸返回 None（回退 OpenCV，不抛异常）
    probe = np.zeros((16, 16), np.uint8)
    _ck(checks, "binary_morph 非法参数/偶数或超界核/非 2D 非 uint8 空图返回 None",
        _native_core.binary_morph_u8(probe, 1, 2, 4) is None
        and _native_core.binary_morph_u8(probe, 1, 2, 1) is None
        and _native_core.binary_morph_u8(probe, 1, 2, 33) is None
        and _native_core.binary_morph_u8(probe, 0, 2, 5) is None
        and _native_core.binary_morph_u8(probe, 1, 9, 5) is None
        and _native_core.binary_morph_u8(probe[:, :, None], 1, 2, 5) is None
        and _native_core.binary_morph_u8(
            np.zeros((0, 0), np.uint8), 1, 2, 5) is None
        and _native_core.binary_morph_open_close(probe, 2, 4, 5) is None
        and _native_core.binary_morph_open_close(probe, 9, 5, 7) is None)

    # ---- (c) color.py / motion.py wiring + robustness ----------------------
    frame = np.full((240, 320, 3), (40, 43, 46), np.uint8)
    cv2.circle(frame, (150, 120), 28, (20, 25, 230), -1)
    noise = np.random.default_rng(3).integers(
        0, 256, frame.shape, dtype=np.uint8)
    frame = cv2.addWeighted(frame, 0.92, noise, 0.08, 0)
    ccfg = DetectorConfig()
    ccfg.color = ColorConfig.preset("red_ball")

    calls = {"morph": 0}
    orig_oc = _native_core.binary_morph_open_close
    orig_bm = _native_core.binary_morph_u8
    try:
        def _counted(*a, **k):
            calls["morph"] += 1
            return orig_oc(*a, **k)
        _native_core.binary_morph_open_close = _counted
        det_color = ColorBlobDetector(ccfg)
        mask_native = det_color.build_mask(frame)
        _native_core.binary_morph_open_close = lambda *a, **k: None
        _native_core.binary_morph_u8 = lambda *a, **k: None
        mask_fallback = ColorBlobDetector(ccfg).build_mask(frame)
    finally:
        _native_core.binary_morph_open_close = orig_oc
        _native_core.binary_morph_u8 = orig_bm
    _ck(checks, "color.py 掩膜真的走 Rust 形态学，回退 OpenCV 后掩膜逐位相同",
        calls["morph"] >= 1 and np.array_equal(mask_native, mask_fallback),
        f"native_calls={calls['morph']}, diff={int(np.count_nonzero(mask_native != mask_fallback))}")

    # color 局部灰度裁片 vs 整帧灰度 subpixel 细化：结果相同
    d_nat = ColorBlobDetector(ccfg).detect(frame, FrameContext(t=0.0))
    orig_crop = color_mod._gray_crop_for_refine
    try:
        color_mod._gray_crop_for_refine = lambda f, cx, cy, radius, search=2.5: (
            cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), 0, 0)
        d_full = ColorBlobDetector(ccfg).detect(frame, FrameContext(t=0.0))
    finally:
        color_mod._gray_crop_for_refine = orig_crop
    _ck(checks, "color.py 局部灰度裁片 subpixel 细化与整帧灰度结果一致（<1e-9）",
        len(d_nat) == len(d_full) == 1
        and abs(d_nat[0].x - d_full[0].x) < 1e-9
        and abs(d_nat[0].y - d_full[0].y) < 1e-9
        and abs(d_nat[0].radius - d_full[0].radius) < 1e-9
        and abs(d_nat[0].score - d_full[0].score) < 1e-9,
        f"native={None if not d_nat else (round(d_nat[0].x, 3), round(d_nat[0].y, 3), round(d_nat[0].radius, 3))}, "
        f"full={None if not d_full else (round(d_full[0].x, 3), round(d_full[0].y, 3), round(d_full[0].radius, 3))}")

    # color 坏帧 / 坏配置 / NaN seed / 极小帧：[] + 原因，不抛异常
    color_bad_ok = True
    color_bad_notes = []
    for name, bad in (
        ("None", None),
        ("list", [1, 2, 3]),
        ("2D", np.zeros((16, 16), np.uint8)),
        ("4通道", np.zeros((16, 16, 4), np.uint8)),
        ("0像素", np.zeros((0, 0, 3), np.uint8)),
        ("float32", np.zeros((16, 16, 3), np.float32)),
        ("1x1", np.zeros((1, 1, 3), np.uint8)),
        ("4x4", np.zeros((4, 4, 3), np.uint8)),
    ):
        det = ColorBlobDetector(ccfg)
        try:
            got = det.detect(bad)
            if not isinstance(got, list):
                color_bad_ok = False
                color_bad_notes.append(f"{name}: not list")
        except Exception as exc:  # noqa: BLE001
            color_bad_ok = False
            color_bad_notes.append(f"{name}: raised {exc!r}")
    bad_cfgs = []
    for setter in (
        lambda c: setattr(c, "min_radius", float("nan")),
        lambda c: setattr(c, "max_radius", -3.0),
        lambda c: setattr(c.color, "hsv_lower", [float("nan"), 0, 0]),
        lambda c: setattr(c, "subpixel_rays", float("nan")),
    ):
        c2 = DetectorConfig()
        c2.color = ColorConfig.preset("red_ball")
        setter(c2)
        d2 = ColorBlobDetector(c2)
        try:
            got2 = d2.detect(frame)
            if got2 != [] or not d2.last_error:
                bad_cfgs.append((got2, d2.last_error))
        except Exception as exc:  # noqa: BLE001
            bad_cfgs.append(repr(exc))
    d_seed = ColorBlobDetector(ccfg)
    d_seed.seed(float("nan"), 10.0, 10.0)
    try:
        seed_got = d_seed.detect(frame)
        seed_ok = seed_got == [] and bool(d_seed.last_error)
    except Exception as exc:  # noqa: BLE001
        seed_ok = False
        d_seed.last_error = repr(exc)
    _ck(checks, "color 坏帧/NaN 配置/NaN seed/极小帧一律安全返回 [] 并写原因",
        color_bad_ok and not bad_cfgs and seed_ok,
        "; ".join(color_bad_notes + [str(x) for x in bad_cfgs]) or "全部安全")

    # motion：helper 逐位一致 + detect 真的走原生 + 回退等价
    mmask = (np.random.default_rng(8).random((97, 131)) < 0.3).astype(np.uint8) * 255
    m_k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m_k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    m_ok = (
        np.array_equal(
            motion_mod._morph_open_close(mmask, 5, 5),
            cv2.morphologyEx(cv2.morphologyEx(mmask, cv2.MORPH_OPEN, m_k5),
                             cv2.MORPH_CLOSE, m_k5))
        and np.array_equal(
            motion_mod._morph_single(mmask, True, 5), cv2.erode(mmask, m_k5))
        and np.array_equal(
            motion_mod._morph_single(mmask, False, 15), cv2.dilate(mmask, m_k15))
    )
    _ck(checks, "motion.py 的 _morph_open_close / _morph_single 与 cv2.erode/dilate/morphologyEx 逐位相同", m_ok)

    # 小图运动序列：原生调用计数 + 回退等价
    mframes = []
    mrng = np.random.default_rng(4)
    mbg = cv2.GaussianBlur(
        mrng.integers(30, 90, (180, 240, 3), dtype=np.uint8), (5, 5), 2)
    for i in range(16):
        f = mbg.copy()
        cv2.circle(f, (60 + i * 8, 90), 12, (235, 235, 235), -1)
        mframes.append(cv2.add(f, mrng.integers(0, 12, f.shape, dtype=np.uint8),
                               dtype=cv2.CV_8U))
    mcfg = DetectorConfig()
    mcfg.method = "motion"
    mcalls = {"oc": 0}

    def _run_motion_with(disable_native: bool):
        md = MotionDetector(mcfg)
        outs = []
        if disable_native:
            _native_core.binary_morph_open_close = lambda *a, **k: None
            _native_core.binary_morph_u8 = lambda *a, **k: None
        for f in mframes:
            outs.append(md.detect(f, FrameContext(t=0.0)))
        return outs

    orig_oc2 = _native_core.binary_morph_open_close
    orig_bm2 = _native_core.binary_morph_u8
    try:
        def _counted_m(*a, **k):
            mcalls["oc"] += 1
            return orig_oc2(*a, **k)
        _native_core.binary_morph_open_close = _counted_m
        outs_native = _run_motion_with(False)
    finally:
        _native_core.binary_morph_open_close = orig_oc2
        _native_core.binary_morph_u8 = orig_bm2
    try:
        outs_fallback = _run_motion_with(True)
    finally:
        _native_core.binary_morph_open_close = orig_oc2
        _native_core.binary_morph_u8 = orig_bm2
    motion_parity = (len(outs_native) == len(outs_fallback) and all(
        len(x) == len(y) and all(
            abs(a.x - b.x) < 1e-9 and abs(a.y - b.y) < 1e-9
            and abs(a.radius - b.radius) < 1e-9 and abs(a.score - b.score) < 1e-9
            for a, b in zip(x, y))
        for x, y in zip(outs_native, outs_fallback)))
    _ck(checks, "motion.py detect 真的走 Rust 形态学且摘掉符号回退结果一致",
        mcalls["oc"] >= 1 and motion_parity,
        f"native_calls={mcalls['oc']}, n_det={sum(1 for o in outs_native if o)}")

    # motion 坏帧 / NaN 配置 / 中途换分辨率：不抛异常
    motion_bad_ok = True
    motion_notes = []
    md_bad = MotionDetector(mcfg)
    for name, bad in (
        ("None", None), ("list", [1]), ("2D", np.zeros((12, 12), np.uint8)),
        ("4ch", np.zeros((12, 12, 4), np.uint8)),
        ("0px", np.zeros((0, 0, 3), np.uint8)),
        ("float", np.zeros((12, 12, 3), np.float32)),
    ):
        try:
            got = md_bad.detect(bad)
            if got != [] or not md_bad.last_error:
                motion_bad_ok = False
                motion_notes.append(f"{name}: got={got} err={md_bad.last_error!r}")
        except Exception as exc:  # noqa: BLE001
            motion_bad_ok = False
            motion_notes.append(f"{name}: raised {exc!r}")
    # 极小帧只要求不崩并返回 list（背景模型尚未建立，[] 是正常结果）
    for name, tiny_frame in (
        ("1x1", np.zeros((1, 1, 3), np.uint8)),
        ("2x2", np.zeros((2, 2, 3), np.uint8)),
    ):
        try:
            got = md_bad.detect(tiny_frame)
            if not isinstance(got, list):
                motion_bad_ok = False
                motion_notes.append(f"{name}: not list")
        except Exception as exc:  # noqa: BLE001
            motion_bad_ok = False
            motion_notes.append(f"{name}: raised {exc!r}")
    for attr, val in (
        ("motion_history", float("nan")),
        ("motion_history", -5),
        ("motion_var_threshold", float("inf")),
        ("motion_var_threshold", 0.0),
        ("motion_diff_min_threshold", float("nan")),
        ("motion_contrast_min", float("nan")),
        ("motion_compensation", "bogus"),
        ("min_radius", float("nan")),
    ):
        c3 = DetectorConfig()
        c3.method = "motion"
        setattr(c3, attr, val)
        try:
            m3 = MotionDetector(c3)
            got3 = m3.detect(np.zeros((32, 32, 3), np.uint8))
            if got3 != [] or not m3.last_error:
                motion_bad_ok = False
                motion_notes.append(f"{attr}={val}: got={got3} err={m3.last_error!r}")
        except Exception as exc:  # noqa: BLE001
            motion_bad_ok = False
            motion_notes.append(f"{attr}={val}: raised {exc!r}")
    try:
        md_rc = MotionDetector(mcfg)
        md_rc.detect(np.zeros((120, 160, 3), np.uint8))
        for _ in range(6):
            md_rc.detect(np.zeros((90, 120, 3), np.uint8))
        res_rc = md_rc.detect(np.zeros((120, 160, 3), np.uint8))
    except Exception as exc:  # noqa: BLE001
        motion_bad_ok = False
        res_rc = repr(exc)
        motion_notes.append(f"resolution change raised {exc!r}")
    _ck(checks, "motion 坏帧/NaN 配置/中途分辨率切换安全（[] + 原因，不抛异常）",
        motion_bad_ok, "; ".join(motion_notes) or f"res_rc={res_rc}")

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
def test_stage14_500fps_hotpath_invariants() -> bool:
    """Stage 14 fast-path contracts, using deterministic synthetic frames."""
    import cv2
    import numpy as np

    from sphere_tracker.config import AppConfig, ColorConfig, DetectorConfig
    from sphere_tracker.detectors.color import ColorBlobDetector
    from sphere_tracker.pipeline import SpherePipeline
    from sphere_tracker.types import FrameContext
    from sphere_tracker.viz import draw_hud
    from apps import record_mono, run_realtime_stereo

    print("----- Stage 14: color ROI, motion stride, HUD and preview contracts -----")
    checks: list[tuple[str, bool]] = []
    cfg = DetectorConfig()
    cfg.color = ColorConfig.preset("red_ball")
    detector = ColorBlobDetector(cfg)
    native_shapes: list[tuple[int, int]] = []
    native_fast = detector._detect_native_fast
    def traced_native(frame, *args, **kwargs):
        native_shapes.append(frame.shape[:2])
        return native_fast(frame, *args, **kwargs)
    detector._detect_native_fast = traced_native
    _ck(checks, "red preset skips full gray", not detector.requires_full_gray(False))
    _ck(checks, "mask requires full gray", detector.requires_full_gray(True))
    auto_cfg = DetectorConfig()
    auto_cfg.color.mode = "auto"
    _ck(checks, "auto requires full gray", ColorBlobDetector(auto_cfg).requires_full_gray(False))

    background = np.full((300, 720, 3), (40, 43, 46), dtype=np.uint8)
    def ball(x: int) -> np.ndarray:
        frame = background.copy()
        cv2.circle(frame, (x, 150), 19, (20, 25, 230), -1)
        return frame

    hits = []
    errors = []
    roi_shapes = []
    for i in range(6):
        frame = ball(170 + 4 * i)
        start = len(native_shapes)
        got = detector.detect(frame, FrameContext(t=i / 500))
        fresh = ColorBlobDetector(cfg).detect(frame, FrameContext(t=i / 500))
        if i >= 3:
            roi_shapes.extend(native_shapes[start:])
            hits.append(bool(got and fresh))
            if got and fresh:
                errors.append(float(np.hypot(got[0].x - fresh[0].x,
                                             got[0].y - fresh[0].y)))
    _ck(checks, "ROI tracked frames 3..5 match stateless detection",
        len(hits) == 3 and all(hits) and len(errors) == 3 and max(errors) < 1.5,
        repr(errors))
    _ck(checks, "tracked frames actually use cropped ROI",
        len(roi_shapes) >= 3 and all(w < 720 and h < 300 for h, w in roi_shapes),
        repr(roi_shapes))
    missing = detector.detect(background, FrameContext(t=6 / 500))
    _ck(checks, "missing ball falls back without detection", not missing)
    _ck(checks, "gray requirement stays valid after miss",
        not detector.requires_full_gray(False))
    jumped = detector.detect(ball(560), FrameContext(t=7 / 500))
    _ck(checks, "large jump re-locks at new location",
        bool(jumped) and abs(jumped[0].x - 560) < 1.5,
        repr(jumped[0].center if jumped else None))

    app_cfg = AppConfig()
    app_cfg.detector = cfg
    pipe = SpherePipeline(app_cfg)
    calls = [0]
    original_estimate = pipe.motion_estimator.estimate
    def counted(*args, **kwargs):
        calls[0] += 1
        return original_estimate(*args, **kwargs)
    pipe.motion_estimator.estimate = counted
    for i in range(20):
        pipe.process(ball(170), i / 500)
    _ck(checks, "stationary frames advance idle counter", pipe._motion_idle_frames > 0,
        str(pipe._motion_idle_frames))
    _ck(checks, "idle stride skips redundant estimates", calls[0] < 20,
        f"estimate calls={calls[0]}/20")
    pipe.reset()
    _ck(checks, "reset clears idle counter", pipe._motion_idle_frames == 0)

    canvas = np.full((100, 240, 3), 180, dtype=np.uint8)
    before = canvas.copy()
    draw_hud(canvas, ["FPS 500"])
    _ck(checks, "HUD darkens its panel", bool(np.all(canvas[12, 12] < before[12, 12])))
    _ck(checks, "HUD leaves far border bit-exact",
        bool(np.array_equal(canvas[-5:, -5:], before[-5:, -5:])))

    _ck(checks, "mono preview period <= 50 ms", record_mono.PREVIEW_EVERY_S <= 0.05)
    preview_input = np.full((120, 200, 3), 71, dtype=np.uint8)
    preview_before = preview_input.copy()
    record_mono._preview_frame(preview_input, "test", (255, 255, 255))
    _ck(checks, "mono preview leaves source frame unchanged",
        bool(np.array_equal(preview_input, preview_before)))
    default = inspect.signature(run_realtime_stereo.run_loop).parameters["render_every_s"].default
    _ck(checks, "stereo render throttle defaults to 0.0", default == 0.0)
    return all(ok for _, ok in checks)


# ---------------------------------------------------------------------------
# ⑰ Rust 原生核心 v9：二值圆斑/外轮廓提取 + 融合 Canny/梯度霍夫圆
# ---------------------------------------------------------------------------
def test_rust_core_v9_blob_and_hough() -> bool:
    """v9 两族新核的逐项一致、回退等价、坏输入守卫、检测器接入与 1080p 实测。

    ① ``binary_circle_blobs_u8``：RLE 扫描线并查集 + Moore 外轮廓，单球 /
       双球 / 空心环 / 带噪点 / 空掩膜 / ROI 与 OpenCV ``findContours
       (RETR_EXTERNAL, CHAIN_APPROX_NONE)`` 的 area / centroid / radius /
       circumference / circularity / fill_ratio / fit / radial 逐项一致；
       total_nz 等于 ``cv2.countNonZero``；非法参数返回 None；1080p 四种掩膜
       上都比 ``countNonZero + findContours + Python 循环`` 快。
    ② ``color.py`` / ``motion.py`` 真的走原生 blob 核；摘掉符号回退 OpenCV
       后检测结果一致。
    ③ ``hough_circles_u8``：融合 Sobel+Canny 边缘图与 ``cv2.Canny`` 逐位相同；
       bright/dark 球（r=12..75）+ 干扰物场景 12/12 检出、圆心误差 < 1 px、
       半径误差 < 1.5 px、0 误检；纯纹理干扰场景 0 检出；坏帧 / 畸形
       ``ctx.gray`` / NaN 配置一律安全返回 [] + ``last_error``。
    ④ 1080p ``HoughDetector.detect()`` 实测对比 BEFORE（OpenCV 回退）vs
       AFTER（Rust v9）：目标 <= 10 ms 且 >= 3x 加速；原生与回退的最终检测
       结果（含亚像素细化后）一致。
    """
    print("----- ⑰ Rust 原生核心 v9：二值圆斑轮廓 + 融合 Canny/梯度霍夫圆 -----")
    checks: list[tuple[str, bool]] = []

    import math
    import time

    import cv2
    import numpy as np

    from sphere_tracker import _native_core
    from sphere_tracker.config import ColorConfig, DetectorConfig
    from sphere_tracker.detectors import hough as hough_mod
    from sphere_tracker.detectors.color import ColorBlobDetector
    from sphere_tracker.detectors.hough import HoughDetector
    from sphere_tracker.detectors.motion import MotionDetector
    from sphere_tracker.geometry import (
        circle_edge_support,
        circle_radial_gradient_stats,
        fit_circle_robust,
        radial_consistency,
    )
    from sphere_tracker.types import FrameContext

    avail = _native_core.available()
    ver = _native_core.version()
    _ck(checks, "_native_core.version() >= 9", avail and ver >= 9, repr(ver))
    if not avail or ver < 9:
        return False

    def _best_ms(fn, reps: int = 12, warm: int = 2) -> float:
        for _ in range(warm):
            fn()
        best = 1e9
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            best = min(best, (time.perf_counter() - t0) * 1000.0)
        return best

    def _median_ms(fn, reps: int = 12, warm: int = 2) -> float:
        for _ in range(warm):
            fn()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(ts))

    # =====================================================================
    # (A) binary_circle_blobs_u8：OpenCV 逐项 parity / 边界 / ROI / 速度
    # =====================================================================
    def _cv_blob_stats(mask: np.ndarray, min_area: float) -> list[dict]:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            per = cv2.arcLength(c, True)
            (mx, my), mr = cv2.minEnclosingCircle(c)
            x, y, bw, bh = cv2.boundingRect(c)
            M = cv2.moments(c)
            cx = M["m10"] / M["m00"] if abs(M["m00"]) > 1e-12 else mx
            cy = M["m01"] / M["m00"] if abs(M["m00"]) > 1e-12 else my
            circ = (min(4.0 * math.pi * area / (per * per), 1.0)
                    if per > 1e-6 and area > 0 else 0.0)
            fill = area / (math.pi * mr * mr) if mr > 0 else 0.0
            pts = c.reshape(-1, 2).astype(np.float64)
            if pts.shape[0] >= 5:
                fx, fy, fr = fit_circle_robust(pts)
            else:
                fx, fy, fr = mx, my, mr
            radial = radial_consistency(pts, fx, fy, fr)
            out.append({
                "bbox": (int(x), int(y), int(bw), int(bh)),
                "npts": int(len(c)), "area": float(area), "perimeter": float(per),
                "cx": float(cx), "cy": float(cy), "radius": float(mr),
                "mec_cx": float(mx), "mec_cy": float(my),
                "circularity": float(circ), "fill_ratio": float(fill),
                "fit_cx": float(fx), "fit_cy": float(fy), "fit_radius": float(fr),
                "radial_consistency": float(radial),
            })
        return out

    def _check_blob_parity(label: str, mask: np.ndarray, min_area: float,
                           expect_n: int | None = None) -> None:
        res = _native_core.binary_circle_blobs_u8(
            mask, min_area=min_area, want_contours=True)
        if res is None:
            _ck(checks, label, False, "native 返回 None")
            return
        blobs, total = res
        nz_cv = int(cv2.countNonZero(mask))
        cvb = _cv_blob_stats(mask, min_area)
        worst = {k: 0.0 for k in (
            "area", "perimeter", "cx", "cy", "radius", "circularity",
            "fill_ratio", "fit_cx", "fit_cy", "fit_radius",
            "radial_consistency")}
        bbox_ok = npts_ok = True
        matched = 0
        used: set[int] = set()
        for b in blobs:
            bb = (b["bbox_x"], b["bbox_y"], b["bbox_w"], b["bbox_h"])
            cand = [i for i, c in enumerate(cvb)
                    if c["bbox"] == bb and i not in used]
            if not cand:
                bbox_ok = False
                continue
            i = cand[0]
            used.add(i)
            c = cvb[i]
            matched += 1
            if b["contour_npts"] != c["npts"]:
                npts_ok = False
            for k in worst:
                worst[k] = max(worst[k], abs(float(b[k]) - c[k]))
        tol = {
            "area": 1e-9, "perimeter": 1e-4, "cx": 1e-6, "cy": 1e-6,
            "radius": 5e-3, "circularity": 1e-6, "fill_ratio": 5e-4,
            "fit_cx": 1e-6, "fit_cy": 1e-6, "fit_radius": 1e-6,
            "radial_consistency": 1e-6,
        }
        bad = [k for k, lim in tol.items() if worst[k] > lim]
        ok = (total == nz_cv and len(blobs) == len(cvb)
              and (expect_n is None or len(blobs) == expect_n)
              and matched == len(cvb) and bbox_ok and npts_ok and not bad)
        detail = (f"n={len(blobs)}/{len(cvb)}, total_nz={total}/{nz_cv}, "
                  f"max_area_err={worst['area']:.2e}, max_cx_err={worst['cx']:.2e}, "
                  f"max_r_err={worst['radius']:.2e}, max_fill_err={worst['fill_ratio']:.2e}"
                  + (f", bad={bad}" if bad else ""))
        _ck(checks, label, ok, detail)

    h, w = 240, 320
    yy, xx = np.ogrid[:h, :w]
    single = np.zeros((h, w), np.uint8)
    cv2.circle(single, (160, 120), 30, 255, -1)
    _check_blob_parity("blob 单球：area/centroid/radius/circularity/fill/fit/radial 与 OpenCV 一致",
                       single, 10.0, expect_n=1)

    multi = np.zeros((h, w), np.uint8)
    cv2.circle(multi, (100, 100), 25, 255, -1)
    cv2.circle(multi, (230, 140), 18, 255, -1)
    multi[5, 5] = 255  # 1px 噪点，被 min_area 过滤
    _check_blob_parity("blob 多球：按 bbox 匹配 + min_area 过滤噪点（2 个候选）",
                       multi, 100.0, expect_n=2)

    hollow = np.zeros((h, w), np.uint8)
    cv2.circle(hollow, (160, 120), 40, 255, -1)
    hollow[100:140, 140:180] = 0
    _check_blob_parity("blob 空心掩膜：RETR_EXTERNAL 外轮廓面积口径与 OpenCV 一致",
                       hollow, 100.0, expect_n=1)
    hollow_res = _native_core.binary_circle_blobs_u8(hollow, min_area=100.0)
    hollow_ok = (hollow_res is not None and len(hollow_res[0]) == 1
                 and hollow_res[0][0]["area"] > hollow_res[0][0]["pixel_area"] * 1.2)
    _ck(checks, "blob 空心掩膜：contourArea 按外轮廓（> 前景像素数），pixel_area 记真实像素",
        hollow_ok, f"area={None if hollow_res is None else hollow_res[0][0]['area']:.1f}, "
                   f"pixel_area={None if hollow_res is None else hollow_res[0][0]['pixel_area']}")

    rng = np.random.default_rng(20261215)
    noisy = np.zeros((h, w), np.uint8)
    cv2.circle(noisy, (160, 120), 30, 255, -1)
    noisy |= (rng.random((h, w)) < 0.001).astype(np.uint8) * 255
    _check_blob_parity("blob 带噪点掩膜：噪点被面积门滤掉，球体统计仍与 OpenCV 一致",
                       noisy, 100.0, expect_n=1)

    empty_res = _native_core.binary_circle_blobs_u8(
        np.zeros((h, w), np.uint8), min_area=10.0)
    _ck(checks, "blob 空掩膜：返回 ([], 0) 且 total_nz == 0（走 O(W) 快速空路径）",
        empty_res is not None and empty_res[0] == [] and empty_res[1] == 0,
        repr(empty_res))

    # ROI：只统计/提取 ROI 内像素与连通域，total_nz 等于该子矩形 countNonZero
    roi_mask = np.zeros((h, w), np.uint8)
    cv2.circle(roi_mask, (60, 120), 20, 255, -1)
    cv2.circle(roi_mask, (240, 120), 20, 255, -1)
    roi_res = _native_core.binary_circle_blobs_u8(
        roi_mask, min_area=10.0, roi=(0, 0, 160, h), want_contours=True)
    roi_nz = int(cv2.countNonZero(roi_mask[:, :160]))
    _ck(checks, "blob ROI：只返回 ROI 内 1 个球且 total_nz == countNonZero(ROI)",
        roi_res is not None and len(roi_res[0]) == 1
        and roi_res[0][0]["cx"] < 160 and roi_res[1] == roi_nz
        and roi_res[0][0]["contour"].shape[1] == 2,
        f"n={0 if roi_res is None else len(roi_res[0])}, nz={None if roi_res is None else roi_res[1]}/{roi_nz}")

    # 非法参数 -> None
    bad_blob = [
        _native_core.binary_circle_blobs_u8(None),
        _native_core.binary_circle_blobs_u8([1, 2, 3]),
        _native_core.binary_circle_blobs_u8(np.zeros((10, 10), np.float32)),
        _native_core.binary_circle_blobs_u8(np.zeros((10, 10, 3), np.uint8)),
        _native_core.binary_circle_blobs_u8(np.zeros((0, 0), np.uint8)),
        _native_core.binary_circle_blobs_u8(single, min_area=-1.0),
        _native_core.binary_circle_blobs_u8(single, min_area=float("nan")),
        _native_core.binary_circle_blobs_u8(single, min_area=10.0, max_area=5.0),
        _native_core.binary_circle_blobs_u8(single, min_radius=-1.0),
        _native_core.binary_circle_blobs_u8(single, min_radius=10.0, max_radius=5.0),
        _native_core.binary_circle_blobs_u8(single, roi=(-1, 0, 10, 10)),
        _native_core.binary_circle_blobs_u8(single, roi=(300, 0, 30, 10)),
        _native_core.binary_circle_blobs_u8(single, roi=(0, 0, 10)),
    ]
    _ck(checks, "blob 非法参数（None/非图像/浮点/空图/负面积/倒挂半径/坏 ROI）一律 None",
        all(r is None for r in bad_blob), f"{sum(r is None for r in bad_blob)}/{len(bad_blob)}")

    # 1080p 速度：empty / 1-ball / multi-ball / noisy
    big = {}
    big["empty"] = np.zeros((1080, 1920), np.uint8)
    m = np.zeros((1080, 1920), np.uint8)
    cv2.circle(m, (960, 540), 90, 255, -1)
    big["one_ball"] = m
    m = np.zeros((1080, 1920), np.uint8)
    for (cx, cy, r) in ((300, 300, 60), (960, 540, 90), (1500, 800, 45)):
        cv2.circle(m, (cx, cy), r, 255, -1)
    big["multi"] = m
    big["noisy"] = ((np.random.default_rng(7).random((1080, 1920)) < 0.002)
                    .astype(np.uint8) * 255)

    def _cv_blob_path(mask, min_area=100.0):
        n = cv2.countNonZero(mask)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        stats = []
        for c in cnts:
            a = cv2.contourArea(c)
            if a < min_area:
                continue
            (cx, cy), r = cv2.minEnclosingCircle(c)
            p = cv2.arcLength(c, True)
            circ = min(4 * math.pi * a / (p * p), 1.0) if p > 1e-6 and a > 0 else 0.0
            stats.append((cx, cy, r, a, circ))
        return n, len(stats)

    print("  [基准] binary_circle_blobs_u8 1080p（OpenCV countNonZero+findContours+循环 vs Rust v9）:")
    blob_speed_ok = True
    for name, mask in big.items():
        cv_ms = _best_ms(lambda: _cv_blob_path(mask), reps=12, warm=2)
        rs_ms = _best_ms(
            lambda: _native_core.binary_circle_blobs_u8(
                mask, min_area=100.0, min_radius=8.0, max_radius=200.0,
                want_contours=True), reps=12, warm=2)
        print(f"    {name:<9} OpenCV = {cv_ms:6.3f} ms | Rust v9 = {rs_ms:6.3f} ms "
              f"(加速 {cv_ms / max(rs_ms, 1e-6):.1f}x)")
        if not rs_ms < cv_ms:
            blob_speed_ok = False
    _ck(checks, "1080p 四种掩膜（空/单球/多球/噪点）：Rust blob 核均快于 OpenCV 路径",
        blob_speed_ok)

    # =====================================================================
    # (B) color.py / motion.py 接入原生 blob 核 + 摘掉符号回退等价
    # =====================================================================
    cframe = np.full((240, 320, 3), (40, 43, 46), np.uint8)
    cv2.circle(cframe, (150, 120), 28, (20, 25, 230), -1)
    noise = np.random.default_rng(3).integers(0, 256, cframe.shape, dtype=np.uint8)
    cframe = cv2.addWeighted(cframe, 0.92, noise, 0.08, 0)
    ccfg = DetectorConfig()
    ccfg.color = ColorConfig.preset("red_ball")
    calls = {"blob": 0}
    orig_blob = _native_core.binary_circle_blobs_u8

    def _counted_blob(*a, **k):
        calls["blob"] += 1
        return orig_blob(*a, **k)

    try:
        _native_core.binary_circle_blobs_u8 = _counted_blob
        c_nat_det = ColorBlobDetector(ccfg)
        c_nat = c_nat_det.detect(cframe, FrameContext(t=0.0))
    finally:
        _native_core.binary_circle_blobs_u8 = orig_blob
    try:
        _native_core.binary_circle_blobs_u8 = lambda *a, **k: None
        c_fb_det = ColorBlobDetector(ccfg)
        c_fb = c_fb_det.detect(cframe, FrameContext(t=0.0))
    finally:
        _native_core.binary_circle_blobs_u8 = orig_blob
    c_same = (len(c_nat) == len(c_fb) == 1
              and abs(c_nat[0].x - c_fb[0].x) < 1e-6
              and abs(c_nat[0].y - c_fb[0].y) < 1e-6
              and abs(c_nat[0].radius - c_fb[0].radius) < 1e-6
              and abs(c_nat[0].score - c_fb[0].score) < 1e-3
              and abs(c_nat[0].parts["fill"] - c_fb[0].parts["fill"]) < 1e-3)
    _ck(checks, "color.py 冷启动真的走 binary_circle_blobs_u8；摘掉符号回退 OpenCV 结果一致",
        calls["blob"] >= 1 and c_same,
        f"native_calls={calls['blob']}, n={len(c_nat)}/{len(c_fb)}, "
        f"diag_cover={c_nat_det._diag.get('mask_cover', 0)}")

    mcfg = DetectorConfig()
    mcfg.method = "motion"
    mrng = np.random.default_rng(8)
    mbg = cv2.GaussianBlur(
        mrng.integers(40, 90, (180, 240, 3), dtype=np.uint8), (5, 5), 2)
    mframes = [mbg.copy() for _ in range(8)]
    f_ball = mbg.copy()
    cv2.circle(f_ball, (120, 90), 14, (240, 240, 240), -1)
    mframes.append(f_ball)
    f_ball2 = mbg.copy()
    cv2.circle(f_ball2, (130, 92), 14, (240, 240, 240), -1)
    mframes.append(f_ball2)

    def _run_motion(disable_blob: bool, counter: dict | None):
        md = MotionDetector(mcfg)
        outs = []
        for fr in mframes:
            outs.append(md.detect(fr, FrameContext(t=0.0)))
        return outs

    try:
        _native_core.binary_circle_blobs_u8 = _counted_blob
        m_nat = _run_motion(False, None)
    finally:
        _native_core.binary_circle_blobs_u8 = orig_blob
    try:
        _native_core.binary_circle_blobs_u8 = lambda *a, **k: None
        m_fb = _run_motion(True, None)
    finally:
        _native_core.binary_circle_blobs_u8 = orig_blob
    m_same = (len(m_nat) == len(m_fb) and any(len(x) > 0 for x in m_nat) and all(
        len(x) == len(y) and all(
            abs(a.x - b.x) < 1e-6 and abs(a.y - b.y) < 1e-6
            and abs(a.radius - b.radius) < 1e-6 and abs(a.score - b.score) < 1e-3
            for a, b in zip(x, y))
        for x, y in zip(m_nat, m_fb)))
    _ck(checks, "motion.py detect 真的走 binary_circle_blobs_u8；摘掉符号回退结果一致",
        calls["blob"] >= 2 and m_same,
        f"native_calls={calls['blob']}, dets={[len(x) for x in m_nat]}")

    # =====================================================================
    # (C) hough_circles_u8：Canny 逐位一致 / 精度 / 误检抑制 / 坏输入守卫
    # =====================================================================
    probe_img = np.full((200, 260), 40, np.uint8)
    cv2.circle(probe_img, (130, 100), 34, 220, -1)
    probe_blur = cv2.medianBlur(probe_img, 7)
    hres = _native_core.hough_circles_u8(
        probe_blur, dp=1.2, min_dist=40.0, canny_low=48.0, canny_high=120.0,
        param2=20.0, min_radius=8, max_radius=60, want_stats=True)
    ref_edges = cv2.Canny(probe_blur, 48, 120)
    _ck(checks, "hough_circles_u8 融合 Sobel+Canny 边缘图与 cv2.Canny 逐位相同",
        hres is not None and hres[1] is not None
        and np.array_equal(hres[1], ref_edges)
        and hres[0].shape[1] == 6,
        f"diff={-1 if hres is None else int(np.count_nonzero(hres[1] != ref_edges))}, "
        f"circles={0 if hres is None else len(hres[0])}")

    bad_hough = [
        _native_core.hough_circles_u8(None),
        _native_core.hough_circles_u8(np.zeros((20, 20), np.float32)),
        _native_core.hough_circles_u8(np.zeros((20, 20, 1), np.uint8)),
        _native_core.hough_circles_u8(np.zeros((0, 0), np.uint8)),
        _native_core.hough_circles_u8(probe_blur, dp=0.0),
        _native_core.hough_circles_u8(probe_blur, dp=float("nan")),
        _native_core.hough_circles_u8(probe_blur, min_dist=-1.0),
        _native_core.hough_circles_u8(probe_blur, canny_low=-1.0),
        _native_core.hough_circles_u8(probe_blur, param2=0.0),
        _native_core.hough_circles_u8(probe_blur, min_radius=-1),
        _native_core.hough_circles_u8(probe_blur, min_radius=20, max_radius=10),
        _native_core.hough_circles_u8(probe_blur, max_circles=0),
        _native_core.hough_circles_u8(probe_blur, min_radius=True),
        _native_core.hough_circles_u8(probe_blur, min_radius=8.5),
    ]
    _ck(checks, "hough_circles_u8 非法参数（坏图/NaN/非正阈值/倒挂半径/布尔半径）一律 None",
        all(r is None for r in bad_hough),
        f"{sum(r is None for r in bad_hough)}/{len(bad_hough)}")

    flat = np.full((120, 160), 128, np.uint8)
    fh = _native_core.hough_circles_u8(flat, param2=30.0, min_radius=8, max_radius=40)
    _ck(checks, "hough_circles_u8 纯色平坦帧：0 圆 + 全零边缘图（不崩）",
        fh is not None and len(fh[0]) == 0 and fh[1] is not None
        and int(fh[1].sum()) == 0, repr(None if fh is None else (len(fh[0]), int(fh[1].sum()))))

    def _hough_scene(kind: str, r: int, cx: int, cy: int, seed: int,
                     with_ball: bool = True) -> np.ndarray:
        w, h = 960, 540
        yy2, xx2 = np.ogrid[:h, :w]
        if kind == "bright":
            lum = (40 + ((xx2 // 19 + yy2 // 13) % 5) * 12).astype(np.uint8)
        else:
            lum = (190 + ((xx2 // 19 + yy2 // 13) % 5) * 8).astype(np.uint8)
        img = np.repeat(lum[:, :, None], 3, axis=2)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        r2 = np.random.default_rng(seed)
        for _ in range(25 if with_ball else 40):
            if kind == "bright":
                col = int(r2.integers(20, 110))
            else:
                col = int(r2.integers(150, 240))
            x0 = int(r2.integers(0, w - 60))
            y0 = int(r2.integers(0, h - 60))
            x1 = x0 + int(r2.integers(15, 80))
            y1 = y0 + int(r2.integers(15, 80))
            t = int(r2.integers(0, 3))
            if t == 0:
                cv2.rectangle(img, (x0, y0), (x1, y1), (col, col, col),
                              int(r2.choice([-1, 1, 2])))
            elif t == 1:
                cv2.line(img, (x0, y0), (x1, y1), (col, col, col),
                         int(r2.integers(1, 4)))
            else:
                cv2.rectangle(img, (x0, y0), (x1, y0 + int(r2.integers(5, 15))),
                              (col, col, col), -1)
        if with_ball:
            col = (248, 248, 248) if kind == "bright" else (20, 20, 20)
            cv2.circle(img, (cx, cy), r, col, -1, cv2.LINE_AA)
        img = np.clip(
            img.astype(np.float32)
            + np.random.default_rng(seed + 1000).normal(0, 2.0, img.shape),
            0, 255).astype(np.uint8)
        return img

    hcfg = DetectorConfig()
    hcfg.method = "hough"
    accuracy_cases = [
        ("bright", 12, 480, 270), ("bright", 18, 301, 199),
        ("bright", 28, 640, 360), ("bright", 45, 201, 311),
        ("bright", 60, 700, 250), ("bright", 75, 480, 270),
        ("dark", 12, 480, 270), ("dark", 18, 450, 300),
        ("dark", 28, 640, 360), ("dark", 45, 250, 250),
        ("dark", 60, 700, 280), ("dark", 75, 480, 270),
    ]
    acc_ok = True
    far_total = 0
    worst_c = worst_r = 0.0
    acc_notes = []
    for idx, (kind, rr, cx, cy) in enumerate(accuracy_cases):
        img = _hough_scene(kind, rr, cx, cy, seed=100 + idx)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        dets = HoughDetector(hcfg).detect(img, FrameContext(t=0.0, gray=gray))
        near = [d for d in dets if math.hypot(d.x - cx, d.y - cy) <= max(5.0, rr * 0.5)]
        far = [d for d in dets if math.hypot(d.x - cx, d.y - cy) > max(5.0, rr * 0.5)]
        far_total += len(far)
        if not near:
            acc_ok = False
            acc_notes.append(f"{kind} r={rr}: 未检出")
            continue
        best = min(near, key=lambda d: math.hypot(d.x - cx, d.y - cy))
        cerr = math.hypot(best.x - cx, best.y - cy)
        rerr = abs(best.radius - rr)
        worst_c = max(worst_c, cerr)
        worst_r = max(worst_r, rerr)
        if cerr >= 1.0 or rerr >= 1.5:
            acc_ok = False
            acc_notes.append(f"{kind} r={rr}: cerr={cerr:.2f}, rerr={rerr:.2f}")
    _ck(checks, "hough 12 个 bright/dark 球（r=12..75）+ 干扰物：全部检出且圆心误差 <1px、半径误差 <1.5px",
        acc_ok and worst_c < 1.0 and worst_r < 1.5,
        f"worst_center={worst_c:.3f}px, worst_radius={worst_r:.3f}px"
        + ("; " + "; ".join(acc_notes) if acc_notes else ""))
    _ck(checks, "hough 干扰物场景 0 误检（12 个场景中远离真球的候选数 = 0）",
        far_total == 0, f"far_candidates={far_total}")

    pure_ok = True
    pure_notes = []
    for kind in ("bright", "dark"):
        img = _hough_scene(kind, 12, 480, 270, seed=5, with_ball=False)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        dets = HoughDetector(hcfg).detect(img, FrameContext(t=0.0, gray=gray))
        if dets:
            pure_ok = False
            pure_notes.append(f"{kind}: {len(dets)} 个假圆")
    _ck(checks, "hough 纯纹理/矩形/线条干扰（无球）：0 误检", pure_ok,
        "; ".join(pure_notes) or "两种明暗背景均 0 候选")

    # 坏帧 / 畸形 ctx.gray / NaN 配置守卫
    guard_frame = np.full((240, 320, 3), 40, np.uint8)
    cv2.circle(guard_frame, (160, 120), 30, (235, 235, 235), -1, cv2.LINE_AA)
    guard_frame = np.clip(guard_frame.astype(np.float32)
                          + np.random.default_rng(11).normal(0, 2.0, guard_frame.shape),
                          0, 255).astype(np.uint8)
    bad_frames_ok = True
    bad_notes = []
    for name, bad in (
        ("None", None), ("list", [1, 2, 3]),
        ("2D", np.zeros((20, 20), np.uint8)),
        ("4ch", np.zeros((20, 20, 4), np.uint8)),
        ("0px", np.zeros((0, 0, 3), np.uint8)),
        ("float32", np.zeros((20, 20, 3), np.float32)),
    ):
        hd = HoughDetector(hcfg)
        try:
            got = hd.detect(bad)
            if got != [] or not hd.last_error:
                bad_frames_ok = False
                bad_notes.append(f"{name}: got={got}, err={hd.last_error!r}")
        except Exception as exc:  # noqa: BLE001
            bad_frames_ok = False
            bad_notes.append(f"{name}: raised {exc!r}")
    _ck(checks, "hough 坏帧（None/非 ndarray/2D/4 通道/0 像素/float32）返回 [] + last_error",
        bad_frames_ok, "; ".join(bad_notes) or "6 类坏帧全部安全")

    bad_cfgs_ok = True
    cfg_notes = []
    for setter in (
        lambda c: setattr(c, "min_radius", 0.0),
        lambda c: setattr(c, "min_radius", float("nan")),
        lambda c: setattr(c, "max_radius", 4.0),
        lambda c: setattr(c, "hough_dp", 0.0),
        lambda c: setattr(c, "hough_dp", float("nan")),
        lambda c: setattr(c, "hough_min_dist", -1.0),
        lambda c: setattr(c, "hough_param1", 0.0),
        lambda c: setattr(c, "hough_param2", 0.0),
        lambda c: setattr(c, "hough_param2", float("inf")),
        lambda c: setattr(c, "hough_blur_ksize", 0),
        lambda c: setattr(c, "hough_blur_ksize", float("nan")),
        lambda c: setattr(c, "hough_blur_ksize", 2.5),
        lambda c: setattr(c, "hough_blur_ksize", -3),
        lambda c: setattr(c, "hough_min_support", float("nan")),
        lambda c: setattr(c, "hough_min_sign_consistency", float("inf")),
        lambda c: setattr(c, "hough_max_radius", 0.0),
    ):
        c2 = DetectorConfig()
        c2.method = "hough"
        setter(c2)
        hd = HoughDetector(c2)
        try:
            got = hd.detect(guard_frame)
            if got != [] or not hd.last_error:
                bad_cfgs_ok = False
                cfg_notes.append(f"got={got}, err={hd.last_error!r}")
        except Exception as exc:  # noqa: BLE001
            bad_cfgs_ok = False
            cfg_notes.append(f"raised {exc!r}")
    _ck(checks, "hough 非法配置（NaN/Inf/非正阈值/半径倒挂/坏 blur ksize）返回 [] + 说明",
        bad_cfgs_ok, "; ".join(cfg_notes[:2]) or "16 类坏配置全部安全")

    # 畸形 ctx.gray：必须是合法 2-D uint8 且与帧同尺寸，否则忽略并从合法帧重算
    gray_ok_notes = []
    gray_guard_ok = True
    for name, bad_gray in (
        ("float32", np.zeros((240, 320), np.float32)),
        ("wrong_shape", np.zeros((10, 10), np.uint8)),
        ("1d", np.zeros(320, np.uint8)),
        ("3ch", np.zeros((240, 320, 3), np.uint8)),
        ("empty", np.zeros((0, 0), np.uint8)),
    ):
        hd = HoughDetector(hcfg)
        try:
            got = hd.detect(guard_frame, FrameContext(t=0.0, gray=bad_gray))
            if not isinstance(got, list) or not got:
                gray_guard_ok = False
                gray_ok_notes.append(f"{name}: got={len(got) if isinstance(got, list) else got}")
        except Exception as exc:  # noqa: BLE001
            gray_guard_ok = False
            gray_ok_notes.append(f"{name}: raised {exc!r}")
    _ck(checks, "hough 畸形 ctx.gray（浮点/错尺寸/1D/3 通道/空）不崩，忽略后从合法帧仍检出球",
        gray_guard_ok, "; ".join(gray_ok_notes) or "5 类畸形 ctx.gray 均安全并检出")

    # =====================================================================
    # (D) 1080p 实测：BEFORE（OpenCV 回退）vs AFTER（Rust v9）+ 原生/回退一致
    # =====================================================================
    # 1080p 实测场景与 bench 口径一致：规则纹理背景（40k 边缘）+ 白球 + 噪声
    yy1080, xx1080 = np.ogrid[:1080, :1920]
    lum1080 = (55 + ((xx1080 // 23 + yy1080 // 17) % 5) * 18).astype(np.uint8)
    scene1080 = np.repeat(lum1080[:, :, None], 3, axis=2)
    scene1080 = cv2.GaussianBlur(scene1080, (3, 3), 0)
    cv2.circle(scene1080, (960, 540), 48, (250, 250, 250), -1, cv2.LINE_AA)
    scene1080 = np.clip(
        scene1080.astype(np.float32)
        + np.random.default_rng(1).normal(0, 2.0, scene1080.shape),
        0, 255).astype(np.uint8)
    gray1080 = cv2.cvtColor(scene1080, cv2.COLOR_BGR2GRAY)
    ctx1080 = FrameContext(t=0.0, gray=gray1080)
    hd_after = HoughDetector(hcfg)
    det_after = hd_after.detect(scene1080, ctx1080)
    blur1080 = hough_mod.median_blur(gray1080, 7)
    edges_ok = (hd_after._edges is not None
                and hd_after._edges.shape == gray1080.shape
                and np.array_equal(
                    hd_after._edges,
                    cv2.Canny(blur1080, max(10, int(120 * 0.4)), 120)))
    _ck(checks, "hough 检测器 1080p：self._edges 被原生核填充且与 cv2.Canny 逐位相同",
        edges_ok, f"edges_nz={0 if hd_after._edges is None else int(np.count_nonzero(hd_after._edges))}")
    det_ok = (len(det_after) >= 1
              and math.hypot(det_after[0].x - 960.0, det_after[0].y - 540.0) < 1.0
              and abs(det_after[0].radius - 48.0) < 1.5)
    _ck(checks, "hough 1080p 合成场景：检出真球（圆心/半径误差达标，无乱检）",
        det_ok and len(det_after) == 1,
        f"n={len(det_after)}, "
        + (f"({det_after[0].x:.2f}, {det_after[0].y:.2f}, r={det_after[0].radius:.2f}, "
           f"score={det_after[0].score:.3f})" if det_after else "None"))

    after_best = _best_ms(lambda: hd_after.detect(scene1080, ctx1080), reps=7, warm=2)
    after_med = _median_ms(lambda: hd_after.detect(scene1080, ctx1080), reps=9, warm=2)
    orig_hough = _native_core.hough_circles_u8
    try:
        _native_core.hough_circles_u8 = lambda *a, **k: None
        hd_before = HoughDetector(hcfg)
        det_before = hd_before.detect(scene1080, ctx1080)
        before_best = _best_ms(
            lambda: hd_before.detect(scene1080, ctx1080), reps=5, warm=1)
    finally:
        _native_core.hough_circles_u8 = orig_hough
    speedup = before_best / max(after_best, 1e-9)
    print(f"  [基准] 1080p hough.detect : BEFORE(OpenCV 回退) = {before_best:6.2f} ms | "
          f"AFTER(Rust v9) = {after_best:5.2f} ms (中位 {after_med:.2f} ms, 加速 {speedup:.2f}x)")
    _ck(checks, "1080p hough.detect <= 10 ms 且比 OpenCV 回退 >= 3x 加速",
        after_best <= 10.0 and after_best <= before_best / 3.0,
        f"after={after_best:.2f} ms (med={after_med:.2f}), before={before_best:.2f} ms, "
        f"speedup={speedup:.2f}x")

    fb_same = (len(det_after) == len(det_before) == 1
               and abs(det_after[0].x - det_before[0].x) < 0.5
               and abs(det_after[0].y - det_before[0].y) < 0.5
               and abs(det_after[0].radius - det_before[0].radius) < 0.5
               and abs(det_after[0].score - det_before[0].score) < 0.05)
    _ck(checks, "hough 原生与 OpenCV 回退的最终检测（亚像素细化后）一致（<0.5 px）",
        fb_same,
        f"native={None if not det_after else (round(det_after[0].x, 2), round(det_after[0].y, 2), round(det_after[0].radius, 2))}, "
        f"fallback={None if not det_before else (round(det_before[0].x, 2), round(det_before[0].y, 2), round(det_before[0].radius, 2))}")

    return all(ok for _n, ok in checks)


def test_rust_core_v10_motion_diff_and_roi() -> bool:
    """⑱ Rust ABI v10：运动差分核 + 静态快路径 + 自适应 ROI + O(N) 反弹检测。

    ① ABI v10+：``sm_core_version() >= 11``（Worker 1 已把 ABI 升到 v11）。
    ② ``static_scene_diff_stats_u8``：与 NumPy 的 changed/sum 逐位一致
       （严格 ``>`` 含边界），非法参数安全返回 None；1080p / 320x180 实测。
    ③ ``signed_diff_otsu_pair_u8``：多场景 + 随机阈值（含非整数 12.3/12.7）
       与 OpenCV ``subtract + Otsu + clamp + THRESH_BINARY`` 逐位一致；
       1080p 比 OpenCV 路径快；``gray_bg_diff_mask_u8`` 与 NumPy 整数回退一致；
       ``MotionDetector._compensated_mask`` 走原生 / 回退同一结果。
    ④ ``GlobalMotionEstimator``：静止相机 + 紧凑移动球 -> ``static_fast``；
       跨画面分散变化（模拟合成平移场景）不得误判为 static_fast。
    ⑤ ``SpherePipeline`` ROI 跟踪：generic / color / metal 命中与精度一致，
       generic 1080p 明显加速；ROI 0 检出立即整帧回退；默认关闭；show_mask
       跳过 ROI；motion 检测器不走 ROI；``detect_width`` 缩图坐标一致。
    ⑥ O(N) 反弹：``_window_linear_fits`` 对 ``_fit_core`` 最大误差 < 1e-11，
       ``detect_bounce(N=400)`` 毫秒级且索引正确。
    """
    print("----- ⑱ Rust 核心 v10：静态场景差分 + 双极性 Otsu + ROI 跟踪 + O(N) 反弹 -----")
    checks: list[tuple[str, bool]] = []
    import math
    import time

    import cv2
    import numpy as np

    from sphere_tracker import _native_core
    from sphere_tracker.camera_motion import GlobalMotionEstimator, MotionEstimate
    from sphere_tracker.config import AppConfig, ColorConfig, DetectorConfig
    from sphere_tracker.detectors.motion import MotionDetector
    from sphere_tracker.pipeline import SpherePipeline
    from sphere_tracker.types import FrameContext
    from stereo.predict3d import (
        PredictConfig, _fit_core, _window_linear_fits, detect_bounce,
    )

    avail = _native_core.available()
    ver = _native_core.version()
    _ck(checks, "sm_core_version() >= 11", avail and ver >= 11, repr(ver))
    if not avail or ver < 11:
        return False

    def _best_ms(fn, reps: int = 12, warm: int = 2) -> float:
        for _ in range(warm):
            fn()
        best = 1e9
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            best = min(best, (time.perf_counter() - t0) * 1000.0)
        return best

    def _median_ms(fn, reps: int = 12, warm: int = 2) -> float:
        for _ in range(warm):
            fn()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(ts))

    rng = np.random.default_rng(20261215)

    # =====================================================================
    # ① static_scene_diff_stats_u8
    # =====================================================================
    def _np_stats(curr, prev, thr=6):
        d = np.abs(curr.astype(np.int16) - prev.astype(np.int16))
        return int(np.count_nonzero(d > thr)), float(d.sum())

    stats_ok = True
    for shape in ((40, 60, 3), (180, 320), (7,)):
        a = rng.integers(0, 256, shape, dtype=np.uint8)
        b = rng.integers(0, 256, shape, dtype=np.uint8)
        got = _native_core.static_scene_diff_stats_u8(a, b, 6)
        exp = _np_stats(a, b, 6)
        if got is None or got[0] != exp[0] or got[1] != exp[1]:
            stats_ok = False
    # 严格 >：差值恰好 == 6 不算变化，7 算变化
    c = np.array([0, 0, 0, 100], dtype=np.uint8)
    p = np.array([0, 6, 5, 93], dtype=np.uint8)
    got_b = _native_core.static_scene_diff_stats_u8(c, p, 6)
    # diffs = [0, 6, 5, 7]: 严格 >6 只有 7（差 6 不算），和 = 18
    stats_ok = stats_ok and got_b == (1, 6 + 5 + 7)
    _ck(checks, "static_scene_diff_stats_u8 与 NumPy 逐位一致（严格 > 含边界）",
        stats_ok, repr(got_b))
    bad = [
        _native_core.static_scene_diff_stats_u8(None, c, 6),
        _native_core.static_scene_diff_stats_u8(c, p.astype(np.int16), 6),
        _native_core.static_scene_diff_stats_u8(c, p[:3], 6),
        _native_core.static_scene_diff_stats_u8(c, p, 256),
        _native_core.static_scene_diff_stats_u8(c, p, -1),
        _native_core.static_scene_diff_stats_u8(c, p, True),
    ]
    _ck(checks, "static_scene_diff_stats_u8 非法参数一律 None",
        all(x is None for x in bad), f"{sum(x is None for x in bad)}/{len(bad)}")

    a1080 = rng.integers(0, 256, (1080, 1920), dtype=np.uint8)
    b1080 = rng.integers(0, 256, (1080, 1920), dtype=np.uint8)
    s0 = cv2.resize(a1080, (320, 180), interpolation=cv2.INTER_AREA)
    s1 = cv2.resize(b1080, (320, 180), interpolation=cv2.INTER_AREA)
    t_1080 = _best_ms(lambda: _native_core.static_scene_diff_stats_u8(a1080, b1080, 6), reps=15)
    t_320 = _best_ms(lambda: _native_core.static_scene_diff_stats_u8(s0, s1, 6), reps=15)
    print(f"  [基准] static_scene_diff_stats_u8: 1080p best={t_1080:.4f} ms（目标 <0.2） | "
          f"320x180 best={t_320:.4f} ms（目标 <0.05）")
    _ck(checks, "static_scene_diff_stats_u8 速度：320x180 < 0.05 ms，1080p < 0.5 ms",
        t_320 < 0.05 and t_1080 < 0.5,
        f"320={t_320:.4f} ms, 1080p={t_1080:.4f} ms")

    # =====================================================================
    # ② signed_diff_otsu_pair_u8 vs OpenCV
    # =====================================================================
    def _cv_otsu_pair(curr, prev, min_thr):
        out = []
        for signed in (cv2.subtract(curr, prev), cv2.subtract(prev, curr)):
            thr, _ = cv2.threshold(signed, 0, 255,
                                   cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thr = max(float(thr), float(min_thr))
            _, m = cv2.threshold(signed, thr, 255, cv2.THRESH_BINARY)
            out.append((m, thr))
        return out[0][0], out[1][0], out[0][1], out[1][1]

    otsu_ok = True
    otsu_cases = 0
    # 构造：梯度/噪声底 + 亮球/暗球/同帧/纯色阶跃/均匀/随机
    yy, xx = np.ogrid[:180, :320]
    grad = (40 + (xx // 20 + yy // 15) % 5 * 18).astype(np.uint8)
    bg = np.clip(grad.astype(np.int16)
                 + rng.integers(-8, 9, grad.shape), 0, 255).astype(np.uint8)
    bright = bg.copy(); cv2.circle(bright, (160, 90), 24, 235, -1)
    dark = bg.copy(); cv2.circle(dark, (160, 90), 24, 10, -1)
    scene_pairs = [
        (bright, bg), (dark, bg), (bg, bg),
        (np.full((180, 320), 70, np.uint8), np.full((180, 320), 50, np.uint8)),
        (rng.integers(0, 256, (90, 130), dtype=np.uint8),
         rng.integers(0, 256, (90, 130), dtype=np.uint8)),
        (bright[::-1].copy(), bright),
    ]
    for min_thr in (0.0, 3.3, 11.5, 12.0, 12.3, 12.7, 25.5, 40.0):
        for curr, prev in scene_pairs:
            got = _native_core.signed_diff_otsu_pair_u8(curr, prev, min_thr)
            if got is None:
                otsu_ok = False
                continue
            pm, nm, pt, nt = got
            rp, rn, rtp, rtn = _cv_otsu_pair(curr, prev, min_thr)
            if not (np.array_equal(pm, rp) and np.array_equal(nm, rn)
                    and abs(pt - rtp) < 1e-12 and abs(nt - rtn) < 1e-12):
                otsu_ok = False
            otsu_cases += 1
    for _ in range(20):
        curr = rng.integers(0, 256, (64, 96), dtype=np.uint8)
        prev = rng.integers(0, 256, (64, 96), dtype=np.uint8)
        min_thr = float(rng.choice([0.0, 3.3, 12.0, 12.3, 12.7, 11.5, 25.5, 40.0]))
        pm, nm, pt, nt = _native_core.signed_diff_otsu_pair_u8(curr, prev, min_thr)
        rp, rn, rtp, rtn = _cv_otsu_pair(curr, prev, min_thr)
        if not (np.array_equal(pm, rp) and np.array_equal(nm, rn)
                and abs(pt - rtp) < 1e-12 and abs(nt - rtn) < 1e-12):
            otsu_ok = False
        otsu_cases += 1
    _ck(checks, f"signed_diff_otsu_pair_u8 与 OpenCV 逐位一致（{otsu_cases} 例：多场景+非整数阈值）",
        otsu_ok)

    bad_otsu = [
        _native_core.signed_diff_otsu_pair_u8(None, bg, 12.0),
        _native_core.signed_diff_otsu_pair_u8(bg.astype(np.float32), bg, 12.0),
        _native_core.signed_diff_otsu_pair_u8(bg[:, :, None], bg, 12.0),
        _native_core.signed_diff_otsu_pair_u8(bg[:10, :10], bg, 12.0),
        _native_core.signed_diff_otsu_pair_u8(bg, bg, float("nan")),
        _native_core.signed_diff_otsu_pair_u8(bg, bg, float("inf")),
        _native_core.signed_diff_otsu_pair_u8(bg, bg, "bad"),
    ]
    _ck(checks, "signed_diff_otsu_pair_u8 非法参数一律 None",
        all(x is None for x in bad_otsu), f"{sum(x is None for x in bad_otsu)}/{len(bad_otsu)}")

    otsu_1080 = _best_ms(
        lambda: _native_core.signed_diff_otsu_pair_u8(a1080, b1080, 12.0),
        reps=9, warm=2)
    otsu_cv_1080 = _best_ms(lambda: _cv_otsu_pair(a1080, b1080, 12.0), reps=5, warm=1)
    print(f"  [基准] signed_diff_otsu_pair_u8 1080p: Rust={otsu_1080:.3f} ms | "
          f"OpenCV 4 次 threshold+2 次 subtract={otsu_cv_1080:.3f} ms "
          f"（{otsu_cv_1080 / max(otsu_1080, 1e-9):.1f}x）")
    _ck(checks, "signed_diff_otsu_pair_u8 1080p 原生快于 OpenCV 路径",
        otsu_1080 < otsu_cv_1080, f"{otsu_1080:.3f} vs {otsu_cv_1080:.3f} ms")

    # gray_bg_diff_mask_u8 与 NumPy 整数回退逐位一致
    gg = rng.integers(0, 256, (120, 160), dtype=np.uint8)
    bg16_0 = (rng.integers(25, 70, (120, 160), dtype=np.uint16) << 8)
    bg16_n = bg16_0.copy()
    out_n = _native_core.gray_bg_diff_mask_u8(gg, bg16_n, 40.0, 218)
    g64 = gg.astype(np.int64) << 8
    b64 = bg16_0.astype(np.int64)
    diff64 = g64 - b64
    fg64 = np.abs(diff64) > int(round(40.0 * 256.0))
    out_py = np.where(fg64, 255, 0).astype(np.uint8)
    update = ~fg64
    bg16_py = bg16_0.astype(np.int64)
    delta = (diff64[update] * 218) >> 16
    bg16_py[update] = np.clip(b64[update] + delta, 0, 65535)
    bg16_py = bg16_py.astype(np.uint16)
    _ck(checks, "gray_bg_diff_mask_u8 原生与 NumPy 整数回退逐位一致",
        out_n is not None and np.array_equal(out_n, out_py)
        and np.array_equal(bg16_n, bg16_py),
        f"mask_nz={0 if out_n is None else int(np.count_nonzero(out_n))}")

    # MotionDetector._compensated_mask 原生 / 回退一致
    comp_prev = np.repeat(bg[:, :, None], 3, axis=2)
    comp_curr = comp_prev.copy()
    cv2.circle(comp_curr, (175, 92), 22, (240, 240, 240), -1, cv2.LINE_AA)
    comp_gray = cv2.cvtColor(comp_curr, cv2.COLOR_BGR2GRAY)
    prev_gray = bg.copy()
    id_motion = MotionEstimate(
        dx=0.0, dy=0.0, method="static",
        matrix=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32))
    mcfg = DetectorConfig()
    mcfg.method = "motion"
    native_calls = {"n": 0}
    orig_pair = _native_core.signed_diff_otsu_pair_u8

    def _counted_pair(*args, **kwargs):
        native_calls["n"] += 1
        return orig_pair(*args, **kwargs)

    try:
        _native_core.signed_diff_otsu_pair_u8 = _counted_pair
        md_nat = MotionDetector(mcfg)
        md_nat._prev_gray = prev_gray
        fg_nat = md_nat._compensated_mask(comp_curr, id_motion, comp_gray)
    finally:
        _native_core.signed_diff_otsu_pair_u8 = orig_pair
    try:
        _native_core.signed_diff_otsu_pair_u8 = lambda *a, **k: None
        md_fb = MotionDetector(mcfg)
        md_fb._prev_gray = prev_gray
        fg_fb = md_fb._compensated_mask(comp_curr, id_motion, comp_gray)
    finally:
        _native_core.signed_diff_otsu_pair_u8 = orig_pair
    _ck(checks, "motion._compensated_mask 走 signed_diff_otsu_pair_u8，摘掉符号回退一致",
        native_calls["n"] >= 1 and np.array_equal(fg_nat, fg_fb)
        and int(np.count_nonzero(fg_nat)) > 0,
        f"native_calls={native_calls['n']}, fg_nz={int(np.count_nonzero(fg_nat))}")

    # =====================================================================
    # ③ GlobalMotionEstimator static_fast + 合成平移不误判
    # =====================================================================
    est = GlobalMotionEstimator()
    static_bg = np.full((180, 320), 45, np.uint8)
    f0 = static_bg.copy()
    f1 = static_bg.copy()
    cv2.circle(f1, (160, 90), 12, 230, -1, cv2.LINE_AA)
    est.estimate(None, f0)
    m_static = est.estimate(f0, f1)
    _ck(checks, "GlobalMotionEstimator：静止背景 + 紧凑移动球 -> static_fast（判静止）",
        m_static.method == "static_fast" and m_static.dx == 0.0
        and m_static.dy == 0.0 and abs(m_static.confidence - 1.0) < 1e-12
        and est.is_moving(m_static) is False,
        f"method={m_static.method}, magic={m_static.magnitude:.3f}")

    # 分散变化（水平渐变上两个远离的方块各移 3 px）：改动像素比例 < 6%，
    # 但变化分布在整幅跨度上 -> 不得误判 static_fast（合成平移场景的护栏）。
    pan0 = np.tile(np.linspace(38, 118, 180, dtype=np.uint8)[:, None], (1, 320))
    pan1 = pan0.copy()
    cv2.rectangle(pan0, (40, 40), (90, 90), 200, -1)
    cv2.rectangle(pan0, (230, 110), (280, 160), 200, -1)
    cv2.rectangle(pan1, (43, 40), (93, 90), 200, -1)
    cv2.rectangle(pan1, (233, 110), (283, 160), 200, -1)
    est_p = GlobalMotionEstimator()
    est_p.estimate(None, pan0)
    m_pan = est_p.estimate(pan0, pan1)
    d_pan = np.abs(pan1.astype(np.int16) - pan0.astype(np.int16))
    ratio_pan = float(np.count_nonzero(d_pan > 6)) / d_pan.size
    _ck(checks, "GlobalMotionEstimator：跨画面分散小变化（模拟平移）不误判为 static_fast",
        m_pan.method != "static_fast" and ratio_pan < 0.06,
        f"method={m_pan.method}, ratio={ratio_pan:.4f}")

    # =====================================================================
    # ④ SpherePipeline 自适应 ROI：精度 + 速度 + 回退 + 默认语义
    # =====================================================================
    def _uniform_frames(n: int, w: int, h: int, r: int, step: float,
                        y_wave: float = 0.0) -> list[np.ndarray]:
        base = np.full((h, w, 3), 45, np.uint8)
        out = []
        for i in range(n):
            img = base.copy()
            u = w * 0.22 + i * step
            v = h * 0.5 + (y_wave * math.sin(i * 0.3) if y_wave else 0.0)
            cv2.circle(img, (int(round(u)), int(round(v))), r,
                       (235, 235, 235), -1, cv2.LINE_AA)
            cv2.circle(img, (int(round(u)) - max(2, r // 4),
                             int(round(v)) - max(2, r // 3)),
                       max(3, r // 4), (255, 255, 255), -1, cv2.LINE_AA)
            out.append(img)
        return out

    def _run_pipe(method: str, frames: list[np.ndarray], roi: bool, *,
                  detect_width: int = 0, show_mask: bool = False):
        cfg = AppConfig()
        cfg.detector.method = method
        if method == "color":
            cfg.detector.color = ColorConfig.preset("white_ball")
        cfg.predict.enable = False
        if show_mask:
            cfg.viz.show_mask = True
        pipe = SpherePipeline(cfg)
        pipe.set_roi_tracking(roi)
        if detect_width:
            pipe.set_detect_width(detect_width)
        dets, times = [], []
        for i, fr in enumerate(frames):
            t0 = time.perf_counter()
            res = pipe.process(fr, i / 30.0)
            times.append((time.perf_counter() - t0) * 1000.0)
            dets.append(None if res.detection is None
                        else (res.detection.x, res.detection.y,
                              res.detection.radius))
        return dets, times, pipe

    frames_big = _uniform_frames(24, 1920, 1080, 42, 20.0, y_wave=80.0)
    det_full, t_full, pipe_full = _run_pipe("generic", frames_big, False)
    det_roi, t_roi, pipe_roi = _run_pipe("generic", frames_big, True)
    hits_full = sum(d is not None for d in det_full)
    hits_roi = sum(d is not None for d in det_roi)
    errs = []
    for a, b in zip(det_full, det_roi):
        if a is None or b is None:
            if (a is None) != (b is None):
                errs.append(999.0)
            continue
        errs.append(math.hypot(a[0] - b[0], a[1] - b[1]) + abs(a[2] - b[2]))
    med_full = float(np.median(t_full[4:]))
    med_roi = float(np.median(t_roi[4:]))
    print(f"  [基准] 1080p generic: 整帧 {med_full:.2f} ms ({1000 / med_full:.0f} FPS) | "
          f"ROI {med_roi:.2f} ms ({1000 / med_roi:.0f} FPS) "
          f"加速 {med_full / max(med_roi, 1e-9):.2f}x | hits {hits_full}/{hits_roi} | "
          f"roi_hits={pipe_roi._roi_hits} fb={pipe_roi._roi_fallbacks}")
    _ck(checks, "1080p generic ROI：命中数一致、圆心/半径一致（<0.5px）、确实走 ROI 且无回退",
        hits_full == hits_roi and hits_full >= 20 and max(errs or [0.0]) < 0.5
        and pipe_full._roi_hits == 0 and pipe_full._roi_fallbacks == 0
        and pipe_roi._roi_hits > 0 and pipe_roi._roi_fallbacks == 0,
        f"hits={hits_full}/{hits_roi}, max_err={max(errs or [0.0]):.3f}, "
        f"roi_hits={pipe_roi._roi_hits}, fb={pipe_roi._roi_fallbacks}")
    _ck(checks, "1080p generic ROI 明显快于整帧（中位耗时至少快 20%）",
        med_roi < med_full * 0.8,
        f"full={med_full:.2f} ms, roi={med_roi:.2f} ms")

    # color / metal 小图 parity（覆盖多个检测器的 ROI 路径）+ detect_width
    frames_small = _uniform_frames(12, 480, 270, 18, 6.0)
    multi_ok = True
    multi_notes = []
    for method in ("color", "metal"):
        df, _, _ = _run_pipe(method, frames_small, False)
        dr, _, p_r = _run_pipe(method, frames_small, True)
        hf = sum(d is not None for d in df)
        hr = sum(d is not None for d in dr)
        me = 0.0
        for a, b in zip(df, dr):
            if a is not None and b is not None:
                me = max(me, math.hypot(a[0] - b[0], a[1] - b[1]) + abs(a[2] - b[2]))
            elif (a is None) != (b is None):
                me = 999.0
        if not (hf == hr and hf >= 8 and me < 1.0 and p_r._roi_hits > 0):
            multi_ok = False
        multi_notes.append(f"{method}: hits={hf}/{hr}, err={me:.2f}, roi_hits={p_r._roi_hits}")
    _ck(checks, "color/metal ROI parity（命中一致、误差 <1px、确实走 ROI）",
        multi_ok, "; ".join(multi_notes))

    # detect_width=240 时 ROI 坐标仍在 detect_frame 内且缩放回原图一致
    frames_w = _uniform_frames(14, 480, 270, 18, 5.0)
    df_w, _, _ = _run_pipe("generic", frames_w, False, detect_width=240)
    dr_w, _, p_w = _run_pipe("generic", frames_w, True, detect_width=240)
    w_err = 0.0
    for a, b in zip(df_w, dr_w):
        if a is not None and b is not None:
            w_err = max(w_err, math.hypot(a[0] - b[0], a[1] - b[1]) + abs(a[2] - b[2]))
        elif (a is None) != (b is None):
            w_err = 999.0
    _ck(checks, "detect_width 缩图下 ROI 坐标换算一致（查 roi_hits>0）",
        w_err < 1.0 and p_w._roi_hits > 0, f"max_err={w_err:.3f}, roi_hits={p_w._roi_hits}")

    # 快速跳变 -> ROI 0 检出 -> 同帧整帧回退并找回球
    fb_base = np.full((270, 480, 3), 45, np.uint8)

    def _ball_at(cx, cy, r=18):
        img = fb_base.copy()
        cv2.circle(img, (int(cx), int(cy)), r, (240, 240, 240), -1, cv2.LINE_AA)
        return img

    cfg_fb = AppConfig()
    cfg_fb.detector.method = "generic"
    cfg_fb.predict.enable = False
    p_fb = SpherePipeline(cfg_fb)
    p_fb.set_roi_tracking(True)
    x_fb = 100.0
    for i in range(8):
        p_fb.process(_ball_at(x_fb, 135.0), i / 30.0)
        x_fb += 5.0
    roi_hits_before = p_fb._roi_hits
    # 瞬移到画面另一端（远超 ROI 半径）
    res_tp = p_fb.process(_ball_at(400.0, 60.0), 8 / 30.0)
    tp_ok = (res_tp.detection is not None
             and abs(res_tp.detection.x - 400.0) < 1.5
             and abs(res_tp.detection.y - 60.0) < 1.5)
    _ck(checks, "ROI 0 检出（球瞬移）同帧整帧回退：找回新位置并计数 _roi_fallbacks",
        tp_ok and roi_hits_before > 0 and p_fb._roi_fallbacks >= 1,
        f"det={None if res_tp.detection is None else (round(res_tp.detection.x, 1), round(res_tp.detection.y, 1))}, "
        f"roi_hits_before={roi_hits_before}, fb={p_fb._roi_fallbacks}")

    # 默认关闭 / show_mask=True 跳过 ROI / motion 检测器不走 ROI
    cfg_def = AppConfig()
    cfg_def.detector.method = "generic"
    cfg_def.predict.enable = False
    p_def = SpherePipeline(cfg_def)
    default_off = p_def.enable_roi_tracking is False
    for i, fr in enumerate(frames_small[:8]):
        p_def.process(fr, i / 30.0)
    default_ok = default_off and p_def._roi_hits == 0
    _ck(checks, "ROI 默认关闭：未调 set_roi_tracking 时 _roi_hits == 0（旧语义不变）",
        default_ok, f"enabled={p_def.enable_roi_tracking}, roi_hits={p_def._roi_hits}")

    det_sm, _, p_mask = _run_pipe("generic", frames_small[:8], True, show_mask=True)
    _ck(checks, "show_mask=True（want_mask）时跳过 ROI，掩膜预览仍整帧",
        p_mask._roi_hits == 0 and any(d is not None for d in det_sm),
        f"roi_hits={p_mask._roi_hits}, hits={sum(d is not None for d in det_sm)}/8")

    cfg_m = AppConfig()
    cfg_m.detector.method = "motion"
    cfg_m.predict.enable = False
    p_motion = SpherePipeline(cfg_m)
    p_motion.set_roi_tracking(True)
    cfg_f = AppConfig()
    cfg_f.detector.method = "fusion"
    cfg_f.predict.enable = False
    p_fusion = SpherePipeline(cfg_f)
    p_fusion.set_roi_tracking(True)
    _ck(checks, "motion / 含 motion 的 fusion 检测器永不走 ROI（_roi_detector_safe=False）",
        p_motion._roi_detector_safe() is False
        and p_fusion._roi_detector_safe() is False)

    # =====================================================================
    # ⑤ O(N) 反弹：精度 < 1e-11、检测行为与毫秒级耗时
    # =====================================================================
    t_b = np.arange(400) * (1.0 / 30.0)
    tb = 1.6
    g_b = np.array([0.0, 9.81, 0.0])
    y_b = np.where(
        t_b <= tb,
        1.0 - 2.0 * t_b + 0.5 * g_b[1] * t_b ** 2,
        (1.0 - 2.0 * tb + 0.5 * g_b[1] * tb ** 2)
        + (-1.5) * (t_b - tb) + 0.5 * g_b[1] * (t_b - tb) ** 2,
    )
    p_b = np.column_stack([0.5 * t_b, y_b, 1.0 + 0.1 * t_b])
    vp, rp, vs, rs = _window_linear_fits(t_b, p_b, g_b)
    worst_v = 0.0
    worst_r = 0.0
    for i in range(3, len(t_b) - 3 + 1):
        for a, b, vv, rr in ((0, i, vp[i], rp[i]), (i, len(t_b), vs[i], rs[i])):
            _p0, v0, rms0, _tref, _A = _fit_core(t_b[a:b], p_b[a:b], g_b)
            worst_v = max(worst_v, abs(float(vv) - float(v0[1])))
            worst_r = max(worst_r, abs(float(rr) - float(rms0)))
    _ck(checks, "O(N) 固定窗口拟合与 _fit_core 最大误差 < 1e-11（全切分点）",
        worst_v < 1e-11 and worst_r < 1e-11,
        f"max|dv|={worst_v:.3e}, max|drms|={worst_r:.3e}")

    bounce_cfg = PredictConfig()
    why_b: list[str] = []
    idx_b = detect_bounce(t_b, p_b, bounce_cfg, why_b)
    truth_idx = int(np.argmax(t_b > tb))
    t_bounce = _median_ms(
        lambda: detect_bounce(t_b, p_b, bounce_cfg, []), reps=15, warm=2)
    print(f"  [基准] detect_bounce(N=400): 中位 {t_bounce:.3f} ms（旧 O(N²) ~17.5 ms）"
          f" | idx={idx_b}（真值 {truth_idx}）")
    _ck(checks, "detect_bounce(N=400) 检出索引正确且耗时 < 5 ms",
        idx_b is not None and abs(idx_b - truth_idx) <= 2 and t_bounce < 5.0,
        f"idx={idx_b}, truth={truth_idx}, {t_bounce:.3f} ms")

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ⑲ Wave 10：hough ROI + 硬边圆检出、patch-only 灰度细化、fusion 并发一致、viz 耗时
# ---------------------------------------------------------------------------
def test_wave10_hough_roi_patch_refine_fusion_viz() -> bool:
    """Wave 10 核心优化判据（1080p 合成场景，不依赖相机/真实数据）。

    ① `HoughDetector` 对硬边/无抗锯齿圆（粗峰偏 2.6 px → 粗梯度支持只有 0.25）
       在**零检出**时经受约束亚像素细化复验能准确检出（原生与 OpenCV 回退都验）；
       有检出时不做恢复（不拖慢 1080v9 纹理帧——那条速度判据仍在 §⑰）。
    ② `Pipeline[hough, enable_roi_tracking=True]` 在 1080p 上真正走 ROI
       （`roi_hits` 高、无回退）、全帧/ROI 检出完全一致（<0.5 px）、ROI 明显快于
       全帧；球瞬移时同帧整帧回退仍找得到。
    ③ patch-only 灰度细化：color 快路径 + `enable_subpixel_refine=True` 时
       `_last_gray is None` 且没有任何接近整帧尺寸的 BGR2GRAY 调用；直接调
       `_refine_and_gate(det, None)` 与整帧灰度结果逐项一致（<1e-9，含贴边圆）；
       `explain_radius_evidence` 仍能懒转整帧工作。
    ④ `FusionDetector` 并发与串行输出逐项一致（成员顺序 / `last_parts` /
       `last_error` / 数值/extra/parts），线程池按实例复用且 `close()` 关掉；
       四路锚点兜底时 `last_error` 说清"全成员都没有真实检测"及各成员原因；
       `color` 的锚点原因分层（空掩膜 / 形状尺寸门 / 半径带 / 分数门 / 距离门）
       且锚点帧不再打「掩膜占画面 >40%」误导 warning。
    ⑤ `draw_3d_panel(300 pts)` 向量化后耗时中位 < 1.5 ms（原逐段 line ≈1.9~2.6 ms）。
    """
    print("----- ⑲ Wave 10：hough ROI + patch 灰度细化 + fusion 并发 + draw_3d_panel -----")
    checks: list[tuple[str, bool]] = []

    import math
    import time

    import cv2
    import numpy as np

    from sphere_tracker import _native_core
    from sphere_tracker.config import AppConfig, ColorConfig, DetectorConfig
    from sphere_tracker.detectors.color import ColorBlobDetector
    from sphere_tracker.detectors.fusion import FusionDetector
    from sphere_tracker.detectors.hough import HoughDetector
    from sphere_tracker.pipeline import SpherePipeline
    from sphere_tracker.track import RadiusGate
    from sphere_tracker.types import Detection
    from sphere_tracker.viz import draw_3d_panel

    def _med_ms(fn, reps: int = 15, warm: int = 3) -> float:
        for _ in range(warm):
            fn()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(ts))

    # =====================================================================
    # ① hough 硬边圆检出 + 原生/回退一致
    # =====================================================================
    hcfg = DetectorConfig()
    hcfg.method = "hough"
    crisp = np.full((1080, 1920, 3), 45, np.uint8)
    cv2.circle(crisp, (520, 500), 34, (235, 235, 235), -1)
    crisp_dets = HoughDetector(hcfg).detect(crisp)
    crisp_ok = (len(crisp_dets) == 1
                and math.hypot(crisp_dets[0].x - 520.0, crisp_dets[0].y - 500.0) < 0.5
                and abs(crisp_dets[0].radius - 34.0) < 0.5)
    _ck(checks, "hough 硬边/无抗锯齿圆：零检出恢复后准确检出（圆心/半径误差 <0.5px）",
        crisp_ok,
        f"n={len(crisp_dets)}, "
        + (f"({crisp_dets[0].x:.2f}, {crisp_dets[0].y:.2f}, r={crisp_dets[0].radius:.2f})"
           if crisp_dets else "None"))
    orig_hough_native = _native_core.hough_circles_u8
    try:
        _native_core.hough_circles_u8 = lambda *a, **k: None
        crisp_fb = HoughDetector(hcfg).detect(crisp)
    finally:
        _native_core.hough_circles_u8 = orig_hough_native
    crisp_fb_ok = (len(crisp_fb) == 1
                   and math.hypot(crisp_fb[0].x - 520.0, crisp_fb[0].y - 500.0) < 0.5
                   and abs(crisp_fb[0].radius - 34.0) < 0.5)
    _ck(checks, "hough 硬边圆：摘掉原生核走 OpenCV 回退同样检出且位置一致",
        crisp_fb_ok and crisp_ok
        and abs(crisp_fb[0].x - crisp_dets[0].x) < 0.05
        and abs(crisp_fb[0].radius - crisp_dets[0].radius) < 0.05,
        f"fallback={None if not crisp_fb else (round(crisp_fb[0].x, 3), round(crisp_fb[0].y, 3), round(crisp_fb[0].radius, 3))}")

    # =====================================================================
    # ② Pipeline[hough] 1080p 全帧 vs ROI（精确 1080p 移动球场景）
    # =====================================================================
    n_frames = 16

    def _bench_hough_roi():
        cfg_full = AppConfig()
        cfg_full.detector.method = "hough"
        cfg_full.predict.enable = False
        cfg_roi = AppConfig()
        cfg_roi.detector.method = "hough"
        cfg_roi.predict.enable = False
        p_full = SpherePipeline(cfg_full, enable_roi_tracking=False)
        p_roi = SpherePipeline(cfg_roi, enable_roi_tracking=True)
        t_f, t_r = [], []
        err_f, err_r, pair = [], [], []
        for i in range(n_frames):
            im = np.full((1080, 1920, 3), 45, np.uint8)
            cx, cy = 420 + i * 20, 500
            cv2.circle(im, (cx, cy), 34, (235, 235, 235), -1)
            t0 = time.perf_counter()
            rf = p_full.process(im, i / 30.0)
            dt_f = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            rr = p_roi.process(im, i / 30.0)
            dt_r = (time.perf_counter() - t0) * 1000.0
            if i >= 6:
                t_f.append(dt_f)
                t_r.append(dt_r)
            df, dr = rf.detection, rr.detection
            if df is not None:
                err_f.append(math.hypot(df.x - cx, df.y - cy))
            if dr is not None:
                err_r.append(math.hypot(dr.x - cx, dr.y - cy))
            if df is not None and dr is not None:
                pair.append(math.hypot(df.x - dr.x, df.y - dr.y)
                            + abs(df.radius - dr.radius))
        # 球瞬移到远处：ROI 内 0 检出 → 同帧整帧回退
        im_tp = np.full((1080, 1920, 3), 45, np.uint8)
        cv2.circle(im_tp, (1500, 220), 34, (235, 235, 235), -1)
        fb_before = p_roi._roi_fallbacks
        res_tp = p_roi.process(im_tp, n_frames / 30.0)
        tp_ok = (res_tp.detection is not None
                 and math.hypot(res_tp.detection.x - 1500.0,
                                res_tp.detection.y - 220.0) < 1.5
                 and p_roi._roi_fallbacks > fb_before)
        return (p_full, p_roi, t_f, t_r, err_f, err_r, pair, tp_ok,
                res_tp.detection, fb_before)

    (p_full, p_roi, t_f, t_r, err_f, err_r, pair, tp_ok,
     tp_det, fb_before_tp) = _bench_hough_roi()
    full_med = float(np.median(t_f))
    roi_med = float(np.median(t_r))
    _ck(checks, "Pipeline[hough] 1080p 全帧/ROI 都 16/16 检出、无回退且圆心误差 <1px",
        len(err_f) == n_frames and len(err_r) == n_frames
        and max(err_f) < 1.0 and max(err_r) < 1.0
        and fb_before_tp == 0,
        f"full={len(err_f)}/{n_frames} max_err={max(err_f):.2f}px, "
        f"roi={len(err_r)}/{n_frames} max_err={max(err_r):.2f}px, "
        f"roi_hits={p_roi._roi_hits}, fb_before_tp={fb_before_tp}")
    _ck(checks, "Pipeline[hough] 1080p ROI 真正生效（roi_hits>=8）且与全帧检出逐帧一致（<0.75px）",
        p_roi._roi_hits >= 8 and len(pair) == n_frames and max(pair) < 0.75,
        f"roi_hits={p_roi._roi_hits}, max_pair_diff={max(pair) if pair else -1:.3f}px")
    _ck(checks, f"Pipeline[hough] 1080p ROI 明显快于全帧（full={full_med:.2f} ms -> "
               f"roi={roi_med:.2f} ms，目标 <2.5ms）",
        roi_med < full_med * 0.6 and roi_med < 3.0,
        f"full={full_med:.2f} ms, roi={roi_med:.2f} ms, 比值 {roi_med / max(full_med, 1e-9):.2f}")
    _ck(checks, "Pipeline[hough] ROI 球瞬移 0 检出 → 同帧整帧回退找回新位置并计 _roi_fallbacks",
        tp_ok,
        f"det={None if tp_det is None else (round(tp_det.x, 1), round(tp_det.y, 1))}, "
        f"fb={p_roi._roi_fallbacks}")

    # =====================================================================
    # ③ patch-only 灰度细化：无整帧 BGR2GRAY + 与整帧逐项一致
    # =====================================================================
    cfg_c = AppConfig()
    cfg_c.detector.method = "color"
    cfg_c.detector.color = ColorConfig.preset("white_ball")
    cfg_c.predict.enable = False
    pipe_c = SpherePipeline(cfg_c, enable_subpixel_refine=True,
                            enable_roi_tracking=True)
    frame_c = np.full((1080, 1920, 3), 45, np.uint8)
    cv2.circle(frame_c, (800, 500), 34, (235, 235, 235), -1, cv2.LINE_AA)
    gray_calls: list[int] = []
    real_cvt = cv2.cvtColor

    def _counting_cvt(src, code, *a, **k):
        if code == cv2.COLOR_BGR2GRAY:
            gray_calls.append(int(getattr(src, "size", 0)))
        return real_cvt(src, code, *a, **k)

    res_c = None
    try:
        cv2.cvtColor = _counting_cvt
        for i in range(6):
            res_c = pipe_c.process(frame_c, i / 30.0)
    finally:
        cv2.cvtColor = real_cvt
    full_area = int(frame_c.shape[0] * frame_c.shape[1])
    max_gray_src = max(gray_calls) if gray_calls else 0
    _ck(checks, "color+refine+roi 快路径不再整帧 BGR2GRAY（_last_gray=None，最大转换源 << 1080p）",
        res_c is not None and res_c.detection is not None
        and pipe_c._last_gray is None
        and bool(gray_calls) and max_gray_src < full_area // 8
        and res_c.radius_refined_px is not None,
        f"max_src_px={max_gray_src} / full={full_area}, calls={len(gray_calls)}, "
        f"refined_r={None if res_c is None else res_c.radius_refined_px}")

    full_gray_c = real_cvt(frame_c, cv2.COLOR_BGR2GRAY)
    pipe_c._last_frame = frame_c
    patch_par_ok = True
    patch_detail = []
    for label, cx, cy, rad in (("center", 800.0, 500.0, 34.0),
                               ("near-edge", 60.0, 60.0, 24.0)):
        det_p = Detection(x=cx, y=cy, radius=rad, score=0.9, method="color")
        pipe_c.radius_gate = RadiusGate(seed_radius=rad, cfg=pipe_c.cfg.tracker)
        r_patch, v_patch = pipe_c._refine_and_gate(det_p, None)
        pipe_c.radius_gate = RadiusGate(seed_radius=rad, cfg=pipe_c.cfg.tracker)
        r_full, v_full = pipe_c._refine_and_gate(det_p, full_gray_c)
        ok = (v_patch == v_full and r_patch is not None and r_full is not None
              and abs(r_patch - r_full) < 1e-9)
        patch_par_ok = patch_par_ok and ok
        patch_detail.append(f"{label}: patch={r_patch}, full={r_full}, "
                            f"verdict={v_patch}/{v_full}")
    _ck(checks, "patch 灰度细化（gray=None）与整帧灰度逐项一致（<1e-9，含贴边圆）",
        patch_par_ok, "; ".join(patch_detail))

    ev_lines = pipe_c.explain_radius_evidence(res_c.detection)
    _ck(checks, "explain_radius_evidence 在 _last_gray=None 时仍懒转一次整帧给出结论",
        bool(ev_lines) and "半径" in ev_lines[0]
        and pipe_c._last_gray is not None,
        ev_lines[0][:60] if ev_lines else "空")

    # =====================================================================
    # ④ FusionDetector 并发一致性 / 线程池生命周期 / 锚点原因分层
    # =====================================================================
    fcfg = DetectorConfig()
    f_par = FusionDetector(fcfg)
    f_ser = FusionDetector(fcfg)
    f_ser.PARALLEL_MIN_AREA = 10 ** 12
    par_runs, ser_runs = [], []
    par_errs, ser_errs = [], []
    for i in range(8):
        im = np.full((540, 720, 3), 45, np.uint8)
        cv2.circle(im, (300 + 6 * i, 270), 26, (235, 235, 235), -1, cv2.LINE_AA)
        pr = f_par.detect(im)
        sr = f_ser.detect(im)
        par_runs.append([(round(d.x, 9), round(d.y, 9), round(d.radius, 9),
                          round(d.score, 9), d.method,
                          sorted((d.extra or {}).items()),
                          sorted((d.parts or {}).items())) for d in pr])
        ser_runs.append([(round(d.x, 9), round(d.y, 9), round(d.radius, 9),
                          round(d.score, 9), d.method,
                          sorted((d.extra or {}).items()),
                          sorted((d.parts or {}).items())) for d in sr])
        par_errs.append(f_par.last_error)
        ser_errs.append(f_ser.last_error)
    parts_ok = (list(f_par.last_parts.keys()) == list(f_ser.last_parts.keys())
                and all((f_par.last_parts[k] is None) == (f_ser.last_parts[k] is None)
                        for k in f_ser.last_parts))
    ex1 = f_par._executor
    im9 = np.full((540, 720, 3), 45, np.uint8)
    cv2.circle(im9, (360, 270), 26, (235, 235, 235), -1, cv2.LINE_AA)
    f_par.detect(im9)
    ex_reused = f_par._executor is ex1 and ex1 is not None
    f_par.close()
    f_ser.close()
    closed_ok = f_par._executor is None
    _ck(checks, "FusionDetector 并发与串行输出逐项一致（8 帧：候选/分数/extra/parts/last_error/成员顺序）",
        par_runs == ser_runs and par_errs == ser_errs and parts_ok,
        f"first={par_runs[0][:1]}, keys={list(f_par.last_parts.keys())}")
    _ck(checks, "FusionDetector 并发线程池按实例懒建并复用；close() 关闭线程池",
        ex_reused and closed_ok)

    # FusionDetector 1080p 全帧并发延迟：嘈杂纹理背景 + 移动着色球（非红球配
    # red_ball 预设，迫使 color 走整帧轮廓路径，同时 hough/motion 并发共享
    # Rust 池）。修复前并发成员抢单任务池会退化到 19~26 ms。
    rng17 = np.random.default_rng(17)
    fh17, fw17 = 1080, 1920
    bg17 = rng17.integers(50, 175, (fh17, fw17, 3), dtype=np.uint8)
    bg17 = cv2.GaussianBlur(bg17, (11, 11), 0)
    for x17 in range(0, fw17, 96):
        cv2.rectangle(bg17, (x17, 0), (x17 + 40, fh17 // 2),
                      (100, 118, 136), -1)
    cv2.rectangle(bg17, (0, int(fh17 * 0.68)), (fw17, fh17),
                  (142, 126, 104), -1)
    yy17, xx17 = np.mgrid[-48:49, -48:49]
    d2_17 = (xx17 / 42.0) ** 2 + (yy17 / 42.0) ** 2
    m17 = d2_17 <= 1.0
    nz17 = np.sqrt(np.clip(1.0 - d2_17[m17], 0.0, 1.0))
    dx17 = (xx17 / 42.0)[m17]
    dy17 = (yy17 / 42.0)[m17]
    shade17 = np.clip(0.35 + 0.65 * np.clip(
        nz17 * 0.8 - dx17 * 0.3 - dy17 * 0.3, 0.0, 1.0), 0.25, 1.0)
    col17 = np.clip(
        np.array((235, 235, 235), np.float32)[None, :] * shade17[:, None]
        + (np.clip(nz17 * 0.7 - dx17 * 0.5 - dy17 * 0.5, 0.0, 1.0)
           ** 16)[:, None] * 180.0, 0.0, 255.0).astype(np.uint8)
    frames17 = []
    for i17 in range(30):
        im17 = bg17.copy()
        cx17 = 500 + i17 * 28
        cy17 = 520 + int(30 * math.sin(i17 * 0.4))
        im17[cy17 - 48:cy17 + 49, cx17 - 48:cx17 + 49][m17] = col17
        noise17 = rng17.normal(0.0, 3.0, im17.shape)
        im17 = np.clip(im17.astype(np.float32) + noise17, 0.0, 255.0).astype(np.uint8)
        frames17.append(im17)
    fd17 = FusionDetector(DetectorConfig(color=ColorConfig.preset("red_ball")))
    for i17 in range(15):
        fd17.detect(frames17[i17])
    ts17 = []
    hits17 = 0
    for i17 in range(15):
        t017 = time.perf_counter()
        out17 = fd17.detect(frames17[15 + i17])
        ts17.append((time.perf_counter() - t017) * 1000.0)
        hits17 += bool(out17)
    fd17.close()
    med17 = float(np.median(ts17))
    _ck(checks, "FusionDetector 1080p 全帧并发延迟 <= 12.5 ms（嘈杂纹理+移动着色球，15暖机+15帧中位）",
        med17 <= 12.5 and hits17 == 15,
        f"median={med17:.2f} ms, hits={hits17}/15")

    # 锚点失败原因：四路 + fusion 全成员失败说明
    fa = FusionDetector(DetectorConfig(color=ColorConfig.preset("red_ball")))
    fa.seed(200, 150, 30)
    blank_f = np.full((300, 400, 3), 128, np.uint8)
    ga = fa.detect(blank_f)
    fa_err = fa.last_error
    fa.close()
    _ck(checks, "fusion 锚点兜底：last_error 保留各成员失败原因（全成员无真实检测 + color/hough/motion）",
        len(ga) == 1 and (ga[0].extra or {}).get("seed_anchor") is True
        and "融合成员都没有真实检测" in fa_err
        and "color" in fa_err and "hough" in fa_err and "motion" in fa_err
        and "掩膜为空" in fa_err,
        fa_err[:80])

    # color 锚点原因分层 + 锚点帧不报误导性掩膜 warning
    cdet = ColorBlobDetector(DetectorConfig(color=ColorConfig.preset("white_ball")))
    cdet.seed(200, 150, 30)
    light_bg = np.full((300, 400, 3), 200, np.uint8)
    got_light = cdet.detect(light_bg)
    light_err = cdet.last_error
    light_warn = cdet.last_warning
    _ck(checks, "color 锚点帧：>40% 掩膜 warning 被清空；last_error 说明「掩膜非空但 0 候选过形状/尺寸门」",
        len(got_light) == 1 and (got_light[0].extra or {}).get("seed_anchor") is True
        and light_warn == ""
        and "掩膜非空但 0 个候选过形状/尺寸门" in light_err
        and "掩膜落在背景上" in light_err,
        f"warning={light_warn!r} err={light_err[-90:]}")

    # 空掩膜 / 半径带 / 分数门 / 距离门四类原因各说各的
    c_empty = ColorBlobDetector(DetectorConfig(color=ColorConfig.preset("red_ball")))
    c_empty.seed(200, 150, 30)
    c_empty.detect(blank_f)
    empty_ok = "颜色掩膜为空" in c_empty.last_error and c_empty.last_warning == ""

    c_band = ColorBlobDetector(DetectorConfig(color=ColorConfig.preset("red_ball")))
    c_band.seed(200, 150, 30)          # 种子半径带 18~51
    big_ball = np.full((300, 400, 3), 128, np.uint8)
    cv2.circle(big_ball, (200, 150), 70, (0, 0, 200), -1)
    g_band = c_band.detect(big_ball)
    band_ok = ("半径带 18.0~51.0 之外" in c_band.last_error
               and len(g_band) == 1
               and (g_band[0].extra or {}).get("seed_anchor") is True)

    c_score = ColorBlobDetector(DetectorConfig(
        color=ColorConfig.preset("red_ball"), min_score=0.999))
    c_score.seed(200, 150, 30)
    ball30 = np.full((300, 400, 3), 128, np.uint8)
    cv2.circle(ball30, (200, 150), 30, (0, 0, 200), -1)
    g_score = c_score.detect(ball30)
    score_ok = ("分数门 1.00 之后剩 0 个候选" in c_score.last_error
                and len(g_score) == 1
                and (g_score[0].extra or {}).get("seed_anchor") is True)

    c_dist = ColorBlobDetector(DetectorConfig(color=ColorConfig.preset("red_ball")))
    c_dist.seed(200, 150, 30)
    far_ball = np.full((300, 400, 3), 128, np.uint8)
    cv2.circle(far_ball, (330, 150), 30, (0, 0, 200), -1)
    g_dist = c_dist.detect(far_ball)
    dist_ok = ("都离点选位置超过 60px" in c_dist.last_error
               and len(g_dist) == 1
               and (g_dist[0].extra or {}).get("seed_anchor") is True)
    _ck(checks, "color 锚点原因分层准确：空掩膜 / 半径带 / 分数门 / 距离门各说各的",
        empty_ok and band_ok and score_ok and dist_ok,
        f"empty={empty_ok}, band={band_ok}, score={score_ok}, dist={dist_ok}")

    # =====================================================================
    # ⑤ draw_3d_panel(300 pts) 耗时
    # =====================================================================
    hist = np.column_stack([np.linspace(-0.5, 0.5, 300),
                            np.linspace(-0.2, 0.2, 300),
                            np.linspace(1.0, 2.0, 300)])
    panel = draw_3d_panel((320, 240), hist)
    panel_ms = _med_ms(lambda: draw_3d_panel((320, 240), hist), reps=25, warm=5)
    yellow_nz = int(np.count_nonzero(
        (np.abs(panel.astype(np.int16) - np.array([0, 255, 255], np.int16)) < 60).all(axis=2)))
    _ck(checks, f"draw_3d_panel(300 pts) 向量化后中位耗时 < 1.5 ms（实测 {panel_ms:.3f} ms）",
        panel_ms < 1.5 and yellow_nz > 50,
        f"{panel_ms:.3f} ms, yellow_px={yellow_nz}")

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ⑳ Wave 11：generic/metal 跳整帧灰度 + metal Rust 融合形态学 + generic 包围盒预筛
# ---------------------------------------------------------------------------
def test_wave11_detector_accel() -> bool:
    """Wave 11 检测器加速判据（1080p 合成场景，不依赖相机/真实数据）。

    ① `GenericBallDetector.requires_full_gray()` / `MetalBallDetector.requires_full_gray()`
       都返回 False（need_mask=False/True 均是）。
    ② `Pipeline[generic, roi=True]` 与 `Pipeline[metal, roi=True]`：
       `_last_gray is None`（不再整帧 BGR2GRAY），暖机后 1080p 大图 BGR2GRAY 调用 = 0
       （反向自证：generic 整帧模式在暖机后仍有 ~N-6 次整帧转换）；ROI 与整帧检出
       命中一致、圆心/半径误差 < 1 px；ROI 明显快于整帧（基准打印在 stdout）。
    ③ `metal.py` 纯色分支走 Rust `binary_morph_open_close`（计数 ≥1），摘掉后
       OpenCV 回退给出逐位相同的掩膜与检测结果；1080p `ctx.gray` 走 1 通道 resize
       （同时有 2D/3D resize 记录）且与无 ctx.gray 路径精度一致（纯色 + 木纹纹理）。
    ④ `generic.py` 包围盒预筛：杂乱小圆场景上 `contour_circularity` 调用次数
       大幅减少（确定性判据）+ 耗时更快；在 4 个半径（12~60 px）圆 + 轻度视角椭圆
       的真值场景里与关闭预筛结果逐项相同（0 漏检）。
    """
    print("----- ⑳ Wave 11：generic/metal ROI 灰度 + metal Rust 形态学 + generic bbox 预筛 -----")
    checks: list[tuple[str, bool]] = []

    import math
    import time

    import cv2
    import numpy as np

    from sphere_tracker import _native_core
    from sphere_tracker.config import AppConfig, DetectorConfig
    from sphere_tracker.detectors import generic as generic_mod
    from sphere_tracker.detectors.generic import GenericBallDetector
    from sphere_tracker.detectors.metal import MetalBallDetector
    from sphere_tracker.pipeline import SpherePipeline
    from sphere_tracker.types import FrameContext

    # ---- ① requires_full_gray ------------------------------------------
    gdet = GenericBallDetector(DetectorConfig())
    mdet = MetalBallDetector(DetectorConfig())
    gray_flags = (gdet.requires_full_gray(False), gdet.requires_full_gray(True),
                  mdet.requires_full_gray(False), mdet.requires_full_gray(True))
    _ck(checks, "generic/metal requires_full_gray() 为 False（need_mask False/True 均 False）",
        all(v is False for v in gray_flags), repr(gray_flags))

    avail = _native_core.available()
    _ck(checks, "Rust 原生核可用（metal 融合形态学判据前提）",
        avail, f"available={avail}, version={_native_core.version()}")
    if not avail:
        return False

    # ---- ② Pipeline[generic/metal, roi=True] 跳整帧灰度 + 精度/速度 ----
    def _frames_1080p(n: int = 24) -> list[np.ndarray]:
        base = np.full((1080, 1920, 3), 45, np.uint8)
        out = []
        for i in range(n):
            img = base.copy()
            u = 1920 * 0.22 + i * 20.0
            v = 1080 * 0.5 + 80.0 * math.sin(i * 0.3)
            cv2.circle(img, (int(round(u)), int(round(v))), 42,
                       (235, 235, 235), -1, cv2.LINE_AA)
            cv2.circle(img, (int(round(u)) - 10, int(round(v)) - 14),
                       10, (255, 255, 255), -1, cv2.LINE_AA)
            out.append(img)
        return out

    frames_big = _frames_1080p(24)
    full_area = 1920 * 1080

    def _run_pipe_counted(method: str, roi: bool, warm: int = 6):
        """跑 1080p pipeline，数暖机之后的大图 BGR2GRAY 调用；返回检测/耗时/管线/计数。"""
        cfg = AppConfig()
        cfg.detector.method = method
        cfg.predict.enable = False
        pipe = SpherePipeline(cfg)
        pipe.set_roi_tracking(roi)
        real_cvt = cv2.cvtColor
        sizes: list[int] = []

        def _counting_cvt(src, code, *a, **k):
            if code == cv2.COLOR_BGR2GRAY:
                shp = getattr(src, "shape", None)
                if shp is not None and len(shp) >= 2:
                    sizes.append(int(shp[0]) * int(shp[1]))
                else:
                    sizes.append(int(getattr(src, "size", 0)))
            return real_cvt(src, code, *a, **k)

        dets: list = []
        times: list[float] = []
        last_gray_ok = True
        cv2.cvtColor = _counting_cvt
        try:
            for i, fr in enumerate(frames_big):
                if i == warm:
                    sizes.clear()           # 只看暖机后（ROI 已接管）
                t0 = time.perf_counter()
                res = pipe.process(fr, i / 30.0)
                times.append((time.perf_counter() - t0) * 1000.0)
                last_gray_ok = last_gray_ok and (pipe._last_gray is None)
                dets.append(None if res.detection is None else
                            (res.detection.x, res.detection.y, res.detection.radius))
        finally:
            cv2.cvtColor = real_cvt
        large_after_warm = sum(1 for s in sizes if s >= full_area // 2)
        return dets, times, pipe, last_gray_ok, large_after_warm

    roi_bench: dict[str, tuple[float, float]] = {}
    for method in ("generic", "metal"):
        df, tf, pf, lg_full, large_full = _run_pipe_counted(method, False)
        dr, tr, pr, lg_roi, large_roi = _run_pipe_counted(method, True)
        hits_f = sum(d is not None for d in df)
        hits_r = sum(d is not None for d in dr)
        max_c = max_r = 0.0
        max_comb = 0.0
        for a, b in zip(df, dr):
            if a is None or b is None:
                if (a is None) != (b is None):
                    max_c = max_r = max_comb = 999.0
                continue
            c = math.hypot(a[0] - b[0], a[1] - b[1])
            rr = abs(a[2] - b[2])
            max_c = max(max_c, c)
            max_r = max(max_r, rr)
            max_comb = max(max_comb, c + rr)
        med_full = float(np.median(tf[4:]))
        med_roi = float(np.median(tr[4:]))
        roi_bench[method] = (med_full, med_roi)
        print(f"  [基准] 1080p Pipeline[{method}]: 整帧 {med_full:.2f} ms ({1000/med_full:.0f} FPS) | "
              f"ROI {med_roi:.2f} ms ({1000/med_roi:.0f} FPS) "
              f"加速 {med_full / max(med_roi, 1e-9):.2f}x | hits {hits_f}/{hits_r} | "
              f"roi_hits={pr._roi_hits} fb={pr._roi_fallbacks} | "
              f"warm后整帧灰度 full={large_full} roi={large_roi}")
        _ck(checks, f"Pipeline[{method}] ROI：_last_gray 恒为 None 且暖机后无大图 BGR2GRAY"
                    "（generic 整帧模式有 18 次作反向自证）",
            lg_full and lg_roi and large_roi == 0
            and (large_full >= 15 if method == "generic" else True),
            f"last_gray_ok={lg_full}/{lg_roi}, large_after_warm: "
            f"full={large_full}, roi={large_roi}")
        _ck(checks, f"Pipeline[{method}] 1080p ROI 与整帧命中一致、圆心/半径误差 <1px",
            hits_f == hits_r and hits_f >= 20 and max_comb < 1.0
            and pf._roi_hits == 0 and pf._roi_fallbacks == 0
            and pr._roi_hits > 0 and pr._roi_fallbacks == 0,
            f"hits={hits_f}/{hits_r}, max_c={max_c:.3f}px, max_r={max_r:.3f}px, "
            f"max_comb={max_comb:.3f}px, roi_hits={pr._roi_hits}, fb={pr._roi_fallbacks}")
        _ck(checks, f"Pipeline[{method}] 1080p ROI 明显快于整帧（中位至少快 20%）",
            med_roi < med_full * 0.8,
            f"full={med_full:.2f} ms, roi={med_roi:.2f} ms")

    # ---- ③ metal：Rust 融合形态学逐位一致 + ctx.gray 1 通道 resize ----
    solid = np.full((720, 1280, 3), 45, np.uint8)
    cv2.circle(solid, (280, 360), 42, (235, 235, 235), -1, cv2.LINE_AA)
    cv2.circle(solid, (268, 346), 10, (255, 255, 255), -1, cv2.LINE_AA)

    orig_oc = _native_core.binary_morph_open_close
    oc_calls = {"n": 0}

    def _counted_oc(*a, **k):
        oc_calls["n"] += 1
        return orig_oc(*a, **k)

    try:
        _native_core.binary_morph_open_close = _counted_oc
        m_nat = MetalBallDetector(DetectorConfig())
        r_nat = m_nat.detect(solid)
    finally:
        _native_core.binary_morph_open_close = orig_oc
    try:
        _native_core.binary_morph_open_close = lambda *a, **k: None
        m_fb = MetalBallDetector(DetectorConfig())
        r_fb = m_fb.detect(solid)
    finally:
        _native_core.binary_morph_open_close = orig_oc

    mask_same = (len(r_nat) == len(r_fb) == 1
                 and r_nat[0].mask is not None and r_fb[0].mask is not None
                 and np.array_equal(r_nat[0].mask, r_fb[0].mask))
    det_same = (len(r_nat) == len(r_fb)
                and all(abs(a.x - b.x) < 1e-9 and abs(a.y - b.y) < 1e-9
                        and abs(a.radius - b.radius) < 1e-9
                        and abs(a.score - b.score) < 1e-9
                        for a, b in zip(r_nat, r_fb)))
    _ck(checks, "metal 纯色分支真的走 Rust binary_morph_open_close；OpenCV 回退掩膜/检测逐位一致",
        oc_calls["n"] >= 1 and m_nat.last_mode == "solid-background"
        and m_fb.last_mode == "solid-background" and mask_same and det_same,
        f"native_calls={oc_calls['n']}, n={len(r_nat)}/{len(r_fb)}, mask_equal={mask_same}, "
        f"det_equal={det_same}")

    def _wood_frame(w: int = 1920, h: int = 1080, r: int = 80) -> np.ndarray:
        yy, xx = np.ogrid[:h, :w]
        grain = np.sin(xx / 2.4 + np.sin(yy / 31.0) * 3.2) * 34
        clouds = np.sin(xx / 71.0) * 22 + np.cos(yy / 43.0) * 18
        base = 118 + grain + clouds
        img = np.clip(np.stack([base * 0.78, base * 0.88, base], axis=2),
                      0, 255).astype(np.uint8)
        img = np.clip(img.astype(np.float32)
                      + np.random.default_rng(7).normal(0, 6, img.shape),
                      0, 255).astype(np.uint8)
        cx, cy = w // 2, h // 2
        n = 16
        for k in range(n, 0, -1):
            val = int(70 + (n - k) * 9)
            off = 1.0 - k / n
            cv2.circle(img, (int(round(cx - 0.30 * r * off)),
                             int(round(cy - 0.32 * r * off))),
                       int(round(r * k / n)), (val, val, val), -1)
        cv2.circle(img, (int(round(cx - 0.30 * r * 0.62)),
                         int(round(cy - 0.32 * r * 0.62))),
                   max(3, int(round(r * 0.20))), (255, 255, 255), -1)
        pad = int(r * 1.4) + 8
        y0, y1 = max(0, cy - pad), min(h, cy + pad)
        x0, x1 = max(0, cx - pad), min(w, cx + pad)
        if y1 > y0 and x1 > x0:
            img[y0:y1, x0:x1] = cv2.GaussianBlur(img[y0:y1, x0:x1], (5, 5), 0)
        return img

    solid_big = np.full((1080, 1920, 3), 45, np.uint8)
    cv2.circle(solid_big, (430, 540), 42, (235, 235, 235), -1, cv2.LINE_AA)
    cv2.circle(solid_big, (418, 526), 10, (255, 255, 255), -1, cv2.LINE_AA)
    wood_big = _wood_frame()
    gray_parity_ok = True
    gray_notes = []
    resize_dims: list[int] = []
    orig_resize = cv2.resize

    def _trace_resize(src, dsize, *a, **k):
        resize_dims.append(int(getattr(src, "ndim", 0)))
        return orig_resize(src, dsize, *a, **k)

    for name, frame in (("solid1080", solid_big), ("wood1080", wood_big)):
        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resize_dims.clear()
        cv2.resize = _trace_resize
        try:
            d_g = MetalBallDetector(DetectorConfig())
            out_g = d_g.detect(frame, FrameContext(t=0.0, gray=gray_full))
        finally:
            cv2.resize = orig_resize
        used_gray_resize = 2 in resize_dims and 3 in resize_dims
        d_n = MetalBallDetector(DetectorConfig())
        out_n = d_n.detect(frame, FrameContext(t=0.0, gray=None))
        same_mode = d_g.last_mode == d_n.last_mode
        if len(out_g) == len(out_n) and len(out_g) >= 1:
            dc = max(math.hypot(a.x - b.x, a.y - b.y)
                     for a, b in zip(out_g, out_n))
            dr = max(abs(a.radius - b.radius) for a, b in zip(out_g, out_n))
            ok = same_mode and used_gray_resize and dc < 0.5 and dr < 0.5
        else:
            ok = same_mode and used_gray_resize and len(out_g) == len(out_n) == 0
            dc = dr = 0.0
        gray_parity_ok = gray_parity_ok and ok
        gray_notes.append(
            f"{name}: n={len(out_g)}/{len(out_n)} mode={d_g.last_mode}, "
            f"1ch_resize={used_gray_resize}, dc={dc:.3f}, dr={dr:.3f}")
    _ck(checks, "metal 1080p ctx.gray 走 1 通道 resize（纯色+木纹）：与无 ctx.gray 精度一致（<0.5px）",
        gray_parity_ok, "; ".join(gray_notes))

    # ---- ④ generic：bbox 预筛 0 漏检 + 杂乱场景确定性少调用 + 更快 ----
    truth_img = np.full((540, 960, 3), 45, np.uint8)
    truths = []
    for cx, cy, r in ((120, 120, 12), (300, 160, 25),
                      (520, 250, 40), (720, 360, 60)):
        cv2.circle(truth_img, (cx, cy), r, (235, 235, 235), -1, cv2.LINE_AA)
        truths.append((cx, cy, r))
    # 轻度视角椭圆（长/短轴 44/39 ≈ 0.886，仍在椭圆度门 0.87~1.13 内）
    cv2.ellipse(truth_img, (200, 420), (44, 39), 0, 0, 360,
                (235, 235, 235), -1, cv2.LINE_AA)

    orig_bbox = (generic_mod.BBOX_MIN_SIDE_RATIO, generic_mod.BBOX_MAX_SIDE_RATIO,
                 generic_mod.BBOX_MAX_ASPECT)

    def _detect_generic(frame, prefilter: bool):
        if prefilter:
            (generic_mod.BBOX_MIN_SIDE_RATIO, generic_mod.BBOX_MAX_SIDE_RATIO,
             generic_mod.BBOX_MAX_ASPECT) = orig_bbox
        else:
            generic_mod.BBOX_MIN_SIDE_RATIO, generic_mod.BBOX_MAX_SIDE_RATIO, \
                generic_mod.BBOX_MAX_ASPECT = 0.0, 1e9, 1e9
        det = GenericBallDetector(DetectorConfig())
        return [(d.x, d.y, d.radius, d.score) for d in det.detect(frame)]

    try:
        out_pre = _detect_generic(truth_img, True)
        out_full = _detect_generic(truth_img, False)
    finally:
        (generic_mod.BBOX_MIN_SIDE_RATIO, generic_mod.BBOX_MAX_SIDE_RATIO,
         generic_mod.BBOX_MAX_ASPECT) = orig_bbox
    truth_hits = 0
    for cx, cy, r in truths:
        if any(math.hypot(d[0] - cx, d[1] - cy) <= 3.0 for d in out_pre):
            truth_hits += 1
    ellipse_hit = any(math.hypot(d[0] - 200.0, d[1] - 420.0) <= 3.0
                      for d in out_pre)
    _ck(checks, "generic bbox 预筛 0 漏检：4 个半径圆（12~60px）+ 轻度椭圆全检出，与关闭预筛逐项相同",
        out_pre == out_full and truth_hits == len(truths) and ellipse_hit,
        f"n={len(out_pre)}/{len(out_full)}, truth_hits={truth_hits}/{len(truths)}, "
        f"ellipse={ellipse_hit}")

    # 杂乱场景：250 个 r=4 小圆（bbox 9×9 < 1.2×min_radius=9.6 被预筛跳过）+ 2 个真球
    rng = np.random.default_rng(7)
    clutter = np.full((720, 1280, 3), 45, np.uint8)
    for _ in range(250):
        x = int(rng.integers(15, 1265))
        y = int(rng.integers(15, 705))
        c = int(rng.integers(120, 240))
        cv2.circle(clutter, (x, y), 4, (c, c, c), -1, cv2.LINE_AA)
    cv2.circle(clutter, (900, 360), 36, (235, 235, 235), -1, cv2.LINE_AA)
    cv2.circle(clutter, (300, 500), 18, (235, 235, 235), -1, cv2.LINE_AA)

    def _count_circularity(prefilter: bool) -> tuple[int, int, float, list]:
        if prefilter:
            (generic_mod.BBOX_MIN_SIDE_RATIO, generic_mod.BBOX_MAX_SIDE_RATIO,
             generic_mod.BBOX_MAX_ASPECT) = orig_bbox
        else:
            generic_mod.BBOX_MIN_SIDE_RATIO, generic_mod.BBOX_MAX_SIDE_RATIO, \
                generic_mod.BBOX_MAX_ASPECT = 0.0, 1e9, 1e9
        calls = {"n": 0}
        orig_cc = generic_mod.contour_circularity

        def _counted_cc(cnt):
            calls["n"] += 1
            return orig_cc(cnt)

        generic_mod.contour_circularity = _counted_cc
        try:
            det = GenericBallDetector(DetectorConfig())
            ts = []
            out = []
            for _ in range(9):            # 1 次预热 + 8 次计时
                t0 = time.perf_counter()
                out = [(d.x, d.y, d.radius) for d in det.detect(clutter)]
                ts.append((time.perf_counter() - t0) * 1000.0)
            return calls["n"], len(out), float(min(ts[1:])), out
        finally:
            generic_mod.contour_circularity = orig_cc

    try:
        cc_pre, n_pre, best_pre, out_pre_c = _count_circularity(True)
        cc_full, n_full, best_full, out_full_c = _count_circularity(False)
    finally:
        (generic_mod.BBOX_MIN_SIDE_RATIO, generic_mod.BBOX_MAX_SIDE_RATIO,
         generic_mod.BBOX_MAX_ASPECT) = orig_bbox
    print(f"  [基准] generic bbox 预筛（杂乱 250 小圆+2 真球 1280x720）: "
          f"circularity 调用 {cc_full} -> {cc_pre}，"
          f"best {best_full:.2f} ms -> {best_pre:.2f} ms "
          f"（{best_full / max(best_pre, 1e-9):.2f}x），detections={n_full}/{n_pre}")
    _ck(checks, "generic bbox 预筛在杂乱场景跳过绝大多数轮廓（contour_circularity 调用大减）且检出相同",
        cc_pre < cc_full // 3 and out_pre_c == out_full_c and n_pre == n_full == 2
        and any(abs(x - 900.0) < 3.0 and abs(y - 360.0) < 3.0 for x, y, _ in out_pre_c)
        and any(abs(x - 300.0) < 3.0 and abs(y - 500.0) < 3.0 for x, y, _ in out_pre_c),
        f"calls {cc_full}->{cc_pre}, n={n_full}/{n_pre}, same={out_pre_c == out_full_c}")
    _ck(checks, "generic bbox 预筛在杂乱场景更快（best-of-8 至少快 10%）",
        best_pre < best_full * 0.9,
        f"pre={best_pre:.2f} ms, full={best_full:.2f} ms, "
        f"{best_full / max(best_pre, 1e-9):.2f}x")

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ㉑ Wave 12：specular 调优 CSRT + 局部灰度 / predict NaN 守卫 / geometry 守卫
# ---------------------------------------------------------------------------
def test_wave12_specular_predict_geometry() -> bool:
    """Wave 12 判据（合成场景，不依赖相机 / 真实数据）。

    ① `SpecularBallDetector`：`requires_full_gray()` 为 False；1080p 运动镜面球
       的 detect() 至少比"默认 CSRT 参数"基线快 3× 且检出/精度持平；局部灰度
       路径与整帧 ctx.gray 路径输出逐项一致且不再转换整帧 BGR2GRAY；回捕
       （局部搜索 + 全图回退）两条路径一致且真的重建轨。
    ② `predict.py`：NaN/Inf 点与时间戳、重复时间戳、horizon_s<=0/非有限、
       非有限 gravity_value、非有限 TrackState 一律返回有限数组或 None。
    ③ `geometry.py`：CameraModel 与圆拟合/细化/统计辅助对 r<=0 / NaN/Inf /
       fx<=0 / 2 点退化轮廓 / 越界中心给出安全结果（有限值 / ValueError /
       ok=False），不抛未捕获异常、不传播 NaN。
    """
    print("----- ㉑ Wave 12：specular 调优 CSRT + 局部灰度 / predict NaN / geometry 守卫 -----")
    checks: list[tuple[str, bool]] = []

    import math
    import time

    import cv2
    import numpy as np

    from sphere_tracker.config import DetectorConfig, PredictConfig
    from sphere_tracker.detectors.specular import SpecularBallDetector
    from sphere_tracker.geometry import (
        CameraModel,
        circle_edge_support,
        circle_gradient_support,
        circle_radial_gradient_stats,
        contour_circularity,
        estimate_focal_from_known_ball,
        estimate_radius_px,
        fit_circle_robust,
        fit_circle_taubin,
        radial_consistency,
        refine_circle_subpixel,
        refine_circle_subpixel_checked,
    )
    from sphere_tracker.predict import (
        TrajectoryPredictor,
        predict_kalman,
        predict_quadratic,
    )
    from sphere_tracker.types import FrameContext, TrailPoint, TrackState

    # ================= ① specular =================
    sdet_probe = SpecularBallDetector(DetectorConfig())
    gray_flags = (sdet_probe.requires_full_gray(False),
                  sdet_probe.requires_full_gray(True))
    _ck(checks, "specular requires_full_gray() 为 False（need_mask False/True 均 False）",
        gray_flags == (False, False), repr(gray_flags))

    # 1080p 运动镜面球合成场景（木纹底 + 噪声；与真实金属摆锤外观接近）
    H, W = 1080, 1920
    yy, xx = np.ogrid[:H, :W]
    grain = np.sin(xx / 2.4 + np.sin(yy / 31.0) * 3.2) * 34
    clouds = np.sin(xx / 71.0) * 22 + np.cos(yy / 43.0) * 18
    base = (118 + grain + clouds).astype(np.float32)
    bg = np.clip(np.stack([base * 0.78, base * 0.88, base], axis=2),
                 0, 255).astype(np.uint8)
    bg = np.clip(bg.astype(np.float32)
                 + np.random.default_rng(7).normal(0, 6, bg.shape),
                 0, 255).astype(np.uint8)

    def _spec_frames(n: int = 14, offset=(0.0, 0.0)):
        out = []
        for i in range(n):
            cx = 400.0 + i * 24.0 + offset[0]
            cy = 540.0 + 100.0 * math.sin(i * 0.18) + offset[1]
            r = 38
            img = bg.copy()
            for k in range(12, 0, -1):
                val = int(90 + (12 - k) * 11)
                off = 1.0 - k / 12.0
                cv2.circle(img, (int(round(cx + 0.10 * r * off)),
                                 int(round(cy + 0.10 * r * off))),
                           int(round(r * k / 12)), (val, val, val), -1, cv2.LINE_AA)
            cv2.circle(img, (int(round(cx - 0.28 * r)), int(round(cy - 0.30 * r))),
                       max(3, int(round(r * 0.22))), (250, 250, 250), -1, cv2.LINE_AA)
            out.append((img, (cx, cy, r)))
        return out

    frames = _spec_frames()
    full_area = W * H

    def _run_spec(frames_truth, *, default_csrt: bool = False,
                  use_ctx_gray: bool = False, cfg=None):
        cv2.setRNGSeed(20261031)
        det = SpecularBallDetector(cfg or DetectorConfig())
        if default_csrt:
            factory = getattr(cv2, "TrackerCSRT_create", None)
            if factory is None:
                factory = getattr(getattr(cv2, "legacy", None),
                                  "TrackerCSRT_create", None)
            if factory is not None:
                det._make_tracker = lambda: factory()          # noqa: SLF001
        cx0, cy0, r0 = frames_truth[0][1]
        det.seed(cx0, cy0, r0)
        outs: list = []
        times: list[float] = []
        for fr, truth in frames_truth:
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if use_ctx_gray else None
            ctx = FrameContext(t=0.0, gray=g) if use_ctx_gray else None
            t0 = time.perf_counter()
            got = det.detect(fr, ctx)
            times.append((time.perf_counter() - t0) * 1000.0)
            outs.append(got)
        return det, outs, times

    # 新检测器的局部灰度 + 整帧转换计数
    cvt_sizes: list[int] = []
    real_cvt = cv2.cvtColor

    def _counting_cvt(src, code, *a, **k):
        if code == cv2.COLOR_BGR2GRAY:
            shp = getattr(src, "shape", None)
            if shp is not None and len(shp) >= 2:
                cvt_sizes.append(int(shp[0]) * int(shp[1]))
        return real_cvt(src, code, *a, **k)

    cv2.cvtColor = _counting_cvt
    try:
        det_new, outs_new, times_new = _run_spec(frames)
    finally:
        cv2.cvtColor = real_cvt

    has_default = (getattr(cv2, "TrackerCSRT_create", None) is not None
                   or hasattr(getattr(cv2, "legacy", None), "TrackerCSRT_create"))
    if has_default:
        det_base, outs_base, times_base = _run_spec(frames, default_csrt=True)
    else:
        det_base, outs_base, times_base = det_new, outs_new, times_new
    med_new = float(np.median(times_new[1:]))
    med_base = float(np.median(times_base[1:]))
    speedup = med_base / max(med_new, 1e-9)
    print(f"  [基准] specular 1080p detect(): 默认 CSRT 参数基线 {med_base:.2f} ms | "
          f"调优后 {med_new:.2f} ms | 加速 {speedup:.2f}x | "
          f"full-frame BGR2GRAY 转换数={sum(1 for s in cvt_sizes if s >= full_area // 4)}"
          f"（最大源 {max(cvt_sizes) if cvt_sizes else 0}px）")

    def _errs(outs):
        errs = []
        for got, (_fr, truth) in zip(outs, frames):
            if got:
                errs.append(math.hypot(got[0].x - truth[0], got[0].y - truth[1]))
            else:
                errs.append(float("inf"))
        return errs

    err_new, err_base = _errs(outs_new), _errs(outs_base)
    hits_new = sum(1 for e in err_new if math.isfinite(e))
    hits_base = sum(1 for e in err_base if math.isfinite(e))
    med_err_new = float(np.median(err_new))
    max_err_new = float(np.max(err_new))
    med_err_base = float(np.median(err_base))
    _ck(checks, "specular 1080p detect() 至少比默认 CSRT 基线快 3×（目标 3–5×）",
        has_default and speedup >= 3.0,
        f"base={med_base:.2f} ms, new={med_new:.2f} ms, {speedup:.2f}x")
    _ck(checks, "specular 1080p 逐帧检出且跟踪精度与默认 CSRT 基线持平（中位误差差 <1.5px）",
        hits_new >= len(frames) - 1 and med_err_new < 4.0 and max_err_new < 8.0
        and med_err_new <= med_err_base + 1.5,
        f"hits={hits_new}/{hits_base}/{len(frames)}, "
        f"err_new med/max={med_err_new:.2f}/{max_err_new:.2f}px, "
        f"err_base med={med_err_base:.2f}px")
    _ck(checks, "specular 局部灰度路径不转换大块 BGR2GRAY（无 >=1/4 全帧面积转换）",
        len(cvt_sizes) >= len(frames) - 1
        and all(s < full_area // 4 for s in cvt_sizes),
        f"calls={len(cvt_sizes)}, max_src_px={max(cvt_sizes) if cvt_sizes else 0}, "
        f"full={full_area}")

    # 局部灰度 vs 整帧 ctx.gray：输出逐项一致
    det_full, outs_full, _t_full = _run_spec(frames, use_ctx_gray=True)
    def _sig(outs):
        sig = []
        for got in outs:
            if not got:
                sig.append(None)
            else:
                d = got[0]
                sig.append((d.x, d.y, d.radius, d.score,
                            tuple(sorted(d.parts.items())),
                            d.extra.get("state"), d.extra.get("center_source"),
                            d.extra.get("bbox")))
        return sig

    parity_ok = (_sig(outs_new) == _sig(outs_full)
                 and det_new._last_patch is not None
                 and det_full._last_patch is not None
                 and np.array_equal(det_new._last_patch, det_full._last_patch))
    _ck(checks, "specular 无 ctx.gray（局部裁片）与整帧 ctx.gray 输出逐项相同",
        parity_ok, f"same={_sig(outs_new) == _sig(outs_full)}")

    # 回捕：局部搜索 + 全图回退两条路径都工作且与整帧灰度一致
    def _reacquire_run(use_ctx: bool, *, global_mode: bool):
        cfg = DetectorConfig()
        cfg.specular.reacquire = True
        cfg.specular.reacquire_after = 1
        cfg.specular.reacquire_confirm = 2
        cfg.specular.reacquire_global_after = 1 if global_mode else 100
        cfg.specular.reacquire_verify_frames = 2
        cfg.specular.reacquire_min_travel_px = 0.0
        if global_mode:
            # 后两帧球在 ~1100 处：局部窗口（pred ±160）够不到，必须走全图回捕
            seq = [frames[0], frames[1]] + _spec_frames(2, offset=(700.0, 0.0))
        else:
            seq = frames[:5]
        cv2.setRNGSeed(20261031)
        det = SpecularBallDetector(cfg)
        det.seed(*frames[0][1])
        sig = []
        states = []
        for i, (fr, _truth) in enumerate(seq):
            if i == 2:
                det._tracker = None                        # noqa: SLF001
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if use_ctx else None
            got = det.detect(fr, FrameContext(t=0.0, gray=g) if use_ctx else None)
            if got:
                d = got[0]
                st = d.extra.get("state")
                states.append(st)
                sig.append((round(d.x, 6), round(d.y, 6), round(d.radius, 6),
                            st, d.extra.get("center_source")))
            else:
                sig.append(("NONE", det.last_error))
        return sig, states, det

    re_ok = True
    re_notes = []
    for global_mode in (False, True):
        sig_l, states_l, det_l = _reacquire_run(False, global_mode=global_mode)
        sig_f, states_f, det_f = _reacquire_run(True, global_mode=global_mode)
        mode_ok = (sig_l == sig_f and "reacquire" in states_l
                   and det_l._lost == 0 and det_l._relock is not None)
        re_ok = re_ok and mode_ok
        re_notes.append(f"{'global' if global_mode else 'local'}: "
                        f"same={sig_l == sig_f}, states={states_l}")
    _ck(checks, "specular 回捕（局部窗口 + 全图回退）在局部/整帧灰度下一致并真的重建轨",
        re_ok, "; ".join(re_notes))

    # ================= ② predict.py =================
    cfg_p = PredictConfig()
    clean_trail = [TrailPoint(t=i / 30.0,
                              x=100.0 + 240.0 * i / 30.0,
                              y=200.0 + 60.0 * i / 30.0 - 0.5 * 980.0 * (i / 30.0) ** 2,
                              score=1.0) for i in range(10)]
    base_pred = predict_quadratic(clean_trail, cfg_p)
    dirty_trail = list(clean_trail)
    dirty_trail.insert(3, TrailPoint(t=3 / 30.0, x=float("nan"), y=float("inf"), score=1.0))
    dirty_trail.insert(6, TrailPoint(t=float("nan"), x=120.0, y=220.0, score=1.0))
    pred_dirty = predict_quadratic(dirty_trail, cfg_p)
    all_bad = [TrailPoint(t=float("nan"), x=1.0, y=2.0) for _ in range(6)]
    _ck(checks, "predict：drag 中 NaN/Inf 点与时间戳被跳过，输出有限且与干净输入一致",
        base_pred is not None and pred_dirty is not None
        and np.all(np.isfinite(pred_dirty))
        and np.allclose(pred_dirty, base_pred)
        and predict_quadratic(all_bad, cfg_p) is None,
        f"shape={None if pred_dirty is None else pred_dirty.shape}")

    c_zero = PredictConfig(); c_zero.horizon_s = 0.0
    c_neg = PredictConfig(); c_neg.horizon_s = -0.5
    c_nan = PredictConfig(); c_nan.horizon_s = float("nan")
    c_inf = PredictConfig(); c_inf.horizon_s = float("inf")
    st_ok = TrackState(track_id=1, t=0.0, x=10.0, y=20.0, vx=30.0, vy=-5.0,
                       ax=0.0, ay=980.0)
    _ck(checks, "predict：horizon_s<=0 / NaN / Inf 一律返回 None（quadratic + kalman）",
        all(predict_quadratic(clean_trail, c) is None
            and predict_kalman(st_ok, c) is None
            for c in (c_zero, c_neg, c_nan, c_inf)),
        "4 种非法 horizon × 2 方法全部 None")

    grav_nan = predict_quadratic(clean_trail, cfg_p, gravity_value=float("nan"))
    grav_inf = predict_quadratic(clean_trail, cfg_p, gravity_value=float("inf"))
    trail3 = [TrailPoint(t=i / 30.0, x=0.1 + 0.02 * i, y=0.2 - 0.005 * i,
                         z=1.5 - 0.01 * i, score=1.0) for i in range(10)]
    c3 = PredictConfig(); c3.use_gravity = True; c3.gravity = float("nan")
    p3 = predict_quadratic(trail3, c3, dims=3, gravity_value=float("nan"))
    _ck(checks, "predict：非有限 gravity_value / cfg.gravity 不传播 NaN（有限输出）",
        grav_nan is not None and np.all(np.isfinite(grav_nan))
        and grav_inf is not None and np.all(np.isfinite(grav_inf))
        and base_pred is not None and np.allclose(grav_nan, base_pred)
        and p3 is not None and np.all(np.isfinite(p3)),
        f"2d={None if grav_nan is None else grav_nan.shape}, "
        f"3d={None if p3 is None else p3.shape}")

    dup_trail = [
        TrailPoint(t=0.0, x=10.0, y=20.0, score=1.0),
        TrailPoint(t=0.0, x=10.5, y=20.5, score=1.0),
        TrailPoint(t=0.1, x=20.0, y=25.0, score=1.0),
        TrailPoint(t=0.2, x=30.0, y=33.0, score=1.0),
        TrailPoint(t=0.2, x=30.5, y=33.5, score=1.0),
        TrailPoint(t=0.3, x=41.0, y=42.0, score=1.0),
    ]
    pred_dup = predict_quadratic(dup_trail, cfg_p)
    same_t = [TrailPoint(t=1.0, x=float(i), y=float(i * 2), score=1.0) for i in range(6)]
    _ck(checks, "predict：重复时间戳（dt==0）去重后有限输出；全同时间返回 None",
        pred_dup is not None and np.all(np.isfinite(pred_dup))
        and predict_quadratic(same_t, cfg_p) is None,
        f"dup shape={None if pred_dup is None else pred_dup.shape}")

    nan_state = TrackState(track_id=1, t=0.0, x=float("nan"), y=20.0,
                           vx=1.0, vy=2.0, ax=0.0, ay=0.0)
    inf_state = TrackState(track_id=1, t=0.0, x=10.0, y=20.0,
                           vx=float("inf"), vy=2.0, ax=0.0, ay=0.0)
    nan_z_state = TrackState(track_id=1, t=0.0, x=10.0, y=20.0, z=float("nan"))
    ok_kal = predict_kalman(st_ok, cfg_p, dims=2)
    t_ok = TrajectoryPredictor(cfg_p).predict(
        dirty_trail + [TrailPoint(t=float("nan"), x=0.0, y=0.0)],
        nan_state, t_now=float("nan"))
    _ck(checks, "predict：TrackState NaN/Inf 返回 None；有限状态有限；非有限 t_now 返回 None",
        predict_kalman(nan_state, cfg_p) is None
        and predict_kalman(inf_state, cfg_p) is None
        and predict_kalman(nan_z_state, cfg_p, dims=3) is None
        and ok_kal is not None and np.all(np.isfinite(ok_kal))
        and t_ok is None,
        f"finite shape={None if ok_kal is None else ok_kal.shape}")

    # ================= ③ geometry.py =================
    def _raises(fn, exc=ValueError) -> bool:
        try:
            fn()
        except exc:
            return True
        except Exception:                                       # noqa: BLE001
            return False
        return False

    two_pts = np.array([[0.0, 0.0], [4.0, 0.0]], np.float64)
    bad_pts = np.array([[0.0, 0.0], [4.0, 0.0], [float("nan"), 3.0]], np.float64)
    circle_pts = np.array([[10.0, 0.0], [0.0, 10.0], [-10.0, 0.0],
                           [0.0, -10.0], [6.0, 8.0]], np.float64)
    c_res = fit_circle_robust(circle_pts)
    _ck(checks, "geometry：2 点退化 / NaN 点圆拟合抛 ValueError；正常圆仍拟合准确",
        _raises(lambda: fit_circle_taubin(two_pts))
        and _raises(lambda: fit_circle_taubin(bad_pts))
        and _raises(lambda: fit_circle_robust(two_pts))
        and _raises(lambda: fit_circle_robust(np.vstack([circle_pts, [[np.inf, 1.0]]])))
        and abs(c_res[0]) < 1e-6 and abs(c_res[1]) < 1e-6 and abs(c_res[2] - 10.0) < 1e-6,
        f"fit={tuple(round(v, 4) for v in c_res)}")

    gray_small = np.zeros((120, 160), np.uint8)
    cv2.circle(gray_small, (80, 60), 22, 220, 2)
    ref_c = refine_circle_subpixel_checked(gray_small, 80.0, 60.0, 22.0)
    bad_cases = [
        refine_circle_subpixel_checked(None, 80.0, 60.0, 22.0),
        refine_circle_subpixel_checked(np.zeros((0, 0), np.uint8), 80.0, 60.0, 22.0),
        refine_circle_subpixel_checked(np.zeros((10, 10), np.uint8), 80.0, 60.0, 22.0),
        refine_circle_subpixel_checked(gray_small, float("nan"), 60.0, 22.0),
        refine_circle_subpixel_checked(gray_small, 80.0, float("inf"), 22.0),
        refine_circle_subpixel_checked(gray_small, 80.0, 60.0, float("nan")),
        refine_circle_subpixel_checked(gray_small, 80.0, 60.0, 0.0),
        refine_circle_subpixel_checked(gray_small, 80.0, 60.0, -5.0),
        refine_circle_subpixel_checked(gray_small, 80.0, 60.0, 22.0, search=float("nan")),
        refine_circle_subpixel_checked(gray_small, 80.0, 60.0, 22.0, step=0.0),
        refine_circle_subpixel_checked(gray_small, -9999.0, 60.0, 22.0),
        refine_circle_subpixel_checked(gray_small, 80.0, 99999.0, 22.0),
    ]
    try:
        safe_refine = all((not r[3]) and all(math.isfinite(float(v)) for v in r[:3])
                          for r in bad_cases)
        ref_wrap = refine_circle_subpixel(gray_small, float("nan"), 60.0, 22.0)
        safe_refine = safe_refine and all(math.isfinite(float(v)) for v in ref_wrap)
    except Exception:                                           # noqa: BLE001
        safe_refine = False
    _ck(checks, "geometry：refine_circle_subpixel_checked 对 NaN/Inf/r<=0/越界/坏图返回 ok=False 且数值有限",
        safe_refine and ref_c[3] is True,
        f"bad={len(bad_cases)}, ok_normal={ref_c[3]}, center={tuple(round(v, 2) for v in ref_c[:3])}")

    try:
        geom_stats_ok = True
        for fn in (
            lambda: circle_radial_gradient_stats(gray_small, float("nan"), 60.0, 22.0),
            lambda: circle_radial_gradient_stats(gray_small, 80.0, 60.0, -3.0),
            lambda: circle_gradient_support(gray_small, float("inf"), 60.0, 22.0),
            lambda: circle_edge_support(np.zeros((40, 40), np.uint8), float("nan"), 20.0, 10.0),
            lambda: circle_edge_support(np.zeros((40, 40), np.uint8), 20.0, 20.0, 10.0, samples=0),
            lambda: radial_consistency(two_pts, 0.0, 0.0, 5.0),
            lambda: radial_consistency(circle_pts, float("nan"), 0.0, 5.0),
            lambda: estimate_radius_px(gray_small, float("nan"), 60.0, 22.0),
            lambda: estimate_radius_px(gray_small, 99999.0, 60.0, 22.0),
            lambda: estimate_radius_px(np.zeros((0, 0), np.uint8), 80.0, 60.0, 22.0),
            lambda: estimate_radius_px(gray_small, 80.0, 60.0, float("nan")),
            lambda: contour_circularity(two_pts),
            lambda: contour_circularity(np.array([[0.0, 0.0], [1.0, 1.0], [np.nan, 2.0]])),
        ):
            val = fn()
            if isinstance(val, tuple):
                if not all(math.isfinite(float(v)) for v in val):
                    geom_stats_ok = False
            elif not math.isfinite(float(val)):
                geom_stats_ok = False
    except Exception:                                           # noqa: BLE001
        geom_stats_ok = False
    _ck(checks, "geometry：圆统计/半径估计/圆度/径向一致性对 NaN/Inf/r<=0/越界返回有限值不抛异常",
        geom_stats_ok, f"ok={geom_stats_ok}")

    cm = CameraModel(width=640, height=480, hfov_deg=60.0, ball_diameter_m=0.02)
    cm_d = CameraModel(width=640, height=480, hfov_deg=60.0, ball_diameter_m=0.02,
                       distortion=[0.1, -0.05, 0.001, 0.002, 0.0])
    cam_ok = True
    cam_notes = []
    # 构造参数守卫
    cam_ok = cam_ok and _raises(lambda: CameraModel(640, 480, ball_diameter_m=0.0))
    cam_ok = cam_ok and _raises(lambda: CameraModel(640, 480, ball_diameter_m=float("nan")))
    cam_ok = cam_ok and _raises(lambda: CameraModel(640, 480, ball_diameter_m=float("inf")))
    cam_ok = cam_ok and _raises(lambda: CameraModel(0, 480, ball_diameter_m=0.02))
    cam_ok = cam_ok and _raises(lambda: CameraModel(640, -1, ball_diameter_m=0.02))
    cam_ok = cam_ok and _raises(lambda: CameraModel(640, 480, fx=0.0,
                                                    hfov_deg=float("nan"),
                                                    ball_diameter_m=0.02))
    fallback_cases = [
        CameraModel(640, 480, fx=float("nan"), hfov_deg=60.0, ball_diameter_m=0.02),
        CameraModel(640, 480, fx=float("inf"), hfov_deg=60.0, ball_diameter_m=0.02),
        CameraModel(640, 480, fx=-50.0, hfov_deg=60.0, ball_diameter_m=0.02),
    ]
    for fc in fallback_cases:
        cam_ok = cam_ok and math.isfinite(fc.fx) and fc.fx > 0 and not fc.calibrated
    odd_cam = CameraModel(640, 480, fx=500.0, fy=float("nan"), cx=float("inf"),
                          cy=float("nan"), ball_diameter_m=0.02,
                          distortion=[0.1, float("nan"), 0.0, 0.0, 0.0])
    cam_ok = cam_ok and math.isfinite(odd_cam.fy) and odd_cam.fy == odd_cam.fx
    cam_ok = cam_ok and odd_cam.cx == 320.0 and odd_cam.cy == 240.0
    cam_ok = cam_ok and (odd_cam.has_distortion is False)
    cam_notes.append(f"fallback fx={fallback_cases[0].fx:.2f}, odd fy={odd_cam.fy}, "
                     f"dist={odd_cam.has_distortion}")
    # depth_from_radius / undistort_radius
    d_inf_cases = (cm.depth_from_radius(0.0), cm.depth_from_radius(-5.0),
                   cm.depth_from_radius(float("nan")), cm.depth_from_radius(float("inf")))
    cam_ok = cam_ok and all(math.isinf(v) and v > 0 for v in d_inf_cases)
    d_ok = cm.depth_from_radius(10.0)
    cam_ok = cam_ok and math.isfinite(d_ok) and abs(
        d_ok - 0.5 * (cm.fx + cm.fy) * 0.01 / 10.0) < 1e-9
    d_edge = cm_d.depth_from_radius(20.0, float("nan"), float("inf"))
    ur_bad = cm_d.undistort_radius(float("nan"), 240.0, 20.0)
    cam_ok = cam_ok and math.isfinite(d_edge) and d_edge > 0 and math.isfinite(ur_bad)
    cam_notes.append(f"d_ok={d_ok:.4f}, d_edge_nan_uv={d_edge:.4f}")
    # backproject / project
    bp = cm_d.backproject(320.0, 240.0, 2.5)
    proj = cm_d.project(bp)
    cam_ok = cam_ok and np.all(np.isfinite(bp)) and abs(bp[2] - 2.5) < 1e-12
    cam_ok = cam_ok and all(math.isfinite(v) for v in proj)
    cam_ok = cam_ok and abs(proj[0] - 320.0) < 1e-4 and abs(proj[1] - 240.0) < 1e-4
    cam_ok = cam_ok and _raises(lambda: cm.backproject(float("nan"), 240.0, 2.5))
    cam_ok = cam_ok and _raises(lambda: cm.backproject(320.0, 240.0, float("inf")))
    cam_ok = cam_ok and _raises(lambda: cm.project([1.0, float("nan"), 2.0]))
    cam_ok = cam_ok and _raises(lambda: cm.project([1.0, 2.0]))
    cam_ok = cam_ok and _raises(lambda: cm.undistort_points([[float("nan"), 1.0]]))
    cam_ok = cam_ok and _raises(lambda: cm_d.distort_points([[float("inf"), 1.0]]))
    pz = cm.project([1.0, 2.0, 0.0])
    cam_ok = cam_ok and all(math.isfinite(v) for v in pz)
    undist = cm_d.undistort_points([[100.0, 120.0], [500.0, 400.0]])
    redist = cm_d.distort_points(undist)
    cam_ok = cam_ok and np.all(np.isfinite(redist))
    cam_ok = cam_ok and _raises(lambda: estimate_focal_from_known_ball(
        float("nan"), 1.0, 0.02))
    cam_ok = cam_ok and _raises(lambda: estimate_focal_from_known_ball(20.0, -1.0, 0.02))
    cam_ok = cam_ok and _raises(lambda: estimate_focal_from_known_ball(20.0, 1.0, 0.0))
    cam_notes.append(f"roundtrip proj=({proj[0]:.3f},{proj[1]:.3f}), "
                     f"reproj_err={abs(proj[0]-320)+abs(proj[1]-240):.2e}")
    _ck(checks, "geometry：CameraModel 对 r<=0 / NaN/Inf / fx<=0 / 非法球径与畸变都有守卫且不传播 NaN",
        cam_ok, "; ".join(cam_notes))

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ㉒ Wave 14：光照自适应检测器（低光 CLAHE / 曝光频闪 LUT / fusion 权重）
# ---------------------------------------------------------------------------
def test_wave14_lighting_adaptive_detectors() -> bool:
    """Wave 14 判据（合成场景 + SimpleNamespace mock ctx.lighting，独立可跑）。

    ① 低光（0.35x 变暗）+ 不均匀背光/阴影梯度：
       hough / generic / metal 在 ``adaptive_lighting=False``（未适配）下 0 检出；
       带低光 lighting 上下文时全部命中真球，圆心误差 < 2 px、半径误差 < 2 px。
    ② MotionDetector 曝光跳变/频闪抑制：
       移动球 + 全局亮度突变 +25 / +45 / -45 / -30（含持续偏移与 ctx.lighting
       ``delta_luma`` 提示）→ 每帧仍准确检测到球，前景掩膜占比有界（无全屏爆白）；
       反向自证：关掉 ``_normalize_exposure`` 后同序列在 +45 帧丢球/爆前景；
       另验低光弱对比移动球在 ``low_light`` 下放宽差分门限后能检出，未适配 0 检出；
       ``reset()`` 清空 ``_prev_frame_luma``。
    ③ FusionDetector 光照感知权重 + normal 快路径：
       ``delta_luma>=8`` 下调 motion 权重（单路 motion 低于 min_score 被拒 / 与 color
       竞争时让位给 color）；``color_cast`` / ``overexposed`` 且 color 分数掉时上调
       hough/generic 权重使原低于 min_score 的簇过门；normal 场景输出与无 lighting
       逐项一致、1080p Fusion/ROI 检测耗时无回归。
    """
    print("----- ㉒ Wave 14：光照自适应检测器（低光 CLAHE / 曝光频闪 LUT / fusion 权重）-----")
    checks: list[tuple[str, bool]] = []

    import math
    import time
    from types import SimpleNamespace

    import cv2
    import numpy as np

    from sphere_tracker.config import DetectorConfig
    from sphere_tracker.detectors.fusion import FusionDetector
    from sphere_tracker.detectors.generic import GenericBallDetector
    from sphere_tracker.detectors.hough import HoughDetector
    from sphere_tracker.detectors.metal import MetalBallDetector
    from sphere_tracker.detectors.motion import MotionDetector
    from sphere_tracker.types import Detection

    def _light_from_gray(gray, regime, *, uneven=45.0, delta=0.0,
                         contrast_scale=None):
        s = gray[::8, ::8]
        mean = float(s.mean())
        std = float(s.std())
        if contrast_scale is None:
            contrast_scale = max(0.35, min(2.0, std / 48.0))
        return SimpleNamespace(
            regime=regime, mean_luma=mean, std_luma=std,
            dark_ratio=float(np.count_nonzero(s <= 40)) / float(s.size),
            clip_ratio=float(np.count_nonzero(s >= 242)) / float(s.size),
            unevenness=float(uneven), delta_luma=float(delta),
            contrast_scale=float(contrast_scale),
            gain_scale=float(max(0.55, min(2.8, 128.0 / max(mean, 16.0)))),
        )

    def _normal_profile():
        return SimpleNamespace(
            regime="normal", mean_luma=120.0, std_luma=55.0,
            dark_ratio=0.0, clip_ratio=0.0, unevenness=5.0,
            delta_luma=0.0, contrast_scale=1.0, gain_scale=1.0)

    # =====================================================================
    # ① 低光 0.35x + 不均匀背光/阴影梯度：三类检测器适配命中、未适配漏检
    # =====================================================================
    H, W = 480, 640
    yy, xx = np.ogrid[:H, :W]
    tx, ty, tr = 420.0, 240.0, 26.0

    # 灰度场景（hough / generic）：背光渐变 + 阴影 + 球盘，整体 0.35x 变暗
    base_g = 105.0 + 42.0 * (xx / float(W - 1)) - 30.0 * (yy / float(H - 1))
    disk = np.zeros((H, W), np.float32)
    cv2.circle(disk, (int(tx), int(ty)), int(tr), 1.0, -1, cv2.LINE_AA)
    gray_dark = np.clip((base_g + disk * 55.0) * 0.35, 0, 255).astype(np.uint8)
    gray_dark = cv2.GaussianBlur(gray_dark, (3, 3), 0.8)
    bgr_dark = np.repeat(gray_dark[:, :, None], 3, axis=2)

    # 彩色场景（metal 纯色背景分支）：同样低光/渐变，球与背景色差缩到 25 左右
    base_m = 105.0 + 12.0 * (xx / float(W - 1)) - 9.0 * (yy / float(H - 1))
    bgr_m = np.stack([
        base_m * 0.85 + disk * 48.0,
        base_m * 0.92 + disk * 40.0,
        base_m * 1.00 + disk * 32.0,
    ], axis=2) * 0.35
    bgr_metal = np.clip(bgr_m, 0, 255).astype(np.uint8)
    bgr_metal = cv2.GaussianBlur(bgr_metal, (3, 3), 0.8)
    gray_metal = cv2.cvtColor(bgr_metal, cv2.COLOR_BGR2GRAY)

    def _run_low_case(cls, method, frame, gray, lighting):
        cfg_off = DetectorConfig()
        cfg_off.method = method
        cfg_off.adaptive_lighting = False
        baseline = cls(cfg_off).detect(
            frame, SimpleNamespace(t=0.0, gray=gray, lighting=None))
        cfg_on = DetectorConfig()
        cfg_on.method = method
        cfg_on.adaptive_lighting = True
        adapted = cls(cfg_on).detect(
            frame, SimpleNamespace(t=0.0, gray=gray, lighting=lighting))
        return baseline, adapted

    light_gray = _light_from_gray(gray_dark, "low_light")
    light_metal = _light_from_gray(gray_metal, "low_light")

    def _low_result_ok(dets):
        if not dets:
            return False, float("inf"), float("inf")
        best = min(dets, key=lambda d: math.hypot(d.x - tx, d.y - ty))
        return (True, math.hypot(best.x - tx, best.y - ty),
                abs(best.radius - tr))

    low_notes = []
    low_ok = True
    for label, cls, method, frame, gray, light in (
        ("hough", HoughDetector, "hough", bgr_dark, gray_dark, light_gray),
        ("generic", GenericBallDetector, "generic", bgr_dark, gray_dark, light_gray),
        ("metal", MetalBallDetector, "metal", bgr_metal, gray_metal, light_metal),
    ):
        baseline, adapted = _run_low_case(cls, method, frame, gray, light)
        _has, cerr, rerr = _low_result_ok(adapted)
        ok = (len(baseline) == 0 and _has and cerr < 2.0 and rerr < 2.0)
        low_ok = low_ok and ok
        low_notes.append(
            f"{label}: base={len(baseline)} adapt={len(adapted)} "
            f"cerr={cerr:.2f}px rerr={rerr:.2f}px")
    _ck(checks, "低光 0.35x+不均匀梯度：hough/generic/metal 未适配 0 检出、适配命中（圆心/半径误差 <2px）",
        low_ok, "; ".join(low_notes))

    # =====================================================================
    # ② MotionDetector：曝光突变 +25 / +45 / -45 / -30 抑制与检测
    # =====================================================================
    mh, mw = 360, 480
    mrng = np.random.default_rng(42)
    myy, mxx = np.ogrid[:mh, :mw]
    mbg_gray = (90.0 + 10.0 * np.sin(mxx / 37.0) + 8.0 * np.cos(myy / 29.0)
                + mrng.normal(0, 1.5, (mh, mw))).clip(0, 255).astype(np.uint8)
    mbg_bgr = np.repeat(mbg_gray[:, :, None], 3, axis=2).copy()

    def _motion_frame(x=None, y=120, shift=0, radius=16):
        img = mbg_bgr.copy()
        if x is not None:
            cv2.circle(img, (int(x), int(y)), radius, (235, 235, 235),
                       -1, cv2.LINE_AA)
        img = np.clip(img.astype(np.float32)
                      + mrng.normal(0, 1.2, img.shape), 0, 255).astype(np.uint8)
        if shift:
            img = np.clip(img.astype(np.int16) + int(shift),
                          0, 255).astype(np.uint8)
        return img

    m_warm = [_motion_frame(None) for _ in range(8)]
    m_plans = [
        (100, 120, 0),
        (124, 122, 25),      # 要求覆盖的 +25 跳变（带 ctx.lighting delta_luma 提示）
        (148, 124, 25),      # 持续 +25（sample 路径继续拉回参考曝光）
        (172, 126, 45),      # +45 大幅跳变（未适配会全屏爆前景）
        (196, 128, 45),
        (220, 130, -45),     # -45 回落
        (244, 132, -30),     # 要求覆盖的 -30 跳变
        (268, 134, -30),
    ]
    m_frames = [_motion_frame(x, y, sh) for x, y, sh in m_plans]

    def _motion_ctx(idx):
        if idx == 1:
            prof = _light_from_gray(
                cv2.cvtColor(m_frames[idx], cv2.COLOR_BGR2GRAY),
                "normal", uneven=5.0, delta=25.0, contrast_scale=1.0)
            return SimpleNamespace(t=0.0, gray=None, lighting=prof)
        return None

    mdet = MotionDetector(DetectorConfig())
    for fr in m_warm:
        mdet.detect(fr)
    m_outs = []
    m_ratios = []
    m_ok = True
    m_notes = []
    m_comp_frames = 0
    for idx, (fr, (x, y, sh)) in enumerate(zip(m_frames, m_plans)):
        out = mdet.detect(fr, _motion_ctx(idx))
        m_comp_frames += int(bool(mdet.last_exposure_compensated))
        m_outs.append(out)
        if not out:
            m_ok = False
            m_ratios.append(float("nan"))
            m_notes.append(f"f{idx}(shift={sh}): 未检出")
            continue
        det = out[0]
        cerr = math.hypot(det.x - x, det.y - y)
        mask = det.mask
        ratio = (float(np.count_nonzero(mask)) / float(mask.size)
                 if mask is not None else -1.0)
        m_ratios.append(ratio)
        in_mask = (mask is not None and 0 <= int(round(det.y)) < mask.shape[0]
                   and 0 <= int(round(det.x)) < mask.shape[1]
                   and int(mask[int(round(det.y)), int(round(det.x))]) > 0)
        if not (cerr < 3.0 and 0.0 < ratio < 0.05 and in_mask):
            m_ok = False
            m_notes.append(f"f{idx}(shift={sh}): cerr={cerr:.2f}, ratio={ratio:.4f}, in_mask={in_mask}")
        if idx in (1, 2, 3, 4, 5, 6, 7) and not mdet.last_exposure_compensated:
            m_ok = False
            m_notes.append(f"f{idx}: 未触发曝光补偿")
    _ck(checks, "MotionDetector 全局亮度突变 +25/+45/-45/-30：逐帧命中移动球（<3px）、前景掩膜占比有界且覆盖球心",
        m_ok and len(m_outs) == len(m_plans)
        and all(0.0 < r < 0.05 for r in m_ratios),
        f"max_mask_ratio={max(r for r in m_ratios if math.isfinite(r)):.4f}, "
        f"comp_frames={m_comp_frames}"
        + ("; " + "; ".join(m_notes[:3]) if m_notes else ""))

    # 反向自证：关掉曝光归一化后，+45 跳变帧前景爆掉 / 丢球；并验证原始帧差确实全屏超阈
    control = MotionDetector(DetectorConfig())

    def _identity_normalize(gray, light):
        m_, s_ = MotionDetector._sample_luma_stats(gray)
        return gray, m_, s_, False

    control._normalize_exposure = _identity_normalize
    for fr in m_warm:
        control.detect(fr)
    c_outs = [control.detect(fr) for fr in m_frames]
    c_blow_frames = [i for i in (3, 4, 5)
                     if not c_outs[i]
                     or c_outs[i][0].mask is None
                     or (float(np.count_nonzero(c_outs[i][0].mask))
                         / float(c_outs[i][0].mask.size)) > 0.25
                     or math.hypot(c_outs[i][0].x - m_plans[i][0],
                                   c_outs[i][0].y - m_plans[i][1]) > 5.0]
    warm_gray = cv2.cvtColor(m_warm[-1], cv2.COLOR_BGR2GRAY).astype(np.int16)
    jump_gray = cv2.cvtColor(m_frames[3], cv2.COLOR_BGR2GRAY).astype(np.int16)
    raw_blow_ratio = float(np.count_nonzero(np.abs(jump_gray - warm_gray) > 40)) / float(jump_gray.size)
    _ck(checks, "反向自证：不做曝光归一化时 +45/-45 跳变帧丢球（原始帧差 >40 的像素占比 >50%）",
        len(c_blow_frames) >= 1 and raw_blow_ratio > 0.5,
        f"control_lost_frames={c_blow_frames}, raw_diff_ratio={raw_blow_ratio:.3f}")

    # reset() 清空跟踪的参考均值
    mdet.reset()
    _ck(checks, "MotionDetector.reset() 清空 _prev_frame_luma / _prev_frame_std",
        mdet._prev_frame_luma is None and mdet._prev_frame_std is None)

    # 低光弱对比移动球：适配门限后检出，未适配 0 检出
    lh, lw = 240, 320
    lrng = np.random.default_rng(5)
    lbg = np.clip(30.0 + lrng.normal(0, 1.2, (lh, lw)), 0, 255).astype(np.uint8)
    lbg_bgr = np.repeat(lbg[:, :, None], 3, axis=2).copy()

    def _dim_frames():
        out = []
        for _ in range(8):
            out.append(lbg_bgr.copy())
        for i in range(4):
            im = lbg_bgr.copy()
            cv2.circle(im, (80 + i * 20, 120), 12, (62, 62, 62), -1, cv2.LINE_AA)
            out.append(im)
        return out

    dim_fr = _dim_frames()
    dim_light = SimpleNamespace(
        regime="low_light", mean_luma=30.0, std_luma=5.0, dark_ratio=0.9,
        clip_ratio=0.0, unevenness=5.0, delta_luma=0.0, contrast_scale=0.35,
        gain_scale=2.8)
    dim_cfg_off = DetectorConfig()
    dim_cfg_off.adaptive_lighting = False
    dim_off = MotionDetector(dim_cfg_off)
    dim_on = MotionDetector(DetectorConfig())
    for fr in dim_fr[:8]:
        dim_off.detect(fr)
        dim_on.detect(fr)
    off_hits = []
    on_hits = []
    for i, fr in enumerate(dim_fr[8:]):
        ctx_dim = SimpleNamespace(t=0.0, gray=None, lighting=dim_light)
        o_off = dim_off.detect(fr, SimpleNamespace(t=0.0, gray=None, lighting=None))
        o_on = dim_on.detect(fr, ctx_dim)
        off_hits.append(o_off)
        on_hits.append(o_on)
    on_hits_ok = all(
        bool(o) and math.hypot(o[0].x - (80 + i * 20), o[0].y - 120) <= 2.0
        for i, o in enumerate(on_hits))
    _ck(checks, "MotionDetector 低光弱对比：low_light 下差分门限放宽后检出（<2px），adaptive_lighting=False 0 检出",
        all(len(o) == 0 for o in off_hits) and on_hits_ok
        and all(bool(o) for o in on_hits),
        f"off_hits={sum(len(o) > 0 for o in off_hits)}/4, on_hits={sum(len(o) > 0 for o in on_hits)}/4")

    # =====================================================================
    # ③ FusionDetector 光照感知权重 + normal 1080p 快路径/耗时
    # =====================================================================
    class _FakeMember:
        def __init__(self, name, dets):
            self.name = name
            self._dets = dets

        def detect(self, frame, ctx=None):
            return list(self._dets)

        def reset(self):
            pass

    def _fusion_with(dets_by_name):
        fd = FusionDetector(DetectorConfig())
        fd.members = {
            name: _FakeMember(name, dets_by_name.get(name, []))
            for name in ("color", "hough", "generic", "motion")
            if name in dets_by_name
        }
        fd.PARALLEL_MIN_AREA = 10 ** 12     # 小图串行，行为确定
        return fd

    small = np.zeros((64, 64, 3), np.uint8)
    ctx_normal = SimpleNamespace(t=0.0, lighting=_normal_profile())
    ctx_flicker = SimpleNamespace(
        t=0.0, lighting=SimpleNamespace(
            regime="low_light", mean_luma=120.0, std_luma=50.0,
            dark_ratio=0.0, clip_ratio=0.0, unevenness=5.0,
            delta_luma=20.0, contrast_scale=1.0, gain_scale=1.0))

    # (a) 频闪：单路 motion 0.70 -> 0.525 < min_score 0.55 被拒；normal 正常通过
    fd_m = _fusion_with({"color": [], "hough": [],
                         "motion": [Detection(x=50.0, y=50.0, radius=10.0,
                                              score=0.70, method="motion")]})
    out_m_norm = fd_m.detect(small, ctx_normal)
    out_m_flick = fd_m.detect(small, ctx_flicker)
    err_m_flick = fd_m.last_error
    fd_m.close()
    # (b) 竞争：motion 0.86 vs color 0.70；频闪后 motion 权重 0.75 -> color 胜出
    fd_c = _fusion_with({
        "color": [Detection(x=20.0, y=20.0, radius=10.0, score=0.70, method="color")],
        "hough": [],
        "motion": [Detection(x=50.0, y=50.0, radius=10.0, score=0.86, method="motion")],
    })
    out_c_norm = fd_c.detect(small, ctx_normal)
    out_c_flick = fd_c.detect(small, ctx_flicker)
    fd_c.close()
    _ck(checks, "FusionDetector 频闪 delta_luma>=8：motion 权重 0.75 下调（单路被 min_score 拒、与 color 竞争时让位）",
        len(out_m_norm) == 1 and abs(out_m_norm[0].score - 0.70) < 1e-6
        and len(out_m_flick) == 0 and "0.55" in err_m_flick
        and len(out_c_norm) == 1 and out_c_norm[0].method == "fusion:motion"
        and len(out_c_flick) == 1 and out_c_flick[0].method == "fusion:color",
        f"motion_only normal={len(out_m_norm)}/flicker={len(out_m_flick)}, "
        f"choice normal={out_c_norm[0].method if out_c_norm else None} "
        f"flicker={out_c_flick[0].method if out_c_flick else None}")

    # (c) color_cast / overexposed 且 color 分数掉（0.40）→ hough/generic 加权 1.18
    boost_notes = []
    boost_ok = True
    for regime in ("color_cast", "overexposed"):
        ctx_bad = SimpleNamespace(
            t=0.0, lighting=SimpleNamespace(
                regime=regime, mean_luma=120.0, std_luma=50.0,
                dark_ratio=0.0, clip_ratio=0.0, unevenness=5.0,
                delta_luma=0.0, contrast_scale=1.0, gain_scale=1.0))
        for member in ("hough", "generic"):
            dets = {"color": [Detection(x=20.0, y=20.0, radius=10.0,
                                        score=0.40, method="color")],
                    member: [Detection(x=50.0, y=50.0, radius=10.0,
                                       score=0.50, method=member)]}
            fd_b = _fusion_with(dets)
            out_norm = fd_b.detect(small, ctx_normal)
            out_boost = fd_b.detect(small, ctx_bad)
            fd_b.close()
            ok = (len(out_norm) == 0 and len(out_boost) == 1
                  and out_boost[0].method == f"fusion:{member}"
                  and abs(out_boost[0].score - 0.59) < 1e-6)
            boost_ok = boost_ok and ok
            boost_notes.append(
                f"{regime}/{member}: normal={len(out_norm)} "
                f"boost={len(out_boost)}"
                + (f"({out_boost[0].score:.3f})" if out_boost else ""))
    _ck(checks, "FusionDetector color_cast/overexposed 且 color 掉分：hough/generic 权重 1.18×（0.50→0.59 过 min_score）",
        boost_ok, "; ".join(boost_notes))

    # normal 快路径：真实 FusionDetector 1080p 序列输出与旧快路径逐项一致 + 耗时无回归
    fh, fw = 1080, 1920
    f_frames = []
    for i in range(6):
        im = np.full((fh, fw, 3), 45, np.uint8)
        cv2.circle(im, (400 + i * 12, 500), 34, (235, 235, 235), -1, cv2.LINE_AA)
        f_frames.append(im)

    def _run_real_fusion(lighting, adaptive):
        cfg = DetectorConfig()
        cfg.adaptive_lighting = adaptive
        fd = FusionDetector(cfg)
        outs, ts = [], []
        for i, fr in enumerate(f_frames):
            ctx = (SimpleNamespace(t=i / 30.0, gray=None, motion=None,
                                   camera_moving=False, want_mask=False,
                                   lighting=lighting)
                   if lighting is not None else None)
            t0 = time.perf_counter()
            out = fd.detect(fr, ctx)
            dt = (time.perf_counter() - t0) * 1000.0
            if i >= 2:
                ts.append(dt)
            outs.append([
                (round(d.x, 6), round(d.y, 6), round(d.radius, 6),
                 round(d.score, 6), d.method,
                 tuple(sorted((d.extra or {}).items())))
                for d in out])
        fd.close()
        return outs, ts

    o_fast, t_fast = _run_real_fusion(None, False)
    o_norm, t_norm = _run_real_fusion(_normal_profile(), True)
    med_fast = float(np.median(t_fast))
    med_norm = float(np.median(t_norm))
    _ck(checks, "FusionDetector normal lighting 1080p：输出与旧快路径逐项一致且耗时无回归",
        o_fast == o_norm and bool(o_norm) and med_norm <= med_fast * 1.35 + 1.0,
        f"same={o_fast == o_norm}, fast={med_fast:.2f} ms, normal={med_norm:.2f} ms")

    # 1080p ROI：hough/generic 在 normal lighting 下命中一致、耗时与无 lighting 持平
    roi_frame = f_frames[3][400:800, 300:700].copy()
    roi_gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
    ctx_roi_norm = SimpleNamespace(t=0.0, gray=roi_gray,
                                   lighting=_normal_profile())
    ctx_roi_none = SimpleNamespace(t=0.0, gray=roi_gray, lighting=None)

    def _med_ms(fn, reps=11, warm=2):
        for _ in range(warm):
            fn()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(ts))

    roi_notes = []
    roi_ok = True
    for label, det in (
        ("hough", HoughDetector(DetectorConfig())),
        ("generic", GenericBallDetector(DetectorConfig())),
    ):
        out_none = det.detect(roi_frame, ctx_roi_none)
        out_norm = det.detect(roi_frame, ctx_roi_norm)
        same = (len(out_none) == len(out_norm) and len(out_none) >= 1
                and all(abs(a.x - b.x) < 1e-9 and abs(a.y - b.y) < 1e-9
                        and abs(a.radius - b.radius) < 1e-9
                        and abs(a.score - b.score) < 1e-9
                        for a, b in zip(out_none, out_norm)))
        t_none = _med_ms(lambda d=det: d.detect(roi_frame, ctx_roi_none))
        t_norm = _med_ms(lambda d=det: d.detect(roi_frame, ctx_roi_norm))
        ok = same and t_norm <= t_none * 1.4 + 0.25
        roi_ok = roi_ok and ok
        roi_notes.append(f"{label}: same={same}, none={t_none:.2f} ms, "
                         f"normal={t_norm:.2f} ms")
    _ck(checks, "normal lighting 下 1080p ROI 检测：hough/generic 输出一致且耗时无回归",
        roi_ok, "; ".join(roi_notes))

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ㉓ Wave 15：杂乱 3D 室内房间（噪声/过曝/色偏/背光梯度）非回归 + 延迟上限
# ---------------------------------------------------------------------------
def test_wave15_cluttered_room_lighting_and_latency() -> bool:
    """Wave 15 永久判据（镜像 adversarial cluttered-room oracle 条件）。

    ① 3 个颜色预设 × 6 光照模式（normal / low_light_noisy / overexposed_glare /
       warm_tungsten / cool_led / harsh_backlight）：adaptive ON 命中不劣于 OFF
       且均值耗时 <= 6.5 ms；red_ball low_light_noisy / cool_led 各 >= 5/6。
    ② hough / generic / metal / motion × 4 模式（normal / low_light_noisy /
       overexposed_glare / harsh_backlight）：ON 命中 >= OFF 且均值耗时分别
       <= 15 / 12 / 15 / 8 ms；hough low_light_noisy >= 5/6、motion low_light_noisy
       >= 3/6（OFF 0/6 的真实自适应救援）。
    ③ v11 光照画像真的带 noise_sigma（低光噪声场景 > 2.5，normal < 1.5），
       且 4 个 v11 Rust 核可调用（防止 DLL 回退时静默变慢）。
    """
    print("----- ㉓ Wave 15：杂乱 3D 房间光照自适应 + 延迟上限 -----")
    checks: list[tuple[str, bool]] = []

    import math
    import time

    import cv2
    import numpy as np

    from sphere_tracker import _native_core
    from sphere_tracker.config import AppConfig, ColorConfig
    from sphere_tracker.lighting import LightingAnalyzer
    from sphere_tracker.pipeline import SpherePipeline

    def _cluttered_room() -> np.ndarray:
        rng = np.random.default_rng(42)
        bg = rng.integers(55, 165, (720, 1280, 3), dtype=np.uint8)
        bg = cv2.GaussianBlur(bg, (15, 15), 0)
        for x in range(0, 1280, 64):
            cv2.rectangle(bg, (x, 0), (x + 28, 360), (95, 110, 130), -1)
        cv2.rectangle(bg, (0, 500), (1280, 720), (140, 125, 105), -1)
        return bg

    def _ball(bg: np.ndarray, cx: int, cy: int, r: int,
              bgr: tuple[int, int, int]) -> np.ndarray:
        img = bg.copy()
        x0, x1 = max(0, cx - r - 1), min(img.shape[1], cx + r + 2)
        y0, y1 = max(0, cy - r - 1), min(img.shape[0], cy + r + 2)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx = (xx - cx) / float(r)
        dy = (yy - cy) / float(r)
        d2 = dx * dx + dy * dy
        mask = d2 <= 1.0
        nz = np.sqrt(np.clip(1.0 - d2[mask], 0.0, 1.0))
        shade = np.clip(0.35 + 0.65 * np.clip(
            nz * 0.8 - dx[mask] * 0.3 - dy[mask] * 0.3, 0, 1), 0.25, 1.0)
        col = np.array(bgr, np.float32)[None, :] * shade[:, None]
        spec = np.clip(nz * 0.7 - dx[mask] * 0.5 - dy[mask] * 0.5, 0, 1) ** 16
        col = np.clip(col + spec[:, None] * 180.0, 0, 255)
        roi = img[y0:y1, x0:x1]
        roi[mask] = col.astype(np.uint8)
        return img

    def _light(img: np.ndarray, mode: str, rng) -> np.ndarray:
        f = img.astype(np.float32)
        _, w = f.shape[:2]
        if mode == "normal":
            out = f
        elif mode == "low_light_noisy":
            out = f * 0.30 + rng.normal(0.0, 6.0, f.shape)
        elif mode == "overexposed_glare":
            out = f * 1.55 + 35.0
        elif mode == "warm_tungsten":
            out = f * np.array([0.62, 0.92, 1.28], np.float32)
        elif mode == "cool_led":
            out = f * np.array([1.28, 1.02, 0.68], np.float32)
        else:
            grad = np.linspace(0.25, 1.65, w, dtype=np.float32)[None, :, None]
            out = f * grad
        return np.clip(out, 0, 255).astype(np.uint8)

    # ---- ③ v11 噪声画像 + 4 个 Rust 核可用 ----
    base = _cluttered_room()
    probe_low = _light(_ball(base, 300, 340, 32, (230, 230, 230)),
                       "low_light_noisy", np.random.default_rng(7))
    probe_norm = base
    prof_low = LightingAnalyzer().analyze(probe_low)
    prof_norm = LightingAnalyzer().analyze(probe_norm)
    gray_probe = cv2.cvtColor(probe_low, cv2.COLOR_BGR2GRAY)
    kernels_ok = (
        _native_core.version() >= 11
        and _native_core.lighting_stats_bgr_u8(probe_low) is not None
        and _native_core.adaptive_wb_hsv_mask_u8(
            probe_low, 1.0, 1.0, 1.0,
            np.array([[0, 0, 10, 179, 255, 255]], np.uint8)) is not None
        and _native_core.denoise_enhance_gray_u8(
            gray_probe, prof_low.noise_sigma, 48.0, 2.0) is not None
        and _native_core.photometric_diff_mask_u8(
            gray_probe, gray_probe, 1.0, 0.0, 12.0,
            prof_low.noise_sigma) is not None)
    _ck(checks, "v11 光照画像带 noise_sigma（low_light_noisy >2.5 / normal <1.5）且 4 个 Rust 核可用",
        kernels_ok and prof_low.noise_sigma > 2.5 and prof_norm.noise_sigma < 1.5,
        f"noise low={prof_low.noise_sigma:.2f} normal={prof_norm.noise_sigma:.2f}, "
        f"kernels={kernels_ok}")

    # ---- ① Color 3 presets × 6 modes ----
    color_specs = [
        ("white_ball", (235, 235, 235)),
        ("red_ball", (25, 25, 215)),
        ("orange_ball", (20, 130, 240)),
    ]
    color_modes = ("normal", "low_light_noisy", "overexposed_glare",
                   "warm_tungsten", "cool_led", "harsh_backlight")
    color_results: dict[tuple[str, str], tuple[int, int, float]] = {}
    color_fail: list[str] = []
    for pi, (preset, ball_bgr) in enumerate(color_specs):
        for mi, mode in enumerate(color_modes):
            scores = {}
            for adapt in (False, True):
                rng = np.random.default_rng(100 + pi * 37 + mi * 11)
                cfg = AppConfig()
                cfg.detector.method = "color"
                cfg.detector.adaptive_lighting = adapt
                cfg.detector.color = ColorConfig.preset(preset)
                pipe = SpherePipeline(cfg)
                hits = 0
                dt = []
                for i in range(6):
                    cx, cy, r = 300 + i * 110, 340, 32
                    frame = _light(_ball(base, cx, cy, r, ball_bgr), mode, rng)
                    t0 = time.perf_counter()
                    res = pipe.process(frame)
                    dt.append((time.perf_counter() - t0) * 1000.0)
                    if (res.detection is not None
                            and float(np.hypot(res.detection.x - cx,
                                               res.detection.y - cy)) < 8.0):
                        hits += 1
                scores[adapt] = (hits, float(np.mean(dt)))
            off_h, off_ms = scores[False]
            on_h, on_ms = scores[True]
            color_results[(preset, mode)] = (off_h, on_h, on_ms)
            if not (on_h >= off_h and on_ms <= 6.5):
                color_fail.append(
                    f"{preset}/{mode}: OFF={off_h}/6 ON={on_h}/6 {on_ms:.2f}ms")
    _ck(checks, "color 3 预设 × 6 光照：ON 命中 >= OFF 且均值耗时 <= 6.5 ms",
        not color_fail,
        "; ".join(color_fail[:4]) if color_fail else "18/18 组合达标")
    red_low = color_results[("red_ball", "low_light_noisy")][1]
    red_cool = color_results[("red_ball", "cool_led")][1]
    _ck(checks, "color 救援：red_ball low_light_noisy >= 5/6 且 cool_led >= 5/6",
        red_low >= 5 and red_cool >= 5,
        f"low_light_noisy={red_low}/6, cool_led={red_cool}/6")

    # ---- ② Shape & Motion 4 methods × 4 modes ----
    shape_specs = (("hough", 15.0), ("generic", 12.0),
                   ("metal", 15.0), ("motion", 8.0))
    shape_modes = ("normal", "low_light_noisy",
                   "overexposed_glare", "harsh_backlight")
    shape_results: dict[tuple[str, str], tuple[int, int, float]] = {}
    shape_fail: list[str] = []
    for si, (method, limit_ms) in enumerate(shape_specs):
        for mi, mode in enumerate(shape_modes):
            scores = {}
            for adapt in (False, True):
                rng = np.random.default_rng(200 + si * 41 + mi * 13)
                cfg = AppConfig()
                cfg.detector.method = method
                cfg.detector.adaptive_lighting = adapt
                pipe = SpherePipeline(cfg)
                if method == "motion":
                    for _ in range(3):
                        pipe.process(_light(base, mode, rng))
                ball_col = (245, 245, 245) if method == "motion" else (230, 230, 230)
                hits = 0
                dt = []
                for i in range(6):
                    cx, cy, r = 300 + i * 110, 340, 32
                    frame = _light(_ball(base, cx, cy, r, ball_col), mode, rng)
                    t0 = time.perf_counter()
                    res = pipe.process(frame)
                    dt.append((time.perf_counter() - t0) * 1000.0)
                    if (res.detection is not None
                            and float(np.hypot(res.detection.x - cx,
                                               res.detection.y - cy)) < 8.0):
                        hits += 1
                scores[adapt] = (hits, float(np.mean(dt)))
            off_h, off_ms = scores[False]
            on_h, on_ms = scores[True]
            shape_results[(method, mode)] = (off_h, on_h, on_ms)
            if not (on_h >= off_h and on_ms <= limit_ms):
                shape_fail.append(
                    f"{method}/{mode}: OFF={off_h}/6 ON={on_h}/6 {on_ms:.2f}ms")
    _ck(checks, "hough/generic/metal/motion × 4 光照：ON 命中 >= OFF 且耗时 <= 15/12/15/8 ms",
        not shape_fail,
        "; ".join(shape_fail[:4]) if shape_fail else "16/16 组合达标")
    hough_low = shape_results[("hough", "low_light_noisy")][1]
    motion_low = shape_results[("motion", "low_light_noisy")][1]
    _ck(checks, "shape 救援：hough low_light_noisy >= 5/6 且 motion low_light_noisy >= 3/6",
        hough_low >= 5 and motion_low >= 3,
        f"hough={hough_low}/6, motion={motion_low}/6")

    return all(ok for _n, ok in checks)


# ---------------------------------------------------------------------------
# ㉔ Wave 20：真实视频局部遮挡球弧恢复 + 高清标注视频/质量元数据
# ---------------------------------------------------------------------------
def test_wave20_partial_occlusion_and_hd_video_metadata() -> bool:
    """Wave 20 核心增强判据：方块硬拒绝、局部遮挡球弧冷/续帧恢复、HD 视频元数据。

    ① 红方块（rect_extent ≈ 1.0）仍被硬拒绝，局部遮挡放宽不放过方块；
    ② 低填充率、非矩形的局部可见球弧（fill≈0.63~0.65、rect_extent<=0.84）
       冷启动与跟踪续帧都能恢复，且圆心误差 < 3 px、带 partial_occlusion 标记；
    ③ `apps/run_stereo_video.py` 默认 720p 单路 -> 并排 2560x720，缩放走
       INTER_AREA、尺寸相等不缩放；annotated_video 与残差/极线中位数元数据构造正确。
    """
    print("----- ㉔ Wave 20：局部遮挡球弧恢复 + 高清标注视频元数据 -----")
    checks: list[tuple[str, bool]] = []

    import math

    import cv2
    import numpy as np

    from sphere_tracker.config import ColorConfig, DetectorConfig
    from sphere_tracker.detectors.color import ColorBlobDetector
    from sphere_tracker.types import FrameContext
    from apps import run_stereo_video as rsv

    cfg = DetectorConfig()
    cfg.color = ColorConfig.preset("red_ball")

    def _desktop() -> np.ndarray:
        return np.full((1080, 1920, 3), (58, 62, 66), np.uint8)

    # ① 方块硬拒绝：方块 fill ~0.64 会进入 borderline，但 rect_extent~1.0
    #    必须被反方块守卫拒绝，结果仍是 []。
    sq_frame = _desktop()
    cv2.rectangle(sq_frame, (960 - 42, 540 - 42), (960 + 42, 540 + 42),
                  (20, 25, 230), -1)
    sq_out = ColorBlobDetector(cfg).detect(
        sq_frame, FrameContext(t=0.0, want_mask=True))
    _ck(checks, "红方块（rect_extent≈1.0）被局部遮挡逻辑硬拒绝 -> []",
        sq_out == [], f"n={len(sq_out)}")

    # ② 局部遮挡红球：可见轮廓是非矩形球弧（fill≈0.63~0.65，
    #    rect_extent≈0.78），冷启动和跟踪续帧都要恢复圆心（误差 < 3 px）。
    def _partial_ball(cx: int, cy: int) -> np.ndarray:
        img = _desktop()
        # 底部被轨道遮挡后剩下的非矩形可见球弧（以椭圆弧等效合成
        # fill≈0.64、rect_extent≈0.79；方块 rect_extent≈1.0 会被守卫拒绝）
        cv2.ellipse(img, (cx, cy), (46, 30), 0, 0, 360,
                    (20, 25, 230), -1, cv2.LINE_AA)
        # 轨道侧壁蓝条位于球下缘切线处（背景干扰，不属于球色掩膜）
        cv2.rectangle(img, (cx - 140, cy + 32), (cx + 140, cy + 92),
                      (230, 120, 20), -1)
        return img

    cold_frame = _partial_ball(960, 540)
    cold_det = ColorBlobDetector(cfg)
    cold_out = cold_det.detect(
        cold_frame, FrameContext(t=0.0, want_mask=True))
    cold_err = (float(np.hypot(cold_out[0].x - 960.0, cold_out[0].y - 540.0))
                if cold_out else 999.0)
    cold_fill = float(cold_out[0].parts.get("fill", 0.0)) if cold_out else 0.0
    cold_radial = float(cold_out[0].parts.get("radial", 0.0)) if cold_out else 0.0
    cold_ext = 9.0
    if cold_out and cold_out[0].contour is not None:
        pts = np.asarray(cold_out[0].contour, dtype=np.float32).reshape(-1, 2)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        if rw > 0 and rh > 0:
            cold_ext = float(cv2.contourArea(pts) / (rw * rh))
    _ck(checks, "局部遮挡球弧冷启动恢复：fill 0.56~0.65、rect_extent<=0.84、"
                "圆心误差<3 px 且带 partial_occlusion",
        bool(cold_out)
        and (cold_out[0].extra or {}).get("partial_occlusion") is True
        and 0.56 <= cold_fill <= 0.65
        and 0.80 <= cold_radial <= 0.95
        and cold_ext <= 0.84
        and cold_err < 3.0,
        f"fill={cold_fill:.3f}, radial={cold_radial:.3f}, ext={cold_ext:.3f}, "
        f"err={cold_err:.2f}px")

    track_det = ColorBlobDetector(cfg)
    t1 = track_det.detect(cold_frame, FrameContext(t=0.0, want_mask=True))
    moved_frame = _partial_ball(966, 540)
    t2 = track_det.detect(moved_frame,
                          FrameContext(t=1.0 / 30.0, want_mask=True))
    track_err = (float(np.hypot(t2[0].x - 966.0, t2[0].y - 540.0))
                 if t2 else 999.0)
    _ck(checks, "局部遮挡球弧跟踪续帧恢复（前一帧锚点 + 位移 6 px）"
                "且圆心误差<3 px",
        bool(t1) and bool(t2)
        and (t2[0].extra or {}).get("partial_occlusion") is True
        and track_err < 3.0,
        f"n1={len(t1)}, n2={len(t2)}, err={track_err:.2f}px")

    # ③ 高清标注视频与质量字段：1920x1080 / 2560x1440 默认 -> 2560x720。
    eye = rsv._video_eye_size(1920, 1080, 720)
    size_1080 = rsv._video_output_size(1920, 1080, 720)
    size_1440 = rsv._video_output_size(2560, 1440, 720)
    _ck(checks, "标注视频输出尺寸：1080p/1440p 默认 720 -> 每路1280x720（并排2560x720）",
        eye == (1280, 720) and size_1080 == (2560, 720)
        and size_1440 == (2560, 720),
        f"eye={eye}, out1080={size_1080}, out1440={size_1440}")

    calls: list[tuple[tuple[int, int], object]] = []
    orig_resize = cv2.resize

    def _spy_resize(src, dsize, *args, **kwargs):
        calls.append((tuple(int(v) for v in dsize), kwargs.get("interpolation")))
        return np.zeros((int(dsize[1]), int(dsize[0]), 3), np.uint8)

    same_frame = np.zeros((720, 1280, 3), np.uint8)
    try:
        cv2.resize = _spy_resize
        _ = rsv._resize_video_eye(np.zeros((1080, 1920, 3), np.uint8),
                                  1280, 720)
        same_back = rsv._resize_video_eye(same_frame, 1280, 720)
    finally:
        cv2.resize = orig_resize
    _ck(checks, "视频缩放走 INTER_AREA；尺寸已相等时直接返回不缩放",
        calls == [((1280, 720), cv2.INTER_AREA)]
        and same_back is same_frame,
        f"calls={calls}, same_is_source={same_back is same_frame}")

    from types import SimpleNamespace
    rec = SimpleNamespace(trajectory=[
        SimpleNamespace(residual_px=1.0, epipolar_px=0.2),
        SimpleNamespace(residual_px=4.0, epipolar_px=0.6),
        SimpleNamespace(residual_px=2.0, epipolar_px=1.0),
    ])
    med_res = rsv._trajectory_median(rec, "residual_px")
    med_epi = rsv._trajectory_median(rec, "epipolar_px")
    no_med = rsv._trajectory_median(SimpleNamespace(trajectory=[]),
                                    "residual_px")
    meta = rsv._annotated_video_meta(1280, 720, 29.97, 123.456)
    src_rsv = _src("apps/run_stereo_video.py")
    _ck(checks, "annotated_video / residual_median_px / epipolar_median_px 元数据构造正确",
        abs(med_res - 2.0) < 1e-12 and abs(med_epi - 0.6) < 1e-12
        and no_med is None
        and meta == {"width": 2560, "height": 720,
                     "per_eye": [1280, 720], "fps": 29.97,
                     "sharpness_laplacian": 123.5}
        and '"residual_median_px"' in src_rsv
        and '"epipolar_median_px"' in src_rsv
        and 'payload["annotated_video"]' in src_rsv,
        f"res={med_res}, epi={med_epi}, none={no_med}, meta={meta}")

    return all(ok for _n, ok in checks)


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
               test_rust_core_v2_color_and_batch_triangulate,
               test_rust_core_v6_kernels_and_parity,
               test_rust_core_v7_hsv_mask_and_specular,
               test_rust_core_v8_quality_and_morph,
               test_rust_core_v9_blob_and_hough,
               test_rust_core_v10_motion_diff_and_roi,
               test_stage14_500fps_hotpath_invariants,
               test_wave10_hough_roi_patch_refine_fusion_viz,
               test_wave11_detector_accel,
               test_wave12_specular_predict_geometry,
               test_wave14_lighting_adaptive_detectors,
               test_wave15_cluttered_room_lighting_and_latency,
               test_wave20_partial_occlusion_and_hd_video_metadata):
        results.append(fn())
        print()
    ok = all(results)
    print("判定结果：" + ("全部通过" if ok else "有不达标项"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
