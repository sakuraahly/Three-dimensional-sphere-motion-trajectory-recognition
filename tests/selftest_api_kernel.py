"""新内核 vs 旧实现的**逐项等价**判据。

## 这个测试守的是什么

新内核（`sphere_tracker/api/`）是把旧实现"给人看的通道"换成"给机器吃的结构体"。
换成结构体这件事**一旦顺手改了判定**，就再没有任何东西能发现 —— 判定照常返回
一个 code，只是那个 code 与旧的 grade 不再一一对应。所以本测试的全部力气都花在
**逐项等价**上，而不是"新代码跑得通"。

五节，对应派发单的 1–5 条：

| 节 | 断言 | 反向自证（改了就会红） |
| --- | --- | --- |
| ① | 对**真实**标定 json，`code` 与旧 `grade` 一一对应（映射表双向严格互逆） | 把映射表改错一项 -> ①/⑤ 同时红 |
| ② | "不可用"样本上，`ok` 与旧判定一致；真实"勉强可用"记录也不被误判 | 让 ok 恒为 True -> ②红 |
| ③ | `check_frame.mean_brightness` 与旧 `print` 文案里解析出的数字差 < 1e-6 | 换一个像素口径（板区均值）-> ③红 |
| ④ | 无相机时 `open_pair` 返回明确错误、不抛未捕获异常、`on_event` 收到 `failed` | 让异常穿出去 -> ④红 |
| ⑤ | 映射表双向互逆 + 等级码全集一致 + API_VERSION 是正整数 | —— |

## 为什么 ③ 要"造一份旧 stdout"而不是直接调旧函数

`calib/capture.py:325` 的那句 print 是 `_hint_if_soft()` 里的**整组偏软提示**，
它在函数内部、需要连续 5 帧以上才触发。要拿到它就得把 `AutoPairCollector`
跑满一组帧 —— 而"亮度数字"其实来自另一个更基础的位置：
`apps/record_stereo.py:398` 的 ``float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())``，
它正是「平均亮度：left=…」那行（`:1333`）与 `apps/_workbench.py:103`
的正则所消费的数字。

所以本节的对照是**逐字复现旧表达式**再比对，并在 ③ 里额外断言
"`_workbench` 的正则真的能从我们造的那行里抠出同一个数" ——
这样既证明了数值等价，也证明了旧消费方（正则）在新数据面前仍然成立。

用法::

    python tests/selftest_api_kernel.py
"""

from __future__ import annotations

import json
import math
import re
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from sphere_tracker.api import (API_VERSION, CODE_TO_LEGACY_GRADE,  # noqa: E402
                                 GRADE_CODES, EVENT_CODES, LEGACY_GRADE_TO_CODE,
                                 CalibQuality, FrameCheck, PairEvent,
                                 assess_calibration, check_frame, grade_code_of,
                                 open_pair)
from sphere_tracker.api import result as api_result  # noqa: E402

CHECKS: list[tuple[str, bool]] = []


def ck(label: str, ok: bool, note: str = "") -> bool:
    CHECKS.append((f"{label}{'（' + note + '）' if note else ''}", bool(ok)))
    return bool(ok)


# --------------------------------------------------------------------------
# 真实标定记录（**磁盘上已有的**，不是合成的）
# --------------------------------------------------------------------------
def real_records() -> list[Path]:
    """仓库里所有真实的双目标定 json（含旁路保存的不可用结果）。

    读不了 / 不是标定记录的**记下来**而不是静默跳过：静默的 `continue`
    与"这里本来就没有文件"不可区分，而本测试的下游断言全靠这份清单。
    """
    out: list[Path] = []
    skipped: list[str] = []
    for base in (ROOT / "config", ROOT / "outputs"):
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.json")):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                skipped.append(f"{path.name}: {type(exc).__name__}")
                continue
            if not isinstance(doc, dict):
                skipped.append(f"{path.name}: 不是对象")
                continue
            quality = doc.get("quality")
            if not isinstance(quality, dict):
                continue
            if not (quality.get("grade") or quality.get("verdict")):
                continue
            if "baseline_mm" not in doc and "image_size" not in doc:
                continue
            out.append(path)
    if skipped:
        print(f"  读不了的 json（{len(skipped)} 个）：{'; '.join(skipped[:3])}")
    return out


# --------------------------------------------------------------------------
# ① 等级码 <-> 旧 grade：一一对应
# --------------------------------------------------------------------------
def test_grade_mapping_is_bijective() -> None:
    print("----- ① 等级码与旧 grade 一一对应 -----")
    values = set(LEGACY_GRADE_TO_CODE.values())
    ck("映射表的取值集合 == GRADE_CODES",
       values == set(GRADE_CODES), f"{sorted(values)}")
    ck("映射表的键集合 == 逆表的取值集合",
       set(LEGACY_GRADE_TO_CODE) == set(CODE_TO_LEGACY_GRADE.values()))
    ck("逆表严格互逆（逐一回代）",
       all(LEGACY_GRADE_TO_CODE[CODE_TO_LEGACY_GRADE[c]] == c
           for c in CODE_TO_LEGACY_GRADE))
    ck("grade_code_of 读的是**模块级表**（不是副本）",
       all(grade_code_of(g) == c for g, c in LEGACY_GRADE_TO_CODE.items()))

    records = real_records()
    ck("找到真实标定记录（≥3 份，含旁路保存的）", len(records) >= 3,
       f"{len(records)} 份")
    # 逐份对拍，但**一条断言汇总**：19 份 × 2 条会把下面的不达标项挤出屏幕。
    # 失败时把全部失配的名字打出来 —— 汇总不等于不具体。
    bad_code: list[str] = []
    bad_back: list[str] = []
    pairs: list[str] = []
    for path in records:
        doc = json.loads(path.read_text(encoding="utf-8"))
        legacy = str((doc.get("quality") or {}).get("grade") or "")
        got = assess_calibration(doc)
        pairs.append(f"{legacy}->{got.code}")
        if got.code != LEGACY_GRADE_TO_CODE.get(legacy, "<unknown>"):
            bad_code.append(f"{path.name}: {legacy} -> {got.code}")
        if got.legacy_grade != legacy:
            bad_back.append(f"{path.name}: {got.legacy_grade} != {legacy}")
    ck(f"{len(records)} 份真实记录：code 与旧 grade 一一对应", not bad_code,
       "; ".join(bad_code[:3]) if bad_code else
       " / ".join(sorted(set(pairs))))
    ck(f"{len(records)} 份真实记录：旧 grade 能从 code 反查回来", not bad_back,
       "; ".join(bad_back[:3]))

    # metrics 必须真的**有出口**：`baseline_mm` 在 json **顶层**（不在 quality 里），
    # 只看 quality 会让它永远是 nan —— 那正是本项目"没有出口的字段"的旧病。
    bad_base: list[str] = []
    for path in records:
        doc = json.loads(path.read_text(encoding="utf-8"))
        want = doc.get("baseline_mm")
        if want is None:
            continue
        got_base = assess_calibration(doc).metrics.get("baseline_mm")
        if got_base is None or abs(got_base - float(want)) > 1e-9:
            bad_base.append(f"{path.name}: {got_base} != {want}")
    ck("metrics['baseline_mm'] 从 json **顶层**读出来（不是永远 nan）",
       not bad_base, "; ".join(bad_base[:3]))
    sample = assess_calibration(json.loads(
        (records[0]).read_text(encoding="utf-8")))
    ck("metrics 里搬了真实数值（rms / epipolar_rms 至少一个有限）",
       any(math.isfinite(sample.metrics.get(k, float("nan")))
           for k in ("rms", "epipolar_rms", "err_left")),
       str({k: sample.metrics.get(k) for k in ("rms", "epipolar_rms")}))


# --------------------------------------------------------------------------
# ② ok 与旧判定一致（含"不可用"样本）
# --------------------------------------------------------------------------
def synth_pair_views(n_pairs: int, *, distance_mm: float = 600.0,
                     noise_px: float = 0.15, baseline_mm: float = 65.0,
                     seed: int = 0) -> tuple[list, list]:
    """按**真实相机模型**合成一对视图（与 `selftest_calib_facts._synth_views` 同法）。

    ⚠️ `BoardSpec.object_points()` 的单位是**米**（x 范围 0~0.175）——
    把它当毫米再乘"距离系数"会把板放到几百米外，解出来的基线是垃圾。
    所以这里老老实实做投影。
    """
    from calib.board import BoardSpec

    spec = BoardSpec()
    w, h = 1280, 720
    K = np.array([[1100.0, 0, w / 2], [0, 1100.0, h / 2], [0, 0, 1]])
    zero = np.zeros(5)
    od = np.zeros(3)
    base = spec.object_points()
    t_r = np.array([-baseline_mm, 0.0, 0.0]) / 1000.0
    rng = np.random.default_rng(seed)
    left, right = [], []
    for k in range(n_pairs):
        ax = 0.25 * np.sin(k * 1.1)
        ay = 0.25 * np.cos(k * 0.9)
        Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)],
                       [0, np.sin(ax), np.cos(ax)]])
        Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0],
                       [-np.sin(ay), 0, np.cos(ay)]])
        R = Ry @ Rx
        cx = ((k % 3) - 1.0) * 0.18
        cy = (((k // 3) % 2) - 0.5) * 0.15
        t = np.array([cx, cy, distance_mm / 1000.0])
        p_l = (R @ base.T).T + t
        p_r = p_l - t_r.reshape(1, 3)
        i1, _ = cv2.projectPoints(p_l, od, od, K, zero)
        i2, _ = cv2.projectPoints(p_r, od, od, K, zero)
        left.append(i1 + rng.normal(0, noise_px, i1.shape))
        right.append(i2 + rng.normal(0, noise_px, i2.shape))
    return left, right


def synth_unusable_result():
    """一份**真的被判成"不可用"**的标定结果（走完整 `calibrate_stereo`）。

    为什么不用手改 `res.grade = "不可用"`：那样测的是"我会不会写字"，
    不是"新内核读的确实是旧判定"。这里只收 6 对 ——
    `stereo_calib.py:1460` 的 ``n_pairs_used < 8`` 分支会判不可用。
    """
    from calib.board import BoardSpec
    from calib.stereo_calib import CalibConfig, calibrate_stereo

    spec = BoardSpec()
    left, right = synth_pair_views(6, seed=3)
    return calibrate_stereo(spec.object_points(), left, right, (1280, 720),
                            CalibConfig(), spec)


def test_ok_matches_legacy() -> None:
    print("----- ② ok 与旧判定一致（含「不可用」样本）-----")
    res = synth_unusable_result()
    ck("合成样本真的被判成不可用（旧实现自己说的）",
       res.grade == "不可用" and res.ok is False,
       f"grade={res.grade!r} ok={res.ok}")

    got = assess_calibration(res)
    ck("不可用样本：新 code == unusable", got.code == "unusable", got.code)
    ck("不可用样本：ok 与旧判定一致（都是 False）", got.ok == res.ok,
       f"新 {got.ok} vs 旧 {res.ok}")
    ck("不可用样本：原中文 verdict 保留在 original 里",
       got.original == res.verdict and "不可用" in got.original)
    ck("不可用样本：message() 是中文人话，且以等级开头",
       got.message().startswith("不可用"), got.message()[:40])

    # 真实记录（磁盘上的「勉强可用」）：ok 必须与旧判定一致
    bad_ok: list[str] = []
    for path in real_records():
        doc = json.loads(path.read_text(encoding="utf-8"))
        legacy_grade = str((doc.get("quality") or {}).get("grade") or "")
        q = assess_calibration(doc)
        expected = legacy_grade in ("优秀", "可用", "勉强可用")
        if q.ok != expected:
            bad_ok.append(f"{path.name}: {legacy_grade!r} -> ok={q.ok}")
    ck("全部真实记录：ok == 等级是否可用", not bad_ok, "; ".join(bad_ok[:3]))

    # 目录里**真的有一份 **被判"不可用"的历史记录**（不是只有合成样本）
    unusable = [p for p in real_records()
                if assess_calibration(
                    json.loads(p.read_text(encoding="utf-8"))).code == "unusable"]
    ck("磁盘上有真实被判「不可用」的记录（旁路保存的那份）", bool(unusable),
       ", ".join(p.name for p in unusable[:3]))

    # 结果里**没有**记录 ok 的情形：必须显式说明"推出来的"
    derived = assess_calibration({"quality": {"grade": "可用"}})
    ck("旧记录不存 ok 时：ok 由等级推出，并在 reasons 里明说",
       derived.ok and "ok_derived" in derived.reasons, ",".join(derived.reasons))

    forced = assess_calibration({"quality": {"grade": "不可用", "verdict": "x",
                                            "forced_unusable": True}})
    ck("forced_unusable 被识别（判定逻辑仍来自 record_plan.is_forced_unusable）",
       forced.forced_unusable and "forced_unusable" in forced.reasons)
    ck("forced_unusable 不改变 code（它标记来源，不是另一档质量）",
       forced.code == "unusable", forced.code)


# --------------------------------------------------------------------------
# ③ 亮度：与旧表达式差 < 1e-6（并与旧正则对拍）
# --------------------------------------------------------------------------
LEGACY_BRIGHTNESS_RE = re.compile(r"平均亮度[：:]\s*left=([0-9.]+)\s*right=([0-9.]+)")
LEGACY_PRINT_RE = re.compile(r"平均亮度 左=([0-9.]+) 右=([0-9.]+)")


def _legacy_mean_brightness(frame: np.ndarray) -> float:
    """**逐字复现** `apps/record_stereo.py:398` 的表达式。"""
    return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())


def test_brightness_equivalent() -> bool:
    print("----- ③ mean_brightness 与旧 print 文案的数字差 < 1e-6 -----")
    ok = True
    rng = np.random.default_rng(7)
    frames = {
        "纯灰 128": np.full((240, 320, 3), 128, np.uint8),
        "横向渐变": np.repeat(
            np.linspace(0, 255, 320, dtype=np.uint8).reshape(1, 320, 1), 240,
            axis=0).repeat(3, axis=2),
        "随机噪声": rng.integers(0, 256, (240, 320, 3), dtype=np.uint8),
        "近全黑": np.full((240, 320, 3), 3, np.uint8),
    }
    for name, frame in frames.items():
        legacy = _legacy_mean_brightness(frame)
        got = check_frame(frame).mean_brightness
        ok &= ck(f"{name}：与旧表达式逐位一致（< 1e-6）",
                 abs(got - legacy) < 1e-6, f"新 {got!r} vs 旧 {legacy!r}")

        # 旧消费方（正则）仍然成立：把我们生成的数字按旧格式写出再抠回来
        line = f"平均亮度：left={got:.1f} right={got:.1f}"
        m = LEGACY_BRIGHTNESS_RE.search(line)
        printed_line = f"[画面] 平均亮度 左={got:.1f} 右={got:.1f}"
        m2 = LEGACY_PRINT_RE.search(printed_line)
        ok &= ck(f"{name}：旧正则能从新数字里抠回同一个值",
                 bool(m) and bool(m2)
                 and abs(float(m.group(1)) - legacy) <= 0.05 + 1e-9
                 and m.group(1) == m2.group(1),
                 f"{m.group(1) if m else None} / {m2.group(1) if m2 else None}")

    # 灰阶图：整帧均值必须**精确**等于填充值（这条钉死"整帧"口径，
    # 换成板区均值 / 中景裁剪都会在这里变红）
    flat = np.full((480, 640, 3), 61, np.uint8)
    got = check_frame(flat).mean_brightness
    ok &= ck("灰阶图：整帧均值 == 填充值（口径是整帧，不是板区/中景）",
              abs(got - 61.0) < 1e-9, repr(got))

    # 灰度输入（ndim==2）不能被 cvtColor 弄坏
    gray = np.full((120, 160), 199, np.uint8)
    ok &= ck("灰度输入：mean_brightness == 199（不因 ndim==2 走错分支）",
              abs(check_frame(gray).mean_brightness - 199.0) < 1e-9)

    # 指标真的算出来了（不是全 nan）
    board = _render_board()
    fc = check_frame(board, side="左")
    print(f"  合成棋盘：亮度 {fc.mean_brightness:.3f} 清晰度 {fc.sharpness:.1f} "
          f"面积 {fc.board_area_ratio:.4f} ok={fc.ok} reasons={fc.reasons}")
    ok &= ck("合成棋盘：检出且三个量都是有限数",
              np.isfinite(fc.mean_brightness) and np.isfinite(fc.sharpness)
              and np.isfinite(fc.board_area_ratio))
    ok &= ck("合成棋盘：area 与旧 `_finish()` 的口径一致（凸包/画面面积）",
              0.0 < fc.board_area_ratio < 1.0, f"{fc.board_area_ratio:.4f}")
    ok &= ck("合成棋盘：这张图单帧应当通过（bright/area/focus 都在门限内）",
              fc.ok is True, ",".join(fc.reasons))
    ok &= ck("没检出棋盘时 area 保持 nan（**不填 0**）",
              np.isnan(check_frame(np.zeros((240, 320), np.uint8)).board_area_ratio))
    return ok


def _render_board(cols_sq: int = 9, rows_sq: int = 6, square: int = 70,
                  border: int = 50, white: int = 230,
                  black: int = 25) -> np.ndarray:
    """画一张 (cols_sq-1)x(rows_sq-1) 内角点的棋盘（`BoardSpec` 默认 8x5）。"""
    w = border * 2 + cols_sq * square
    h = border * 2 + rows_sq * square
    img = np.full((h, w), white, np.uint8)
    for y in range(rows_sq):
        for x in range(cols_sq):
            if (x + y) % 2 == 0:
                x0, y0 = border + x * square, border + y * square
                img[y0:y0 + square, x0:x0 + square] = black
    return img


# --------------------------------------------------------------------------
# ④ 无相机时 open_pair 明确报错 + failed 事件
# --------------------------------------------------------------------------
def test_open_pair_without_camera() -> bool:
    print("----- ④ 无相机时 open_pair 返回明确错误、on_event 收到 failed -----")
    ok = True
    seen: list[PairEvent] = []

    # 场景 A：角色未绑定（config/cameras.json 里 roles 为空 —— 本机当前就是）
    captured = StringIO()
    with redirect_stdout(captured):
        res = open_pair(left="left", right="right", on_event=seen.append)
    ok &= ck("场景 A（角色名未绑定）：不抛异常，返回 ok=False", res.ok is False)
    ok &= ck("场景 A：code 落在已知错误码里",
             res.code in ("bad_params", "not_found", "precondition_failed",
                          "timeout", "hardware_unavailable", "internal"),
             res.code)
    ok &= ck("场景 A：message 非空（调用方有话说）", bool(res.message.strip()))
    ok &= ck("场景 A：hint 给出可执行的下一步", bool(res.hint.strip()),
             res.hint[:60])
    ok &= ck("场景 A：on_event 收到了 failed", any(e.code == "failed" for e in seen),
             ",".join(sorted({e.code for e in seen})))
    ok &= ck("场景 A：failed 事件的级别是 error",
             any(e.code == "failed" and e.level == "error" for e in seen))
    ok &= ck("场景 A：返回值的 events 与 on_event 收到的是同一批",
             tuple(seen) == res.events)
    ok &= ck("场景 A：stdout 一个字节都没漏（新内核里没有 print）",
             captured.getvalue() == "", repr(captured.getvalue()[:60]))

    # 场景 B：显式编号，但那个编号上**确定没有设备**（900/901 越界，
    # 实测两个后端都秒失败 0.11 s —— 用 0/1 会真去开本机内置相机，
    # 判据就变成"看这台机器插了什么"，不是"新内核行为对不对"）。
    seen_b: list[PairEvent] = []
    captured_b = StringIO()
    with redirect_stdout(captured_b):
        res_b = open_pair(left="900", right="901", width=640, height=480,
                          fps=30.0, on_event=seen_b.append)
    ok &= ck("场景 B（不存在的显式编号）：不抛异常，返回 ok=False",
             res_b.ok is False, res_b.code)
    ok &= ck("场景 B：code 是 hardware_unavailable（该插设备，不是该改参数）",
             res_b.code == "hardware_unavailable", res_b.code)
    ok &= ck("场景 B：on_event 收到了 failed",
             any(e.code == "failed" for e in seen_b),
             ",".join(sorted({e.code for e in seen_b})))
    ok &= ck("场景 B：stdout 一个字节都没漏", captured_b.getvalue() == "",
             repr(captured_b.getvalue()[:60]))
    ok &= ck("场景 B：失败时 source 是 None（不返回半开的东西）",
             res_b.source is None)
    ok &= ck("场景 B：applied 如实回写了实际生效的参数",
             res_b.applied.get("width") == 640
             and res_b.applied.get("height") == 480,
             str(res_b.applied))

    # 场景 C：高速预设会**写回** width/height/fps/exposure —— 旧实现在 args 上改，
    # 这里必须体现在返回值里，且调用方传进来的东西不被改。
    # 期望值直接从 `stereo.pair_source` 取（改档位只改那一处，本测试不手抄）。
    from stereo.pair_source import (HIGH_SPEED_FPS, HIGH_SPEED_HEIGHT,
                                     HIGH_SPEED_WIDTH)
    res_hs = open_pair(left="left", right="right", high_speed=True)
    ok &= ck("场景 C（high_speed）：applied 里有被预设改写后的值",
             res_hs.applied.get("high_speed") is True
             and res_hs.applied.get("width") == HIGH_SPEED_WIDTH
             and res_hs.applied.get("height") == HIGH_SPEED_HEIGHT
             and abs(res_hs.applied.get("fps") - HIGH_SPEED_FPS) < 1e-9,
             str(res_hs.applied))
    ok &= ck("场景 C：事件流里出现 high_speed（旧实现那句 print 被转成事件）",
             "high_speed" in res_hs.codes(), ",".join(res_hs.codes()))
    ok &= ck("场景 C：那条事件里带着旧的曝光/尺寸原文（不是只剩一个码）",
             any(e.code == "high_speed" and "us" in e.detail
                 for e in res_hs.events),
             next((e.detail[:60] for e in res_hs.events
                   if e.code == "high_speed"), ""))

    # 不传 on_event 也必须能回答"刚才发生了什么"
    res_quiet = open_pair(left="left", right="right")
    ok &= ck("不传 on_event 时事件仍被收进返回值（不许丢日志）",
             any(e.code == "failed" for e in res_quiet.events))
    return ok


# --------------------------------------------------------------------------
# ⑤ 反向自证：把映射表改错一项 -> 必须红
# --------------------------------------------------------------------------
def _mapping_is_consistent(mapping: dict[str, str]) -> tuple[bool, bool, bool]:
    """返回 (取值集合==GRADE_CODES, 逆表互逆, 全仓一致)。

    三个都是"把映射表改错一项之后就为假"的判据 —— 被测的是**模块级那张表**
    本身，不是这里另写一份。
    """
    inv = {v: k for k, v in mapping.items()}
    set_ok = set(mapping.values()) == set(GRADE_CODES)
    bij_ok = (len(inv) == len(mapping)
              and all(mapping[inv[c]] == c for c in inv))
    all_ok = all(grade_code_of(g) == c for g, c in mapping.items())
    return set_ok, bij_ok, all_ok


def test_mapping_mutation_probe() -> bool:
    print("----- ⑤ 反向自证：把映射表改错 -> 判据必须红 -----")
    ok = True
    original = dict(api_result.LEGACY_GRADE_TO_CODE)
    ok &= ck("基线：当前映射表三项判据都成立", all(_mapping_is_consistent(original)))
    try:
        # ① 把「可用」指向 excellent（典型手抄错误：相邻档串位）
        api_result.LEGACY_GRADE_TO_CODE["可用"] = "excellent"
        set_ok, bij_ok, _ = _mapping_is_consistent(api_result.LEGACY_GRADE_TO_CODE)
        ok &= ck("变异 ①：「可用」-> excellent 必须被检出（取值集合不再完整）",
                 not set_ok)
        ok &= ck("变异 ①：逆表必须不再互逆", not bij_ok)
        ok &= ck("变异 ①：grade_code_of 跟着变（证明确实读的是这张表）",
                 grade_code_of("可用") == "excellent")

        # ② 加一个不存在的等级码
        api_result.LEGACY_GRADE_TO_CODE["勉强可用"] = "so-so"
        set_ok, _, _ = _mapping_is_consistent(api_result.LEGACY_GRADE_TO_CODE)
        ok &= ck("变异 ②：写一个非法 code 必须被检出", not set_ok)

        # ③ 删一项（旧记录里会出现 grade 但映射不到）
        api_result.LEGACY_GRADE_TO_CODE.pop("不可用", None)
        ok &= ck("变异 ③：删掉「不可用」后「不可用」的 code 变了",
                 grade_code_of("不可用") != "unusable", grade_code_of("不可用"))
    finally:
        api_result.LEGACY_GRADE_TO_CODE.clear()
        api_result.LEGACY_GRADE_TO_CODE.update(original)

    ok &= ck("恢复后判据重新变绿（证明上面的红是变异引起的，不是本来就红）",
             all(_mapping_is_consistent(api_result.LEGACY_GRADE_TO_CODE)))
    ok &= ck("恢复后真实记录的 code 与旧 grade 仍然一一对应",
             all(assess_calibration(json.loads(p.read_text(encoding="utf-8"))).code
                 == LEGACY_GRADE_TO_CODE.get(
                     str((json.loads(p.read_text(encoding="utf-8")).get("quality")
                          or {}).get("grade") or ""), "<unknown>")
                 for p in real_records()))
    return ok


# --------------------------------------------------------------------------
# 契约自查（不属于 5 条判据，但"新内核"少了它们就白写）
# --------------------------------------------------------------------------
def test_contract_shape() -> bool:
    print("----- 契约自查：公开名字 / 版本 / 无 print / 无 Namespace -----")
    import sphere_tracker.api as api

    ok = True
    ok &= ck("API_VERSION 是正整数", isinstance(API_VERSION, int) and API_VERSION >= 1,
             repr(API_VERSION))
    ok &= ck("__all__ == PUBLIC_NAMES（白名单只有一份）",
             tuple(api.__all__) == tuple(api.PUBLIC_NAMES))
    ok &= ck("每个公开名字真的存在",
             all(hasattr(api, name) for name in api.PUBLIC_NAMES))
    ok &= ck("结果类型真的是 frozen dataclass",
             all(_is_frozen(cls) for cls in (CalibQuality, FrameCheck, PairEvent)))
    ok &= ck("非法 code 会被 CalibQuality 拒绝",
             _raises(lambda: CalibQuality(code="bad", ok=True, forced_unusable=False)))
    ok &= ck("非法 code 会被 Envelope 拒绝（同一套错误码纪律）",
             _raises(lambda: __import__("apps.bridge", fromlist=["Envelope"])
                      .Envelope(code="bad")))

    # 新内核里一个 print 都不许有
    offenders = _print_sites(ROOT / "src" / "sphere_tracker" / "api")
    ok &= ck("sphere_tracker/api/ 里没有 print（一个都不许有）", not offenders,
             "; ".join(offenders[:3]))
    ns = _namespace_sites(ROOT / "src" / "sphere_tracker" / "api")
    ok &= ck("sphere_tracker/api/ 里没有 argparse.Namespace / from_args(args)",
             not ns, "; ".join(ns[:3]))
    ok &= ck("sphere_tracker/api/ 不 import apps.（依赖方向 §5）",
             not _imports_apps(ROOT / "src" / "sphere_tracker" / "api"))

    # 事件码与规则表自洽
    rules_codes = {r.code for r in api.DEFAULT_RULES}
    ok &= ck("规则表产出的 code 都在 EVENT_CODES 里（拼错即红）",
             rules_codes <= set(EVENT_CODES), str(sorted(rules_codes - set(EVENT_CODES))))
    return ok


def _is_frozen(cls) -> bool:
    import dataclasses

    return dataclasses.is_dataclass(cls) and getattr(cls, "__dataclass_params__").frozen


def _raises(fn) -> bool:
    """`fn()` 抛异常则 True。抛的那条**记下来**（不静默吞）。"""
    hit: list[str] = []
    try:
        fn()
    except Exception as exc:                                # noqa: BLE001
        hit.append(f"{type(exc).__name__}: {exc}")
    return bool(hit)


def _print_sites(directory: Path) -> list[str]:
    import ast

    out: list[str] = []
    for path in sorted(directory.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "print"):
                out.append(f"{path.name}:{node.lineno}")
    return out


def _namespace_sites(directory: Path) -> list[str]:
    """`argparse.Namespace` / `from_args(...)` 都不许出现在**代码**里。

    **用 AST，不用文本 grep**：模块文档串里必须能写"我们不吃
    `argparse.Namespace`、只调 `from_args`"—— 那是说明，不是用法。
    文本扫描会把说明也算成违例，于是只能把说明删掉，等于用判据毁掉文档。
    """
    import ast

    out: list[str] = []
    for path in sorted(directory.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] == "argparse":
                        out.append(f"{path.name}:{node.lineno} import argparse")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] == "argparse":
                    out.append(f"{path.name}:{node.lineno} from argparse")
            elif isinstance(node, ast.Call):
                fn = node.func
                name = (fn.attr if isinstance(fn, ast.Attribute) else
                        fn.id if isinstance(fn, ast.Name) else "")
                if name == "Namespace":
                    out.append(f"{path.name}:{node.lineno} Namespace(...)")
                elif name == "from_args" and node.args:
                    # 只有 `from_args(<形参就叫 args 的东西>)` 才算"吃 CLI 形状"。
                    # `from_args(shim)` 是**对的**用法（自造参数对象 + 不写回调用方），
                    # 正是本内核要推广的形态，不许把它也判成违例。
                    arg = node.args[0]
                    if isinstance(arg, ast.Name) and arg.id == "args":
                        out.append(f"{path.name}:{node.lineno} from_args(args)")
    return out


def _imports_apps(directory: Path) -> list[str]:
    import ast

    out: list[str] = []
    for path in sorted(directory.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "apps" or alias.name.startswith("apps."):
                        out.append(f"{path.name}:{node.lineno} import {alias.name}")
            elif (isinstance(node, ast.ImportFrom) and node.level == 0
                    and node.module and (node.module == "apps"
                                          or node.module.startswith("apps."))):
                out.append(f"{path.name}:{node.lineno} from {node.module}")
    return out


# --------------------------------------------------------------------------
def main() -> int:
    print("=" * 74)
    print("新内核 vs 旧实现：逐项等价判据")
    print("=" * 74)
    test_grade_mapping_is_bijective()
    print()
    test_ok_matches_legacy()
    print()
    test_brightness_equivalent()
    print()
    test_open_pair_without_camera()
    print()
    test_mapping_mutation_probe()
    print()
    test_contract_shape()
    print()

    for label, good in CHECKS:
        print(f"  [{'通过' if good else '不达标'}] {label}")
    bad = [label for label, good in CHECKS if not good]
    print()
    print(f"共 {len(CHECKS)} 项，不达标 {len(bad)} 项")
    if bad:
        print("不达标清单：")
        for label in bad:
            print(f"  · {label}")
    ok = not bad
    print("判定结果：" + ("全部通过" if ok else "有不达标项"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
