"""角点出身自测：检测器可辨识 + 回退必须显式 + 一对之内禁止混用。

为什么需要它
------------
`calib/board.py` 里有两条角点检测路径：

- `cv2.findChessboardCornersSB`（SB，抗模糊那版，首选）
- `cv2.findChessboardCorners`（经典版，早期是"SB 失败就自动试"的静默回退）

两者返回的角点顺序**恰好整体反序**（实测直接对应 RMS **323.112 px**、
整份反序后 **0.020 px**；分类正好是 8x5 点阵的 `rot180` 自同构）。
后果具有极强的欺骗性：

- **单目标定免疫** —— 顺序反序仍是一组自洽对应（实测 RMS -0.0066 vs 0.0704 px），
  所以**每一路各自看起来都正常**；
- **双目标定不免疫** —— 左右两路若一路 SB、一路经典，同名下标不是同一个物理角点。
  合成复现：整体 RMS 21~42 px、极线误差上万像素、**基线被吹到真值的 8~15 倍**。

更要命的是**它不会报错**，单目指标也好看 —— 真机上只能靠事后猜。所以本测试钉三件事：

**1. 出身必须可辨识。** `BoardObservation.detector` 如实记录 `"sb"` / `"classic"`，
没找到时是 `""`。**不记录出身 = 事后无从归因。**

**2. 回退必须显式。** `allow_classic_fallback` 默认 `False`：
- `exhaustive=False`（每帧粗检那条路）**永远不回退** —— 这是原有的隐式行为，
  现在变成**显式且可断言**的；
- `exhaustive=True` + 默认 → 也不回退（**这是相对旧代码的行为变更**，
  所以下面第 2 节把它单独钉住）。

第 2 节用**桩**把 SB 分支钉成确定性失败（经典分支仍是真的），测的是
`allow_classic_fallback` 这个**开关语义**，不是"某张图 SB 检不检得出"。
原来的做法是拿一张高斯模糊图当"SB 必然失败"的样本，SB 变强之后那张图
`found=True detector='sb'`，判据前提消失 —— 那属于判据过时，不是产品回归。

**3. 一对之内禁止混用。** 两道守卫：粗检后一道、精确复核后一道。
用替身（stub）真造出"左 SB / 右经典"的场景，断言该帧被拒、且原因里
**同时含"出身/检测器"字样与是哪一路**。

这里**不测**"关掉回退会不会少收帧"—— 那条已经实测过（`outputs/_probe_detector_coverage.py`：
高斯模糊 k=15 时 **SB 失败而经典成功**，所以采集器是**显式打开**回退的）。
本测试只保证"开了回退也不会静默混用"。

反向自证（改了就会红）
--------------------
==================================  ================================================  ========
改动                                注入方式                                          结果
==================================  ================================================  ========
让 detector 永远记 "sb"             `obs.detector = "sb"`（_finish 里）                exit=1
把回退恢复成隐式（去掉显式闸门）    `if corners is None and exhaustive:`               exit=1
去掉粗检那道出身守卫                `del` 掉 `offer()` 里第 0 步的分支                 exit=1
去掉精确复核那道守卫                `del` 掉 7b) 的分支                                exit=1
==================================  ================================================  ========

用法::

    python tests/selftest_calib_provenance.py
"""

from __future__ import annotations

import dataclasses
import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cv2
import numpy as np

from calib import board as board_module
from calib import capture as cap_module
from calib.board import BoardObservation, BoardSpec, detect_board, detect_board_in_roi
from calib.capture import (
    AutoPairCollector,
    CaptureConfig,
    focus_gate,
    still_px_limit,
    stillness_gate,
)

SPEC = BoardSpec(cols=8, rows=5, square_mm=25.0)
LOGGER = logging.getLogger("selftest_calib_provenance")


def render_board(px: int = 60, margin: int = 120) -> np.ndarray:
    w = (SPEC.cols + 1) * px + 2 * margin
    h = (SPEC.rows + 1) * px + 2 * margin
    img = np.full((h, w), 255, np.uint8)
    for r in range(SPEC.rows + 1):
        for c in range(SPEC.cols + 1):
            if (r + c) % 2 == 0:
                img[margin + r * px:margin + (r + 1) * px,
                    margin + c * px:margin + (c + 1) * px] = 0
    return img


def _blank(size: tuple[int, int] = (300, 400)) -> np.ndarray:
    return np.full(size, 255, np.uint8)


# --------------------------------------------------------------------------
def test_provenance_is_recorded() -> bool:
    """第 1 节：`detector` 如实记录出身；没找到时是空串。"""
    print("----- 1. 角点出身必须可辨识 -----")
    img = render_board()
    by_sb = detect_board(img, SPEC, exhaustive=True)
    by_classic = detect_board(img, SPEC, use_sb=False, exhaustive=True,
                              allow_classic_fallback=True)
    not_found = detect_board(_blank(), SPEC, exhaustive=True)

    print(f"  首选路径            -> found={by_sb.found}  detector={by_sb.detector!r}")
    print(f"  use_sb=False + 允许 -> found={by_classic.found}  detector={by_classic.detector!r}")
    print(f"  空白图              -> found={not_found.found}  detector={not_found.detector!r}")

    checks = [
        ("SB 路径记成 'sb'", by_sb.found and by_sb.detector == "sb"),
        ("经典路径记成 'classic'（**不是**混成一个值）",
         by_classic.found and by_classic.detector == "classic"),
        ("两条路的出身确实不同（这是本测试的前提）",
         by_sb.detector != by_classic.detector),
        ("没找到时 found=False 且 detector=''（不假装知道自己是谁）",
         not not_found.found and not_found.detector == ""),
        ("默认构造的 BoardObservation 也是 ''（不默认成 sb）",
         BoardObservation().detector == ""),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


class SbBlindCv2:
    """`calib.board` 用的 cv2 代理：**只把 SB 钉成必然失败**，经典保持真实现。

    为什么需要它：本节的被测对象是 `allow_classic_fallback` 这个**开关**，
    可它只有在"SB 找不到"时才可观察。原来靠一张高斯模糊图制造这个前提，
    SB 检测器变强之后那张图 `found=True detector='sb'`，前提消失，
    两条判据就必然红 —— 那是**判据依赖了某张图的检测结果**，不是产品回归。
    改成桩之后，"SB 必然失败"是**由本测试保证**的确定性前提，
    于是"默认不回退 / 显式允许才回退"永远可复现。

    经典分支不桩：仍然真调 `cv2.findChessboardCorners` 去检真渲染的棋盘，
    所以 `detector='classic'` 与角点数都是真跑出来的，不是编的。
    """

    def __init__(self, real) -> None:
        self._real = real
        self.sb_calls = 0
        self.classic_calls = 0

    def __getattr__(self, name):          # 其余接口（cvtColor/resize/cornerSubPix…）直通
        return getattr(self._real, name)

    def findChessboardCornersSB(self, *a, **kw):
        self.sb_calls += 1
        return False, None                # 确定性"SB 找不到"

    def findChessboardCorners(self, *a, **kw):
        self.classic_calls += 1
        return self._real.findChessboardCorners(*a, **kw)


def test_fallback_is_explicit() -> bool:
    """第 2 节：不回退是默认；`exhaustive=False` 永远不回退。

    ⚠️ 判据不再依赖"这张图 SB 检不检得出"（那是 SB 的实现细节，会变强 /
    会随 OpenCV 版本漂）。改成：桩让 SB 必然失败 → 观察**经典分支被调用了几次**。
    "没回退"的硬证据是 `classic_calls == 0`，比看 `detector` 更直接。
    """
    print("----- 2. 回退必须显式（默认不许自作主张） -----")
    img = render_board()

    real_cv2 = board_module.cv2
    stub = SbBlindCv2(real_cv2)
    board_module.cv2 = stub

    def run(**kw) -> tuple[BoardObservation, int, int]:
        before = (stub.sb_calls, stub.classic_calls)
        obs = detect_board(img, SPEC, **kw)
        return obs, stub.sb_calls - before[0], stub.classic_calls - before[1]

    try:
        # 默认（allow_classic_fallback=False）：SB 找不到就认找不到
        sb_alone, sb_n, cl_n = run(exhaustive=True)
        # 显式允许：经典把它救回来
        with_fb, _sb_n2, cl_n2 = run(exhaustive=True, allow_classic_fallback=True)
        # 粗检路径：即使允许也不许回退（exhaustive=False 是硬闸门）
        coarse, _sb_n3, cl_n3 = run(work_width=640, exhaustive=False,
                                   allow_classic_fallback=True)
        note = sb_alone.note
    finally:
        board_module.cv2 = real_cv2

    print(f"  桩让 SB 必然失败；SB 被调用 {sb_n} 次")
    print(f"  默认            -> found={sb_alone.found} detector={sb_alone.detector!r}"
          f" note={note!r} 经典被调用 {cl_n} 次")
    print(f"  显式允许回退    -> found={with_fb.found} detector={with_fb.detector!r}"
          f" 角点 {0 if with_fb.corners is None else with_fb.corners.reshape(-1, 2).shape[0]} 个"
          f" 经典被调用 {cl_n2} 次")
    print(f"  粗检+允许回退   -> found={coarse.found} detector={coarse.detector!r}"
          f" 经典被调用 {cl_n3} 次")

    checks = [
        ("桩确实生效：SB 分支被调用过（不是「根本没跑」）", sb_n >= 1),
        ("默认**不回退**：经典分支一次都没被调用（硬证据，不靠 note 措辞）",
         cl_n == 0),
        ("默认 SB 找不到就认找不到：found=False 且 detector=''",
         not sb_alone.found and sb_alone.detector == ""),
        ("默认的诊断说清「没找到棋盘」（不是空着让人猜）",
         "未检测到" in note),
        ("显式允许后，经典被**恰好**调用一次并把板救回来（说明回退本身是有用的）",
         cl_n2 == 1 and with_fb.found and with_fb.detector == "classic"),
        ("救回来的角点数正确（真经典检出的，不是桩编的）",
         with_fb.corners is not None
         and with_fb.corners.reshape(-1, 2).shape[0] == SPEC.n_points),
        ("**粗检路径即使允许也不回退**（exhaustive=False 是硬闸门）",
         cl_n3 == 0 and not coarse.found),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_roi_passes_detector_through() -> bool:
    """第 3 节：`detect_board_in_roi()` 把出身原样带出来。"""
    print("----- 3. 精确复核（ROI）不许把出身弄丢 -----")
    img = render_board()
    hint = detect_board(img, SPEC, exhaustive=True).corners
    roi_sb = detect_board_in_roi(img, SPEC, hint)
    roi_cl = detect_board_in_roi(img, SPEC, hint, allow_classic_fallback=True)
    # hint 来自经典时，ROI 仍走自己的首选（SB）—— 出身以 **ROI 这一次** 为准
    hint_cl = detect_board(img, SPEC, use_sb=False, exhaustive=True,
                           allow_classic_fallback=True).corners
    roi_from_classic_hint = detect_board_in_roi(img, SPEC, hint_cl,
                                                allow_classic_fallback=True)

    print(f"  ROI 默认          -> detector={roi_sb.detector!r}")
    print(f"  ROI 允许回退      -> detector={roi_cl.detector!r}")
    print(f"  ROI（hint 来自经典）-> detector={roi_from_classic_hint.detector!r}")

    checks = [
        ("ROI 默认记 'sb'", roi_sb is not None and roi_sb.detector == "sb"),
        ("ROI 允许回退时仍走 SB（SB 成功就不回退）",
         roi_cl is not None and roi_cl.detector == "sb"),
        ("**出身以 ROI 这一次为准**，不是照抄 hint 的来源",
         roi_from_classic_hint is not None and roi_from_classic_hint.detector == "sb"),
        ("ROI 的 precise 仍为 True（精度语义没被改动影响）",
         roi_sb is not None and roi_sb.precise is True),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def _offer_with_stub(want_detectors: tuple[str, ...]) -> tuple[bool, str, dict]:
    """用替身造出"两路出身不同"的一帧。

    `want_detectors` **按调用序号**给出身：第 1、2 次调用是粗检（左、右），
    第 3、4 次是精确复核（左、右）。超出范围的调用沿用最后一个值。

    ⚠️ 第一版这里写成了 `want_detectors[i % 2]` —— 只要调用次数超过 2 次
    取模就会错位，于是"精确复核才混用"那个场景**根本没被造出来**，
    测试却以为通过了。是它自己报红才发现的。
    """
    img = render_board()
    real_detect = cap_module.detect_board
    real_roi = cap_module.detect_board_in_roi
    real_obs = real_detect(img, SPEC, exhaustive=True)
    calls = {"n": 0}
    call_lock = threading.Lock()

    def _pick() -> str:
        # 左右粗检/精检现在是并行的：计数必须加锁，否则两线程可能读到同一个 i。
        with call_lock:
            i = calls["n"]
            calls["n"] = i + 1
        return want_detectors[min(i, len(want_detectors) - 1)]

    def _make(which: str) -> BoardObservation:
        obs = BoardObservation()
        obs.found = True
        obs.detector = which
        obs.corners = real_obs.corners
        obs.homography = real_obs.homography
        obs.sharpness, obs.area_ratio = 500.0, 0.30
        # 清晰度门限比的是**尺度无关**的 focus（=sharpness × 格子像素数），
        # 替身只造 sharpness 的话会被当成"focus=0 全糊"，把本节的场景挡在门外。
        obs.square_px, obs.focus = 16.0, 8000.0
        obs.margin_px, obs.brightness = 100.0, 128.0
        return obs

    def fake_detect(gray, spec, **kw):
        return _make(_pick())

    def fake_roi(gray, spec, hint, **kw):
        return _make(_pick())

    cfg = CaptureConfig()
    cfg.require_stationary = False
    col = AutoPairCollector(SPEC, cfg)
    cap_module.detect_board = fake_detect
    cap_module.detect_board_in_roi = fake_roi
    try:
        ok, why = col.offer(img, img)
    finally:
        cap_module.detect_board = real_detect
        cap_module.detect_board_in_roi = real_roi
        col.close()
    return ok, why, {"count": col.count, "calls": calls["n"]}


def test_mixed_detectors_are_rejected() -> bool:
    """第 4 节：一对之内混用检测器 -> 当场拒绝，并指出是哪一路。"""
    print("----- 4. 一对之内禁止混用（两道守卫） -----")
    # 粗检（第 1、2 次调用）就混用 -> 第 0 步守卫拦下
    ok_coarse, why_coarse, st_coarse = _offer_with_stub(("sb", "classic"))
    # 粗检一致、精确复核（第 3、4 次调用）才混用 -> 第 7b 步守卫拦下
    ok_deep, why_deep, st_deep = _offer_with_stub(("sb", "sb", "sb", "classic"))

    print(f"  粗检就混用      -> ok={ok_coarse}  收下 {st_coarse['count']} 对"
          f"（探测调用 {st_coarse['calls']} 次）")
    print(f"      原因：{why_coarse}")
    print(f"  精确复核才混用  -> ok={ok_deep}  收下 {st_deep['count']} 对"
          f"（探测调用 {st_deep['calls']} 次）")
    print(f"      原因：{why_deep}")

    def mentions_side_and_detector(why: str) -> bool:
        has_side = ("左" in why and "右" in why)
        has_det = ("出身" in why or "检测器" in why)
        return has_side and has_det

    checks = [
        ("粗检混用被拒", ok_coarse is False),
        ("粗检混用一条都没收下", st_coarse["count"] == 0),
        ("原因里同时点出「左/右」与「出身/检测器」（可行动，不只是「失败了」）",
         mentions_side_and_detector(why_coarse)),
        ("原因里带上两路各自的出身值（sb / classic）",
         "sb" in why_coarse and "classic" in why_coarse),
        ("替身确实被调用到精确复核那一步（≥4 次，否则这个场景没被造出来）",
         st_deep["calls"] >= 4),
        ("精确复核混用也被拒", ok_deep is False),
        ("精确复核混用一条都没收下", st_deep["count"] == 0),
        ("该原因同样点出左右与出身", mentions_side_and_detector(why_deep)),
        ("该原因也带上两路出身值", "sb" in why_deep and "classic" in why_deep),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_consistent_pair_still_passes() -> bool:
    """第 5 节：守卫不能误伤 —— 两路出身一致时照收。"""
    print("----- 5. 守卫不误伤：两路一致时照收 -----")
    img = render_board()
    cfg = CaptureConfig()
    cfg.require_stationary = False
    col = AutoPairCollector(SPEC, cfg)
    try:
        ok, why = col.offer(img, img)
        det_l = col.last_obs[0].detector
        det_r = col.last_obs[1].detector
    finally:
        col.close()
    print(f"  真渲染合成帧 -> ok={ok}  收下 {col.count} 对")
    print(f"      两路出身：左={det_l!r} 右={det_r!r}")

    checks = [
        ("两路出身一致（都 sb）", det_l == det_r == "sb"),
        ("该帧被收下（守卫没有误伤正常路径）", ok is True and col.count == 1),
        ("收下的对里角点数正确", col.pairs[0].corners_left.shape[0] == SPEC.n_points),
    ]
    for name, ok_ in checks:
        print(f"  [{'通过' if ok_ else '不达标'}] {name}")
    return all(ok_ for _n, ok_ in checks)


def _make_obs_from(real_obs: BoardObservation, *, detector: str = "sb",
                   focus: float = 8000.0) -> BoardObservation:
    obs = BoardObservation()
    obs.found = True
    obs.detector = detector
    obs.corners = real_obs.corners
    obs.homography = real_obs.homography
    obs.sharpness, obs.area_ratio = 500.0, 0.30
    obs.square_px, obs.focus = 16.0, float(focus)
    obs.margin_px, obs.brightness = 100.0, 128.0
    return obs


def test_parallel_detection_and_close() -> bool:
    """第 6 节：左右两路粗检 + 精确复核并行（Barrier 证明并发），close 清理线程。"""
    print("----- 6. 左右并行检测（Barrier 证明并发）+ close 清理线程 -----")
    img = render_board()
    real_detect = cap_module.detect_board
    real_roi = cap_module.detect_board_in_roi
    real_obs = real_detect(img, SPEC, exhaustive=True)
    coarse_barrier = threading.Barrier(2, timeout=2.0)
    roi_barrier = threading.Barrier(2, timeout=2.0)
    seen = {"coarse_threads": [], "roi_threads": [],
            "coarse_broken": False, "roi_broken": False}
    lock = threading.Lock()

    def fake_detect(gray, spec, **kw):
        tid = threading.get_ident()
        try:
            coarse_barrier.wait()
        except threading.BrokenBarrierError:
            with lock:
                seen["coarse_broken"] = True
        with lock:
            seen["coarse_threads"].append(tid)
        return _make_obs_from(real_obs)

    def fake_roi(gray, spec, hint, **kw):
        tid = threading.get_ident()
        try:
            roi_barrier.wait()
        except threading.BrokenBarrierError:
            with lock:
                seen["roi_broken"] = True
        with lock:
            seen["roi_threads"].append(tid)
        return _make_obs_from(real_obs)

    cfg = CaptureConfig()
    cfg.require_stationary = False
    col = AutoPairCollector(SPEC, cfg)
    baseline = {t.name for t in threading.enumerate()
                if t.name.startswith("calib-pair-detect")}
    cap_module.detect_board = fake_detect
    cap_module.detect_board_in_roi = fake_roi
    try:
        ok, why = col.offer(img, img)
        pool_created = col._pool is not None
    finally:
        cap_module.detect_board = real_detect
        cap_module.detect_board_in_roi = real_roi
    created = {t.name for t in threading.enumerate()
               if t.name.startswith("calib-pair-detect")} - baseline
    col.close()
    leftover = [t.name for t in threading.enumerate()
                if t.name.startswith("calib-pair-detect")]
    pool_cleared = col._pool is None

    # executor 已 shutdown（模拟正在关闭）时自动退回串行，不崩且结果照收
    col2 = AutoPairCollector(SPEC, cfg)
    dead = ThreadPoolExecutor(max_workers=1, thread_name_prefix="calib-pair-dead")
    dead.shutdown(wait=True)
    col2._pool = dead
    cap_module.detect_board = lambda *a, **k: _make_obs_from(real_obs)
    cap_module.detect_board_in_roi = lambda *a, **k: _make_obs_from(real_obs)
    try:
        ok_serial, why_serial = col2.offer(img, img)
        count_serial = col2.count
        pool_after_serial = col2._pool
    finally:
        cap_module.detect_board = real_detect
        cap_module.detect_board_in_roi = real_roi
        col2.close()

    print(f"  并行 offer -> ok={ok} count={col.count}  粗检线程数="
          f"{len(set(seen['coarse_threads']))} 精检线程数={len(set(seen['roi_threads']))}")
    print(f"  close 前线程={sorted(created)}  close 后残留={leftover}")
    print(f"  线程池 shutdown 后 offer -> ok={ok_serial} count={count_serial}")

    checks = [
        ("粗检两路并发：两个不同线程同时到达 Barrier（串行会 BrokenBarrier）",
         not seen["coarse_broken"] and len(set(seen["coarse_threads"])) == 2
         and len(seen["coarse_threads"]) == 2),
        ("精确复核两路并发：两个不同线程同时到达 Barrier",
         not seen["roi_broken"] and len(set(seen["roi_threads"])) == 2
         and len(seen["roi_threads"]) == 2),
        ("并行路径照常收下该帧（行为与串行一致）", ok is True and col.count == 1),
        ("线程池懒创建（offer 后 _pool 非空、确有 2 个 worker 线程）",
         pool_created and len(created) >= 2),
        ("close() 后 _pool 置空且没有残留 worker 线程（无泄漏）",
         pool_cleared and not leftover),
        ("executor 已 shutdown 时安全退回串行并正常收帧",
         ok_serial is True and count_serial == 1 and pool_after_serial is None),
        ("退回串行时 offer 原因仍按正常格式（不是异常）", "已收" in why_serial),
    ]
    for name, ok_ in checks:
        print(f"  [{'通过' if ok_ else '不达标'}] {name}")
    return all(ok_ for _n, ok_ in checks)


def _legacy_diagnose_frame(gray: np.ndarray, work_width: int = 640) -> str:
    """改造前的参考实现（逐字保留旧公式），只在测试里用来对拍输出。"""
    if gray is None or not isinstance(gray, np.ndarray) or gray.size == 0:
        return ""
    if gray.ndim != 2:
        return ""
    try:
        h, w = gray.shape[:2]
        if h < 8 or w < 8:
            return ""
        scale = 320.0 / float(w)
        small = cv2.resize(gray, (320, max(8, int(round(h * scale)))),
                           interpolation=cv2.INTER_AREA)
    except cv2.error:
        return ""
    mean = float(small.mean())
    white = float((small > 245).mean())
    black = float((small < 12).mean())
    sharp = float(cv2.Laplacian(small, cv2.CV_64F).var())
    p5, p95 = (float(v) for v in np.percentile(small, (5.0, 95.0)))
    spread = p95 - p5
    if mean < 12:
        return "整幅几乎全黑 —— 镜头被挡住了，或者这条流根本没打开"
    if black > 0.6:
        return f"画面 {black * 100:.0f}% 是死黑 —— 镜头被挡住或没打开"
    if mean < 30:
        return f"画面过暗（均值 {mean:.0f}）—— 补光或调高曝光"
    if white > 0.45 or mean > 240:
        return (f"画面 {white * 100:.0f}% 过曝（均值 {mean:.0f}）——"
                f"多半是逆光/正对强光源，或自动曝光被拉满；"
                f"挪开强光或关掉自动曝光再试")
    if spread < 70.0 and mean > 110:
        return (f"画面动态范围被压到只剩 {spread:.0f} 级（均值 {mean:.0f}）——"
                f"像蒙了一层雾：先擦镜头、撕掉保护膜，检查有没有起雾/结露、"
                f"或有没有东西紧贴镜头")
    if sharp < 25.0:
        return (f"画面细节很少（清晰度 {sharp:.1f}）——"
                f"跑焦或严重运动模糊；对准远处有细节的地方看能不能合焦")
    if white > 0.12:
        return (f"画面有 {white * 100:.0f}% 过曝区 ——"
                f"强光直射会把棋盘对比吃掉，转个方向或降低曝光")
    return ""


def _textured(h: int = 480, w: int = 640, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (h, w), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    cv2.rectangle(img, (80, 60), (300, 260), 240, -1)
    cv2.rectangle(img, (360, 140), (560, 380), 15, -1)
    return img


def test_diagnose_frame_parity_and_safety() -> bool:
    """第 7 节：diag 单趟直方图与旧实现各分支逐字一致 + NaN/空图安全。"""
    print("----- 7. diagnose_frame 直方图对拍（全分支）+ 空/坏输入安全 -----")
    sharp_img = _textured(480, 640, 0)
    dark_img = np.clip(15.0 + sharp_img.astype(np.float32) * 0.06, 0, 255).astype(np.uint8)
    black_img = np.zeros((480, 640), np.uint8)
    partial_black = sharp_img.copy()
    partial_black[:, :int(640 * 0.75)] = 0
    over_const = np.full((480, 640), 252, np.uint8)
    over_patch = sharp_img.copy()
    over_patch[:130, :] = 250
    haze = cv2.GaussianBlur(sharp_img, (0, 0), 1.2)
    fog_img = (haze.astype(np.float32) * 0.28 + 160).clip(0, 255).astype(np.uint8)
    blur_img = np.tile(np.linspace(0, 255, 640, dtype=np.uint8), (480, 1))
    scenes = {
        "sharp": sharp_img,
        "dark": dark_img,
        "black": black_img,
        "partial_black": partial_black,
        "over_const": over_const,
        "over_patch": over_patch,
        "fog": fog_img,
        "blur": blur_img,
    }
    for i in range(6):
        rng = np.random.default_rng(100 + i)
        scenes[f"random_{i}"] = rng.integers(0, 256, (97 + i, 131 + i), dtype=np.uint8)

    branch_parity = True
    numeric_parity = True
    max_diff = 0.0
    labels = set()
    for name, img in scenes.items():
        got = cap_module.diagnose_frame(img)
        want = _legacy_diagnose_frame(img)
        if got != want:
            branch_parity = False
            print(f"  [不达标] {name}: got={got!r} want={want!r}")
        labels.add(got)
        small = cv2.resize(img, (320, max(8, int(round(img.shape[0] * 320.0 / img.shape[1])))),
                           interpolation=cv2.INTER_AREA)
        total = float(small.size)
        hist = cv2.calcHist([small], [0], None, [256], [0, 256]).ravel().astype(np.float64)
        h_mean = float(np.dot(hist, np.arange(256, dtype=np.float64)) / total)
        h_white = float(hist[246:].sum() / total)
        h_black = float(hist[:12].sum() / total)
        h_p5, h_p95 = cap_module._hist_percentiles(np.cumsum(hist), total, (5.0, 95.0))
        l_p5, l_p95 = (float(v) for v in np.percentile(small, (5.0, 95.0)))
        diffs = [abs(h_mean - float(small.mean())),
                 abs(h_white - float((small > 245).mean())),
                 abs(h_black - float((small < 12).mean())),
                 abs(h_p5 - l_p5), abs(h_p95 - l_p95)]
        max_diff = max(max_diff, max(diffs))
        if max(diffs) >= 1e-6:
            numeric_parity = False
            print(f"  [不达标] {name} 统计量差 {diffs}")

    # 确认各分支都被真实覆盖（不是所有场景都返回同一句）
    branch_markers = ["", "整幅几乎全黑", "死黑", "过暗", "过曝", "蒙了一层雾",
                      "细节很少", "过曝区"]
    covered = sum(1 for m in branch_markers if any(m in s for s in labels))

    safety = {
        "None": cap_module.diagnose_frame(None) == "",
        "empty_array": cap_module.diagnose_frame(np.array([], dtype=np.uint8)) == "",
        "zero_size": cap_module.diagnose_frame(np.zeros((0, 0), np.uint8)) == "",
        "too_short": cap_module.diagnose_frame(np.zeros((4, 64), np.uint8)) == "",
        "too_narrow": cap_module.diagnose_frame(np.zeros((64, 4), np.uint8)) == "",
        "1d_array": cap_module.diagnose_frame(np.zeros((20,), np.uint8)) == "",
        "non_ndarray": cap_module.diagnose_frame("not an image") == "",
        "nan_float": cap_module.diagnose_frame(np.full((48, 64), np.nan, np.float32)) == "",
        "inf_float": cap_module.diagnose_frame(np.full((48, 64), np.inf, np.float32)) == "",
        "bad_channels": cap_module.diagnose_frame(np.zeros((32, 32, 2), np.uint8)) == "",
    }
    try:
        bgr_note = cap_module.diagnose_frame(np.zeros((32, 32, 3), np.uint8))
        bgr_ok = isinstance(bgr_note, str) and bool(bgr_note)
    except Exception:
        bgr_ok = False
    safety["bgr_3ch_works"] = bgr_ok

    print(f"  场景数 {len(scenes)}，逐场景输出与旧实现一致={branch_parity}；"
          f"统计量最大差={max_diff:.3e}；覆盖分支标记 {covered}/{len(branch_markers)}")
    print(f"  空/坏输入安全：{sum(safety.values())}/{len(safety)} 通过")

    checks = [
        ("全部场景（含随机图）输出与旧实现逐字一致（所有分支）",
         branch_parity and len(scenes) >= 12),
        ("mean/white/black/p5/p95 与旧公式数值一致（< 1e-6 灰级）", numeric_parity),
        ("各诊断分支都被真实触发（不是空转对拍）", covered == len(branch_markers)),
        ("None / 空图 / 0 尺寸 / 坏维度 / 非有限浮点 / 坏通道返回空串不崩",
         all(safety[k] for k in safety if k != "bgr_3ch_works")),
        ("3 通道 BGR 正常输入也能给诊断串（不崩）", safety["bgr_3ch_works"]),
    ]
    for name, ok_ in checks:
        print(f"  [{'通过' if ok_ else '不达标'}] {name}")
    return all(ok_ for _n, ok_ in checks)


def test_gate_guards_nan_inf_nonpositive() -> bool:
    """第 8 节：focus_gate / stillness_gate / still_px_limit 的 NaN/Inf/<=0 守卫。"""
    print("----- 8. 清晰度/停稳门 NaN/Inf/<=0 守卫 -----")
    bad_focus = [None, float("nan"), float("inf"), float("-inf"),
                 0, 0.0, -1.0, -500.0, "abc", True]
    fg_results = []
    for v in bad_focus:
        try:
            ok_, _why = focus_gate(v)
            fg_results.append(ok_ is False)
        except Exception:
            fg_results.append(False)
    fg_zero_floor = focus_gate(0.0, floor=0.0, abs_min=None)[0]
    fg_neg_floor = focus_gate(-5.0, floor=-10.0, abs_min=-20.0)[0]
    fg_nan_med = focus_gate(1200.0, median_focus=float("nan"), n_samples=10)[0]
    fg_none_med = focus_gate(1200.0, median_focus=None, n_samples=10)[0]
    fg_bad_params = True
    for kw in (dict(floor=None), dict(min_ratio=None), dict(n_samples=None),
               dict(abs_min=None, median_focus=float("inf"))):
        try:
            r = focus_gate(1200.0, **kw)
            fg_bad_params = fg_bad_params and isinstance(r, tuple) and len(r) == 2
        except Exception:
            fg_bad_params = False
    fg_ok = focus_gate(1200.0)
    fg_floor = focus_gate(180.0)

    bad_fps = [None, float("nan"), float("inf"), float("-inf"), -30.0, 0.0, "abc", True]
    sg_ok_all = True
    for v in bad_fps:
        try:
            g = stillness_gate(v)
            finite = all(np.isfinite(x) for x in (g.fps, g.max_px_per_frame,
                                                  g.velocity_px_s, g.window_s))
            if not (finite and g.fps == 0.0 and g.max_px_per_frame == 3.0
                    and g.hold_frames == 6 and g.scaled is False):
                sg_ok_all = False
        except Exception:
            sg_ok_all = False
    g30 = stillness_gate(30.0)
    g526 = stillness_gate(526.0)
    legacy_30 = (g30.fps == 30.0 and g30.max_px_per_frame == 3.0
                 and g30.hold_frames == 6 and g30.velocity_px_s == 90.0
                 and g30.scaled is False and abs(g30.window_s - 0.2) < 1e-12)
    scaled_526 = (g526.scaled is True and g526.max_px_per_frame < 0.25
                  and g526.hold_frames >= 100 and g526.window_s >= 0.19
                  and abs(still_px_limit(g526, 0.2) - 18.0) < 0.1)
    bad_param_ok = True
    for kw in (dict(stationary_max_px=float("nan")),
               dict(stationary_max_px=float("inf")),
               dict(stationary_max_px=None),
               dict(stationary_max_px=-5.0),
               dict(auto_hold=float("nan")),
               dict(auto_hold=float("inf")),
               dict(auto_hold=None),
               dict(auto_hold=-3)):
        try:
            g = stillness_gate(526.0, **kw)
            if not all(np.isfinite(x) for x in (g.fps, g.max_px_per_frame,
                                                g.velocity_px_s, g.window_s)):
                bad_param_ok = False
            if g.max_px_per_frame < 0.0 or g.hold_frames < 1:
                bad_param_ok = False
        except Exception:
            bad_param_ok = False
    g526_nan = stillness_gate(526.0, stationary_max_px=float("nan"))

    spl_bad_dt = [None, float("nan"), float("inf"), float("-inf"), 0, 0.0, -0.1, "abc"]
    dt_ok = True
    for dt in spl_bad_dt:
        try:
            v = still_px_limit(g526, dt)
            if not (np.isfinite(v) and v == 0.0):
                dt_ok = False
        except Exception:
            dt_ok = False
    spl_unscaled_dt = (still_px_limit(g30, float("nan")) == 3.0
                       and still_px_limit(g30, None) == 3.0
                       and still_px_limit(g30, 0.002) == 3.0)
    spl_malformed = (still_px_limit(None, 0.2) == 0.0
                     and still_px_limit(dataclasses.replace(
                         g30, max_px_per_frame=float("nan")), 0.1) == 0.0
                     and still_px_limit(dataclasses.replace(
                         g30, max_px_per_frame=float("inf")), 0.1) == 0.0
                     and still_px_limit(dataclasses.replace(
                         g526, velocity_px_s=float("nan")), 0.2) == 0.0
                     and still_px_limit(dataclasses.replace(
                         g526, velocity_px_s=float("inf")), 0.2) == 0.0)

    checks = [
        ("focus_gate: None/NaN/±Inf/<=0/非数字/bool 全部拒收且不崩",
         all(fg_results)),
        ("focus_gate: 即使 floor<=0 也挡 focus<=0（非正度量不冒充清晰）",
         fg_zero_floor is False and fg_neg_floor is False),
        ("focus_gate: 正常帧仍放行、低于地板仍拒（不误伤）",
         fg_ok[0] is True and fg_floor[0] is False and "地板" in fg_floor[1]),
        ("focus_gate: 中位数 NaN/None 或门限参数为 None 不崩",
         fg_nan_med is True and fg_none_med is True and fg_bad_params),
        ("stillness_gate: NaN/±Inf/<=0/None/非数字 fps 全部回落老默认",
         sg_ok_all),
        ("stillness_gate: 30 fps 与 526 fps 既有行为逐项不变",
         legacy_30 and scaled_526),
        ("stillness_gate: 非法 stationary_max_px/auto_hold 产出有限非负门限",
         bad_param_ok and g526_nan.max_px_per_frame == 0.0),
        ("still_px_limit: 高帧率下 NaN/±Inf/<=0/None/非数字 dt 返回 0（有限）",
         dt_ok),
        ("still_px_limit: 非换算档不受 dt 影响（老行为不变）", spl_unscaled_dt),
        ("still_px_limit: 门限为 None 或含 NaN/Inf 字段时返回 0（有限）",
         spl_malformed),
    ]
    for name, ok_ in checks:
        print(f"  [{'通过' if ok_ else '不达标'}] {name}")
    return all(ok_ for _n, ok_ in checks)


def test_offer_and_fps_guards() -> bool:
    """第 9 节：AutoPairCollector 的 fps / offer 输入守卫。"""
    print("----- 9. AutoPairCollector fps / offer 输入守卫 -----")
    img = render_board()
    cfg = CaptureConfig()
    cfg.require_stationary = False
    col = AutoPairCollector(SPEC, cfg, fps=float("nan"))
    fps_guards = []
    fps_guards.append(col.fps == 0.0)
    for bad in (float("inf"), float("-inf"), -5.0, None, "abc", True):
        col.fps = bad
        fps_guards.append(col.fps == 0.0)
    col.fps = 526.0
    fps_guards.append(col.fps == 526.0)

    bad_inputs = [
        (None, img), (img, None),
        (np.zeros((0, 0), np.uint8), img),
        (img, np.zeros((0,), np.uint8)),
        (np.zeros((10, 10, 2), np.uint8), img),
        ("bad", img), (np.zeros((5,), np.uint8), img),
    ]
    bad_results = []
    for l_img, r_img in bad_inputs:
        try:
            ok_, why_ = col.offer(l_img, r_img)
            bad_results.append(ok_ is False and bool(why_))
        except Exception:
            bad_results.append(False)

    real_obs = detect_board(img, SPEC, exhaustive=True)
    real_detect = cap_module.detect_board
    real_roi = cap_module.detect_board_in_roi
    nan_obs = _make_obs_from(real_obs, focus=float("nan"))
    cap_module.detect_board = lambda *a, **k: nan_obs
    cap_module.detect_board_in_roi = lambda *a, **k: nan_obs
    try:
        ok_nan, why_nan = col.offer(img, img)
    finally:
        cap_module.detect_board = real_detect
        cap_module.detect_board_in_roi = real_roi
        col.close()

    print(f"  fps 守卫 {sum(fps_guards)}/{len(fps_guards)}；"
          f"坏输入拒收 {sum(bad_results)}/{len(bad_results)}；"
          f"focus=NaN 帧 -> ok={ok_nan} why={why_nan}")
    checks = [
        ("collector 的 fps 构造/setter 对 NaN/±Inf/<=0/None/非数字回落 0",
         all(fps_guards)),
        ("offer 对 None / 空图 / 0 尺寸 / 坏通道 / 非 ndarray 明确拒收不崩",
         all(bad_results)),
        ("检测器返回 focus=NaN 时被清晰度守卫拒收（不把 NaN 帧收进来）",
         ok_nan is False and ("清晰度" in why_nan or "focus" in why_nan)),
    ]
    for name, ok_ in checks:
        print(f"  [{'通过' if ok_ else '不达标'}] {name}")
    return all(ok_ for _n, ok_ in checks)


def main() -> int:
    print("=" * 70)
    print("角点出身自测（检测器可辨识 / 回退显式 / 禁止混用 / 并行与守卫）")
    print("=" * 70)
    logging.disable(logging.CRITICAL)
    results = []
    for fn in (test_provenance_is_recorded,
               test_fallback_is_explicit,
               test_roi_passes_detector_through,
               test_mixed_detectors_are_rejected,
               test_consistent_pair_still_passes,
               test_parallel_detection_and_close,
               test_diagnose_frame_parity_and_safety,
               test_gate_guards_nan_inf_nonpositive,
               test_offer_and_fps_guards):
        results.append(fn())
        print()
    ok = all(results)
    print("判定结果：" + ("全部通过" if ok else "有不达标项"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
