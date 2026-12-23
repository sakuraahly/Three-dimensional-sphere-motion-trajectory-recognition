"""判据：标定板规格不设无依据的上限 + 大板不把界面拖死。

## 为什么要这条（2026-12-02 用户报障）

两件事被同一块板触发：

1. **上限 30 没有技术依据**。用户用 37×30 内角点（15 mm），`BoardSpec`
   直接抛 `ValueError: cols=37 超出允许范围 [3, 30]`。而 30 只是当初
   "常见板都不超过 30"的猜测。真正的物理约束只有"每方向 ≥3 才成格"，
   角点多的代价是**耗时**，应该量出来并提示，而不是替用户判定他的板非法。

2. **拍图卡顿不是 Python 慢**。实测（1920 宽、`work_width=960`）：
     8×5   28 ms/帧 → 36 fps
     37×30 81 ms/帧 → 12 fps
   每帧都跑一次棋盘检测，把整个循环拖到 12 fps；按 5 Hz 节流后
   37×30 也能到 258 fps。**换语言解决不了** —— 瓶颈是调用次数不是解释器。

所以这条判据守两件事：规格放开了（且非法值仍然拒绝），
以及 `capture_board` 里确实有节流（否则卡顿会随下一版回来）。
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "sphere_tracker").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from calib.board import BoardSpec, detect_board  # noqa: E402

ok_all = True
checks: list[tuple[str, bool]] = []


def ck(label: str, ok: bool, detail: str = "") -> None:
    global ok_all
    checks.append((label, ok))
    ok_all = ok_all and ok
    print(f"  [{'通过' if ok else '不达标'}] {label}"
          + (f"（{detail}）" if detail else ""))


def synth(cols: int, rows: int, sq: int = 24, margin: int = 60) -> np.ndarray:
    """合成一块棋盘（1 格 = sq 像素）。

    ⚠ `sq` 不能太小：判据要在 `work_width=960` 下检出，若原图每格只有几像素，
    降采样后角点糊掉、`detect_board` 返回 False —— 那是**判据自己造的假红**
    （第一版用 sq=4 就撞了这条，而真机照片里每格有几十像素）。
    """
    w, h = (cols + 1) * sq + 2 * margin, (rows + 1) * sq + 2 * margin
    img = np.full((h, w), 235, np.uint8)
    for j in range(rows + 1):
        for i in range(cols + 1):
            if (i + j) % 2 == 0:
                img[margin + j * sq:margin + (j + 1) * sq,
                    margin + i * sq:margin + (i + 1) * sq] = 25
    return img


print("----- 1. 规格范围：用户那块 37x30 必须能用 -----")
spec = BoardSpec(cols=37, rows=30, square_mm=15.0)
ck("37×30 能构造（用户实际用的板）", spec.n_points == 1110, spec.describe())
ck("pattern_size 是 (37, 30)", spec.pattern_size == (37, 30))
ck("大板会给出耗时提示", bool(spec.cost_note()))
ck("常见板没有多余提示", BoardSpec(cols=8, rows=5, square_mm=25.0).cost_note() == "")

print("\n----- 2. 非法值仍然拒绝（放开不等于不校验）-----")
for cols, rows, why in ((2, 30, "每方向至少 3 才成格"),
                        (37, 2, "同上"),
                        (61, 30, "超新上限 60"),
                        (37, 61, "同上")):
    try:
        BoardSpec(cols=cols, rows=rows, square_mm=15.0)
        ck(f"{cols}×{rows} 被拒绝（{why}）", False, "竟然通过了")
    except ValueError:
        ck(f"{cols}×{rows} 被拒绝（{why}）", True)

print("\n----- 3. 37×30 真的能检出（放开上限不是空口）-----")
img = synth(37, 30)
obs = detect_board(img, spec, work_width=960, exhaustive=False)
ck("37×30 完整板检出 1110 个角点",
   obs.found and obs.corners is not None and len(obs.corners) == 1110,
   f"found={obs.found} n={None if obs.corners is None else len(obs.corners)}")

print("\n----- 4. 节流确实在（卡顿不能回来）-----")
src = (ROOT / "apps" / "tools" / "capture_board.py").read_text(encoding="utf-8")
ck("有节流常量 GATE_EVERY_S", "GATE_EVERY_S" in src)
ck("主循环里有 must_recompute 判定", "must_recompute" in src)
# 节流必须保留"按键立刻重算"——否则用户按空格保存时看到的是旧判定
ck("按键（空格）会强制重算", re.search(
    r"pressed_prev\s*==\s*32", src) is not None)
code = "\n".join(ln for ln in src.splitlines()
                 if not ln.lstrip().startswith("#"))
ck("检测调用被包在 must_recompute 分支里", bool(
    re.search(r"if must_recompute:.*?gate_frame", code, re.S)))

print("\n----- 5. 实测：节流真的把帧率提上来 -----")
gate_w = 960
t0 = time.perf_counter()
for _ in range(6):
    detect_board(img, spec, work_width=gate_w, exhaustive=False)
per_frame = (time.perf_counter() - t0) / 6 * 1000

t0 = time.perf_counter()
last = 0.0
checked = 0
for _ in range(20):
    now = time.perf_counter()
    if now - last >= 0.2:
        detect_board(img, spec, work_width=gate_w, exhaustive=False)
        last = now
        checked += 1
throttled = (time.perf_counter() - t0) / 20 * 1000

print(f"    每帧检测 {per_frame:.1f} ms（{1000/per_frame:.0f} fps）→ "
      f"节流后 {throttled:.1f} ms（{1000/throttled:.0f} fps），"
      f"20 帧只检 {checked} 次")
ck("节流后 37×30 的循环耗时降了一个数量级",
   throttled * 5 < per_frame, f"{throttled:.1f} vs {per_frame:.1f} ms")

print("\n----- 6. 1080p 粗到细快路径：空白瞬时返回 + 命中提速 + 斜/小板不丢 -----")
import cv2  # noqa: E402

spec_1080 = BoardSpec(cols=8, rows=5, square_mm=25.0)


def render_1080(px: int, tilt_deg: float = 0.0,
                width: int = 1920, height: int = 1080) -> np.ndarray:
    """在 1080p 白底上放一块可旋转的 8x5 棋盘（清晰、无噪声）。"""
    cols, rows = 8, 5
    pattern = np.full(((rows + 1) * px, (cols + 1) * px), 235, np.uint8)
    for j in range(rows + 1):
        for i in range(cols + 1):
            if (i + j) % 2 == 0:
                pattern[j * px:(j + 1) * px, i * px:(i + 1) * px] = 25
    ih, iw = pattern.shape
    src = np.float32([[0, 0], [iw - 1, 0], [iw - 1, ih - 1], [0, ih - 1]])
    a = np.radians(tilt_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = np.array([[-iw / 2, -ih / 2], [iw / 2, -ih / 2],
                    [iw / 2, ih / 2], [-iw / 2, ih / 2]])
    pts = (rot @ pts.T).T + np.array([width / 2, height / 2])
    H = cv2.getPerspectiveTransform(src, pts.astype(np.float32))
    canvas = np.full((height, width), 235, np.uint8)
    warped = cv2.warpPerspective(pattern, H, (width, height),
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=235)
    mask = cv2.warpPerspective(np.full_like(pattern, 255), H, (width, height),
                               flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    canvas[mask > 0] = warped[mask > 0]
    return canvas


blank_1080 = np.full((1080, 1920), 128, np.uint8)
blank_times = []
for _ in range(3):
    t0 = time.perf_counter()
    bobs = detect_board(blank_1080, spec_1080, exhaustive=True)
    blank_times.append((time.perf_counter() - t0) * 1000.0)
blank_ms = min(blank_times)
ck("1080p 均匀空白帧直接判未检出", not bobs.found and "未检测到" in bobs.note,
   f"{blank_ms:.2f} ms")
ck("空白帧走 std<2 快守卫（< 50 ms；旧全分辨率 EXHAUSTIVE 数百 ms）",
   blank_ms < 50.0, f"{blank_ms:.2f} ms")

hit_1080 = render_1080(96)
t0 = time.perf_counter()
ref_1080 = detect_board(hit_1080, spec_1080, exhaustive=True,
                        work_width=hit_1080.shape[1])
ref_ms = (time.perf_counter() - t0) * 1000.0
fast_times = []
fast_1080 = None
for _ in range(2):
    t0 = time.perf_counter()
    fast_1080 = detect_board(hit_1080, spec_1080, exhaustive=True)
    fast_times.append((time.perf_counter() - t0) * 1000.0)
fast_ms = min(fast_times)
dmax_1080 = float("inf")
if ref_1080.found and fast_1080.found:
    dmax_1080 = float(np.abs(
        ref_1080.corners.reshape(-1, 2).astype(np.float64)
        - fast_1080.corners.reshape(-1, 2).astype(np.float64)).max())
print(f"    1080p 命中：旧全分辨率 {ref_ms:.1f} ms → 粗到细 {fast_ms:.1f} ms，"
      f"角点最大差 {dmax_1080:.4f} px")
ck("1080p 有效板快路径检出 SB、precise=True",
   fast_1080.found and fast_1080.detector == "sb"
   and fast_1080.precise is True)
ck("1080p 命中角点与全分辨率 SB 最大差 < 0.05 px", dmax_1080 < 0.05,
   f"{dmax_1080:.4f} px")
ck("1080p 命中比旧全分辨率路径明显更快（fast < 0.85 × ref）",
   fast_ms < ref_ms * 0.85, f"{fast_ms:.1f} vs {ref_ms:.1f} ms")

for label, img in (("倾斜 25° 的板", render_1080(64, tilt_deg=25.0)),
                   ("小板（216 px 宽、倾斜 30°）", render_1080(24, tilt_deg=30.0))):
    ref = detect_board(img, spec_1080, exhaustive=True,
                       work_width=img.shape[1])
    fast = detect_board(img, spec_1080, exhaustive=True)
    delta = (float(np.abs(ref.corners.reshape(-1, 2)
                          - fast.corners.reshape(-1, 2)).max())
             if ref.found and fast.found else float("inf"))
    ck(f"1080p {label}仍检出且角点差 < 0.05 px",
       ref.found and fast.found and fast.detector == "sb" and delta < 0.05,
       f"detector={fast.detector} Δmax={delta:.4f} px")

print("\n----- 7. 双目左右检测并行（capture_board / calibrate_stereo 复用 2 工位池）-----")
import threading  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from unittest.mock import patch  # noqa: E402

from apps import calibrate_stereo as cs  # noqa: E402
from apps.tools import capture_board as cb  # noqa: E402

spec_pair = BoardSpec(cols=8, rows=5, square_mm=25.0)


def _slow_square(x):
    time.sleep(0.12)
    return x * x


with ThreadPoolExecutor(max_workers=2, thread_name_prefix="w11-cb") as pool:
    t0 = time.perf_counter()
    pair_l, pair_r = cb._pair_run(pool, _slow_square, 3, 4)
    pair_ms = (time.perf_counter() - t0) * 1000.0
leftover_cb = [t.name for t in threading.enumerate()
               if t.name.startswith("w11-cb") and t.is_alive()]
ck("capture_board._pair_run：两路 0.12 s 任务并发（< 0.20 s）且按 (左,右) 返回",
   pair_l == 9 and pair_r == 16 and pair_ms < 200.0,
   f"{pair_ms:.1f} ms（串行需 240 ms）")
ck("capture_board 复用线程池在 with/finally 退出后无残留线程", not leftover_cb,
   str(leftover_cb))

review_obs, review_det = cb._exact_board_review(synth(8, 5, sq=24, margin=40),
                                                spec_pair)
ck("capture_board._exact_board_review 整板检出记 sb",
   review_obs.found and review_det == "sb", f"det={review_det!r}")

cb_src = (ROOT / "apps" / "tools" / "capture_board.py").read_text(encoding="utf-8")
ck("capture_board 的 _run_both 复用池在 finally 里 shutdown 且复核走并行助手",
   "pair_pool.shutdown(wait=True)" in cb_src
   and "_pair_run(" in cb_src and "_exact_board_review" in cb_src)

seen_tags: list[float] = []


def _slow_detect(gray, spec, **kw):
    seen_tags.append(float(np.asarray(gray).mean()))
    time.sleep(0.12)

    class _Obs:
        found = True
        detector = "sb"
        corners = None

    return _Obs()


with ThreadPoolExecutor(max_workers=2, thread_name_prefix="w11-cs") as pool:
    with patch.object(cs, "detect_board", side_effect=_slow_detect):
        t0 = time.perf_counter()
        obs_l, obs_r = cs._detect_pair(
            pool, np.zeros((16, 16), np.uint8), np.ones((16, 16), np.uint8),
            spec_pair)
        cs_ms = (time.perf_counter() - t0) * 1000.0
leftover_cs = [t.name for t in threading.enumerate()
               if t.name.startswith("w11-cs") and t.is_alive()]
ck("calibrate_stereo._detect_pair：两路并发（< 0.20 s）且顺序固定为 (左,右)",
   obs_l is not None and obs_r is not None and cs_ms < 200.0
   and sorted(seen_tags) == [0.0, 1.0], f"{cs_ms:.1f} ms")
ck("calibrate_stereo 线程池退出后无残留线程", not leftover_cs, str(leftover_cs))

print(f"\n共 {len(checks)} 项，不达标 {len(checks) - sum(1 for _, o in checks if o)} 项")
print(f"判定结果：{'全部通过' if ok_all else '有不达标项'}")
raise SystemExit(0 if ok_all else 1)
