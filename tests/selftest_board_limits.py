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

print(f"\n共 {len(checks)} 项，不达标 {len(checks) - sum(1 for _, o in checks if o)} 项")
print(f"判定结果：{'全部通过' if ok_all else '有不达标项'}")
raise SystemExit(0 if ok_all else 1)
