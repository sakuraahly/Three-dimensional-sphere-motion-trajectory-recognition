"""轻量可重复：实时双目按 ``b`` 的原始两路编码相对开销（不碰相机）。

用途：回答「双路原始录像对主循环帧率的影响有多大」。做法是同一路**可控帧流**
跑三遍生产 `run_loop` + `_Ui.write_frame`：

  1. 不录制（基线，只跑检测/三角测量的空转）；
  2. 只录检测画面（``v``）；
  3. 检测画面 + 原始左右两路（``b``）。

判据不设硬阈值（编码耗时随机器/编码器波动），只打印每对开销；它测的是**编码
相对开销**的真实量级，不是绝对性能。真实运行时检测/三角测量（约 17 ms/路）会
稀释这个比例，所以这里的百分比是**上限**。

用法::

    python tests/bench_realtime_record_overhead.py [--frames N] [--size WxH]
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np

import apps.run_realtime_stereo as rts


class _Pipe:
    """最小 pipeline 替身：不算检测，只为让主循环走通。"""

    def process(self, frame, t):
        return types.SimpleNamespace(track=None, detection=None, detect_ms=0.0)

    def render(self, frame, res, health=None, display_width=None):
        return frame

    def reset(self):
        pass


class _Args:
    def __init__(self, record):
        self.record = record
        self.no_3d = False


class _Source:
    """可控帧源：第 i 对左路 30fps、右路 25fps 的时间戳（真值不重要）。"""

    kind = "camera"

    def __init__(self, n, w, h):
        self.n, self.w, self.h, self.i = n, w, h, 0
        self.dropped_pairs = 0

    def read_pair(self, max_skew_ms=None):
        if self.i >= self.n:
            return False, None, None, 0.0, 0.0, None, 0, 0
        i = self.i
        self.i += 1
        fl = np.full((self.h, self.w, 3), 60, np.uint8)
        fr = np.full((self.h, self.w, 3), 50, np.uint8)
        return True, fl, fr, 100.0 + i / 30.0, 100.0 + i / 25.0, 0.0, i + 1, i + 1

    def stalled_sides(self, timeout=1.0):
        return (False, False)

    def release(self):
        pass


def _measure(mode: str, n: int, w: int, h: int) -> float:
    with tempfile.TemporaryDirectory(prefix="bench_raw_") as td:
        ui = rts._Ui(
            _Args(str(Path(td) / "canvas.mp4")),
            types.SimpleNamespace(detector=types.SimpleNamespace(method="color")),
            _Pipe(), _Pipe(), None, object(), fps=30.0)
        if mode:
            ui._toggle_record(mode)
        t0 = time.perf_counter()
        rts.run_loop(lambda: _Source(n, w, h), _Pipe(), _Pipe(), None,
                     max_frames=n, display_width=0, panel_on=False, log_every=0,
                     render_every_s=0.0,
                     on_frame=lambda c, s: (ui.write_frame(c, s), True)[1])
        dt = time.perf_counter() - t0
        ui.close()
        return dt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="实时双目原始录像开销（不碰相机）")
    ap.add_argument("--frames", type=int, default=120, help="每轮处理多少对帧")
    ap.add_argument("--size", default="960x540", help="合成帧尺寸 WxH")
    args = ap.parse_args(argv)
    w, h = (int(v) for v in args.size.lower().split("x"))
    n = max(2, int(args.frames))

    base = _measure("", n, w, h)
    canvas = _measure("canvas", n, w, h)
    both = _measure("both", n, w, h)
    print(f"帧对 {n}，合成帧 {w}x{h}（空循环，无检测；比例是**上限**）")
    print(f"  不录制             {base * 1000 / n:6.1f} ms/对  ({n / base:5.1f} FPS)")
    print(f"  只录检测画面 v      {canvas * 1000 / n:6.1f} ms/对  "
          f"(净增 {(canvas - base) * 1000 / n:5.1f} ms/对)")
    print(f"  检测+原始两路 b     {both * 1000 / n:6.1f} ms/对  "
          f"(净增 {(both - base) * 1000 / n:5.1f} ms/对)")
    print(f"  三路编码相对开销约 {(both / base - 1) * 100:+.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
