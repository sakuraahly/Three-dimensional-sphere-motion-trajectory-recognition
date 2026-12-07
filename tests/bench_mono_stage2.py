"""Stage 2 性能基准：优化前 / 优化后跑同一脚本，对比输出即可。

测四件事（brief §三）：
1. ``calibrate_mono`` 在 12 张整板图 / 12 张满屏无白边图上的端到端耗时；
2. 逐帧独立检测 ``detect_board`` 串行 vs ``ThreadPoolExecutor`` 并行（同一批图）；
3. 单目检测器 color / hough / specular 在 1920x1080 合成帧上的单帧延迟；
4. ``scan_mono_sessions`` 在 60 个会话目录上的扫描耗时。

输出一行 JSON，便于前后两次直接对比。合成图渲染不计入耗时（只测被测函数）。
"""
from __future__ import annotations

import json
import statistics
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
for _p in (ROOT, ROOT / "src", ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import selftest_mono_calib as smc                      # noqa: E402
from apps._mono_sessions import scan_mono_sessions    # noqa: E402
from calib.board import detect_board                  # noqa: E402
from calib.mono_calib import calibrate_mono          # noqa: E402
from sphere_tracker.config import DetectorConfig     # noqa: E402
from sphere_tracker.detectors import build_detector  # noqa: E402
from sphere_tracker.types import FrameContext        # noqa: E402


def _ms(fn, reps: int = 1) -> float:
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, (time.perf_counter() - t0) * 1000.0)
    return best


def _render_inputs(tmp: Path):
    (tmp / "full").mkdir(exist_ok=True)
    (tmp / "edge").mkdir(exist_ok=True)
    full = smc._render(tmp / "full", 12)
    edge = smc._write_edge_images(
        tmp / "edge", 12, W=smc.EDGE_W, H=smc.EDGE_H, K=smc.EDGE_K,
        D=smc.EDGE_D, L=smc.EDGE_L, ss=smc.EDGE_SS, z_mm=smc.EDGE_Z)
    return full, edge


def _detect_all(grays, parallel: bool) -> None:
    def one(g):
        return detect_board(g, smc.EDGE_SPEC)

    if parallel:
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(one, grays))
    else:
        for g in grays:
            one(g)
    return 0.0


def _detectors(frame: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    out: dict[str, float] = {}
    for method in ("color", "hough", "specular"):
        cfg = DetectorConfig(method=method)
        det = build_detector(cfg)
        ctx = FrameContext(t=0.0, gray=gray)
        times = []
        for _ in range(15):
            t0 = time.perf_counter()
            det.detect(frame, ctx)
            times.append((time.perf_counter() - t0) * 1000.0)
        out[method] = round(statistics.median(times), 3)
    return out


def _sessions(tmp: Path, n: int) -> Path:
    base = tmp / "sessions"
    for i in range(n):
        d = base / f"20261201-{i % 60:02d}{i // 60:04d}"
        (d / "derived").mkdir(parents=True, exist_ok=True)
        (d / "session.json").write_text(json.dumps({
            "schema": "mono-session/1", "created": "2026-12-01 12:00:00",
            "label": f"bench-{i}", "camera": "main", "width": 1920,
            "height": 1080, "fps": 30, "frame_count": 100,
            "duration_s": 3.3, "encoder": "hfyuv",
        }), encoding="utf-8")
        (d / "clip.mkv").write_bytes(b"")
    return base


def main() -> int:
    result: dict[str, float | dict] = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        full, edge = _render_inputs(tmp)

        result["calib_full_ms"] = round(
            _ms(lambda: calibrate_mono(full, smc.SPEC, min_regions=1)), 1)
        result["calib_partial_ms"] = round(
            _ms(lambda: calibrate_mono(edge, smc.EDGE_SPEC, min_regions=1)), 1)

        # 检测并行化对照（同一批满屏图，OpenCV 释放 GIL；读图不计入）
        grays = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in edge]
        result["detect_seq_ms"] = round(_ms(lambda: _detect_all(grays, False)), 1)
        result["detect_par4_ms"] = round(_ms(lambda: _detect_all(grays, True)), 1)

        # 单目检测器：1920x1080 合成帧（中间一个亮球 + 渐变背景）
        frame = np.full((smc.H, smc.W, 3), 40, np.uint8)
        cv2.circle(frame, (smc.W // 2, smc.H // 2), 120, (235, 235, 235), -1)
        result["detectors_ms"] = _detectors(frame)

        base = _sessions(tmp, 60)
        result["scan60_ms"] = round(_ms(lambda: scan_mono_sessions(base), reps=5), 2)

    print("BENCH " + json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
