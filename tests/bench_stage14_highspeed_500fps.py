"""Stage 14 synthetic 500-frame throughput and accuracy benchmark.

Run with the project Python. Video encoding is setup; decoding is reported
separately from the pipeline-only gate. No camera or persistent data is used.
"""
from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
for path in (ROOT, ROOT / "src", ROOT / "apps", ROOT / "apps" / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from calib.params import StereoRig
from sphere_tracker.config import AppConfig, ColorConfig
from sphere_tracker.detectors.color import ColorBlobDetector
from sphere_tracker.pipeline import SpherePipeline
from sphere_tracker.sources import SourceInfo, open_source
from stereo.triangulate import StereoReconstructor
import capture_board as cb
import record_mono

N = 500


def scene(width: int, height: int, x: int, y: int) -> np.ndarray:
    """Deterministic room-like luminance texture plus a sharp red target."""
    yy, xx = np.ogrid[:height, :width]
    lum = (40 + ((xx // 19 + yy // 13) % 5) * 20).astype(np.uint8)
    frame = np.repeat(lum[:, :, None], 3, axis=2)
    cv2.circle(frame, (x, y), 17, (0, 0, 240), -1, cv2.LINE_AA)
    return frame


def frames(width: int, height: int, offset: int = 0) -> list[np.ndarray]:
    return [scene(width, height, width // 2 + (i % 20) - 10 - offset,
                  height // 2 + (i % 7) - 3) for i in range(20)]


def pipeline() -> SpherePipeline:
    cfg = AppConfig()
    cfg.detector.color = ColorConfig.preset("red_ball")
    return SpherePipeline(cfg)


def check_rate(label: str, seconds: float, limit: float = 1.0) -> None:
    fps = N / seconds
    print(f"{label}: {seconds:.4f} s / {fps:.1f} FPS")
    assert seconds < limit, f"{label}: {fps:.1f} FPS < {N / limit:.1f} FPS"


def mono(width: int, height: int) -> None:
    bank = frames(width, height)
    pipe = pipeline()
    pipe.process(bank[0], -1 / 500)
    sampled = {}
    start = time.perf_counter()
    hits = 0
    for i in range(N):
        frame = bank[i % len(bank)]
        result = pipe.process(frame, i / 500)
        hits += result.detection is not None
        if i % 50 == 0:
            sampled[i] = (frame, result.detection)
    elapsed = time.perf_counter() - start
    check_rate(f"mono {width}x{height}", elapsed)
    assert hits == N, f"mono detection hits {hits}/{N}"
    center_error = radius_error = 0.0
    for frame, actual in sampled.values():
        fresh = ColorBlobDetector(pipe.cfg.detector).detect(frame)[0]
        center_error = max(center_error, float(np.hypot(actual.x - fresh.x, actual.y - fresh.y)))
        radius_error = max(radius_error, abs(actual.radius - fresh.radius))
    print(f"  hits={hits}, center_error={center_error:.3f}px, radius_error={radius_error:.3f}px")
    assert center_error < 1.5 and radius_error < 1.5


def decoded_video() -> None:
    bank = frames(720, 300)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "stage14.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 500, (720, 300))
        assert writer.isOpened(), "MJPG writer unavailable"
        try:
            for i in range(N):
                writer.write(bank[i % len(bank)])
        finally:
            writer.release()
        src = open_source(str(path))
        pipe = pipeline()
        pipe_seconds = 0.0
        hits = 0
        start = time.perf_counter()
        try:
            for _ in range(N):
                ok, frame, ts = src.read()
                assert ok and frame is not None
                t0 = time.perf_counter()
                hits += pipe.process(frame, ts).detection is not None
                pipe_seconds += time.perf_counter() - t0
        finally:
            src.release()
        total = time.perf_counter() - start
    check_rate("decoded pipeline-only", pipe_seconds)
    print(f"decoded read+process: {total:.4f} s / {N / total:.1f} FPS; hits={hits}/{N}")
    assert hits == N


def stereo() -> None:
    width, height = 720, 300
    k = np.array([[600., 0., width / 2], [0., 600., height / 2], [0., 0., 1.]])
    z = np.zeros(5)
    eye = np.eye(3)
    p1 = k @ np.column_stack((eye, np.zeros(3)))
    p2 = k @ np.column_stack((eye, np.array([-0.10, 0., 0.])))
    rig = StereoRig(k, z, k.copy(), z.copy(), eye, np.array([-0.10, 0., 0.]),
                    (width, height), R1=eye, R2=eye, P1=p1, P2=p2)
    recon = StereoReconstructor(rig)
    left, right = frames(width, height), frames(width, height, offset=30)
    pl, pr = pipeline(), pipeline()
    pl.process(left[0], -1 / 500)
    pr.process(right[0], -1 / 500)
    matched = 0
    start = time.perf_counter()
    for i in range(N):
        t = i / 500
        dl = pl.process(left[i % 20], t).detection
        dr = pr.process(right[i % 20], t).detection
        matched += recon.update(t, dl, [dr] if dr is not None else []) is not None
    check_rate("stereo dual-eye+triangulate", time.perf_counter() - start)
    print(f"  matched={matched}/{N}")
    assert matched >= 490


class MemorySource:
    def __init__(self, frame: np.ndarray):
        self.frame = frame
        self.index = 0
        self.info = SourceInfo("video", frame.shape[1], frame.shape[0], 500., "memory", "")

    def read(self):
        if self.index >= N:
            return False, None, self.index / 500
        self.index += 1
        return True, self.frame, self.index / 500

    def release(self):
        pass


def app_loops() -> None:
    frame = scene(1920, 1080, 960, 540)
    args = cb._build_parser().parse_args(["--no-show", "--auto", "--target", "1"])
    spec = cb.BoardSpec(cols=8, rows=5, square_mm=15.)
    source = MemorySource(frame)
    # Gate is intentionally stubbed: measure capture orchestration and throttle,
    # while board detection itself is exercised in selftest_capture_health.
    empty_gate = (cb.BoardObservation(), float("inf"), False, "no board", None)
    with tempfile.TemporaryDirectory() as directory, \
            patch.object(cb, "_open_source", return_value=source), \
            patch.object(cb, "gate_frame", return_value=empty_gate):
        start = time.perf_counter()
        rc = cb._run_single(args, spec, Path(directory))
        elapsed = time.perf_counter() - start
    check_rate("capture_board headless loop", elapsed)
    assert source.index == N and rc == 3

    started = threading.Event()
    def slow_gate(_frame):
        started.set()
        time.sleep(0.2)
        return (True,)

    worker = cb._AsyncGateWorker(slow_gate)
    try:
        worker.submit((frame,))
        assert started.wait(1.0), "slow gate never started"
        start = time.perf_counter()
        for _ in range(N):
            worker.submit((frame,))
            worker.latest()
        elapsed = time.perf_counter() - start
    finally:
        worker.stop()
    check_rate("async gate submit+latest", elapsed, 0.15)
    assert not worker._thread.is_alive()

    last_preview = -1.0
    start = time.perf_counter()
    preview_calls = 0
    for i in range(N):
        now = i / 500
        if now - last_preview >= record_mono.PREVIEW_EVERY_S:
            record_mono._preview_frame(frame, "capture", (255, 255, 255))
            preview_calls += 1
            last_preview = now
    elapsed = time.perf_counter() - start
    check_rate("record_mono throttled preview", elapsed, 0.5)
    print(f"  previews={preview_calls}/{N}")


def main() -> int:
    try:
        mono(720, 300)
        mono(1920, 1080)
        decoded_video()
        stereo()
        app_loops()
        return 0
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
