"""Stage 8 一次性剖析：先量后改，输出真实数字（JSON，不编造）。

用法（全部前台）：

    python -B tests/bench_stage8_native_profile.py all
    python -B tests/bench_stage8_native_profile.py saddle
    python -B tests/bench_stage8_native_profile.py detectors
    python -B tests/bench_stage8_native_profile.py pipeline
    python -B tests/bench_stage8_native_profile.py queue

这是**测量工具**，不是回归判据：不进 47 个判据的计数，不写任何仓库文件，
只把 stdout 的 `PROFILE {...}` JSON 抄进测绘文档。
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
for _p in (ROOT, ROOT / "src", ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from calib import subgrid_axial as sa                    # noqa: E402
from sphere_tracker import _native_core                  # noqa: E402


def _median_ms(fn, reps: int, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    xs = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        xs.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(xs), 3)


# ---------------------------------------------------------------------------
# 满屏无白边棋盘渲染（与单目自测同口径：超采样 + 透视反投影 + INTER_AREA）
# ---------------------------------------------------------------------------
def render_checkerboard(w: int, h: int, fx: float, fy: float, k1: float,
                        square_mm: float, z_mm: float, ss: int = 3) -> np.ndarray:
    cx, cy = w / 2.0, h / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], np.float64)
    D = np.array([k1, 0.0, 0.0, 0.0, 0.0], np.float64)
    ys, xs = np.mgrid[0:h * ss, 0:w * ss]
    pts = np.empty((xs.size, 1, 2), np.float32)
    pts[:, 0, 0] = ((xs + 0.5) / ss - 0.5).ravel()
    pts[:, 0, 1] = ((ys + 0.5) / ss - 0.5).ravel()
    und = cv2.undistortPoints(pts, K, D).reshape(-1, 2)
    idx = (np.floor(und[:, 0] * z_mm / square_mm).astype(np.int64)
           + np.floor(und[:, 1] * z_mm / square_mm).astype(np.int64))
    board = ((idx & 1).astype(np.uint8) * 255).reshape(h * ss, w * ss)
    return cv2.resize(board, (w, h), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# 1. detect_saddle_lattice 逐阶段剖析（逐行复刻，计时点之外与实现一致）
# ---------------------------------------------------------------------------
def saddle_profiled(gray: np.ndarray, out: dict) -> tuple[np.ndarray, np.ndarray]:
    from scipy.spatial import cKDTree

    h, w = gray.shape
    t = time.perf_counter()

    crop = gray[h // 6:5 * h // 6, w // 6:5 * w // 6].astype(np.float64)
    gx = np.abs(cv2.Sobel(crop, cv2.CV_64F, 1, 0, ksize=3)).mean(axis=0)
    gy = np.abs(cv2.Sobel(crop, cv2.CV_64F, 0, 1, ksize=3)).mean(axis=1)
    px = sa._estimate_pitch_1d(gx)
    py = sa._estimate_pitch_1d(gy)
    est_p0 = 0.5 * (px + py)
    out["pitch_fft_ms"] = (time.perf_counter() - t) * 1000.0

    t = time.perf_counter()
    sigma = max(1.2, est_p0 * 0.12)
    g_f = gray.astype(np.float64)
    g_f = (g_f - g_f.mean()) / (g_f.std() + 1e-6)
    sm = cv2.GaussianBlur(g_f, (0, 0), sigma)
    ixx = cv2.Sobel(sm, cv2.CV_64F, 2, 0, ksize=3)
    iyy = cv2.Sobel(sm, cv2.CV_64F, 0, 2, ksize=3)
    ixy = cv2.Sobel(sm, cv2.CV_64F, 1, 1, ksize=3)
    saddle = ixy * ixy - ixx * iyy
    out["hessian_ms"] = (time.perf_counter() - t) * 1000.0

    t = time.perf_counter()
    margin = max(8, int(est_p0 * 0.55))
    saddle[:margin, :] = 0
    saddle[-margin:, :] = 0
    saddle[:, :margin] = 0
    saddle[:, -margin:] = 0
    nms_r = max(3, int(est_p0 * 0.42))
    dil = cv2.dilate(saddle, np.ones((2 * nms_r + 1, 2 * nms_r + 1), np.uint8))
    positive = saddle[saddle > 0]
    thresh = float(np.percentile(positive, 85)) * 0.25
    mask = (saddle == dil) & (saddle > thresh)
    ys, xs = np.where(mask)
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    out["nms_ms"] = (time.perf_counter() - t) * 1000.0
    out["n_candidates"] = int(xs.size)

    t = time.perf_counter()
    nn_tree = cKDTree(pts)
    nn_d, _ = nn_tree.query(pts, k=2)
    est_p = float(np.median(nn_d[:, 1]))
    out["nn_pitch_ms"] = (time.perf_counter() - t) * 1000.0

    t = time.perf_counter()
    win = max(3, min(7, int(est_p * 0.28)))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    pts_sub = cv2.cornerSubPix(
        gray, pts.reshape(-1, 1, 2).copy(), (win, win), (-1, -1), crit
    ).reshape(-1, 2).astype(np.float64)
    out["subpix_ms"] = (time.perf_counter() - t) * 1000.0

    t = time.perf_counter()
    cx0 = float(pts_sub[:, 0].mean())
    cy0 = float(pts_sub[:, 1].mean())
    seed_idx = int(np.argmin(np.hypot(pts_sub[:, 0] - cx0, pts_sub[:, 1] - cy0)))
    diffs = pts_sub - pts_sub[seed_idx]
    dists = np.linalg.norm(diffs, axis=1)
    cand = (dists > est_p * 0.65) & (dists < est_p * 1.40)
    cand_diffs = diffs[cand]
    cand_norm = np.linalg.norm(cand_diffs, axis=1) + 1e-9
    vx = cand_diffs[int(np.argmax(cand_diffs[:, 0] / cand_norm))]
    vy = cand_diffs[int(np.argmax(cand_diffs[:, 1] / cand_norm))]
    out["seed_basis_ms"] = (time.perf_counter() - t) * 1000.0

    t = time.perf_counter()
    tree = cKDTree(pts_sub)
    out["bfs_tree_build_ms"] = (time.perf_counter() - t) * 1000.0

    t = time.perf_counter()
    tol = est_p * 0.25
    grid: dict[tuple[int, int], np.ndarray] = {(0, 0): pts_sub[seed_idx]}
    visited: set[int] = {seed_idx}
    queue: deque[tuple[int, int]] = deque([(0, 0)])
    queries = 0
    while queue:
        ci, cj = queue.popleft()
        p0 = grid[(ci, cj)]
        for di, dj, base_v in ((1, 0, vx), (-1, 0, -vx), (0, 1, vy), (0, -1, -vy)):
            ni, nj = ci + di, cj + dj
            if (ni, nj) in grid:
                continue
            if (ci - di, cj - dj) in grid:
                step = p0 - grid[(ci - di, cj - dj)]
            else:
                step = base_v
            dist, idx = tree.query(p0 + step)
            queries += 1
            idx_i = int(idx)
            if dist < tol and idx_i not in visited:
                grid[(ni, nj)] = pts_sub[idx_i]
                visited.add(idx_i)
                queue.append((ni, nj))
    out["bfs_loop_ms"] = (time.perf_counter() - t) * 1000.0
    out["bfs_query_calls"] = queries
    out["est_p_px"] = round(est_p, 4)
    out["tol_px"] = round(tol, 4)

    ij = np.array(list(grid.keys()), dtype=np.int32)
    uv = np.array(list(grid.values()), dtype=np.float64)
    out["n_corners"] = int(len(grid))
    out["grid_cols"] = int(ij[:, 0].max() - ij[:, 0].min() + 1)
    out["grid_rows"] = int(ij[:, 1].max() - ij[:, 1].min() + 1)
    return ij, uv


def profile_saddle() -> dict:
    result: dict = {}
    for tag, (w, h) in (("720x540", (720, 540)), ("1280x720", (1280, 720))):
        gray = render_checkerboard(w, h, fx=610.0 if w == 720 else 1000.0,
                                   fy=610.0 if w == 720 else 1000.0,
                                   k1=-0.10 if w == 720 else -0.08,
                                   square_mm=15.0, z_mm=300.0 if w == 720 else 330.0)
        stage: dict = {}
        ij, uv = saddle_profiled(gray, stage)
        ij2, uv2 = sa.detect_saddle_lattice(gray)
        exact = bool(np.array_equal(ij, ij2) and np.array_equal(uv, uv2))
        stages = [k for k in stage if k.endswith("_ms")]
        agg = {k: [] for k in stages}
        for _ in range(7):
            cur: dict = {}
            saddle_profiled(gray, cur)
            for k in stages:
                agg[k].append(cur[k])
        breakdown = {k: round(statistics.median(v), 3) for k, v in agg.items()}
        breakdown["sum_stages_ms"] = round(sum(breakdown.values()), 3)
        breakdown["total_replicated_ms"] = _median_ms(
            lambda: saddle_profiled(gray, {}), 7)
        breakdown["total_real_ms"] = _median_ms(
            lambda: sa.detect_saddle_lattice(gray), 7)
        breakdown["replica_exact"] = exact
        breakdown.update({k: v for k, v in stage.items() if not k.endswith("_ms")})
        breakdown["n_calls_query_per_corner"] = round(
            stage["bfs_query_calls"] / max(stage["n_corners"], 1), 2)
        result[tag] = breakdown
    return result


# ---------------------------------------------------------------------------
# 2. 1920x1080 真实纹理单帧检测器
# ---------------------------------------------------------------------------
def profile_detectors() -> dict:
    from sphere_tracker.config import DetectorConfig
    from sphere_tracker.detectors import build_detector
    from sphere_tracker.types import FrameContext

    h, w = 1080, 1920
    rng = np.random.default_rng(20261206)
    # 纹理背景：多尺度随机块 + 模糊，模拟房间/书架的高边缘密度
    coarse = rng.integers(0, 256, (h // 16, w // 16), dtype=np.uint8)
    frame = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    frame = cv2.addWeighted(frame, 0.55,
                            cv2.GaussianBlur(frame, (0, 0), 7), 0.45, 0)
    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    cv2.circle(frame, (w // 2, h // 2), 95, (235, 235, 235), -1, lineType=cv2.LINE_AA)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    out: dict = {}
    for method in ("color", "hough", "specular"):
        det = build_detector(DetectorConfig(method=method))
        ctx = FrameContext(t=0.0, gray=gray)
        det.detect(frame, ctx)  # warmup
        reps = 2 if method == "hough" else 7
        out[method] = _median_ms(lambda: det.detect(frame, ctx), reps, warmup=0)
    return out


# ---------------------------------------------------------------------------
# 3. 双目三角测量 / 跨视图细化 / SpherePipeline.process 端到端分解
# ---------------------------------------------------------------------------
def profile_pipeline() -> dict:
    from sphere_tracker.config import AppConfig
    from sphere_tracker.pipeline import SpherePipeline
    from stereo import angled_geometry as ag

    out: dict = {}

    # (a) 双目 angled_geometry：原生 vs 纯 NumPy 回退，同 300 对
    r = np.random.default_rng(20261203)
    n = 300
    xyz = np.column_stack([r.uniform(-0.6, 0.6, n), r.uniform(-0.4, 0.4, n),
                           r.uniform(0.8, 2.5, n)])
    K = np.array([[800.0, 0.0, 360.0], [0.0, 800.0, 270.0], [0.0, 0.0, 1.0]])
    D = np.zeros(5)
    R = cv2.Rodrigues(np.array([0.0, np.deg2rad(35.0), 0.0]))[0]
    T = np.array([-0.55, 0.02, 0.15])
    world_r = (R @ xyz.T).T
    p_l = np.array([ag._project_pixel(p, K, D) for p in xyz])
    p_r = np.array([ag._project_pixel(p, K, D) for p in world_r])

    def native():
        for i in range(n):
            ag.triangulate_pixels(K, D, K, D, R, T, p_l[i], p_r[i])

    orig = _native_core.available
    try:
        out["angled_native_ms_300"] = _median_ms(native, 3)
        _native_core.available = lambda: False
        out["angled_numpy_ms_300"] = _median_ms(native, 3)
    finally:
        _native_core.available = orig

    # (b) SpherePipeline.process() 单帧分解（1280x720，颜色球 + 默认跟踪/预测）
    cfg = AppConfig()
    cfg.camera.ball_diameter_m = 0.04
    pipe = SpherePipeline(cfg, enable_subpixel_refine=True)
    frame = np.full((720, 1280, 3), 45, np.uint8)
    rng2 = np.random.default_rng(1234)
    noise = rng2.integers(0, 30, (720, 1280), dtype=np.int16).astype(np.uint8)
    frame[:, :, 0] += noise
    frame[:, :, 1] += noise
    frame[:, :, 2] += noise
    cv2.circle(frame, (660, 350), 62, (235, 235, 235), -1, lineType=cv2.LINE_AA)

    times: dict[str, list[float]] = {
        k: [] for k in ("motion", "detect", "track", "predict", "refine_gate", "depth")
    }

    def timed(obj, name, key):
        orig_fn = getattr(obj, name)

        def wrap(*args, **kw):
            t0 = time.perf_counter()
            r = orig_fn(*args, **kw)
            times[key].append((time.perf_counter() - t0) * 1000.0)
            return r
        setattr(obj, name, wrap)
        return orig_fn

    wrapped = []
    wrapped.append(timed(pipe.motion_estimator, "estimate", "motion"))
    wrapped.append(timed(pipe.detector, "detect", "detect"))
    wrapped.append(timed(pipe.tracker, "update", "track"))
    wrapped.append(timed(pipe.predictor, "predict", "predict"))
    wrapped.append(timed(pipe, "_refine_and_gate", "refine_gate"))
    wrapped.append(timed(pipe, "apply_depth", "depth"))

    for i in range(16):
        pipe.process(frame, t=i / 30.0)
    for key in ("motion", "detect", "track", "predict", "refine_gate", "depth"):
        vals = times[key][-15:]
        out[f"pipe_{key}_ms"] = round(statistics.median(vals), 3) if vals else 0.0

    e2e = []
    for i in range(16, 30):
        t0 = time.perf_counter()
        pipe.process(frame, t=i / 30.0)
        e2e.append((time.perf_counter() - t0) * 1000.0)
    out["pipe_process_ms"] = round(statistics.median(e2e), 3)
    return out


# ---------------------------------------------------------------------------
# 4. 采集队列接入面 + LatestFrameCamera 零拷贝检查
# ---------------------------------------------------------------------------
def profile_queue() -> dict:
    import threading

    from sphere_tracker.sources import LatestFrameCamera

    out: dict = {}
    out["native_queue_bindings"] = [
        name for name in ("frame_ring", "capture_queue", "sm_frame")
        if hasattr(_native_core, name)
    ]
    out["native_queue_c_abi_exports"] = []  # 静态确认：Rust 模块只导出 Rust API
    for name in ("sm_frame_ring_push", "sm_capture_queue_submit", "sm_frame"):
        lib = _native_core._ensure_loaded()
        if lib is not None and hasattr(lib, name):
            out["native_queue_c_abi_exports"].append(name)

    class _FakeSource:
        def __init__(self):
            self.frame = np.full((64, 64, 3), 7, np.uint8)

        def read(self):
            return True, self.frame, time.perf_counter()

        def release(self):
            pass

        @property
        def info(self):
            return None

    src = _FakeSource()
    cam = LatestFrameCamera(src)
    try:
        f1 = cam.wait_first(timeout=2.0)
        _seq2, f2, t2 = cam.latest()
        t1 = t2
        out["latest_zero_copy"] = bool(
            f1 is not None and f2 is not None
            and np.shares_memory(f1, src.frame)
            and np.shares_memory(f2, src.frame)
            and id(f1) == id(f2)
            and t1 == t2)
    finally:
        cam.stop()
    out["native_version"] = _native_core.version()
    out["native_dll"] = str(_native_core.dll_path())
    return out


def main() -> int:
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    result: dict = {}
    if what in ("all", "saddle"):
        result["saddle"] = profile_saddle()
    if what in ("all", "detectors"):
        result["detectors"] = profile_detectors()
    if what in ("all", "pipeline"):
        result["pipeline"] = profile_pipeline()
    if what in ("all", "queue"):
        result["queue"] = profile_queue()
    print("PROFILE " + json.dumps(result, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
