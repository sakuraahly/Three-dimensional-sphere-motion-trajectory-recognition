"""Stage 12 优化前后对比：同一批图，纯 Python/OpenCV 全回退 vs Rust v5 混合路径。

用法（前台）：

    python -B tests/bench_stage8_native_parity.py

输出 `PARITY {...}` JSON：

- `detect_saddle_lattice`：720×540×12、1280×720、1920×1080 的中位延迟/吞吐/
  角点数，6 组 ΔZ=100 mm 轴向标定的 fx/fy/k1/RMS/ΔZ 差值；
- `ColorDetector`：1920×1080 红/橙球优化前后耗时 + 中心/半径误差。

"优化前"同时禁用 `saddle_hessian_peaks`、`saddle_nms_peaks` 与 `lattice_bfs_grow`
（鞍点峰值、NMS 与格网 BFS 都走纯 Python/OpenCV），"优化后"三条原生路径全开
（小图/小核走 v4 全融合，大图/大核走 OpenCV SIMD Hessian + v5 Rust NMS + BFS）。
精度判据：`|ΔRMS| < 0.01 px`、`|Δfx/fx| < 0.1%`、ColorDetector 中心/半径误差 < 0.5 px，
并要求 720×540 / 1280×720 / 1920×1080 三档全正加速（零回退劣化）。
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
for _p in (ROOT, ROOT / "src", ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bench_stage8_native_profile import render_checkerboard  # noqa: E402
from calib import subgrid_axial as sa                        # noqa: E402
from sphere_tracker import _native_core as nc                # noqa: E402
from sphere_tracker.config import ColorConfig, DetectorConfig  # noqa: E402
from sphere_tracker.detectors import build_detector          # noqa: E402
from sphere_tracker.types import FrameContext                # noqa: E402

SQ_MM = 15.0
DZ_MM = 100.0
NEAR_Z = [280.0, 290.0, 300.0, 310.0, 320.0, 330.0]
REPS = 9


def _median_ms(fn, reps: int = REPS) -> float:
    fn()
    xs = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        xs.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(xs), 3)


def _ab_median_ms(fn_a, fn_b, reps: int = REPS):
    """交错 A/B 计时（逐轮交替先后），消除机器负载漂移与固定顺序偏差。"""
    fn_a()
    fn_b()
    xs, ys = [], []
    for r in range(reps):
        if r % 2 == 0:
            order = ((fn_a, xs), (fn_b, ys))
        else:
            order = ((fn_b, ys), (fn_a, xs))
        for fn, bucket in order:
            t0 = time.perf_counter()
            fn()
            bucket.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(xs), 3), round(statistics.median(ys), 3)


def detect_with(gray: np.ndarray, native: bool):
    """native=False 同时禁用 v4 鞍点峰值、v5 NMS 与 v3 格网 BFS，强制全回退。"""
    orig_peaks = nc.saddle_hessian_peaks
    orig_nms = nc.saddle_nms_peaks
    orig_bfs = nc.lattice_bfs_grow
    if not native:
        nc.saddle_hessian_peaks = lambda *_a, **_k: None  # type: ignore[assignment]
        nc.saddle_nms_peaks = lambda *_a, **_k: None      # type: ignore[assignment]
        nc.lattice_bfs_grow = lambda *_a, **_k: None      # type: ignore[assignment]
    try:
        return sa.detect_saddle_lattice(gray)
    finally:
        nc.saddle_hessian_peaks = orig_peaks
        nc.saddle_nms_peaks = orig_nms
        nc.lattice_bfs_grow = orig_bfs


def _color_case(label: str, bgr, preset: str, cx: int, cy: int, radius: int) -> dict:
    """1920×1080 合成球：原生预热后逐帧计时，中心/半径对真值与对回退都校验。"""
    h, w = 1080, 1920
    yy, xx = np.mgrid[0:h, 0:w]
    frame = np.full((h, w, 3), (35, 38, 40), dtype=np.uint8)
    frame[((xx - cx) ** 2 + (yy - cy) ** 2) <= radius * radius] = bgr
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ctx = FrameContext(t=0.0, gray=gray)

    cfg = DetectorConfig(method="color")
    for key, value in vars(ColorConfig.preset(preset)).items():
        setattr(cfg.color, key, value)

    # 优化后：第一帧建立 _prev_center，其后走原生单遍路径。
    det_native = build_detector(cfg)
    det_native.detect(frame, ctx)
    t_native = _median_ms(lambda: det_native.detect(frame, ctx), reps=7)
    out_native = det_native.detect(frame, ctx)
    native_used = bool(out_native and (out_native[0].extra or {}).get("native_fast"))

    # 优化前：强制 _native_core.available() == False，走既有 OpenCV 轮廓流水线。
    cfg_fb = DetectorConfig(method="color")
    for key, value in vars(ColorConfig.preset(preset)).items():
        setattr(cfg_fb.color, key, value)
    det_fb = build_detector(cfg_fb)
    orig_avail = nc.available
    nc.available = lambda: False  # type: ignore[assignment]
    try:
        det_fb.detect(frame, ctx)
        t_fb = _median_ms(lambda: det_fb.detect(frame, ctx), reps=7)
        out_fb = det_fb.detect(frame, ctx)
    finally:
        nc.available = orig_avail

    def _errs(out):
        if not out:
            return -1.0, -1.0
        return (float(np.hypot(out[0].x - cx, out[0].y - cy)),
                float(abs(out[0].radius - radius)))

    ec_n, er_n = _errs(out_native)
    ec_f, er_f = _errs(out_fb)
    cross_c = (float(np.hypot(out_native[0].x - out_fb[0].x,
                              out_native[0].y - out_fb[0].y))
               if out_native and out_fb else -1.0)
    cross_r = (float(abs(out_native[0].radius - out_fb[0].radius))
               if out_native and out_fb else -1.0)
    return {
        "label": label,
        "native_used": native_used,
        "t_native_ms": t_native,
        "t_fallback_ms": t_fb,
        "speedup": round(t_fb / max(t_native, 1e-6), 3),
        "center_err_native": round(ec_n, 4),
        "radius_err_native": round(er_n, 4),
        "center_err_fallback": round(ec_f, 4),
        "radius_err_fallback": round(er_f, 4),
        "native_vs_fallback_center": round(cross_c, 4),
        "native_vs_fallback_radius": round(cross_r, 4),
        "pass": bool(native_used and ec_n < 0.5 and er_n < 0.5
                     and ec_f < 0.5 and er_f < 0.5
                     and cross_c < 0.5 and cross_r < 0.5),
    }


def main() -> int:
    out: dict = {"version": nc.version(), "dll": str(nc.dll_path())}

    images = []
    for z in NEAR_Z:
        images.append(("near", render_checkerboard(720, 540, 610.0, 610.0, -0.10,
                                                   SQ_MM, z)))
    for z in NEAR_Z:
        images.append(("far", render_checkerboard(720, 540, 610.0, 610.0, -0.10,
                                                  SQ_MM, z + DZ_MM)))
    big = render_checkerboard(1280, 720, 1000.0, 1000.0, -0.08, SQ_MM, 330.0)
    # Stage 12：fx/fy 按分辨率同比放大（1000→1500），保持视场与棋盘图案一致。
    big1080 = render_checkerboard(1920, 1080, 1500.0, 1500.0, -0.08, SQ_MM, 330.0)

    per_image = []
    for idx, (tag, gray) in enumerate(images):
        ij_n, uv_n = detect_with(gray, True)
        ij_p, uv_p = detect_with(gray, False)
        per_image.append({
            "idx": idx, "tag": tag,
            "corners_native": int(len(ij_n)),
            "corners_fallback": int(len(ij_p)),
            "ij_exact": bool(np.array_equal(ij_n, ij_p)),
            "uv_exact": bool(np.array_equal(uv_n, uv_p)),
        })
    out["per_image"] = per_image
    out["all_ij_exact"] = all(p["ij_exact"] for p in per_image)
    out["all_uv_exact"] = all(p["uv_exact"] for p in per_image)

    # 单帧延迟：12 张 720x540 的中位 + 1280x720（交错 A/B 消除漂移）
    ab = [_ab_median_ms(lambda g=g: detect_with(g, False),
                        lambda g=g: detect_with(g, True)) for _, g in images]
    fb_ms = [p[0] for p in ab]
    na_ms = [p[1] for p in ab]
    out["720x540_12img_fallback_ms_median"] = round(statistics.median(fb_ms), 3)
    out["720x540_12img_native_ms_median"] = round(statistics.median(na_ms), 3)
    out["720x540_speedup"] = round(
        out["720x540_12img_fallback_ms_median"] / max(out["720x540_12img_native_ms_median"], 1e-6), 3)
    out["720x540_fallback_fps"] = round(1000.0 / out["720x540_12img_fallback_ms_median"], 2)
    out["720x540_native_fps"] = round(1000.0 / out["720x540_12img_native_ms_median"], 2)

    out["1280x720_fallback_ms"], out["1280x720_native_ms"] = _ab_median_ms(
        lambda: detect_with(big, False), lambda: detect_with(big, True))
    out["1280x720_speedup"] = round(
        out["1280x720_fallback_ms"] / max(out["1280x720_native_ms"], 1e-6), 3)
    out["1280x720_fallback_fps"] = round(1000.0 / out["1280x720_fallback_ms"], 2)
    out["1280x720_native_fps"] = round(1000.0 / out["1280x720_native_ms"], 2)

    # Stage 12：1280×720 / 1920×1080 混合路径 vs 纯 OpenCV 全回退逐位一致
    big_ij_n, big_uv_n = detect_with(big, True)
    big_ij_p, big_uv_p = detect_with(big, False)
    out["1280x720_corners_native"] = int(len(big_ij_n))
    out["1280x720_corners_fallback"] = int(len(big_ij_p))
    out["1280x720_ij_exact"] = bool(np.array_equal(big_ij_n, big_ij_p))
    out["1280x720_uv_exact"] = bool(np.array_equal(big_uv_n, big_uv_p))

    out["1920x1080_fallback_ms"], out["1920x1080_native_ms"] = _ab_median_ms(
        lambda: detect_with(big1080, False), lambda: detect_with(big1080, True))
    out["1920x1080_speedup"] = round(
        out["1920x1080_fallback_ms"] / max(out["1920x1080_native_ms"], 1e-6), 3)
    out["1920x1080_fallback_fps"] = round(1000.0 / out["1920x1080_fallback_ms"], 2)
    out["1920x1080_native_fps"] = round(1000.0 / out["1920x1080_native_ms"], 2)

    big1080_ij_n, big1080_uv_n = detect_with(big1080, True)
    big1080_ij_p, big1080_uv_p = detect_with(big1080, False)
    out["1920x1080_corners_native"] = int(len(big1080_ij_n))
    out["1920x1080_corners_fallback"] = int(len(big1080_ij_p))
    out["1920x1080_ij_exact"] = bool(np.array_equal(big1080_ij_n, big1080_ij_p))
    out["1920x1080_uv_exact"] = bool(np.array_equal(big1080_uv_n, big1080_uv_p))

    # 三档全正加速（零回退劣化）——Stage 12 硬指标
    out["three_res_all_positive"] = bool(
        out["720x540_speedup"] > 1.0
        and out["1280x720_speedup"] > 1.0
        and out["1920x1080_speedup"] > 1.0)
    out["all_res_exact"] = bool(
        out["all_ij_exact"] and out["all_uv_exact"]
        and out["1280x720_ij_exact"] and out["1280x720_uv_exact"]
        and out["1920x1080_ij_exact"] and out["1920x1080_uv_exact"])

    # 标定回收：6 组 (近, 远) ΔZ=100 mm
    pairs = [(images[p][1], images[p + 6][1]) for p in range(6)]
    orig_peaks = nc.saddle_hessian_peaks
    orig_nms = nc.saddle_nms_peaks
    orig_bfs = nc.lattice_bfs_grow
    nc.saddle_hessian_peaks = lambda *_a, **_k: None  # type: ignore[assignment]
    nc.saddle_nms_peaks = lambda *_a, **_k: None      # type: ignore[assignment]
    nc.lattice_bfs_grow = lambda *_a, **_k: None      # type: ignore[assignment]
    try:
        res_p = sa.solve_axial_pairs(pairs, square_mm=SQ_MM, delta_z_mm=DZ_MM)
    finally:
        nc.saddle_hessian_peaks = orig_peaks
        nc.saddle_nms_peaks = orig_nms
        nc.lattice_bfs_grow = orig_bfs
    res_n = sa.solve_axial_pairs(pairs, square_mm=SQ_MM, delta_z_mm=DZ_MM)

    keys = ("fx", "fy", "cx", "cy", "rms_px")
    out["calib"] = {k: {
        "fallback": round(float(getattr(res_p, k)), 6),
        "native": round(float(getattr(res_n, k)), 6),
        "abs_diff": round(abs(float(getattr(res_p, k)) - float(getattr(res_n, k))), 9),
    } for k in keys}
    out["calib"]["k1"] = {
        "fallback": round(float(res_p.dist[0]), 9),
        "native": round(float(res_n.dist[0]), 9),
        "abs_diff": round(abs(float(res_p.dist[0] - res_n.dist[0])), 12),
    }
    out["calib"]["dz_verify_mm"] = {
        "fallback": [round(v, 4) for v in res_p.dz_verify_mm],
        "native": [round(v, 4) for v in res_n.dz_verify_mm],
        "max_abs_diff": round(max(abs(a - b) for a, b in
                                  zip(res_p.dz_verify_mm, res_n.dz_verify_mm)), 9),
    }
    out["calib_exact"] = all(
        out["calib"][k]["abs_diff"] == 0.0
        for k in (*keys, "k1")
    ) and out["calib"]["dz_verify_mm"]["max_abs_diff"] == 0.0
    rel_fx = out["calib"]["fx"]["abs_diff"] / max(abs(out["calib"]["fx"]["fallback"]), 1e-9)
    out["calib_rel_fx"] = round(rel_fx, 9)
    out["calib_abs_rms_diff"] = out["calib"]["rms_px"]["abs_diff"]
    out["calib_within_tolerance"] = bool(rel_fx < 0.001 and out["calib_abs_rms_diff"] < 0.01)

    # 1920×1080 红/橙球 ColorDetector 优化前后对比
    out["color"] = [
        _color_case("red", (20, 25, 230), "red_ball", 960, 540, 100),
        _color_case("orange", (30, 150, 235), "orange_ball", 1120, 600, 90),
    ]
    out["color_pass"] = all(c["pass"] for c in out["color"])

    print("PARITY " + json.dumps(out, sort_keys=True, ensure_ascii=False))
    # 精度判据用容差（ΔRMS / Δfx），不要求亚像素 uv 逐位相等（v4 融合路径
    # 与 OpenCV 的 cornerSubPix 数值有 ±1e-3 px 级差异，属正常范围）。
    return 0 if (out["calib_within_tolerance"] and out["color_pass"]
                 and out["three_res_all_positive"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
