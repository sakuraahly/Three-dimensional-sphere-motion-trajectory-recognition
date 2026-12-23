"""双目链路自测：同步 + 极线配对 + 三角测量。

用已知真值的合成双目装置验证 stereo/ 包：
  1. 同步：造一段带闪光的亮度序列，把其中一路人为平移 k 帧，看能不能找回来；
  2. 配对 + 三角测量：把已知三维点投到两路，再让程序反算回去，看误差；
  3. FOV 自动对齐：1.5x 合成视场差、同视场、空白帧、序列化往返。

    python tests/selftest_stereo_pipeline.py
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import warnings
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

from calib import StereoRig
from stereo import (
    SMOOTH_METHODS,
    Kalman3D,
    MatchConfig,
    PredictConfig,
    StereoReconstructor,
    SyncConfig,
    detect_bounce,
    find_offset,
    fit_ballistic,
    fuse_depth,
    jitter_rms,
    match_epipolar,
    mono_depth,
    predict,
    savgol_trajectory,
    smooth_trajectory,
    stereo_depth,
    timestamp_offset,
)
from stereo.fov_align import FovAlignment, estimate_fov_alignment
from stereo.joint_refine import describe_result, refine_pair
from stereo.motion import (kinematics, resample_uniform, smooth_positions,
                           split_segments)
from stereo.sync import brightness_jumps, brightness_series
from stereo.triangulate import (anchor_accepts, anchor_problem,
                                build_radius_anchor, epipolar_gate_px,
                                rectify_point_left, rectify_point_right)
from stereo.visualization import (
    build_trajectory_payload, export_session_visualization, load_seeds, write_seeds,
)
from sphere_tracker.geometry import refine_circle_subpixel_checked
from sphere_tracker.types import Detection


def _K(fx, fy, cx, cy):
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)


def make_rig(size=(1280, 720)):
    K1 = _K(900.0, 900.0, 640.0, 360.0)
    K2 = _K(880.0, 880.0, 620.0, 355.0)
    D1 = np.zeros(5)
    D2 = np.zeros(5)
    R, _ = cv2.Rodrigues(np.radians([0.5, -1.0, 0.3]))
    T = np.array([-0.100, 0.0015, 0.002], np.float64).reshape(3, 1)
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0
    )
    return StereoRig(K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, image_size=size,
                     R1=R1, R2=R2, P1=P1, P2=P2, Q=Q), (K1, D1, K2, D2, R, T)


# --------------------------------------------------------------------------
def test_sync() -> bool:
    print("----- 视频同步 -----")
    rng = np.random.default_rng(7)
    n = 240
    base = 120.0 + rng.normal(0, 0.8, n)
    for f in (40, 95, 160):          # 三次闪光
        base[f] += 45.0
    ok = True
    for k in (0, 8, -11, 37):
        left = np.concatenate([np.full(k, 120.0), base])[:n] if k > 0 else \
               np.concatenate([base[-k:], np.full(-k, 120.0)])[:n] if k < 0 else base.copy()
        res = find_offset(left, base, SyncConfig(max_offset=100))
        # left[i] = base[i-k]  =>  left[i] 对应 right[i-k]，所以偏移应是 -k
        good = (res.offset == -k)
        ok = ok and good
        print(f"  人为平移 {k:+3d} 帧 -> 检出 {res.offset:+3d} 帧  "
              f"置信度 {res.confidence:.3f}  {'通过' if good else '不达标'}")
    # 闪光只在一路明显时也要数得到（另一路曝光不同）
    right_only = np.full(n, 120.0)
    right_only[40] += 45.0
    res = find_offset(np.full(n, 120.0), right_only, SyncConfig(max_offset=100))
    good = res.peak_count >= 1
    ok = ok and good
    print(f"  仅右路有闪光 -> peak_count={res.peak_count}  "
          f"{'通过' if good else '不达标'}")

    # 没有闪光时的自动兜底：右路整体晚 3 帧（时间戳晚 3/fps），
    # left[i] 应配 right[i-3]，即 offset=-3。
    t0 = 1000.0
    left_t = t0 + np.arange(n) / 30.0
    right_t = t0 + 3.0 / 30.0 + np.arange(n) / 30.0 + rng.normal(0, 0.001, n)
    ts = timestamp_offset(left_t, right_t, 30.0)
    good = ts.offset == -3 and ts.usable
    ok = ok and good
    print(f"  时间戳兜底：右路晚 3 帧 -> offset={ts.offset:+d}，"
          f"中位差 {ts.median_abs_ms:.2f} ms  {'通过' if good else '不达标'}")
    return ok


def test_motion_sync_fusion_edge_cases() -> bool:
    """motion / depth_fusion / sync 的退化输入与快速路径判据（无 Tk/硬件）。"""
    print("----- 运动学 / 深度融合 / 同步的退化输入与快速路径 -----")
    checks: list[tuple[str, bool]] = []

    def _no_runtime_warning(fn):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            value = fn()
        runtime = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        return value, runtime

    # ---------------- motion.py ----------------
    t0 = np.empty(0)
    P0 = np.zeros((0, 3))
    segs0 = split_segments(t0)
    out0, valid0 = smooth_positions(t0, P0)
    kin0 = kinematics(t0, P0)
    tu0, Pu0 = resample_uniform(t0, P0, 1.0 / 30.0)
    checks.append((
        "motion 空数组 (0,3)：不崩、形状保持、无 NaN/Inf 产生",
        segs0 == [] and out0.shape == (0, 3) and Pu0.shape == (0, 3)
        and valid0.size == 0 and kin0["V"].shape == (0, 3)
        and kin0["speed"].shape == (0,)))

    t1 = np.array([0.0])
    P1 = np.array([[1.0, 2.0, 3.0]])
    segs1 = split_segments(t1)
    out1, valid1 = smooth_positions(t1, P1)
    kin1 = kinematics(t1, P1, smooth=False)
    checks.append((
        "motion 1 点：分段保留、不平滑标 False、速度留 NaN（未参与计算）",
        len(segs1) == 1 and segs1[0].tolist() == [0]
        and np.array_equal(out1, P1) and not bool(np.any(valid1))
        and kin1["segment"].tolist() == [-1]
        and bool(np.all(np.isnan(kin1["V"])))
        and bool(np.all(np.isnan(kin1["A"])))))

    t2 = np.array([0.0, 1.0 / 30.0])
    P2 = np.column_stack([0.5 * t2, np.zeros(2), np.zeros(2)])
    out2, valid2 = smooth_positions(t2, P2)
    kin2, warn2 = _no_runtime_warning(
        lambda: kinematics(t2, P2, smooth=False))
    finite_v = bool(np.all(np.isfinite(kin2["V"])))
    speed_err = (float(np.max(np.abs(kin2["speed"] - 0.5)))
                 if finite_v else 9e9)
    checks.append((
        f"motion 2 点：不平滑、速度有限且={speed_err:.1e} 误差、加速度留 NaN（无除零/警告）",
        np.array_equal(out2, P2) and not bool(np.any(valid2))
        and finite_v and speed_err < 1e-9
        and bool(np.all(np.isnan(kin2["A"]))) and not warn2))

    t_dup = np.array([0.0, 0.033, 0.033, 0.099, 0.132])
    P5 = np.column_stack([0.5 * t_dup, np.zeros(5), np.zeros(5)])
    out_dup, valid_dup = smooth_positions(t_dup, P5)
    kin_dup, warn_dup = _no_runtime_warning(
        lambda: kinematics(t_dup, P5, smooth=False))
    checks.append((
        "motion 重复时间戳：平滑整段跳过、速度/加速度全 NaN 且无 inf/警告",
        not bool(np.any(valid_dup)) and np.array_equal(out_dup, P5)
        and bool(np.all(np.isnan(kin_dup["V"])))
        and bool(np.all(np.isnan(kin_dup["A"])))
        and not bool(np.any(np.isinf(kin_dup["V"]))) and not warn_dup))

    t_non = np.array([0.0, 0.066, 0.033, 0.099, 0.132])
    P_non = np.column_stack([0.5 * t_non, np.zeros(5), np.zeros(5)])
    out_non, valid_non = smooth_positions(t_non, P_non)
    kin_non, warn_non = _no_runtime_warning(
        lambda: kinematics(t_non, P_non, smooth=False))
    checks.append((
        "motion 非单调时间：整段标 False、区间不求导、无 inf/警告",
        not bool(np.any(valid_non)) and np.array_equal(out_non, P_non)
        and bool(np.all(np.isnan(kin_non["V"])))
        and bool(np.all(np.isnan(kin_non["A"]))) and not warn_non))

    t_nan = np.array([0.0, 0.033, np.nan, 0.099, 0.132])
    t_inf = np.array([0.0, 0.033, np.inf, 0.099, 0.132])
    Pn = np.column_stack([0.5 * np.arange(5.0), np.zeros(5), np.zeros(5)])
    out_nan, valid_nan = _no_runtime_warning(
        lambda: smooth_positions(t_nan, Pn))[0]
    kin_nan, warn_nan = _no_runtime_warning(
        lambda: kinematics(t_nan, Pn, smooth=False))
    out_inf, valid_inf = _no_runtime_warning(
        lambda: smooth_positions(t_inf, Pn))[0]
    kin_inf, warn_inf = _no_runtime_warning(
        lambda: kinematics(t_inf, Pn, smooth=False))
    checks.append((
        "motion NaN/Inf 时间戳：不崩、无警告、保持原始位置、不产生 inf",
        not bool(np.any(valid_nan)) and not bool(np.any(valid_inf))
        and bool(np.all(np.isfinite(out_nan))) and bool(np.all(np.isfinite(out_inf)))
        and bool(np.all(np.isnan(kin_nan["V"])))
        and not bool(np.any(np.isinf(kin_nan["V"])))
        and not bool(np.any(np.isinf(kin_inf["V"])))
        and not warn_nan and not warn_inf))

    P_bad = np.column_stack([0.5 * np.arange(6.0) / 30.0,
                             np.zeros(6), np.zeros(6)])
    t6 = np.arange(6.0) / 30.0
    P_bad[2, 1] = np.nan
    out_bad, valid_bad = _no_runtime_warning(
        lambda: smooth_positions(t6, P_bad))[0]
    kin_bad, warn_bad = _no_runtime_warning(
        lambda: kinematics(t6, P_bad, smooth=False))
    P_inf_coord = P_bad.copy()
    P_inf_coord[2, 1] = np.inf
    out_infc, valid_infc = _no_runtime_warning(
        lambda: smooth_positions(t6, P_inf_coord))[0]
    kin_infc, warn_infc = _no_runtime_warning(
        lambda: kinematics(t6, P_inf_coord, smooth=False))
    checks.append((
        "motion NaN/Inf 坐标：不标“已平滑”、整段不求导、无 inf/警告",
        not bool(np.any(valid_bad)) and not bool(np.any(valid_infc))
        and np.array_equal(out_bad, P_bad, equal_nan=True)
        and np.array_equal(out_infc, P_inf_coord)
        and bool(np.all(np.isnan(kin_bad["V"])))
        and bool(np.all(np.isnan(kin_infc["V"])))
        and not bool(np.any(np.isinf(kin_infc["V"])))
        and not warn_bad and not warn_infc))

    # 混合段：前一段正常、后一段坏坐标；正常段仍应被处理。
    t_mix = np.concatenate([t6, t6 + 1.0])
    P_mix = np.vstack([np.column_stack([0.5 * t6, np.zeros(6), np.zeros(6)]),
                       np.column_stack([0.5 * (t6 + 1.0), np.zeros(6),
                                        np.zeros(6)])])
    P_mix[8, 2] = np.nan
    out_mix, valid_mix = _no_runtime_warning(
        lambda: smooth_positions(t_mix, P_mix))[0]
    checks.append((
        "motion 混合段：坏坐标只影响本段，好段仍平滑/标 True",
        bool(np.all(valid_mix[:6])) and not bool(np.any(valid_mix[6:]))
        and np.array_equal(out_mix[6:], P_mix[6:], equal_nan=True)))

    # resample_uniform 的坏 dt / 坏时间 / 长度不一致
    tu_nan, Pu_nan = _no_runtime_warning(
        lambda: resample_uniform(t6[:3], P_mix[:3], float("nan")))[0]
    tu_zero, Pu_zero = resample_uniform(t6[:3], P_mix[:3], 0.0)
    tu_bad_t, Pu_bad_t = resample_uniform(t_inf[:3], P_mix[:3], 1.0 / 30.0)
    tu_non_t, Pu_non_t = resample_uniform(t_non[:3], P_mix[:3], 1.0 / 30.0)
    try:
        resample_uniform(t6[:3], P_mix[:2], 1.0 / 30.0)
        mismatch = ""
    except ValueError as exc:
        mismatch = str(exc)
    t_lin = np.array([0.0, 0.01, 0.03])
    P_lin = np.column_stack([2.0 * t_lin, np.ones(3), np.zeros(3)])
    tu_lin, Pu_lin = resample_uniform(t_lin, P_lin, 0.01)
    checks.append((
        "resample_uniform：坏 dt/坏时间原样返回、长度不一致点名 ValueError、好数据插值正确",
        np.array_equal(Pu_nan, P_mix[:3]) and np.array_equal(Pu_zero, P_mix[:3])
        and np.array_equal(Pu_bad_t, P_mix[:3])
        and np.array_equal(Pu_non_t, P_mix[:3])
        and "长度不一致" in mismatch
        and tu_lin.size == 4 and abs(Pu_lin[2, 0] - 0.04) < 1e-12))

    try:
        split_segments(t6, float("nan"))
        bad_gap = ""
    except ValueError as exc:
        bad_gap = str(exc)
    checks.append(("split_segments：非有限 max_gap_s 给清晰 ValueError",
                   "max_gap_s" in bad_gap))

    # ---------------- depth_fusion.py ----------------
    z_s = stereo_depth(90.0, 900.0, 0.100)
    z_neg = stereo_depth(-90.0, 900.0, 0.100)
    z_m = mono_depth(18.0, 900.0, 0.040)
    z_f, sig_f = fuse_depth(1.0, 0.01, 1.0, 0.05)
    bad_depths = [
        stereo_depth(0.0, 900.0, 0.1),
        stereo_depth(float("nan"), 900.0, 0.1),
        stereo_depth(float("inf"), 900.0, 0.1),
        stereo_depth(90.0, float("nan"), 0.1),
        stereo_depth(90.0, 900.0, float("inf")),
        stereo_depth(90.0, -1.0, 0.1),
        stereo_depth(90.0, 900.0, 0.0),
        mono_depth(0.0, 900.0, 0.04),
        mono_depth(-2.0, 900.0, 0.04),
        mono_depth(float("nan"), 900.0, 0.04),
        mono_depth(float("inf"), 900.0, 0.04),
        mono_depth(18.0, 900.0, float("nan")),
        mono_depth(18.0, float("inf"), 0.04),
        mono_depth(18.0, 900.0, -0.04),
    ]
    checks.append((
        "depth_fusion 单路：正常值精确、NaN/Inf/<=0 全部返回 inf",
        abs(z_s - 1.0) < 1e-12 and abs(z_neg - 1.0) < 1e-12
        and abs(z_m - 1.0) < 1e-12
        and all(math.isinf(v) and v > 0 for v in bad_depths),
    ))
    checks.append((
        f"fuse_depth 正常融合 Z={z_f:.6f} σ={sig_f:.6f}（与旧精度一致）",
        abs(z_f - 1.0) < 1e-12 and abs(sig_f - 0.01 / math.sqrt(1.04)) < 1e-12))

    fb_pairs = [
        (fuse_depth(float("inf"), 0.0, 1.2, 0.05), (1.2, 0.05)),
        (fuse_depth(float("nan"), 0.01, 1.2, 0.05), (1.2, 0.05)),
        (fuse_depth(1.0, 0.0, 1.2, 0.05), (1.2, 0.05)),
        (fuse_depth(1.0, -0.1, 1.2, 0.05), (1.2, 0.05)),
        (fuse_depth(0.0, 0.01, 1.2, 0.05), (1.2, 0.05)),
        (fuse_depth(-1.0, 0.01, 1.2, 0.05), (1.2, 0.05)),
        (fuse_depth(1.0, 0.01, float("nan"), 0.05), (1.0, 0.01)),
        (fuse_depth(1.0, 0.01, float("inf"), 0.05), (1.0, 0.01)),
        (fuse_depth(1.0, 0.01, 1.2, 0.0), (1.0, 0.01)),
        (fuse_depth(1.0, 0.01, 1.2, float("inf")), (1.0, 0.01)),
        (fuse_depth(float("inf"), 0.1, float("nan"), 0.1),
         (math.inf, math.inf)),
    ]
    fb_ok = True
    for got, want in fb_pairs:
        if math.isinf(want[0]):
            fb_ok = fb_ok and math.isinf(got[0]) and math.isinf(got[1])
        else:
            fb_ok = (fb_ok and abs(got[0] - want[0]) < 1e-12
                     and abs(got[1] - want[1]) < 1e-12)
    checks.append(("fuse_depth 单路无效/nan/inf/<=0/σ<=0 全退化到另一路，两路无效 (inf,inf)",
                   fb_ok))

    ext, warn_ext = _no_runtime_warning(
        lambda: (fuse_depth(1.0, 1e200, 2.0, 1e200),
                 fuse_depth(1.0, 1e-300, 2.0, 1e-300)))
    (z_big, s_big), (z_small, s_small) = ext
    checks.append((
        "fuse_depth 极端 σ（1e±300）不除零/不上溢，结果有限且为正",
        math.isfinite(z_big) and abs(z_big - 1.5) < 1e-12
        and math.isfinite(s_big) and s_big > 0
        and math.isfinite(z_small) and abs(z_small - 1.5) < 1e-12
        and math.isfinite(s_small) and s_small > 0 and not warn_ext))

    # ---------------- sync.py ----------------
    rng = np.random.default_rng(1234)
    gray_frames = [rng.integers(0, 256, (h, w), dtype=np.uint8)
                   for h, w in ((1, 1), (3, 5), (48, 64))]
    bgr_frames = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                  for h, w in ((1, 1), (3, 5), (48, 64))]
    got_gray, warn_gray = _no_runtime_warning(
        lambda: brightness_series(gray_frames))
    got_bgr, warn_bgr = _no_runtime_warning(
        lambda: brightness_series(bgr_frames))
    ref_gray = np.array([f.mean() for f in gray_frames], dtype=float)
    ref_bgr = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean()
                        for f in bgr_frames], dtype=float)
    got_sm = brightness_series(gray_frames, smooth=3)
    ref_sm = np.convolve(ref_gray, np.ones(3) / 3.0, mode="same")
    checks.append((
        "brightness_series 快速 cv2.mean 路径与 numpy 参考一致（uint8 灰度/BGR/平滑）",
        got_gray.size == 3 and got_bgr.size == 3
        and float(np.max(np.abs(got_gray - ref_gray))) < 1e-9
        and float(np.max(np.abs(got_bgr - ref_bgr))) < 1e-9
        and float(np.max(np.abs(got_sm - ref_sm))) < 1e-9
        and not warn_gray and not warn_bgr))
    empty_series = brightness_series([])
    float_series = brightness_series([np.full((2, 2), 0.5, np.float32)])
    checks.append((
        "brightness_series 空序列/浮点帧仍可用（浮点帧保留 numpy 精度）",
        empty_series.size == 0 and abs(float(float_series[0]) - 0.5) < 1e-6))

    j_empty = brightness_jumps([])
    j_one = brightness_jumps([5.0])
    j_const = brightness_jumps(np.full(10, 120.0), min_jump=0.5)
    base_j = np.full(30, 10.0)
    for idx in (5, 14, 24):
        base_j[idx] += 60.0
    j_peak = brightness_jumps(base_j, min_jump=1.0)
    j_nan, warn_nan = _no_runtime_warning(
        lambda: brightness_jumps([10.0, np.nan, 60.0, 10.0, np.inf]))
    checks.append((
        "brightness_jumps 空/单点/常量安全，峰值计数正确，NaN/Inf 不产生 nan",
        j_empty["peak_count"] == 0 and j_one["peak_count"] == 0
        and j_const["max_jump"] == 0.0 and j_const["peak_count"] == 0
        and j_peak["peak_count"] == 6
        and math.isfinite(j_nan["max_jump"])
        and math.isfinite(j_nan["median_abs_diff"])
        and math.isfinite(j_nan["threshold"]) and j_nan["peak_count"] == 0
        and not warn_nan))

    res_cases = {}
    res_cases["empty"], w1 = _no_runtime_warning(
        lambda: find_offset([], [], SyncConfig(max_offset=20)))
    res_cases["short"], w2 = _no_runtime_warning(
        lambda: find_offset([1.0, 2.0], [1.0, 2.0], SyncConfig(max_offset=20)))
    res_cases["const"], w3 = _no_runtime_warning(
        lambda: find_offset(np.full(120, 120.0), np.full(120, 120.0),
                            SyncConfig(max_offset=20)))
    res_cases["nan"], w4 = _no_runtime_warning(
        lambda: find_offset(np.array([1.0, np.nan, 3.0, 4.0]),
                            np.array([1.0, 2.0, 3.0, 4.0]),
                            SyncConfig(max_offset=3)))
    res_cases["inf"], w5 = _no_runtime_warning(
        lambda: find_offset(np.array([1.0, np.inf, 3.0, 4.0]),
                            np.array([1.0, 2.0, 3.0, 4.0]),
                            SyncConfig(max_offset=3)))
    checks.append((
        "find_offset 空/<3 帧/常量/NaN/Inf：无异常警告，不可用，NaN/Inf 给出明确说明",
        all(not r.usable for r in res_cases.values())
        and res_cases["empty"].offset == 0 and res_cases["short"].offset == 0
        and res_cases["const"].offset == 0
        and res_cases["const"].confidence == 0.0
        and "序列太短" in res_cases["empty"].note
        and "非有限值" in res_cases["nan"].note
        and "非有限值" in res_cases["inf"].note
        and not (w1 or w2 or w3 or w4 or w5)))

    ts_good = np.arange(12.0) / 30.0
    ts_empty, tw1 = _no_runtime_warning(
        lambda: timestamp_offset([], [], 30.0))
    ts_short, tw2 = _no_runtime_warning(
        lambda: timestamp_offset([0.0, 0.1, 0.2], [0.0, 0.1, 0.2], 30.0))
    ts_nan, tw3 = _no_runtime_warning(
        lambda: timestamp_offset(
            np.array([0.0, 0.033, np.nan, 0.099, 0.132, 0.165]),
            ts_good[:6], 30.0))
    ts_const, tw4 = _no_runtime_warning(
        lambda: timestamp_offset(np.full(12, 0.5), np.full(12, 0.5), 30.0))
    ts_fps, tw5 = _no_runtime_warning(
        lambda: timestamp_offset(ts_good, ts_good, float("nan")))
    checks.append((
        "timestamp_offset 空/<5/NaN/常量时间戳/非法 fps：不可用且无异常/警告",
        not any(t.usable for t in (ts_empty, ts_short, ts_nan, ts_const, ts_fps))
        and math.isinf(ts_empty.median_abs_ms)
        and "非有限值" in ts_nan.note
        and "常量" in ts_const.note
        and "帧率" in ts_fps.note
        and ts_const.offset == 0
        and not (tw1 or tw2 or tw3 or tw4 or tw5)))

    ok = True
    for label, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {label}")
        ok = ok and passed
    return ok


def test_triangulate() -> bool:
    print("----- 极线配对 + 三角测量 -----")
    rig, (K1, D1, K2, D2, R, T) = make_rig()
    rvec_R, _ = cv2.Rodrigues(R)
    rng = np.random.default_rng(11)

    pts3d = np.array([
        [0.00, 0.00, 0.60], [0.06, 0.02, 0.55], [-0.05, 0.03, 0.70],
        [0.02, -0.04, 0.50], [-0.07, -0.02, 0.65], [0.04, 0.05, 0.75],
        [0.10, -0.06, 0.45], [-0.10, 0.07, 0.80],
    ], np.float64)
    uv1 = cv2.projectPoints(pts3d, np.zeros(3), np.zeros(3), K1, D1)[0].reshape(-1, 2)
    uv2 = cv2.projectPoints(pts3d, rvec_R, T, K2, D2)[0].reshape(-1, 2)
    # 检测噪声（真实检测器就是亚像素量级）
    uv1 += rng.normal(0, 0.2, uv1.shape)
    uv2 += rng.normal(0, 0.2, uv2.shape)

    rec = StereoReconstructor(rig, MatchConfig(max_epipolar_px=3.0))
    errs = []
    for i in range(len(pts3d)):
        left = Detection(x=float(uv1[i, 0]), y=float(uv1[i, 1]), radius=20.0, score=1.0)
        # 右图给 3 个候选：正确的那个 + 两个干扰
        cands = [
            Detection(x=float(uv2[i, 0] + rng.normal(0, 40)), y=float(uv2[i, 1] + rng.normal(0, 40)),
                      radius=20.0, score=0.8),
            Detection(x=float(uv2[i, 0]), y=float(uv2[i, 1]), radius=20.0, score=0.9),
            Detection(x=float(uv2[i, 0] + rng.normal(0, 30)), y=float(uv2[i, 1] + rng.normal(0, 30)),
                      radius=20.0, score=0.7),
        ]
        pt = rec.update(t=i * 0.01, left=left, right_dets=cands)
        if pt is None:
            print(f"  点 {i}: 没配上")
            continue
        # 三角测量结果在【校正后】左相机系，真值要乘 R1 换算
        truth = rig.R1 @ pts3d[i]
        errs.append(float(np.linalg.norm(pt.xyz - truth)))

    print(f"  {rec.summary()}")
    if not errs:
        return False
    mean_mm = float(np.mean(errs)) * 1000
    max_mm = float(np.max(errs)) * 1000
    print(f"  三维误差：均值 {mean_mm:.3f} mm，最大 {max_mm:.3f} mm")
    checks = [
        ("配对率 100%", rec.match_rate >= 0.999),
        ("三维误差均值 <= 5 mm", mean_mm <= 5.0),
        ("三维误差最大 <= 10 mm", max_mm <= 10.0),
    ]
    # ---- 使用点护栏：none_raw（链式/未校正）不能走 parallel 重建 ----
    # 为什么要测：历史标定文件把 chain 记成 stereo_mode="parallel"，而
    # dy ≤ 2.5 px / 视差范围都建立在校正图上 —— 90° 原始像素 |dy| 可达几百 px，
    # 结果是全部候选被拒、配对率 0、**不报错**。护栏必须在构造点就拒绝。
    bad_rig, _ = make_rig()
    bad_rig.meta["rectification"] = "none_raw"
    guard_text, guard_ok = "", False
    try:
        StereoReconstructor(bad_rig)
    except ValueError as exc:
        guard_text = str(exc)
        guard_ok = "none_raw" in guard_text and "angled" in guard_text
    print(f"  none_raw 护栏："
          f"{guard_text.splitlines()[0][:62] if guard_text else '**没有报错**'}")
    checks.append(("none_raw 标定构造 StereoReconstructor -> ValueError（拒绝 parallel 重建）",
                   guard_ok))
    # 护栏不能误伤正常标定：stereo_rectify 的 rig 仍可构造
    checks.append(("stereo_rectify 标定不受护栏影响",
                   StereoReconstructor(rig).n_frames == 0))

    # ---- 自适应极线门限 epipolar_gate_px：纯函数，默认行为不变 ----
    # 本机自报极线 RMS 0.584 px；4×RMS ≈ 2.336，非回退值 2.5（证明真按 RMS 算）。
    gate_0584 = epipolar_gate_px({"epipolar_rms": 0.584})
    checks.append((f"0.584 px RMS -> 门限 {gate_0584:.4f}（≈4×RMS 且 != 2.5，"
                   f"确非偷偷回退）",
                   abs(gate_0584 - 2.336) < 0.01 and gate_0584 != 2.5))
    checks.append(("0.30 px RMS -> 门限 1.2（比 2.5 更紧）",
                   abs(epipolar_gate_px({"epipolar_rms": 0.30}) - 1.2) < 1e-9))
    checks.append(("3.0 px RMS -> 门限被上限夹在 6.0",
                   epipolar_gate_px({"epipolar_rms": 3.0}) == 6.0))
    checks.append(("0.05 px RMS -> 门限被下限夹在 1.0",
                   epipolar_gate_px({"epipolar_rms": 0.05}) == 1.0))
    _fb_cases = [None, {}, {"epipolar_rms": float("nan")},
                 {"epipolar_rms": float("inf")}, {"epipolar_rms": 0.0},
                 {"epipolar_rms": "0.6"}]
    _fb_vals = [epipolar_gate_px(c) for c in _fb_cases]
    checks.append((f"回退分支全覆盖（None/空/NaN/inf/0.0/字符串）-> {_fb_vals}"
                   f"（全部 = 2.5）", all(v == 2.5 for v in _fb_vals)))
    _sweep = [epipolar_gate_px({"epipolar_rms": float(r)})
              for r in np.arange(0.1, 2.0 + 1e-9, 0.05)]
    _mono_ok = all(b >= a for a, b in zip(_sweep, _sweep[1:]))
    _bnd_ok = all(1.0 <= v <= 6.0 for v in _sweep)
    # 两端必须真的碰到夹子（0.1×4=0.4→下限 1.0；2.0×4=8→上限 6.0）：
    # 少了这一条，"k 写错成永远回退"这类改动会给出恒定 2.5，仍满足单调+在界内，
    # 判据就空转了。
    _clip_ok = abs(_sweep[0] - 1.0) < 1e-9 and abs(_sweep[-1] - 6.0) < 1e-9
    checks.append((f"单调性/边界：RMS 0.1→2.0 门限非降={_mono_ok}，"
                   f"全程落在 [{min(_sweep):.1f}, {max(_sweep):.1f}] 内={_bnd_ok}，"
                   f"两端触及夹子={_clip_ok}",
                   _mono_ok and _bnd_ok and _clip_ok))
    # 两路等价：自适应路径与显式同值路径必须给出完全相同的匹配
    rig.quality = {"epipolar_rms": 0.584}
    auto_px = epipolar_gate_px(rig.quality)
    explicit_px = 4.0 * 0.584                      # 人手写死的同一个数
    left_d = Detection(x=float(uv1[0, 0]), y=float(uv1[0, 1]), radius=20.0, score=1.0)

    def _cands():
        return [Detection(x=float(uv2[0, 0]), y=float(uv2[0, 1]), radius=20.0, score=0.9),
                Detection(x=float(uv2[0, 0]) + 30.0, y=float(uv2[0, 1]) + 30.0,
                          radius=20.0, score=0.6)]

    b_auto, dy_auto = match_epipolar(rig, left_d, _cands(),
                                     MatchConfig(max_epipolar_px=auto_px))
    b_exp, dy_exp = match_epipolar(rig, left_d, _cands(),
                                   MatchConfig(max_epipolar_px=explicit_px))
    _same = (abs(auto_px - explicit_px) < 1e-9 and dy_auto == dy_exp
             and b_auto is not None and b_exp is not None
             and b_auto.x == b_exp.x and b_auto.y == b_exp.y)
    checks.append((f"自适应 {auto_px:.4f} 与显式 {explicit_px:.4f} 同值 -> 匹配一致={_same}",
                   _same))

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


def test_trajectory_fusion() -> bool:
    """第 3 节：三维平滑 / Kalman / 深度融合的纯数学行为。"""
    print("----- 三维平滑 / Kalman / 深度融合 -----")
    rng = np.random.default_rng(7)
    n, fps = 60, 30.0
    t = np.arange(n) / fps
    truth = np.column_stack([0.20 * t, 0.10 + 0.05 * t, 1.00 + 0.30 * t])
    noisy = truth + rng.normal(0.0, 0.004, truth.shape)

    smooth = savgol_trajectory(t, noisy, window=11, polyorder=2)
    rmse_before = float(np.sqrt(np.mean((noisy - truth) ** 2)))
    rmse_after = float(np.sqrt(np.mean((smooth - truth) ** 2)))

    kf = Kalman3D(process_var=1e-5, measure_var=2e-5)
    for ti, p in zip(t, noisy):
        kf.update(float(ti), p)
    t_ahead = t[-1] + 0.2
    pred = kf.predict(float(t_ahead))
    truth_ahead = np.array([0.20 * t_ahead, 0.10 + 0.05 * t_ahead, 1.00 + 0.30 * t_ahead])
    pred_err = float(np.linalg.norm(pred - truth_ahead)) if pred is not None else 1e9

    # ---- M4：抖动指标 + 平滑分派（savgol / kalman）----
    # 抖动 = 二阶中心差分 RMS；这里是"同一序列平滑前后"的相对量（真值线性，故只有噪声）。
    jit_before = jitter_rms(noisy)
    jit_after = jitter_rms(smooth)
    jit_red = (1.0 - jit_after / jit_before) * 100.0 if jit_before > 0 else 0.0
    sm_kal, sm_kal_params = smooth_trajectory(t, noisy, method="kalman")
    sm_sg, sm_sg_params = smooth_trajectory(t, noisy, method="savgol")
    bad_method = False
    try:
        smooth_trajectory(t, noisy, method="nope")
    except ValueError:
        bad_method = True

    z_s = stereo_depth(90.0, 900.0, 0.100)          # 900*0.1/90 = 1.000
    z_m = mono_depth(18.0, 900.0, 0.040)            # 900*0.04/(2*18) = 1.000
    z_f, sig_f = fuse_depth(z_s, 0.010, z_m, 0.050)
    z_bad, sig_bad = fuse_depth(float("inf"), 0.0, 1.2, 0.05)

    checks = [
        (f"Savitzky-Golay 降噪（RMSE {rmse_before:.4f} -> {rmse_after:.4f}）",
         rmse_after < rmse_before * 0.8),
        (f"抖动 RMS（二阶差分）{jit_before * 1e3:.2f} -> {jit_after * 1e3:.2f} mm，"
         f"下降 {jit_red:.1f}%（M4 验收 ≥50%）",
         jit_before > 0.0 and jit_red >= 50.0),
        (f"smooth_trajectory 分派：savgol {sm_sg_params} / kalman {sm_kal_params}；"
         f"形状 {sm_sg.shape}/{sm_kal.shape}；未知方法报错={bad_method}",
         sm_sg.shape == noisy.shape and sm_kal.shape == noisy.shape
         and bool(np.all(np.isfinite(sm_sg))) and bool(np.all(np.isfinite(sm_kal)))
         and bad_method and set(SMOOTH_METHODS) == {"savgol", "kalman"}),
        (f"Kalman 外推 0.2 s 误差 {pred_err*1000:.1f} mm", pred_err < 0.05),
        (f"双目深度 Z={z_s:.3f} m / 单目 Z={z_m:.3f} m",
         abs(z_s - 1.0) < 1e-6 and abs(z_m - 1.0) < 1e-6),
        (f"逆方差融合 Z={z_f:.3f}，σ={sig_f*1000:.1f} mm",
         abs(z_f - 1.0) < 0.02 and sig_f < 0.01),
        ("单目无效时退化为双目", abs(z_bad - 1.2) < 1e-9 and abs(sig_bad - 0.05) < 1e-9),
    ]
    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


def test_predict3d() -> bool:
    """第 7 节：三维弹道预测（重力是已知常向量）+ 反弹重初始化。"""
    print("----- 三维弹道预测（匀速 + 已知重力） -----")
    cfg = PredictConfig()
    g = np.asarray(cfg.g, dtype=np.float64)
    # 默认重力必须跟本项目的坐标约定一致（Y 向下 = +9.81）；写回 -9.81 要红。
    default_g_ok = tuple(cfg.g) == (0.0, 9.81, 0.0)
    p_origin = np.array([0.0, 1.0, 0.0])
    v_origin = np.array([2.0, 3.0, 0.0])
    t = np.arange(0.0, 0.5 + 1e-9, 1.0 / 30.0)
    pts = p_origin + v_origin * t[:, None] + 0.5 * g * (t ** 2)[:, None]

    # ---- 1. 解析解：无噪点必须被精确恢复 ----
    # 注意 state 的时基是 t_ref = 最后一个样本（"现在"），所以 v0 对应 v(t_ref)，
    # 不是 t=0 的初速度 —— 这正是预测该用的量。
    st = fit_ballistic(t, pts, cfg)
    t_ref = float(t[-1])
    p_ref = p_origin + v_origin * t_ref + 0.5 * g * t_ref ** 2
    v_ref = v_origin + g * t_ref
    err_p = float(np.max(np.abs(st.p0 - p_ref))) if st is not None else 1e9
    err_v = float(np.max(np.abs(st.v0 - v_ref))) if st is not None else 1e9
    pred = predict(st, cfg.horizons) if st is not None else {}
    truth_03 = p_origin + v_origin * (t_ref + 0.3) + 0.5 * g * (t_ref + 0.3) ** 2
    err_03 = float(np.linalg.norm(pred[0.3] - truth_03)) if 0.3 in pred else 1e9

    # 重复时间戳：去重 + 记账，不能把 p0/v0 拉偏
    st_dup = fit_ballistic(np.concatenate([t, t[-1:]]),
                           np.concatenate([pts, pts[-1:]]), cfg)

    # ---- 2. 噪声鲁棒：1 mm 高斯噪声 ----
    rng = np.random.default_rng(5)
    noisy = pts + rng.normal(0.0, 1e-3, pts.shape)
    st_n = fit_ballistic(t, noisy, cfg)
    err_03_n = (float(np.linalg.norm(predict(st_n, [0.3])[0.3] - truth_03))
                if st_n is not None else 1e9)

    # ---- 3. 样本不足：n=3 必须拒绝并说明原因 ----
    why_short: list[str] = []
    st_short = fit_ballistic(t[:3], pts[:3], cfg, why_short)

    # ---- 4. 机动检测：0.4 s 落地反弹（速度沿重力方向由同向变反向）----
    # 反弹后的速度方向必须跟着 g 的符号走：默认 Y 向下（g[1]>0）时下落速度为正、
    # 反弹后向上（负）；Y 向上的数学系则相反。写死一个符号会让合成数据与
    # `detect_bounce` 的判据互相矛盾。
    tb = 0.4
    tt = np.arange(0.0, 0.8 + 1e-9, 1.0 / 30.0)
    y_b = 1.0 - 2.0 * tb + 0.5 * g[1] * tb ** 2
    v_bounce = -1.5 if g[1] > 0 else 1.5
    y = np.where(tt <= tb, 1.0 - 2.0 * tt + 0.5 * g[1] * tt ** 2,
                 y_b + v_bounce * (tt - tb) + 0.5 * g[1] * (tt - tb) ** 2)
    bounce_pts = np.column_stack([0.5 * tt, y, 1.0 + 0.1 * tt])
    truth_idx = int(np.argmax(tt > tb))
    why_b: list[str] = []
    idx = detect_bounce(tt, bounce_pts, cfg, why_b)
    idx_err = abs(idx - truth_idx) if idx is not None else 10 ** 6

    # ---- 4b. 负 g（Y 向上的数学系）也要能检出反弹：判据是 v·g，不是写死符号 ----
    cfg_up = PredictConfig(g=(0.0, -9.81, 0.0))
    g_up = np.asarray(cfg_up.g, dtype=np.float64)
    y_bu = 1.0 - 2.0 * tb + 0.5 * g_up[1] * tb ** 2
    v_bu = -1.5 if g_up[1] > 0 else 1.5
    y_up = np.where(tt <= tb, 1.0 - 2.0 * tt + 0.5 * g_up[1] * tt ** 2,
                    y_bu + v_bu * (tt - tb) + 0.5 * g_up[1] * (tt - tb) ** 2)
    bounce_up = np.column_stack([0.5 * tt, y_up, 1.0 + 0.1 * tt])
    idx_up = detect_bounce(tt, bounce_up, cfg_up, [])

    # 关键证伪：纯噪声（同一条弹道 + 2 mm 噪声，无反弹）必须返回 None
    tn = np.arange(0.0, 0.5 + 1e-9, 1.0 / 30.0)
    pn = (p_origin + v_origin * tn[:, None] + 0.5 * g * (tn ** 2)[:, None]
          + rng.normal(0.0, 2e-3, (tn.size, 3)))
    why_n: list[str] = []
    idx_noise = detect_bounce(tn, pn, cfg, why_n)

    # ---- 5. 平滑不得移动反弹拐点（M4 验收：≤2 帧）----
    # 放在 pn 之后算，避免多吃 rng 状态影响上面"纯噪声"那条判据。
    bounce_noisy = bounce_pts + rng.normal(0.0, 3e-3, bounce_pts.shape)
    bounce_sg = savgol_trajectory(tt, bounce_noisy, window=11, polyorder=2)
    why_s: list[str] = []
    idx_s = detect_bounce(tt, bounce_sg, cfg, why_s)
    idx_s_err = abs(idx_s - truth_idx) if idx_s is not None else 10 ** 6

    checks = [
        (f"解析解：n={getattr(st, 'n', 0)}，v0 误差 {err_v:.1e} m/s，"
         f"p(t_ref) 误差 {err_p:.1e} m，rms={getattr(st, 'rms_m', float('nan')):.1e}",
         st is not None and err_v < 1e-9 and err_p < 1e-9 and st.rms_m < 1e-9),
        (f"predict 四档 {0.1}/{0.2}/{0.3}/{0.5} s 键齐全，0.3 s 误差 {err_03:.1e} m",
         set(pred) == {0.1, 0.2, 0.3, 0.5} and err_03 < 1e-9
         and predict(None, cfg.horizons) == {}),
        (f"重复时间戳去重：dropped={getattr(st_dup, 'dropped', -1)}，n={getattr(st_dup, 'n', 0)}",
         st_dup is not None and st_dup.dropped == 1 and st_dup.n == t.size
         and float(np.max(np.abs(st_dup.v0 - v_ref))) < 1e-9),
        (f"1 mm 噪声：rms={st_n.rms_m * 1e3 if st_n else float('nan'):.2f} mm"
         f"（最小二乘吸收约 0.8x，故略低于 1 mm），0.3 s 误差 {err_03_n * 1e3:.2f} mm",
         st_n is not None and 0.5e-3 <= st_n.rms_m <= 3e-3 and err_03_n < 0.010),
        (f"n=3 -> None，原因「{why_short[0] if why_short else '无'}」",
         st_short is None and bool(why_short) and "样本" in why_short[0]),
        (f"0.4 s 反弹：检出索引 {idx}（真值 {truth_idx}，{len(tt)} 点，"
         f"±2 帧内）；{why_b[0][:46] if why_b else '无'}",
         idx is not None and idx_err <= 2),
        (f"平滑后反弹拐点：S-G 检出 {idx_s}（真值 {truth_idx}，误差 {idx_s_err} 帧，"
         f"≤2 帧）；{why_s[0][:40] if why_s else '无'}",
         idx_s is not None and idx_s_err <= 2),
        (f"纯噪声（无反弹）-> {idx_noise}（必须为 None）；"
         f"{why_n[0][:34] if why_n else '无'}",
         idx_noise is None),
        (f"默认 g 是 Y 向下（+9.81），不是 Y 向上", default_g_ok),
        (f"负 g（Y 向上）也能检出反弹：{idx_up}（真值 {truth_idx}）",
         idx_up is not None and abs(idx_up - truth_idx) <= 2),
    ]
    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


def test_angled() -> bool:
    """大角度模式：F 匹配 + 原始像素射线交会，与平行模式隔离。"""
    print("----- 大角度（近似直角）合成真值 -----")
    from types import SimpleNamespace
    from sphere_tracker.types import Detection
    from stereo.angled import AngledMatchConfig, AngledReconstructor
    from stereo.stereo_mode import geometry_advice, infer_mode, normalize_mode
    import cv2
    import numpy as np

    K = np.array([[800.0, 0, 320.0], [0, 800.0, 240.0], [0, 0, 1.0]])
    D = np.zeros(5)
    R = cv2.Rodrigues(np.array([0.0, np.pi / 2, 0.0]))[0]
    # 右相机在左相机 +X 0.4 m：X_right = R X_left + T
    T = -R @ np.array([0.4, 0.0, 0.0])
    rig = SimpleNamespace(K1=K, D1=D, K2=K, D2=D, R=R, T=T, F=None,
                          stereo_mode="angled")
    pts = np.array([[0.10, 0.02, 1.00],
                    [0.20, -0.05, 1.10],
                    [0.15, 0.08, 0.95]], np.float64)
    rvec = cv2.Rodrigues(R)[0]
    uv_l, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, D)
    uv_r, _ = cv2.projectPoints(pts, rvec, T, K, D)
    rec = AngledReconstructor(rig, AngledMatchConfig(max_epipolar_px=3.0))
    errors = []
    for i, p in enumerate(pts):
        dl = Detection(x=float(uv_l[i, 0, 0]), y=float(uv_l[i, 0, 1]), radius=20)
        dr = Detection(x=float(uv_r[i, 0, 0]), y=float(uv_r[i, 0, 1]), radius=20)
        out = rec.update(float(i), dl, [dr])
        if out is not None:
            errors.append(float(np.linalg.norm(out.xyz - p)))
    checks = [
        ("F 匹配 + 射线交会，3/3 点误差 <1e-5 m",
         len(errors) == len(pts) and max(errors) < 1e-5),
        ("模式别名/旧数据默认 parallel",
         normalize_mode("orthogonal") == "angled"
         and infer_mode({}) == "parallel"),
        ("旧会话无字段 + angled 标定 -> auto=angled",
         infer_mode(session={}, calibration={"meta": {"stereo_mode": "angled"}})
         == "angled"),
        ("显式 session=parallel 不被标定覆盖",
         infer_mode(session={"stereo_mode": "parallel"},
                    calibration={"meta": {"stereo_mode": "angled"}})
         == "parallel"),
        ("B=600mm/D=0.3m 估算约 90°",
         abs(geometry_advice(600.0, 0.30)["angle_deg"] - 90.0) < 1e-6),
        ("大角度统计计数器",
         rec.n_matched == len(pts) and rec.match_rate > 0.99),
    ]
    from calib.angled_quality import evaluate_angled, grade_angled
    q = evaluate_angled(K, D, K, D, R, T,
                        uv_l.reshape(-1, 2), uv_r.reshape(-1, 2))
    grade, verdict = grade_angled(q, min_pairs=3, min_angle=5)
    checks.append(("F 线距离/交会角质量评估",
                   q.line_rms_px < 1e-5 and "极线" in verdict
                   and q.n_pairs == len(pts)))
    # run_stereo_video 的旧数据兼容：parallel + none_raw 必须改判 angled，
    # 否则 90° 标定会走进 dy 门限为 0 配对的 parallel 路径。纯函数，可直接断言。
    from apps.run_stereo_video import _mode_guard
    checks.append(("run_video：parallel + none_raw -> 自动改判 angled",
                   _mode_guard("parallel", "none_raw") == ("angled", True)))
    checks.append(("run_video：已校正的 parallel / 显式 angled 不被改判",
                   _mode_guard("parallel", "stereo_rectify") == ("parallel", False)
                   and _mode_guard("angled", "none_raw") == ("angled", False)))
    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


def test_visualization() -> bool:
    """标准数据：seeds.json / traj3d.json / visualization.json 的契约。"""
    print("----- 标准数据导出 -----")
    ok = True
    with tempfile.TemporaryDirectory(prefix="dsh_stereo_vis_") as tmp:
        d = Path(tmp)
        (d / "session.json").write_text(json.dumps({
            "schema": "sphere-stereo-session", "version": 1, "id": "synthetic",
            "left": {"width": 1920, "height": 1080},
            "sync": {"method": "flash", "offset": 0, "confidence": 0.9},
            "stereo_mode": "angled",
            "rig": {"stereo_mode": "angled", "angle_deg": 90.0},
            "calibration": {"baseline_mm": 65.0, "created": "x", "verdict": "ok"},
        }), encoding="utf-8")
        (d / "derived").mkdir()
        (d / "derived" / "traj3d.csv").write_text(
            "frame,t,matched,X,Y,Z,u_left,v_left,u_right,v_right,epipolar_px,residual_px,confident,method_left,method_right\n"
            "0,0.0,1,0.1,0.05,0.3,100,200,90,200,1.0,0.5,1,track,track\n"
            "1,0.03,0,0,,,,,,,,,0,track,track\n", encoding="utf-8")
        s = write_seeds(d, (100, 200, 30), (90, 200, 30), seed_frame=0)
        loaded = load_seeds(s)
        paths = export_session_visualization(d)
        traj = json.loads(paths["trajectory"].read_text(encoding="utf-8"))
        vis = json.loads(paths["visualization"].read_text(encoding="utf-8"))
        checks = [
            ("seeds schema/坐标", loaded["schema"] == "sphere-stereo-seeds"
             and loaded["left"]["x"] == 100),
            ("traj3d.json schema/单位", traj["schema"] == "sphere-stereo-trajectory"
             and traj["unit"] == "m" and traj["n_matched"] == 1),
            ("短行（未匹配）不破坏解析", len(traj["samples"]) == 2
             and traj["samples"][1]["matched"] is False),
            ("visualization.json 点数/bounds",
             vis["schema"] == "sphere-stereo-visualization"
             and vis["n_points"] == 1 and vis["bounds"]["max"][2] == 0.3),
            ("大角度轨迹坐标/模式透传",
             traj["stereo_mode"] == "angled"
             and traj["coordinate_system"] == "left_camera"
             and vis["stereo_mode"] == "angled"),
            ("显式 parallel 覆盖不会沿用旧 session 的 angled",
             build_trajectory_payload(d, stereo_mode="parallel")["coordinate_system"]
             == "rectified_left_camera"),
        ]
        for name, passed in checks:
            print(f"  [{'通过' if passed else '不达标'}] {name}")
            ok = ok and passed
    return ok


def test_guardrails() -> bool:
    """P1 护栏：--max-epipolar 非法值（B-142）+ --out 非破坏导出（B-161/172）。"""
    print("----- P1 护栏：门限参数 / 非破坏导出 -----")
    checks = []

    # ---- B-142：<=0 / 非有限值的 --max-epipolar 必须回退默认值并警告 ----
    # 门限的语义是"|dv| ≤ 门限"，非正值等于把**所有**候选都拒掉：整段录像
    # 0 配对、CSV 只剩表头，却不会报错 —— 静默空结果是最糟的失效形态。
    from apps.run_stereo_video import _resolve_max_epipolar
    default_parallel = 2.5      # parallel 模式默认（见 _resolve_max_epipolar）
    bad_inputs = (0, -3, "0", "-1.5", "nan", "inf")
    for bad in bad_inputs:
        val, msg = _resolve_max_epipolar(bad, None, "parallel")
        checks.append((f"--max-epipolar {bad!r} -> 回退 {default_parallel:g}px 且带 [警告]",
                       val == default_parallel and "[警告]" in msg))
    val_ok, msg_ok = _resolve_max_epipolar("4.2", None, "parallel")
    checks.append(("--max-epipolar '4.2' -> 原样 4.2、无警告（正常值不被拦）",
                   val_ok == 4.2 and msg_ok == ""))
    val_ang, msg_ang = _resolve_max_epipolar("-2", None, "angled")
    checks.append(("angled 下非法值回退 8px（回退的是本模式默认值）",
                   val_ang == 8.0 and "[警告]" in msg_ang))

    # ---- B-161/172：out_dir 导出不许碰会话 derived 里的既有文件 ----
    # 旧实现"先写 session_dir/derived，再复制+unlink"，等于每次带 --out 重跑
    # 都删一次会话里的同名 JSON。这里预置两个哨兵文件，导出后必须逐字还在。
    with tempfile.TemporaryDirectory(prefix="dsh_out_guard_") as tmp:
        root = Path(tmp)
        sess = root / "session"
        (sess / "derived").mkdir(parents=True)
        (sess / "session.json").write_text(json.dumps({
            "schema": "sphere-stereo-session", "version": 1, "id": "guard",
            "left": {"width": 1920, "height": 1080},
            "sync": {"method": "flash", "offset": 0, "confidence": 0.9},
            "stereo_mode": "angled",
        }), encoding="utf-8")
        (sess / "derived" / "traj3d.csv").write_text(
            "frame,t,matched,X,Y,Z,u_left,v_left,u_right,v_right,epipolar_px,residual_px,confident,method_left,method_right\n"
            "0,0.0,1,0.1,0.05,0.3,100,200,90,200,1.0,0.5,1,track,track\n",
            encoding="utf-8")
        sentinels = {
            "traj3d.json": '{"sentinel": "do-not-touch-trajectory"}',
            "visualization.json": '{"sentinel": "do-not-touch-visualization"}',
        }
        for name, text in sentinels.items():
            (sess / "derived" / name).write_text(text, encoding="utf-8")
        custom = root / "custom_out"
        paths = export_session_visualization(sess, out_dir=custom)
        fresh = json.loads((custom / "traj3d.json").read_text(encoding="utf-8"))
        checks.append(("out_dir 导出：自定义目录真的拿到两个 JSON",
                       paths["trajectory"] == custom / "traj3d.json"
                       and paths["visualization"] == custom / "visualization.json"
                       and fresh["schema"] == "sphere-stereo-trajectory"
                       and (custom / "visualization.json").is_file()))
        untouched = all((sess / "derived" / name).read_text(encoding="utf-8") == text
                        for name, text in sentinels.items())
        checks.append(("out_dir 导出不删除/不改动会话 derived 的既有文件（非破坏）",
                       untouched))

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


def _fov_texture(seed: int = 42):
    """合成随机纹理：低频色块 + 几何/文字标记，保证 SIFT 有足够稳定特征。"""
    rng = np.random.default_rng(seed)
    h, w = 1350, 2400
    low = rng.normal(0.0, 1.0, (h // 16 + 2, w // 16 + 2, 3)).astype(np.float32)
    base = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
    base = cv2.normalize(base, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    for _ in range(900):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        radius = int(rng.integers(4, 50))
        color = tuple(int(v) for v in rng.integers(0, 256, 3))
        kind = int(rng.integers(0, 4))
        if kind == 0:
            cv2.circle(base, (x, y), radius, color, -1)
        elif kind == 1:
            cv2.rectangle(base, (x, y), (x + radius, y + radius), color, 2)
        elif kind == 2:
            cv2.line(base, (x, y),
                     (x + int(rng.integers(-80, 80)), y + int(rng.integers(-80, 80))),
                     color, int(rng.integers(1, 4)))
        else:
            cv2.putText(base, str(int(rng.integers(0, 1000))), (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.4, 1.1)),
                        color, 2, cv2.LINE_AA)
    return base


def _fov_pair(size=(2560, 1440)):
    """左=纹理中央 1600x900（放大 1.5x），右=整幅 2400x1350。"""
    master = _fov_texture()
    width, height = size
    left = cv2.resize(master[225:1125, 400:2000], (width, height),
                      interpolation=cv2.INTER_LINEAR)
    right = cv2.resize(master, (width, height), interpolation=cv2.INTER_LINEAR)
    return left, right


def test_fov_alignment() -> bool:
    """FOV 自动对齐：已知 1.5x 合成视场差、共同不放大目标、同视场、空白帧、序列化。"""
    print("----- 双目 FOV 自动对齐 -----")
    cv2.setRNGSeed(20261024)
    left, right = _fov_pair()
    checks = []
    align = None

    try:
        align = estimate_fov_alignment(left, right)
        aligned_left, aligned_right = align.apply(left, right)
        x, y, w, h = align.crop_rect
        # 共同输出尺寸 = 参考帧与裁剪区逐轴取小、再向下取偶（无损 MKV 要偶数）。
        want_w, want_h = min(2560, w), min(1440, h)
        want_target = (want_w - want_w % 2, want_h - want_h % 2)
        checks.extend([
            (f"1.5x 视场差 -> 参考 {align.reference_side} / 裁剪 {align.crop_side}，"
             f"尺度 {align.scale:.3f}",
             align.active and align.reference_side == "left"
             and align.crop_side == "right"
             and abs(align.scale - 1.0 / 1.5) <= 0.05),
            (f"裁剪区 {align.crop_rect}（内点 {align.inliers}、"
             f"质量 {align.quality:.2f}、方法 {align.method}）",
             align.method == "sift" and align.inliers >= 30
             and 0.0 <= align.quality <= 1.0
             and 0 <= x and 0 <= y and x + w <= 2560 and y + h <= 1440
             and abs(x - 426) <= 25 and abs(y - 240) <= 25
             and abs(w - 1707) <= 25 and abs(h - 960) <= 25),
            (f"target_size {align.target_size} 取共同（不放大）尺寸并取偶，"
             f"不是参考帧 2560x1440",
             align.target_size == want_target
             and align.target_size[0] % 2 == 0 and align.target_size[1] % 2 == 0
             and align.target_size[0] <= w and align.target_size[1] <= h
             and align.target_size[0] <= 2560 and align.target_size[1] <= 1440
             and align.target_size != (2560, 1440)),
            ("两路都缩到共同 target_size；参考路下采样、广角裁剪区不放大",
             aligned_left.shape == aligned_right.shape
             == (want_target[1], want_target[0], 3)
             and not np.shares_memory(aligned_left, left)
             and not np.shares_memory(aligned_right, right)),
        ])
        ref_only = align.apply_side(left, "left")
        crop_only = align.apply_side(right, "right")
        checks.append((
            "apply_side：参考路与裁剪路都到 target_size，单路结果与成对 apply 一致",
            ref_only.shape == crop_only.shape == aligned_left.shape
            and np.array_equal(ref_only, aligned_left)
            and np.array_equal(crop_only, aligned_right),
        ))
        post = estimate_fov_alignment(aligned_left, aligned_right)
        checks.append((f"对齐后残余尺度 {post.scale:.4f}（目标 1±0.1），target 为原生尺寸",
                       abs(post.scale - 1.0) <= 0.10
                       and post.target_size == (want_target[0], want_target[1])))
    except ValueError as exc:
        checks.append((f"1.5x 合成帧对估计失败：{exc}", False))

    # 根因守卫：target_size 大于裁剪区 / 参考帧时必须拒绝，绝不静默放大
    # （旧实现把 1685x979 放大到 2560x1440，Laplacian 清晰度塌到 ~20）。
    try:
        bad = FovAlignment(reference_side="left", crop_side="right",
                           crop_rect=(0, 0, 160, 90), target_size=(320, 180),
                           scale=0.5, method="sift", inliers=40, quality=0.9)
        rejected = []
        for side in ("right", "left"):
            try:
                bad.apply_side(np.zeros((90, 160, 3), np.uint8), side)
            except ValueError:
                rejected.append(True)
            else:
                rejected.append(False)
        checks.append(("target_size 大于裁剪区 / 参考帧 -> 拒绝放大",
                       rejected == [True, True]))
    except Exception as exc:                                # noqa: BLE001
        checks.append((f"放大守卫异常：{exc}", False))

    try:
        mirror = estimate_fov_alignment(right, left)
        mw, mh = mirror.crop_rect[2], mirror.crop_rect[3]
        checks.append((f"交换左右（右更窄）-> 参考 {mirror.reference_side} / "
                       f"裁剪 {mirror.crop_side}，尺度 {mirror.scale:.3f}",
                       mirror.reference_side == "right"
                       and mirror.crop_side == "left"
                       and abs(mirror.scale - 1.5) <= 0.075
                       and mirror.target_size[0] <= min(2560, mw)
                       and mirror.target_size[1] <= min(1440, mh)
                       and mirror.target_size[0] % 2 == 0
                       and mirror.target_size[1] % 2 == 0))
    except ValueError as exc:
        checks.append((f"右窄左宽估计失败：{exc}", False))

    try:
        same = estimate_fov_alignment(left, left.copy())
        same_l, same_r = same.apply(left, left.copy())
        checks.append(("相同画面 -> crop_side='none'，target=参考原生尺寸，不缩放",
                       same.crop_side == "none" and not same.active
                       and same.target_size == (2560, 1440)
                       and np.array_equal(same_l, left)
                       and np.array_equal(same_r, left)))
    except ValueError as exc:
        checks.append((f"相同画面被误判为需要对齐：{exc}", False))

    blank = np.full((480, 640, 3), 127, np.uint8)
    try:
        estimate_fov_alignment(blank, blank.copy())
    except ValueError as exc:
        checks.append((f"空白无特征 -> ValueError（{str(exc)[:32]}…）", True))
    else:
        checks.append(("空白无特征必须报错，不能静默返回对齐", False))

    # 参考帧四角越界的判定：少量越界（<=16 px）容忍轻微旋转/取整；
    # 大幅越界即共同视场不足。
    try:
        from stereo.fov_align import _mapped_rect

        corners = np.float32(
            [[0, 0], [100, 0], [100, 100], [0, 100]]).reshape(-1, 1, 2)
        h_tol = np.array([[1.0, 0.0, -0.5], [0.0, 1.0, -0.5], [0.0, 0.0, 1.0]])
        rect = _mapped_rect(corners, h_tol, 100, 100)
        h_bad = np.array([[1.0, 0.0, -20.5], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        try:
            _mapped_rect(corners, h_bad, 100, 100)
        except ValueError:
            bad_raised = True
        else:
            bad_raised = False
        checks.append(("四角少量越界容忍；>16 px 报共同视场不足",
                       rect == (0, 0, 100, 100) and bad_raised))
    except Exception as exc:                                # noqa: BLE001
        checks.append((f"_mapped_rect 越界判定异常：{exc}", False))

    # 参考帧没有完整落在广角帧内（共同视场不足）：不能把越界角裁掉、
    # 拿“部分重叠”继续做主动对齐。
    try:
        partial_right = cv2.resize(right[0:1080, 0:1920], (2560, 1440),
                                   interpolation=cv2.INTER_LINEAR)
        estimate_fov_alignment(left, partial_right)
    except ValueError as exc:
        text = str(exc)
        checks.append((f"参考帧未完整落在广角帧内 -> ValueError（{text[:32]}…）",
                       "共同视场不足" in text and "完整" in text))
    else:
        checks.append(("参考帧未完整落在广角帧内必须报错，不能被静默裁剪", False))

    # 损坏的 fov 记录必须被当成“损坏”，而不是被“空值 = 旧标定”静默跳过。
    try:
        from apps.record_stereo import _load_calib_fov

        bad_rejected = True
        for bad in ({}, [], "fov", 3):
            try:
                _load_calib_fov(bad)
            except ValueError:
                continue
            bad_rejected = False
        valid_ok = align is None or _load_calib_fov(align.to_dict()) == align
        checks.append(("record：fov 缺失/None=旧标定，{} / [] / 非 mapping=损坏",
                       _load_calib_fov(None) is None and bad_rejected and valid_ok))
    except Exception as exc:                                # noqa: BLE001
        checks.append((f"record 的 fov 读取接线异常：{exc}", False))

    # verify：视频/图片首对帧的一次性“是否已归一化”判定（用桩替代 SIFT）。
    try:
        import io
        from contextlib import redirect_stdout
        from types import SimpleNamespace

        import apps.verify_stereo as verify_app

        def _probe(active, scale):
            return SimpleNamespace(active=active, scale=scale,
                                   crop_side="right" if active else "none",
                                   crop_rect=(10, 20, 30, 40))

        def _raise(*_a, **_k):
            raise ValueError("特征不足")

        probe_cases = [
            ("原生画面（scale 0.667）-> 退出 2",
             lambda *_a, **_k: _probe(True, 0.667), 2, False),
            ("已归一化（无需对齐）-> 放行",
             lambda *_a, **_k: _probe(False, 1.0), 0, False),
            ("低纹理估不出来 -> 退出 2（不静默假定）", _raise, 2, False),
            ("--fov-input-normalized -> 跳过校验", _raise, 0, True),
            ("仍需要对齐但尺度在 0.9–1.1 -> 退出 2（fail closed）",
             lambda *_a, **_k: _probe(True, 0.98), 2, False),
        ]
        original = verify_app.estimate_fov_alignment
        verdicts = []
        try:
            with redirect_stdout(io.StringIO()):
                for name, stub, want, assume in probe_cases:
                    verify_app.estimate_fov_alignment = stub
                    got = verify_app._check_normalized_input(
                        blank, blank.copy(), assume_normalized=assume)
                    verdicts.append((name, got == want))
        finally:
            verify_app.estimate_fov_alignment = original
        checks.extend(verdicts)
    except Exception as exc:                                # noqa: BLE001
        checks.append((f"verify 的输入归一化校验接线异常：{exc}", False))

    roundtrip_ok = False
    if align is not None:
        try:
            payload = json.loads(json.dumps(align.to_dict()))
            roundtrip_ok = FovAlignment.from_dict(payload) == align
        except (TypeError, ValueError) as exc:
            print(f"  序列化往返异常：{exc}")
    checks.append(("to_dict/from_dict 往返一致", roundtrip_ok))

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


def test_pipeline_blocks() -> bool:
    """主流程（run_stereo_video）的两段纯函数：世界系块 / 预测块。

    不启动相机、不读真实会话 —— 只喂数组，验证"该给的给、该拒的拒"。
    """
    print("----- 主流程纯函数（世界系 / 预测块） -----")
    from calib.world_frame import WorldFrame
    from apps.run_stereo_video import _predict_block, _world_block

    # ---- 1. 没有世界系：坐标系由调用处给定，必须如实写，不改写 ----
    arr = np.array([[0.0, 0.1, 0.2, 0.3],
                    [0.1, 0.2, 0.3, 0.4]], np.float64)
    w_par, j_par = _world_block(None, arr, "rectified_left_camera")
    w_ang, j_ang = _world_block(None, arr, "left_camera")
    # ---- 2. 已知世界系（平移 +10 mm）：点整体平移，时间列不受影响 ----
    T = np.eye(4)
    T[:3, 3] = [0.010, 0.010, 0.010]
    wf = WorldFrame(T_world_cam=T, source="selftest", note="平移 10 mm")
    w_out, j_out = _world_block(wf, arr, "left_camera")
    w_out_p, j_out_p = _world_block(wf, arr, "rectified_left_camera")
    shift_err = (float(np.max(np.abs(w_out[:, 1:4] - arr[:, 1:4] - 0.010)))
                 if w_out is not None else float("inf"))
    # ---- 3. 解析抛物线（无噪）：0.3 s 预测必须精确复现 ----
    cfg = PredictConfig()
    g = np.asarray(cfg.g, np.float64)
    p0 = np.array([0.05, 1.20, 0.80])
    v0 = np.array([1.5, 0.8, -0.4])
    t = np.arange(0.0, 0.5 + 1e-9, 1.0 / 30.0)
    pts = p0 + v0 * t[:, None] + 0.5 * g * (t ** 2)[:, None]
    rows, block = _predict_block(np.column_stack([t, pts]), cfg)
    t_ref = float(t[-1])
    truth_03 = p0 + v0 * (t_ref + 0.3) + 0.5 * g * (t_ref + 0.3) ** 2
    row_03 = next((r for r in rows if abs(r["horizon_s"] - 0.3) < 1e-12), None)
    err_03 = (float(np.max(np.abs(np.array([row_03["x"], row_03["y"], row_03["z"]])
                                 - truth_03)))
              if row_03 is not None else 1e9)
    # ---- 4. 样本不足（3 点）：必须拒绝并给出"样本"原因 ----
    rows_short, block_short = _predict_block(np.column_stack([t[:3], pts[:3]]), cfg)

    checks = [
        ("parallel 无世界系 -> rectified_left_camera / world_frame=None",
         w_par is None and j_par["coordinate_system"] == "rectified_left_camera"
         and j_par["world_frame"] is None),
        ("angled 无世界系 -> left_camera / world_frame=None",
         w_ang is None and j_ang["coordinate_system"] == "left_camera"
         and j_ang["world_frame"] is None),
        (f"世界系平移 10 mm -> 最大偏差 {shift_err:.1e} m",
         w_out is not None and j_out["coordinate_system"] == "world"
         and shift_err < 1e-12
         and float(np.max(np.abs(w_out[:, 0] - arr[:, 0]))) == 0.0),
        ("有世界系：两种基础系都记 world（不再暴露 base_frame）",
         j_out_p["coordinate_system"] == "world"
         and w_out_p is not None
         and float(np.max(np.abs(w_out_p - w_out))) == 0.0),
        (f"抛物线 0.3 s 预测误差 {err_03:.1e} m（{len(rows)} 档）",
         len(rows) == len(cfg.horizons) and err_03 < 1e-9
         and block["state"]["n"] == t.size),
        (f"3 点 -> rows 空，原因「{block_short.get('skipped', '无')}」",
         rows_short == [] and "样本" in str(block_short.get("skipped", ""))),
    ]
    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


def test_radius_anchor() -> bool:
    """人工锚点：一次左右点选 → 期望半径比 → 用它拒掉假目标。

    必须证明两件事，缺一不算：
      ① **数学对**（Z、两路各自的期望半径、比值 = f_L/f_R）；
      ② **这道门真的改变了配对结果** —— 所以故意让"错的那个候选"极线偏差更小：
         不开门它会被选中，开门它被拒。只断言"过滤掉了一个坏候选"是不够的，
         因为那可能只是一次本来就不会发生的选择。
    """
    print("----- 人工锚点（左右半径比）-----")
    size = (1920, 1080)
    # 两路焦距差 40%：镜面球那种"左右一样粗"的假设不成立的极端情形。
    K1 = _K(1000.0, 1000.0, 960.0, 540.0)
    K2 = _K(1400.0, 1400.0, 960.0, 540.0)
    D1, D2 = np.zeros(5), np.zeros(5)
    R = np.eye(3)
    T = np.array([[-0.1], [0.0], [0.0]], np.float64)
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0)
    rig = StereoRig(K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, image_size=size,
                    R1=R1, R2=R2, P1=P1, P2=P2, Q=Q)

    # 真值：球在 Z=1.0 m、直径 40 mm。T=(-0.1,0,0) 的约定下，右光心在 x 的**负**方向
    # （OpenCV：T 是"左→右"的平移），所以右图横坐标 = 960 − f2·0.1/1.0 = 820。
    # 这个符号写反会让三角化给出 Z=−1（我第一版就写反了，测试当场抓住）。
    dia = 0.04
    anchor = build_radius_anchor(rig, (960.0, 540.0), (820.0, 540.0), dia)
    r_l_expect, r_r_expect = 1000.0 * dia / 2.0, 1400.0 * dia / 2.0   # 20 / 28 px

    # 候选：对的（半径 28、y 偏 2px）与错的（半径 40、y 恰好对上）。
    det_l = Detection(x=960.0, y=540.0, radius=r_l_expect)
    good = Detection(x=820.0, y=543.0, radius=r_r_expect)
    bad = Detection(x=820.0, y=540.0, radius=r_r_expect * 1.6)

    cfg_off = MatchConfig(max_epipolar_px=4.0)
    cfg_on = MatchConfig(max_epipolar_px=4.0,
                         radius_ratio_expected=anchor.radius_ratio,
                         radius_ratio_band=anchor.band)
    pick_off, _ = match_epipolar(rig, det_l, [good, bad], cfg_off)
    pick_on, _ = match_epipolar(rig, det_l, [good, bad], cfg_on)

    ok_pair = anchor_accepts(anchor, r_l_expect, r_r_expect)[0]
    bad_pair = anchor_accepts(anchor, r_l_expect, r_r_expect * 1.6)[0]
    no_r = anchor_accepts(anchor, r_l_expect, 0.0)[0]
    # 锚点自身的几何判据：y 差超限必须给理由（用 dataclasses.replace 造一个坏锚点）
    import dataclasses
    # 12px：远超"人工点高光斑"的 6px 系统偏移，说明这次点选真的对不上
    bad_anchor = dataclasses.replace(anchor, dy_px=12.0)
    bad_why = anchor_problem(bad_anchor)

    checks = [
        (f"锚点三角化 Z={anchor.z_m:.4f} m（真值 1.0）", abs(anchor.z_m - 1.0) < 1e-6),
        (f"左右期望半径 {anchor.r_left_px:.2f} / {anchor.r_right_px:.2f} px"
         f"（真值 {r_l_expect:.0f} / {r_r_expect:.0f}）",
         abs(anchor.r_left_px - r_l_expect) < 0.05
         and abs(anchor.r_right_px - r_r_expect) < 0.05),
        (f"期望比值 {anchor.radius_ratio:.3f} = f_L/f_R（不是 1）",
         abs(anchor.radius_ratio - 1000.0 / 1400.0) < 1e-6),
        ("不开门：被『半径离谱但极线更准』的候选骗走（这就是要修的那个错）",
         pick_off is bad),
        ("开门：选中半径比正确的那个", pick_on is good),
        ("半径比符合 → 接受；离谱 → 拒绝；缺半径 → 拒绝（不静默放行）",
         ok_pair and not bad_pair and not no_r),
        ("锚点自身 y 差超限 → 给得出原因（不是只返回 False）",
         bool(bad_why) and "y 差" in str(bad_why)),
        # 真实会话（20261101-205709）人点出来是 6.4px：那是高光斑偏移，不是几何坏。
        # 门限若沿用检测器口径的 3px，会把合法点选判成"标定坏了"。
        ("6.4px（人工点高光斑）→ 放行；12px（真的对不上）→ 拒绝",
         anchor_problem(dataclasses.replace(anchor, dy_px=6.43)) is None
         and anchor_problem(dataclasses.replace(anchor, dy_px=12.0)) is not None),
    ]
    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


def test_warmup_no_false_alarm() -> bool:
    """种子落在第 N 帧时，前 N 帧的 0 检出是**设计如此**，不能判成检测器坏了。

    真实踩到过：用户在 GUI 第 80 帧点选球心，跑离线三维时 `seed_frame=80` 被正确读入，
    但零配对门禁在第 20 帧就抛错，界面看起来像"点选没用"。
    """
    print("----- 预热期不误杀（seed_frame>0）-----")
    rec = StereoReconstructor(rig=None, warmup_frames=20)
    for _ in range(25):
        rec.update(0.0, None, [])          # 左路一直没检测 = 预热期的样子
    warm_ok = rec.n_frames == 25 and rec.match_rate == 0.0

    control_raised = False
    rec2 = StereoReconstructor(rig=None)     # 没有预热期：同样 25 帧应该判死
    try:
        for _ in range(25):
            rec2.update(0.0, None, [])
    except RuntimeError as exc:
        control_raised = "0 个配对" in str(exc)

    checks = [
        ("有 warmup=20：25 帧全空不抛错（预热期不参与判据）", warm_ok),
        ("对照：没有 warmup 时同样 25 帧必须抛『0 个配对』", control_raised),
    ]
    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


def _joint_rig(size=(640, 480)) -> StereoRig:
    """给跨视图联合细化用的平行装置（R=I、T=(-0.1,0,0)）。

    特意让 R=I：`stereoRectify` 出来的校正映射就是恒等映射，于是"校正后的 v"
    与原图 y 是同一个数，测试可以直接拿真值比，不必再换算一层。
    T 的符号按 OpenCV 约定（T 是"左→右"的平移），右相机在 x 的**负**方向 ——
    写反了三角化会给出 Z<0（`test_radius_anchor` 里踩过这个坑）。
    焦距按画幅的 0.8 倍取，640/1080p 两档都落在"正常镜头"的视场里。
    """
    fx = 0.8 * float(size[0])
    K = _K(fx, fx, size[0] / 2.0, size[1] / 2.0)
    D = np.zeros(5)
    R = np.eye(3)
    T = np.array([[-0.1], [0.0], [0.0]], np.float64)
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K, D, K, D, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0)
    return StereoRig(K1=K, D1=D, K2=K, D2=D, R=R, T=T, image_size=size,
                     R1=R1, R2=R2, P1=P1, P2=P2, Q=Q)


def _draw_arc_ball(size, center, radius, a0, a1, highlight_dy, seed, noise=4.0):
    """画一颗"只有 (a1-a0) 这段圆周上有轮廓"的镜面球，外加一个偏离球心的亮斑。

    为什么用**填充扇形**而不是粗弧线：粗线会造出第二条圆边（内沿），环核会把它
    当成半径更小的假轮廓，圆心被拉走 6 px（第一版就踩了）。扇形只有一条阶跃边，
    正好落在 radius 上；两条辐条是径向边，梯度是切向的，既不计入轮廓支撑
    （支撑只看径向分量），也不随圆心平移变化，构不成竞争峰。

    高光用实心小圆（偏离球心 8 px）：镜面球的高光在左右视图落在球面不同位置，
    这正是检测框中心会往两边各偏一点的来由。
    """
    img = np.full((size[1], size[0]), 30, np.uint8)
    cx, cy = int(round(center[0])), int(round(center[1]))
    r = int(round(radius))
    cv2.ellipse(img, (cx, cy), (r, r), 0, a0, a1, 200, -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy + int(round(highlight_dy))), 5, 255, -1, cv2.LINE_AA)
    rng = np.random.default_rng(seed)
    out = img.astype(np.float32) + rng.normal(0.0, noise, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def test_joint_refine() -> bool:
    """跨视图联合细化：共享极线 v，把两路圆心**一起**解出来（B-166）。

    必须证明三件事，缺一不算：
      ① **问题真实存在**：两路各自独立细化出的圆心，校正后 v 差是像素级起步的；
      ② **联合细化解得对**：v 差落进 1 px，且两路圆心各自离真值 < 6 px
         （说明解出来的是**球心**，不是被高光拉偏的框中心）；
      ③ **诚实降级**：没轮廓时不采纳、坐标原样返回；也不许动半径。
    """
    print("----- 跨视图联合细化（共享极线 v） -----")
    import dataclasses
    import time

    size = (640, 480)
    rig = _joint_rig(size)
    truth_l, truth_r, rad = (300.0, 240.0), (280.0, 240.0), 40.0
    # 可见弧各 108 度 = 整圈 30%（`B-130` 实测 25%~35%）。
    # 左弧在 3 点钟（切线竖直：v 病态、u 清楚），右弧在 12 点钟（反过来）。
    # 故意的：任意一路单独都定不死圆心，只能靠对面那一路补信息。
    gray_l = _draw_arc_ball(size, truth_l, rad, -54, 54, -8.0, seed=3)
    gray_r = _draw_arc_ball(size, truth_r, rad, -144, -36, 8.0, seed=4)

    # 检测框中心被高光拉偏（CSRT 框就是这么偏的）：左偏上、右偏下各 6 px
    det_l = Detection(x=truth_l[0], y=truth_l[1] - 6.0, radius=rad)
    det_r = Detection(x=truth_r[0], y=truth_r[1] + 6.0, radius=rad)

    # ① 现有做法：两路各解各的（`refine_circle_subpixel_checked`，检测器用的就是它）
    ind = []
    for gray, det in ((gray_l, det_l), (gray_r, det_r)):
        x, y, _r, ok = refine_circle_subpixel_checked(gray, det.x, det.y, det.radius)
        ind.append((x, y, ok))
        print(f"  独立细化 {'左' if gray is gray_l else '右'}路：ok={ok} "
              f"({x:.2f}, {y:.2f})，相对检测框 dy={y - det.y:+.2f} px")
    vl = rectify_point_left(rig, ind[0][0], ind[0][1])
    vr = rectify_point_right(rig, ind[1][0], ind[1][1])
    dv_ind = abs(vl[1] - vr[1])
    print(f"  独立细化后两路 v 差 {dv_ind:.2f} px（真值应该差 0：同一行的同名点）")

    # ② 联合细化：输入就是上一步的结果（真实接线：检测 -> 独立细化 -> 配对）
    det_l2 = Detection(x=ind[0][0], y=ind[0][1], radius=rad)
    det_r2 = Detection(x=ind[1][0], y=ind[1][1], radius=rad)
    res = refine_pair(gray_l, gray_r, det_l2, det_r2, rig)
    print("  " + describe_result(res))
    err_l = float(np.hypot(res.left[0] - truth_l[0], res.left[1] - truth_l[1]))
    err_r = float(np.hypot(res.right[0] - truth_r[0], res.right[1] - truth_r[1]))
    print(f"  圆心误差：左 {err_l:.2f} px，右 {err_r:.2f} px；"
          f"轮廓支撑 {res.support_left:.2f} / {res.support_right:.2f}")

    # ③-1 没有任何轮廓（纯噪声）时必须拒绝，而且坐标逐位不变
    rng = np.random.default_rng(9)
    noise_l = np.clip(rng.normal(120, 8, (size[1], size[0])), 0, 255).astype(np.uint8)
    noise_r = np.clip(rng.normal(120, 8, (size[1], size[0])), 0, 255).astype(np.uint8)
    res_noise = refine_pair(noise_l, noise_r, det_l2, det_r2, rig)
    print("  " + describe_result(res_noise))
    noise_same = (res_noise.left == (det_l2.x, det_l2.y)
                  and res_noise.right == (det_r2.x, det_r2.y))

    # ③-2 v 差本来就在门限内（同一行基本对上了）-> 不值得动，也别白动
    gray_lf = _draw_arc_ball(size, truth_l, rad, 0, 360, -8.0, seed=13)
    gray_rf = _draw_arc_ball(size, truth_r, rad, 0, 360, 8.0, seed=14)
    det_lf = Detection(x=truth_l[0], y=truth_l[1], radius=rad)
    det_rf = Detection(x=truth_r[0], y=truth_r[1], radius=rad)
    res_full = refine_pair(gray_lf, gray_rf, det_lf, det_rf, rig)
    print("  " + describe_result(res_full))
    full_same = (res_full.left == (det_lf.x, det_lf.y)
                 and res_full.right == (det_rf.x, det_rf.y))

    # ③-3 未做极线校正的标定：没有"同一行"可言，必须直接说清
    rig_raw = dataclasses.replace(rig, meta={"rectification": "none_raw"})
    res_raw = refine_pair(gray_l, gray_r, det_l2, det_r2, rig_raw)
    print("  " + describe_result(res_raw))

    # ③-4 两路 v 差远超搜索窗：必须**拒绝**，不能"取个平均"把左边一路拽走。
    #
    # 这条是线上实测倒逼出来的：右路跟丢时两路 v 差能到 200+ px，而候选 v 的窗口
    # 若只围绕两路均值展开，就会跟着错误一起平移 —— 实测把左路圆心从球上拽到了
    # 130 px 外的背景墙上，然后"成功采纳"。所以夹逼必须同时用两侧原始 v。
    far = dataclasses.replace(det_l2, y=det_l2.y + 120.0)
    res_far = refine_pair(gray_l, gray_r, far, det_r2, rig)
    print("  " + describe_result(res_far))

    # ④ 耗时：1080p、r=70（真机量级），20 次取均值
    big = (1920, 1080)
    rig_big = _joint_rig(big)
    gl_b = _draw_arc_ball(big, (1000.0, 540.0), 70.0, -54, 54, -10.0, seed=5)
    gr_b = _draw_arc_ball(big, (925.0, 540.0), 70.0, -144, -36, 10.0, seed=6)
    dl_b = Detection(x=1000.0, y=530.0, radius=70.0)
    dr_b = Detection(x=925.0, y=550.0, radius=70.0)
    refine_pair(gl_b, gr_b, dl_b, dr_b, rig_big)          # 预热（建映射/环核）
    t0 = time.perf_counter()
    for _ in range(20):
        res_big = refine_pair(gl_b, gr_b, dl_b, dr_b, rig_big)
    ms_pair = (time.perf_counter() - t0) / 20.0 * 1000.0
    print(f"  1080p（r=70）单帧耗时 {ms_pair:.2f} ms/对；"
          f"|v 差| {res_big.dv_before:.2f} -> {res_big.dv_after:.2f} px")

    checks = [
        (f"独立细化后两路 v 差 {dv_ind:.2f} px（> 2：两路各偏一边，问题真实存在）",
         dv_ind > 2.0),
        (f"联合细化：已采纳且 |v 差| {res.dv_after:.2f} px（< 1.0，落得进极线门）",
         res.applied and res.dv_after < 1.0),
        (f"共享 v 的契约：两路校正后 y 相等，残差 {res.dv_after:.4f} px（< 0.05，"
         f"只剩数值往返误差）", res.dv_after < 0.05),
        (f"支撑保留率可查：own {res.support_left_own:.2f} / {res.support_right_own:.2f}"
         f" -> 共享 {res.support_left:.2f} / {res.support_right:.2f}（都不掉，"
         f"证明这两处是同一条轮廓）",
         res.support_left_own > 0.0 and res.support_right_own > 0.0
         and res.support_left >= 0.85 * res.support_left_own
         and res.support_right >= 0.85 * res.support_right_own),
        (f"联合细化的两路圆心离真值 {err_l:.2f} / {err_r:.2f} px（各 < 6：解的是球心）",
         err_l < 6.0 and err_r < 6.0),
        ("reason 非空且摘要带 [已采纳]（用户能看懂为什么动）",
         bool(res.reason.strip()) and "[已采纳]" in describe_result(res)),
        (f"纯噪声：不采纳且坐标原样（支撑 {res_noise.support_left:.2f} / "
         f"{res_noise.support_right:.2f}）", (not res_noise.applied) and noise_same),
        ("v 差本来就在 0.5 px 内：不采纳且坐标原样（不值得动就不动）",
         (not res_full.applied) and full_same),
        ("未做极线校正：不采纳并说明原因（不假装能算）",
         (not res_raw.applied) and "极线校正" in res_raw.reason
         and res_raw.left == (det_l2.x, det_l2.y)),
        (f"两路 v 差 {res_far.dv_before:.0f}px 远超搜索窗：必须拒绝（不许取平均把"
         f"圆心拽走），且原样返回",
         (not res_far.applied) and "同一颗球" in res_far.reason
         and res_far.left == (far.x, far.y)),
        ("半径不被改（镜面球半径量不准，只解圆心）",
         det_l2.radius == rad and det_r2.radius == rad),
        (f"1080p 一对 {ms_pair:.2f} ms（< 20，防退化成逐点采样）", ms_pair < 20.0),
    ]
    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


def test_cli_entrypoint_contract() -> bool:
    """入口脚本的坏参数/坏输入必须**干净退出**，不甩 traceback（2026-12-14 审计）。

    守的都是本轮真查出来的缺陷：

    - `apps/calibrate_stereo.py` 的 joint 路径把
      ``{"cols","rows","square"}`` 交给 `make_board_spec()`，而它只读
      ``values["square_mm"]`` → **平行/大角度标定在开相机之前就 KeyError**
      （GUI「开始标定」100% 失败）。这里用 `main()` 的真实字典形状钉住。
    - `run_stereo_video.py` 缺会话 / `run_video.py` 缺输入文件时，库层抛的
      `SessionError` / `FileNotFoundError` 以前没人接 → 一段 traceback。
    - `check_stereo_setup.py --cols 0` / `verify_stereo.py --cols 0` 以前也在
      `BoardSpec` 的 `ValueError` 上崩（其它标定入口早就是 `[参数错误]` + 2）。
    - `check_dataset.py --root <拼错的目录>` 以前与“根下还没有会话”同样返回 0，
      会被 run_all/GUI 当成**校验通过**。
    - `calibrate_mono.py --check` 在“一张棋盘都没检出”时以前返回 0
      （模块头写的是“1 = 这组图不可用”）。
    """
    import os
    import subprocess

    from apps.calibrate_stereo import make_board_spec
    from apps.run_stereo_video import _parse_horizons

    checks: list[tuple[str, bool]] = []

    # 1) 板规格：main() 的原始字典（square）与核对结果（square_mm）都必须能构造
    spec_a, code_a = make_board_spec({"cols": 8, "rows": 5, "square": 25})
    spec_b, code_b = make_board_spec({"cols": 8, "rows": 5, "square_mm": 25})
    checks.append((
        "make_board_spec 接受 main() 的 --square 字典（joint 标定不再 KeyError）",
        code_a == 0 and spec_a is not None and spec_a.square_mm == 25.0))
    checks.append((
        "make_board_spec 仍接受 resolve_board_spec 的 square_mm 键",
        code_b == 0 and spec_b == spec_a))

    # 2) --predict-horizons：nan/inf/0/负数/空/非数字都必须在开跑前被拒
    bad_all_rejected = True
    for text in ("nan", "inf", "0", "-1", "", "0.1,abc"):
        try:
            _parse_horizons(text)
        except ValueError:
            continue
        bad_all_rejected = False
    checks.append((
        "--predict-horizons 拒绝 nan/inf/0/负数/空/非数字",
        bad_all_rejected and _parse_horizons("0.1,0.2") == (0.1, 0.2)))

    # 3) 实时双目：--max-skew-ms nan/-5 会让门禁静默失效或丢掉每一对
    import apps.run_realtime_stereo as rts

    def _arg_error(argv: list[str]) -> int:
        try:
            rts.parse_args(argv)
        except SystemExit as exc:
            return int(exc.code or 0)
        return 0

    default = rts.parse_args([])
    checks.append((
        "--max-skew-ms nan/-5 被 argparse 拒绝（退出 2）",
        _arg_error(["--max-skew-ms", "nan"]) == 2
        and _arg_error(["--max-skew-ms", "-5"]) == 2))
    checks.append((
        "默认 --max-skew-ms 仍是 60 ms（不合法的校验没改掉旧行为）",
        abs(float(default.max_skew_ms) - 60.0) < 1e-9))

    # 4) --focal 非法值不能偷偷乘进深度：保持原 fx + 来源说明里明确警告
    from types import SimpleNamespace

    from apps._common import apply_mono_calibration
    from sphere_tracker.config import AppConfig

    cfg = AppConfig()
    cfg.camera.fx = 1234.5
    note = apply_mono_calibration(
        cfg, SimpleNamespace(focal=float("nan"), mono_calib=None,
                             no_mono_calib=True))
    checks.append((
        "--focal nan 被忽略、fx 保持原值且来源说明里有警告",
        abs(float(cfg.camera.fx) - 1234.5) < 1e-9 and "已忽略" in note))

    # 5) 真跑入口：坏输入必须 exit 非 0、输出人话、且没有 Traceback
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    tmp = Path(tempfile.mkdtemp(prefix="cli_contract_"))
    missing = tmp / "missing_session"

    def _run(rel: str, *argv: str) -> tuple[int, str]:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "apps" / rel), *argv],
            cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
            errors="replace", env=env, timeout=180)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")

    rc, out = _run("run_stereo_video.py", str(missing))
    checks.append((
        "run_stereo_video 缺会话 -> 退出 2，无 traceback",
        rc == 2 and "Traceback" not in out and "读不了会话" in out))

    rc, out = _run("run_video.py", str(tmp / "missing_clip.mp4"),
                   "--ball-diameter", "0.0216", "--method", "color")
    checks.append((
        "run_video 缺输入文件 -> 退出 2，无 traceback",
        rc == 2 and "Traceback" not in out and "打不开输入" in out))

    rc, out = _run("tools/check_stereo_setup.py", "--cols", "0", "--no-show")
    checks.append((
        "check_stereo_setup --cols 0 -> [参数错误] + 2，无 traceback",
        rc == 2 and "[参数错误]" in out and "Traceback" not in out))

    rc, out = _run("tools/check_dataset.py", "--root", str(tmp / "missing_root"))
    checks.append((
        "check_dataset --root 拼错 -> 退出 2（不再冒充“没有会话 = 通过”）",
        rc == 2 and "不存在" in out and "Traceback" not in out))

    blank_dir = tmp / "blank_board"
    blank_dir.mkdir()
    cv2.imwrite(str(blank_dir / "blank.png"),
                np.full((480, 640, 3), 127, np.uint8))
    rc, out = _run("calibrate_mono.py", "--dir", str(blank_dir), "--check")
    checks.append((
        "calibrate_mono --check 一张棋盘都没检出 -> 退出 1（不再报“通过”）",
        rc == 1 and "不通过" in out and "Traceback" not in out))

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


def test_realtime_recording_reliability() -> bool:
    """实时/录制入口的坏参数、断线停录、资源释放与原子元数据（2026-12-15）。"""
    print("----- 实时/录制可靠性：坏参数 / 断线 / 释放 / 原子元数据 -----")
    import contextlib
    import csv as _csv
    import io
    import json
    import threading
    from unittest.mock import patch

    import apps.record_mono as record_mono
    import apps.record_stereo as record_stereo
    import apps.run_realtime as run_realtime
    import apps.run_realtime_stereo as rts
    import sphere_tracker.sources as sources
    from sphere_tracker import video_profiles

    checks: list[tuple[str, bool]] = []

    def _arg_exit(fn, argv) -> int:
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                fn(argv)
            except SystemExit as exc:
                return int(exc.code or 0)
        return 0

    def _code_noarg(fn, argv) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                rc = fn(argv)
            except SystemExit as exc:
                rc = int(exc.code if exc.code is not None else 2)
        return int(rc), buf.getvalue()

    # 1) run_realtime：nan/inf/0/负数数值参数在开相机前被 argparse 拒绝
    bad_rt = [
        ["--width", "0"], ["--height", "-1"], ["--fps", "0"],
        ["--fps", "nan"], ["--ball-diameter", "nan"],
        ["--ball-diameter", "-1"], ["--horizon", "0"],
        ["--horizon", "inf"], ["--scale", "0"],
        ["--display-width", "-5"], ["--detect-width", "-1"],
        ["--log-every", "-1"], ["--log-every", "nan"],
    ]
    rejected = sum(1 for argv in bad_rt if _arg_exit(run_realtime.parse_args, argv) == 2)
    checks.append((
        "run_realtime 拒绝 nan/inf/0/负数数值参数（退出码 2）",
        rejected == len(bad_rt)))
    default_rt = run_realtime.parse_args([])
    checks.append((
        "run_realtime 默认参数仍可用（默认采集档/帧率未改）",
        default_rt.width == video_profiles.DEFAULT.width
        and default_rt.height == video_profiles.DEFAULT.height
        and abs(float(default_rt.fps) - video_profiles.DEFAULT_FPS) < 1e-9))

    # 2) run_realtime_stereo：同样在开相机前拒绝，默认仍自动挑相机
    bad_rts = [
        ["--width", "-1"], ["--height", "-1"], ["--exposure-us", "nan"],
        ["--exposure-us", "-1"], ["--detect-width", "-1"],
        ["--display-width", "-1"], ["--horizon", "nan"], ["--horizon", "0"],
        ["--log-every", "-1"], ["--log-every", "inf"],
        ["--max-skew-ms", "nan"],
    ]
    ok_rts = all(_arg_exit(rts.parse_args, a) == 2 for a in bad_rts)
    default_rts = rts.parse_args([])
    checks.append((
        "run_realtime_stereo 拒绝 NaN/Inf/负数参数且默认仍自动挑相机",
        ok_rts and default_rts.auto_cameras is True))

    # 3) record_stereo：坏数值参数在开相机/读标定前干净退出 2，无 traceback
    bad_stereo = [
        ["--duration", "-1"], ["--duration", "nan"], ["--fps", "nan"],
        ["--exposure-us", "nan"], ["--exposure-us", "-1"],
        ["--width", "0"], ["--height", "-1"], ["--baseline-mm", "nan"],
    ]
    ok_st = 0
    for argv in bad_stereo:
        rc, out = _code_noarg(record_stereo.main, argv)
        if rc == 2 and "Traceback" not in out:
            ok_st += 1
    checks.append((
        "record_stereo 坏数值参数开相机前退出 2、无 traceback",
        ok_st == len(bad_stereo)))

    # 4) record_mono：坏数值参数退出 2 并明确 [参数错误]
    bad_mono = [
        ["--width", "0"], ["--height", "-1"], ["--fps", "nan"],
        ["--fps", "0"], ["--duration", "-1"], ["--countdown", "nan"],
    ]
    ok_mono = 0
    for argv in bad_mono:
        rc, out = _code_noarg(record_mono.main, argv)
        if rc == 2 and "[参数错误]" in out and "Traceback" not in out:
            ok_mono += 1
    checks.append((
        "record_mono 坏数值参数退出 2 并说明 [参数错误]",
        ok_mono == len(bad_mono)))

    # 5) record_mono：录制中途断线（连续 ok=False）-> 干净停录、释放资源、
    #    保留已写帧并落原子元数据（标 incomplete_reason）+ 非 0 退出
    class _Info:
        width, height, fps, backend = 64, 48, 30.0, "selftest"

    class _Src:
        def __init__(self):
            self.info = _Info()
            self.index = "selftest"
            self.released = False
            self.n = 0

        def read(self):
            self.n += 1
            if self.n <= 3:
                return True, np.zeros((48, 64, 3), np.uint8), float(self.n)
            return False, None, 0.0

        def release(self):
            self.released = True

    class _Writer:
        def __init__(self, path):
            self.path = Path(path)
            self.released = False
            self.writes = 0

        def isOpened(self):
            return True

        def write(self, frame):
            self.writes += 1

        def release(self):
            self.released = True
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_bytes(b"fake-video" * 8)
            except OSError:
                pass

    from apps.record_stereo import FormatNegotiation

    fake_neg = FormatNegotiation("auto", "mkv", "", "HFYU", "selftest")
    with tempfile.TemporaryDirectory(prefix="rec_mono_disconnect_") as td:
        out = Path(td) / "mono" / "clip.mkv"
        src = _Src()
        writers: list[_Writer] = []

        def fake_vw(path, *a, **k):
            w = _Writer(path)
            writers.append(w)
            return w

        buf = io.StringIO()
        try:
            with patch.object(record_mono, "negotiate_recording_format",
                              lambda *a, **k: fake_neg), \
                    patch.object(record_mono.cv2, "VideoWriter", side_effect=fake_vw), \
                    patch.object(sources, "open_camera_arg", lambda *a, **k: src):
                with contextlib.redirect_stdout(buf):
                    rc = record_mono.main([
                        "--no-preview", "--duration", "0", "--countdown", "0",
                        "--out", str(out)])
        finally:
            pass
        msg = buf.getvalue()
        meta_path = out.with_suffix(".mkv.json")
        meta = None
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except ValueError:
                meta = None
        checks.append((
            "record_mono 连续读不到帧：停录、释放 writer 与相机、退出码非 0",
            rc != 0 and src.released and bool(writers)
            and all(w.released for w in writers)
            and "读不到帧" in msg and "Traceback" not in msg))
        checks.append((
            "record_mono 断线后保留已写 3 帧并原子写出元数据（标 incomplete_reason，无 .tmp 残留）",
            meta is not None and meta.get("frames") == 3
            and "读不到" in str(meta.get("incomplete_reason") or "")
            and not any(".tmp-" in p.name for p in out.parent.iterdir())))

    # 6) record_stereo._open_pair：一路打不开时必须释放另一路已打开的相机
    class _FakeCam:
        def __init__(self):
            self.released = False

        def release(self):
            self.released = True

    fake_cam = _FakeCam()

    def fake_open_one(side, value, args, api, out):
        if side == "left":
            out["left"] = (0, fake_cam)
        else:
            out["right"] = RuntimeError("right camera missing")

    pair_args = record_stereo.build_parser().parse_args(
        ["--left", "0", "--right", "1"])
    with patch.object(record_stereo, "_open_one", fake_open_one), \
            contextlib.redirect_stdout(io.StringIO()):
        cams, code = record_stereo._open_pair(pair_args)
    checks.append((
        "_open_pair 一路失败时释放另一路已打开的相机（设备不被占住）",
        code == 1 and cams == {} and fake_cam.released))

    # 7) record_stereo._SideRecorder：连续空帧（拔线典型形态）会停录并置 stop_evt
    class _DeadSrc:
        def read(self):
            return False, None, 0.0

    class _DummyWriter:
        def write(self, frame):
            pass

    start = threading.Event()
    stop = threading.Event()
    rec = record_stereo._SideRecorder(
        "left", _DeadSrc(), _DummyWriter(), start, stop, None, threading.Lock())
    rec.start()
    start.set()
    rec.join(timeout=2.0)
    checks.append((
        "_SideRecorder 连续读不到帧会停录并置 stop_evt（不静默死等）",
        (not rec.is_alive()) and stop.is_set() and "读不到" in rec.error))

    # 8) run_realtime_stereo.run_loop：read_pair 抛异常不崩，按连续失败计数收尾
    class _BoomSrc:
        def read_pair(self):
            raise RuntimeError("camera unplugged")

        def stalled_sides(self):
            return (False, False)

        def release(self):
            pass

    class _Pipe:
        def process(self, frame, t):
            raise AssertionError("failed reads must not be processed")

    st_boom = rts.run_loop(
        _BoomSrc(), _Pipe(), _Pipe(), None, max_frames=1, log_every=0.0,
        render_every_s=0.0, on_frame=lambda c, s: True)
    checks.append((
        "run_loop read_pair 抛异常：计数到上限后收尾且原因含异常（不崩溃）",
        st_boom.failed_reads == rts.MAX_CONSECUTIVE_READ_FAILS
        and "camera unplugged" in st_boom.stop_reason
        and st_boom.pairs == 0))

    # 9) _SessionRecorder：CSV 原子写；会话目录建不出来时 save 返回 None 不抛
    with tempfile.TemporaryDirectory(prefix="rts_recorder_") as td:
        d = Path(td) / "sess"
        (d / "derived").mkdir(parents=True)
        rec_s = rts._SessionRecorder(
            root=Path(td), mode="parallel", image_size=(64, 48), fps=30.0)
        st_rows = rts.LoopStats()
        st_rows.session_rows = [[
            "0", "0.0000", "1", "0.0", "0.0", "1.0",
            "1.0", "2.0", "3.0", "2.0", "0.1", "0.2", "1", "", ""]]
        rec_s._write_csv(d, st_rows)
        csv_path = d / "derived" / "traj3d.csv"
        rows_ok = False
        if csv_path.is_file():
            rows = list(_csv.reader(io.StringIO(
                csv_path.read_text(encoding="utf-8"))))
            rows_ok = (len(rows) == 2 and len(rows[0]) == 15
                       and len(rows[1]) == 15)
        checks.append((
            "_SessionRecorder._write_csv 原子写出合法 CSV（表头+1 行，无 .tmp 残留）",
            rows_ok and not any(".tmp-" in p.name
                                for p in (d / "derived").iterdir())))

        blocked = Path(td) / "blocked_file"
        blocked.write_text("not a dir", encoding="utf-8")
        rec_bad = rts._SessionRecorder(
            root=blocked, mode="parallel", image_size=(64, 48), fps=30.0)
        rec_bad.keep_anyway = True
        st_pts = rts.LoopStats(points=100, frame_index=100)
        crashed = False
        saved = None
        try:
            saved = rec_bad.save(st_pts)
        except Exception:                                   # noqa: BLE001
            crashed = True
        checks.append((
            "_SessionRecorder.save 目录建不出来时返回 None（不抛异常掀翻收尾）",
            (not crashed) and saved is None))

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


def test_async_writer_and_finite_guards() -> bool:
    """§15 异步视频写入 / NaN-Inf 检测坐标 / 实时三维预测 helper。

    这三条守的是 2026-12-15 的性能与鲁棒性改造：
    * `_AsyncVideoWriter` 严格档必须**逐帧按序**写完（不能丢一帧，视频与
      `*_times.csv` / 轨迹 frame 列一一对应），且内层异常要能被调用方看到；
    * `StereoReconstructor.update` / `AngledReconstructor.update` 收到
      NaN/Inf 的 (x, y, radius) 时必须跳过，不能喂给
      `cv2.undistortPoints` / `cv2.triangulatePoints` 或写进轨迹；
    * `realtime_predict_3d` 的抛物外推误差 < 1 mm、样本不足返回 None。
    """
    print("----- 异步写入 / 非有限检测 / 实时三维预测 -----")
    from types import SimpleNamespace

    import apps.run_realtime_stereo as rts
    from apps.record_stereo import _AsyncVideoWriter
    from stereo.angled import AngledReconstructor

    checks: list[tuple[str, bool]] = []
    rig, (K1, D1, K2, D2, R, T) = make_rig()
    rvec_R, _ = cv2.Rodrigues(R)
    pts3d = np.array([[0.0, 0.0, 0.60]], np.float64)
    uv1 = cv2.projectPoints(pts3d, np.zeros(3), np.zeros(3), K1, D1)[0].reshape(-1, 2)
    uv2 = cv2.projectPoints(pts3d, rvec_R, T, K2, D2)[0].reshape(-1, 2)
    good_l = Detection(x=float(uv1[0, 0]), y=float(uv1[0, 1]), radius=20.0)
    good_r = Detection(x=float(uv2[0, 0]), y=float(uv2[0, 1]), radius=20.0)
    nan_l = Detection(x=float("nan"), y=good_l.y, radius=20.0)
    inf_l = Detection(x=good_l.x, y=float("inf"), radius=20.0)
    nan_r = Detection(x=float("nan"), y=good_r.y, radius=20.0)

    rec = StereoReconstructor(rig, MatchConfig(max_epipolar_px=3.0),
                              allow_zero_match=True)
    p_nan = rec.update(0.0, nan_l, [good_r])
    p_inf = rec.update(0.01, inf_l, [good_r])
    p_all_bad = rec.update(0.02, good_l, [nan_r])
    traj_empty = not rec.trajectory
    matched_before = rec.n_matched
    p_good = rec.update(0.03, good_l, [nan_r, good_r])
    checks.append(("parallel：NaN/Inf 左点与全坏右候选都被拒（不出点、不进轨迹、"
                   "n_rejected=3）",
                   p_nan is None and p_inf is None and p_all_bad is None
                   and traj_empty and rec.n_rejected == 3
                   and matched_before == 0))
    checks.append(("parallel：坏候选被跳过，真候选仍配上（xyz 有限、只进轨迹一次）",
                   p_good is not None and bool(np.all(np.isfinite(p_good.xyz)))
                   and len(rec.trajectory) == 1 and rec.n_matched == 1
                   and all(math.isfinite(float(d)) for d in rec.dy_samples)))

    a_rig = SimpleNamespace(K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, F=None)
    a_rec = AngledReconstructor(a_rig)
    a1 = a_rec.update(0.0, nan_l, [good_r])
    a2 = a_rec.update(0.01, good_l, [nan_r])
    a3 = a_rec.update(0.02, good_l, [nan_r, good_r])
    checks.append(("angled：NaN 左点 / 全坏右候选被拒；坏候选被跳过后真候选仍配上",
                   a1 is None and a2 is None and a3 is not None
                   and bool(np.all(np.isfinite(a3.xyz)))
                   and a_rec.n_matched == 1 and a_rec.n_rejected == 2))

    class _Sink:
        def __init__(self) -> None:
            self.frames: list[int] = []
            self.released = False

        def write(self, frame) -> None:
            self.frames.append(int(np.asarray(frame).reshape(-1)[0]))

        def release(self) -> None:
            self.released = True

    sink = _Sink()
    aw = _AsyncVideoWriter(sink, maxsize=4)
    frames = [np.full((2, 2, 3), i, np.uint8) for i in range(12)]
    accepted = all(aw.write(f) for f in frames)
    aw.close()
    checks.append(("_AsyncVideoWriter 严格档：12 帧顺序完整、close 排空后 release",
                   accepted and sink.frames == list(range(12))
                   and sink.released and aw.error is None))

    class _Boom:
        def __init__(self) -> None:
            self.released = False

        def write(self, frame) -> None:
            raise RuntimeError("boom-pipeline")

        def release(self) -> None:
            self.released = True

    boom = _Boom()
    aw_bad = _AsyncVideoWriter(boom, maxsize=2)
    aw_bad.write(np.zeros((2, 2, 3), np.uint8))
    aw_bad.close()
    checks.append(("_AsyncVideoWriter 写异常被 capture（error 保留原文且仍 release）",
                   aw_bad.error is not None
                   and "boom-pipeline" in str(aw_bad.error) and boom.released))

    g = np.array([0.0, 9.81, 0.0])
    p0 = np.array([-0.2, 0.5, 1.5])
    v0 = np.array([1.2, -0.3, 0.2])
    t = np.arange(0.0, 0.4 + 1e-9, 1.0 / 30.0)
    traj = p0 + v0 * t[:, None] + 0.5 * g * (t ** 2)[:, None]
    pred, meta = rts.realtime_predict_3d(
        [(float(ti), p.copy()) for ti, p in zip(t, traj)], horizon_s=0.3, steps=9)
    t_ref = float(t[-1])
    hs = np.array([(0.3 / 9.0) * k for k in range(1, 10)], np.float64)
    truth = (p0 + v0 * ((t_ref + hs)[:, None])
             + 0.5 * g * ((t_ref + hs) ** 2)[:, None])
    err = (float(np.max(np.linalg.norm(pred - truth, axis=1)))
           if pred is not None else 9e9)
    short_pts, short_meta = rts.realtime_predict_3d(
        [(float(ti), p.copy()) for ti, p in zip(t[:3], traj[:3])])
    checks.append((f"realtime_predict_3d 抛物外推：9 点、最大误差 {err * 1000:.2e} mm "
                   "< 1 mm", pred is not None and pred.shape == (9, 3)
                   and err < 1e-3 and meta.get("bounced") is False))
    checks.append(("realtime_predict_3d 样本不足 -> (None, status=few)",
                   short_pts is None and short_meta.get("status") == "few"))

    ok = True
    for label, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {label}")
        ok = ok and passed
    return ok


def test_joint_refine_hardening() -> bool:
    """联合细化加固 / 缓存隔离 / 数值与速度回归（Wave 13）。"""
    print("----- 联合细化加固 / 缓存隔离 / 速度回归 -----")
    import dataclasses
    import statistics
    import time
    from types import SimpleNamespace

    import stereo.joint_refine as jr

    checks: list[tuple[str, bool]] = []
    size = (320, 240)
    rig = _joint_rig(size)
    gl = _draw_arc_ball(size, (160.0, 120.0), 22.0, -54, 54, -4.0, seed=3)
    gr = _draw_arc_ball(size, (145.0, 120.0), 22.0, -144, -36, 4.0, seed=4)
    dl = Detection(x=160.0, y=118.0, radius=22.0)
    dr = Detection(x=145.0, y=122.0, radius=22.0)

    def finite_result(res) -> bool:
        vals = (res.left[0], res.left[1], res.right[0], res.right[1],
                res.dv_before, res.dv_after, res.support_left,
                res.support_right, res.support_left_own,
                res.support_right_own)
        try:
            return (all(math.isfinite(float(v)) for v in vals)
                    and bool(str(res.reason).strip()))
        except (TypeError, ValueError, AttributeError, IndexError):
            return False

    bad_inputs = [
        ("None 检测", jr.refine_pair(gl, gr, None, dr, rig)),
        ("畸形检测对象", jr.refine_pair(
            gl, gr, SimpleNamespace(x="bad"), dr, rig)),
        ("NaN 圆心", jr.refine_pair(
            gl, gr, Detection(float("nan"), 118.0, 22.0), dr, rig)),
        ("Inf 圆心", jr.refine_pair(
            gl, gr, dl, Detection(float("inf"), 122.0, 22.0), rig)),
        ("NaN 半径", jr.refine_pair(
            gl, gr, Detection(160.0, 118.0, float("nan")), dr, rig)),
        ("Inf 半径", jr.refine_pair(
            gl, gr, dl, Detection(145.0, 122.0, float("inf")), rig)),
        ("零半径", jr.refine_pair(
            gl, gr, Detection(160.0, 118.0, 0.0), dr, rig)),
        ("负半径", jr.refine_pair(
            gl, gr, Detection(160.0, 118.0, -8.0), dr, rig)),
        ("巨大半径", jr.refine_pair(
            gl, gr, Detection(160.0, 118.0, 1e6), dr, rig)),
        ("越界圆心底边", jr.refine_pair(
            gl, gr, Detection(160.0, -5.0, 22.0), dr, rig)),
        ("越界圆心右边", jr.refine_pair(
            gl, gr, dl, Detection(9999.0, 122.0, 22.0), rig)),
        ("空图", jr.refine_pair(
            np.zeros((0, 0), np.uint8), gr, dl, dr, rig)),
        ("1D 图", jr.refine_pair(
            np.zeros(100, np.uint8), gr, dl, dr, rig)),
        ("2 通道图", jr.refine_pair(
            np.zeros((240, 320, 2), np.uint8), gr, dl, dr, rig)),
        ("NaN 浮点图", jr.refine_pair(
            gl.astype(np.float32) * np.nan, gr, dl, dr, rig)),
        ("Inf 浮点图", jr.refine_pair(
            gl, np.full_like(gr, np.inf, dtype=np.float32), dl, dr, rig)),
        ("NaN 阈值", jr.refine_pair(
            gl, gr, dl, dr, rig, min_support=float("nan"))),
    ]
    checks.append((
        "NaN/Inf/0/负/巨大半径/越界/坏图/坏阈值：不崩、不采纳、字段全有限",
        all((not res.applied) and finite_result(res) for _tag, res in bad_inputs)))

    deg_rigs = [
        ("无标定", None, "没有标定"),
        ("none_raw", dataclasses.replace(rig, meta={"rectification": "none_raw"}),
         "极线校正"),
        ("零基线", dataclasses.replace(rig, T=np.zeros((3, 1))), "基线"),
        ("NaN T", dataclasses.replace(rig, T=np.full((3, 1), np.nan)),
         "标定参数"),
    ]
    k_sing = rig.K1.copy()
    k_sing[0, 0] = 0.0
    deg_rigs.append(("奇异 K", dataclasses.replace(rig, K1=k_sing),
                     "标定参数"))
    deg_rigs.append(("NaN R", dataclasses.replace(
        rig, R=np.full((3, 3), np.nan)), "标定参数"))
    deg_rigs.append(("退化 P1", dataclasses.replace(
        rig, P1=np.zeros((3, 4))), "标定参数"))
    deg_rigs.append(("退化 R1", dataclasses.replace(
        rig, R1=np.zeros((3, 3))), "标定参数"))
    deg_res = [(tag, jr.refine_pair(gl, gr, dl, dr, r), token)
               for tag, r, token in deg_rigs]
    checks.append((
        "退化 rig（None/none_raw/零基线/NaN/奇异 K/零 P1/R1）：干净拒绝且字段有限",
        all((not res.applied) and token in res.reason and finite_result(res)
            for _tag, res, token in deg_res)))

    desc_none = describe_result(None)
    desc_bad = jr.describe_result(SimpleNamespace(
        applied=False, reason=None, left=None, right=(float("nan"), 1.0)))
    good = jr.refine_pair(gl, gr, dl, dr, rig)
    desc_good = describe_result(good)
    checks.append((
        "describe_result：None/残缺/NaN 字段不崩；正常结果仍带『左 (』与标签",
        isinstance(desc_none, str) and bool(desc_none)
        and isinstance(desc_bad, str) and "非有限" in desc_bad
        and isinstance(desc_good, str) and "左 (" in desc_good
        and ("[已采纳]" in desc_good or "[未采纳]" in desc_good)))

    # ---- 映射缓存按内容索引：不同 rig 不串，rig 就地修改后映射刷新 ----
    def _rig_with(fx: float, tx: float) -> StereoRig:
        K = _K(fx, fx, 160.0, 120.0)
        Dz = np.zeros(5)
        R = np.eye(3)
        T = np.array([[tx], [0.0], [0.0]], np.float64)
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
            K, Dz, K, Dz, (320, 240), R, T,
            flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0)
        return StereoRig(K1=K, D1=Dz, K2=K, D2=Dz, R=R, T=T,
                         image_size=(320, 240), R1=R1, R2=R2,
                         P1=P1, P2=P2, Q=Q)

    def _fresh_maps(rig_obj, side: str):
        K, Dz, R, P = rig_obj._side_target(side)
        R, P = rig_obj._undistort_target(R, P, K)
        return cv2.initUndistortRectifyMap(
            K, Dz, R, P, (320, 240), cv2.CV_32FC1)

    rig_a = _rig_with(300.0, -0.10)
    rig_b = _rig_with(330.0, -0.12)
    saved_cache = dict(jr._MAP_CACHE)
    try:
        jr._MAP_CACHE.clear()
        ma = jr._rectify_maps(rig_a, "left", (320, 240))
        mb = jr._rectify_maps(rig_b, "left", (320, 240))
        ea = _fresh_maps(rig_a, "left")
        eb = _fresh_maps(rig_b, "left")
        same_a = all(np.array_equal(x, y) for x, y in zip(ma, ea))
        same_b = all(np.array_equal(x, y) for x, y in zip(mb, eb))
        differ = not np.array_equal(ma[0], mb[0])
        rig_a.K1 = rig_a.K1.copy()
        rig_a.K1[0, 2] += 25.0
        ma2 = jr._rectify_maps(rig_a, "left", (320, 240))
        ea2 = _fresh_maps(rig_a, "left")
        refreshed = (not np.array_equal(ma2[0], ma[0])
                     and all(np.array_equal(x, y) for x, y in zip(ma2, ea2)))
    finally:
        jr._MAP_CACHE.clear()
        jr._MAP_CACHE.update(saved_cache)
    checks.append((
        "校正映射缓存按标定矩阵内容隔离：不同 rig 不混用、就地改 K 后刷新",
        same_a and same_b and differ and refreshed))

    # ---- 只读缓存结构 / 非法半径 / 中位数快路径逐位一致 ----
    k1, h1 = jr._ring_kernel(22.0)
    k2, h2 = jr._ring_kernel(22.0)
    bad_k, bad_h = jr._ring_kernel(float("nan"))
    g1 = jr._support_grid(22.0)
    g2 = jr._support_grid(22.0)
    band = jr._support_band(22.0)
    rr = np.arange(22.0 - band, 22.0 + band + 1e-6, jr._SUPPORT_STEP_PX)
    grid_ok = (g1 is not None and g1 is g2
               and np.array_equal(g1[0], np.outer(rr, jr._SUPPORT_COS))
               and np.array_equal(g1[1], np.outer(rr, jr._SUPPORT_SIN))
               and not g1[0].flags.writeable and not g1[1].flags.writeable)
    checks.append((
        "环核/支撑网格缓存同一对象且只读；NaN 半径返回安全占位/None",
        k1 is k2 and h1 == h2 and not k1.flags.writeable
        and np.all(np.isfinite(k1)) and float(k1.sum()) > 0.0
        and bad_k.shape == (1, 1) and bad_h == 0
        and grid_ok and jr._support_grid(float("nan")) is None))

    rng = np.random.default_rng(11)
    med_ok = True
    for dtype in (np.float32, np.float64):
        for n in (1, 2, 17, 18, 101, 102):
            arr = (rng.random(n) * 100.0).astype(dtype)
            if jr._median_value(arr) != float(np.median(arr)):
                med_ok = False
    checks.append((
        "梯度底噪快路径 _median_value 与 np.median 逐位一致（float32/64 奇偶）",
        med_ok))
    sup_bad = jr._ray_support(
        np.zeros((4, 4), np.float32), np.zeros((4, 4), np.float32),
        0.0, float("nan"), 0.0, 22.0)
    checks.append((
        "_ray_support 遇到 NaN 中心返回 (0,0)；_best_u 空表不崩",
        sup_bad == (0.0, 0.0)
        and jr._best_u(np.zeros((0, 3), np.float64))[0].size == 0))

    # ---- 1080p 速度回归（防退化成逐点采样 / 过大窗口）----
    big = (1920, 1080)
    rig_big = _joint_rig(big)
    gl_b = _draw_arc_ball(big, (1000.0, 540.0), 70.0, -54, 54, -10.0, seed=5)
    gr_b = _draw_arc_ball(big, (925.0, 540.0), 70.0, -144, -36, 10.0, seed=6)
    dl_b = Detection(x=1000.0, y=530.0, radius=70.0)
    dr_b = Detection(x=925.0, y=550.0, radius=70.0)
    jr.refine_pair(gl_b, gr_b, dl_b, dr_b, rig_big)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(20):
            res_big = jr.refine_pair(gl_b, gr_b, dl_b, dr_b, rig_big)
        times.append((time.perf_counter() - t0) / 20.0 * 1000.0)
    ms_pair = float(statistics.median(times))
    print(f"  1080p 联合细化中位 {ms_pair:.2f} ms/对（{res_big.dv_before:.1f} -> "
          f"{res_big.dv_after:.1f} px）")
    checks.append((
        f"1080p 联合细化中位 {ms_pair:.2f} ms/对（< 12 ms 且结果仍采纳）",
        ms_pair < 12.0 and res_big.applied and res_big.dv_after < 0.05))

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


def test_fov_align_hardening() -> bool:
    """FOV 对齐：坏图 / 坏参数 / 退化 homography 加固（Wave 13）。"""
    print("----- FOV 对齐加固（坏图 / 退化参数）-----")
    from stereo import fov_align as fa

    checks: list[tuple[str, bool]] = []

    def _ve(fn) -> bool:
        try:
            fn()
        except ValueError:
            return True
        except Exception:                                     # noqa: BLE001
            return False
        return False

    bad_gray = [
        ("None", lambda: fa._as_gray(None, "left")),
        ("空帧", lambda: fa._as_gray(np.zeros((0, 0, 3), np.uint8), "left")),
        ("1D", lambda: fa._as_gray(np.zeros(12, np.uint8), "left")),
        ("2 通道", lambda: fa._as_gray(np.zeros((16, 16, 2), np.uint8), "left")),
        ("NaN float", lambda: fa._as_gray(
            np.full((16, 16), np.nan, np.float32), "left")),
        ("Inf float", lambda: fa._as_gray(
            np.full((16, 16), np.inf, np.float32), "left")),
        ("complex", lambda: fa._as_gray(
            np.zeros((16, 16), np.complex64), "left")),
        ("空图估计", lambda: fa.estimate_fov_alignment(
            np.zeros((0, 0, 3), np.uint8), np.zeros((0, 0, 3), np.uint8))),
        ("8x8 太小", lambda: fa.estimate_fov_alignment(
            np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8, 3), np.uint8))),
        ("NaN 图估计", lambda: fa.estimate_fov_alignment(
            np.full((32, 32, 3), np.nan, np.float32),
            np.zeros((32, 32, 3), np.uint8))),
        ("min_inliers=inf", lambda: fa.estimate_fov_alignment(
            np.zeros((32, 32, 3), np.uint8),
            np.zeros((32, 32, 3), np.uint8), min_inliers=float("inf"))),
        ("max_scale=nan", lambda: fa.estimate_fov_alignment(
            np.zeros((32, 32, 3), np.uint8),
            np.zeros((32, 32, 3), np.uint8), max_scale=float("nan"))),
    ]
    checks.append((
        "坏图/小图/NaN/complex/坏阈值 -> ValueError（不崩、不静默返回对齐）",
        all(_ve(fn) for _name, fn in bad_gray)))

    bad_align = [
        lambda: fa.FovAlignment("left", "right", (0, 0, float("inf"), 10),
                                (10, 10), 0.5, "sift", 10, 0.5),
        lambda: fa.FovAlignment("left", "right", (0, 0, 10, 10),
                                (float("nan"), 10), 0.5, "sift", 10, 0.5),
        lambda: fa.FovAlignment("left", "right", (0, 0, 10, 10),
                                (10, 10), float("inf"), "sift", 10, 0.5),
        lambda: fa.FovAlignment("left", "right", (0, 0, 10, 10),
                                (10, 10), 0.5, "sift", float("inf"), 0.5),
        lambda: fa.FovAlignment("left", "right", (0, 0, 10, 10),
                                (10, 10), 0.5, "sift", 10, float("nan")),
    ]
    checks.append((
        "FovAlignment：crop_rect/target_size 含 Inf/NaN、scale/inliers/quality 非法 -> ValueError",
        all(_ve(fn) for fn in bad_align)))

    frame = np.arange(100 * 100 * 3, dtype=np.uint8).reshape(100, 100, 3)
    align = fa.FovAlignment("left", "right", (10, 10, 50, 40), (50, 40),
                            0.5, "sift", 100, 0.9)
    bad_apply = [
        lambda: align.apply_side(np.zeros((0, 0, 3), np.uint8), "right"),
        lambda: align.apply_side(np.zeros(100, np.uint8), "right"),
        lambda: align.apply(np.zeros((10, 10, 0), np.uint8),
                            np.zeros((10, 10, 0), np.uint8)),
        lambda: align.apply_side(np.zeros((30, 30, 3), np.uint8), "left"),
        lambda: align.apply_side(np.zeros((20, 20, 3), np.uint8), "right"),
    ]
    right_out = align.apply_side(frame, "right")
    expect_region = frame[10:50, 10:60]
    checks.append((
        "apply_side/apply：空/1D/0 通道/过小帧 -> ValueError；等尺寸裁剪返回独立副本",
        all(_ve(fn) for fn in bad_apply)
        and np.array_equal(right_out, expect_region)
        and not np.shares_memory(right_out, frame)))

    corners = np.float32(
        [[0, 0], [100, 0], [100, 100], [0, 100]]).reshape(-1, 1, 2)
    h_nan = np.eye(3)
    h_nan[0, 0] = np.nan
    bad_rect = [
        lambda: fa._mapped_rect(corners, h_nan, 100, 100),
        lambda: fa._mapped_rect(corners, np.eye(2), 100, 100),
        lambda: fa._mapped_rect(corners, np.eye(3), 0, 100),
        lambda: fa._mapped_rect(np.zeros((0, 1, 2), np.float32),
                                np.eye(3), 100, 100),
    ]
    checks.append((
        "_mapped_rect：NaN/非 3x3 homography、0 宽或空角点 -> ValueError",
        all(_ve(fn) for fn in bad_rect)))

    h_bad_fit = fa._find_homography(
        np.array([[0., 0.], [1., 1.], [np.nan, 2.], [3., 3.]]),
        np.zeros((4, 2)))
    aff_bad = fa._find_affine(np.zeros((4, 3)), np.zeros((4, 3)))
    hs_bad = [fa._homography_scale(np.eye(2), 0.0, 0.0),
              fa._homography_scale(np.full((3, 3), np.nan), 0.0, 0.0),
              fa._homography_scale(np.diag([1.0, 1.0, 0.0]), 0.0, 0.0)]
    checks.append((
        "几何辅助：NaN 点 homography/坏形状 affine 干净失败；退化 H 的尺度为 None；"
        "_scale_sane/_ratio_matches 坏参数安全",
        h_bad_fit == (None, None, 0)
        and aff_bad == (None, None, 0)
        and all(v is None for v in hs_bad)
        and not any(fa._scale_sane(v, 2.5)
                    for v in (float("nan"), float("inf"), 0.0, -1.0))
        and fa._scale_sane(1.0, 2.5)
        and fa._ratio_matches(object(), np.zeros((2, 1)), np.zeros((2, 1)),
                              float("nan")) == []
        and fa._ratio_matches(object(), None, None, 0.75) == []))

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


def test_flash_alignment_protection() -> bool:
    """Wave 14b：标定闪光同步保护 + 自适应光照闪光瞬态保护 + 只读缓冲。"""
    print("----- 标定闪光同步保护 & 只读缓冲 -----")
    from sphere_tracker.config import AppConfig, ColorConfig
    from sphere_tracker.pipeline import SpherePipeline

    checks: list[tuple[str, bool]] = []

    def _pipeline() -> SpherePipeline:
        cfg = AppConfig()
        cfg.detector.adaptive_lighting = True
        cfg.detector.color = ColorConfig.preset("white_ball")
        cfg.camera.ball_diameter_m = None
        return SpherePipeline(cfg)

    def _raw_mean(fr: np.ndarray) -> float:
        sub = fr[::8, ::8]
        b = sub[..., 0].astype(np.uint16)
        g = sub[..., 1].astype(np.uint16)
        r = sub[..., 2].astype(np.uint16)
        luma = (((r * 77 + g * 150 + b * 29) >> 8).astype(np.uint8))
        return float(luma.mean())

    # ---- 1) 已知偏移 +4 + 2 帧闪光：管线处理前后 find_offset 仍精确 +4 ----
    H, W = 64, 80
    N = 96
    template = np.repeat(
        np.linspace(100.0, 130.0, H, dtype=np.float32)[:, None], W, axis=1)
    template = np.repeat(template[:, :, None], 3, axis=2)
    base_vals = 115.0 + 3.0 * np.sin(np.arange(N + 4) / 7.0)
    for idx in (25, 26, 60, 61):
        base_vals[idx] = min(255.0, base_vals[idx] + 80.0)

    def _timeline_frame(val: float) -> np.ndarray:
        out = np.clip(
            template + (float(val) - 115.0), 0.0, 255.0).astype(np.uint8)
        out.setflags(write=False)
        return out

    left_frames = [_timeline_frame(base_vals[i]) for i in range(N)]
    right_frames = [
        _timeline_frame(base_vals[j - 4] if j >= 4 else base_vals[0])
        for j in range(N)
    ]
    left_snaps = [f.copy() for f in left_frames]
    right_snaps = [f.copy() for f in right_frames]
    sync_cfg = SyncConfig(max_offset=20, min_overlap=30)
    sl_before = brightness_series(left_frames)
    sr_before = brightness_series(right_frames)
    res_before = find_offset(sl_before, sr_before, sync_cfg)

    pipe_l = _pipeline()
    pipe_r = _pipeline()
    left_flash_ok = True
    for i, fr in enumerate(left_frames):
        pipe_l.process(fr, i / 30.0)
        lp = pipe_l.lighting_analyzer.last_profile
        if i in (25, 26):
            left_flash_ok = left_flash_ok and lp is not None and lp.flash_spike
        if i in (27, 28, 29):
            left_flash_ok = left_flash_ok and lp is not None and (
                not lp.flash_spike and lp.regime == "normal")
    for i, fr in enumerate(right_frames):
        pipe_r.process(fr, i / 30.0)

    unchanged = (
        all(np.array_equal(f, s) and not f.flags.writeable
            for f, s in zip(left_frames, left_snaps))
        and all(np.array_equal(f, s) and not f.flags.writeable
                for f, s in zip(right_frames, right_snaps)))
    sl_after = brightness_series(left_frames)
    sr_after = brightness_series(right_frames)
    res_after = find_offset(sl_after, sr_after, sync_cfg)
    sync_ok = (
        res_before.offset == 4 and res_before.usable
        and res_after.offset == 4 and res_after.usable
        and res_after.confidence > 0.85
        and np.array_equal(sl_before, sl_after)
        and np.array_equal(sr_before, sr_after)
        and unchanged and left_flash_ok)
    checks.append((
        f"stereo.sync 闪光同步在 SpherePipeline(adaptive_lighting=True) 处理 "
        f"write=False 帧前后均精确 offset=+4（置信度 "
        f"{res_before.confidence:.3f}->{res_after.confidence:.3f}，"
        f"帧内容逐字节不变={unchanged}，闪光帧标记={left_flash_ok}）",
        sync_ok))

    # ---- 2) [normal x5, flash x2 (+90), normal x5] 不污染 post-flash regime ----
    fh, fw = 72, 96
    fb = np.repeat(
        np.linspace(100.0, 130.0, fh, dtype=np.float32)[:, None], fw, axis=1)
    base = np.clip(np.rint(fb), 0, 255).astype(np.uint8)
    base = np.repeat(base[:, :, None], 3, axis=2)
    base.setflags(write=False)
    flash = np.clip(base.astype(np.int16) + 90, 0, 255).astype(np.uint8)
    flash.setflags(write=False)
    seq = [base] * 5 + [flash] * 2 + [base] * 5
    pipe_seq = _pipeline()
    profs = []
    for i, fr in enumerate(seq):
        pipe_seq.process(fr, i / 30.0)
        profs.append(pipe_seq.lighting_analyzer.last_profile)
    raw_means = [_raw_mean(fr) for fr in seq]
    deltas_ok = True
    for i in range(1, len(seq)):
        want_delta = raw_means[i] - raw_means[i - 1]
        deltas_ok = deltas_ok and abs(profs[i].delta_luma - want_delta) < 1e-6
    post_ok = all(
        profs[i] is not None and not profs[i].flash_spike
        and profs[i].regime == "normal"
        for i in range(7, 12))
    flash_ok = all(
        profs[i] is not None and profs[i].flash_spike
        and profs[i].regime == "normal"
        and abs(profs[i].mean_luma - profs[4].mean_luma) < 1e-9
        for i in (5, 6))
    delta_flash_ok = (
        profs[5].delta_luma > 50.0 and abs(profs[6].delta_luma) < 1e-6
        and profs[7].delta_luma < -50.0)
    checks.append((
        f"Pipeline [normal x5, flash x2 (+90), normal x5]：闪光帧 flash_spike=True "
        f"且保持基线（delta={profs[5].delta_luma:.1f}/{profs[6].delta_luma:.1f}），"
        f"post-flash 立即 normal/flash_spike=False（回归 delta={profs[7].delta_luma:.1f}）",
        post_ok and flash_ok and deltas_ok and delta_flash_ok))

    # ---- 3) 持续 >=4 帧亮/暗变化能干净切换到 overexposed / low_light ----
    over = np.clip(base.astype(np.float32) * 1.55 + 80.0, 0, 255).astype(np.uint8)
    low = np.clip(base.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)
    over.setflags(write=False)
    low.setflags(write=False)
    sustained_ok = True
    sus_notes = []
    for label, bad, want in (("overexposed", over, "overexposed"),
                             ("low_light", low, "low_light")):
        pipe_s = _pipeline()
        seq_s = [base] * 5 + [bad] * 4
        ps = []
        for i, fr in enumerate(seq_s):
            pipe_s.process(fr, i / 30.0)
            ps.append(pipe_s.lighting_analyzer.last_profile)
        one_ok = (
            ps[5].flash_spike and ps[6].flash_spike
            and ps[5].regime == "normal" and ps[6].regime == "normal"
            and not ps[7].flash_spike and not ps[8].flash_spike
            and ps[7].regime == want and ps[8].regime == want)
        sustained_ok = sustained_ok and one_ok
        sus_notes.append(
            f"{label}: 帧5/6 spike={ps[5].flash_spike}/{ps[6].flash_spike} "
            f"regime={ps[5].regime}/{ps[6].regime} -> 帧7/8 "
            f"spike={ps[7].flash_spike}/{ps[8].flash_spike} "
            f"regime={ps[7].regime}/{ps[8].regime}")
    checks.append((
        "Pipeline 持续 >=4 帧亮/暗变化：前 2 帧闪光保护、第 3 帧提交并切入 "
        "overexposed / low_light（" + "；".join(sus_notes) + "）",
        sustained_ok))

    ok = True
    for name, passed in checks:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok = ok and passed
    return ok


def main() -> int:
    print("=" * 62)
    print("双目链路自测（合成真值）")
    print("=" * 62)
    a = test_sync()
    print()
    sa = test_flash_alignment_protection()
    print()
    ms = test_motion_sync_fusion_edge_cases()
    print()
    b = test_triangulate()
    print()
    c = test_trajectory_fusion()
    print()
    d = test_visualization()
    print()
    dg = test_guardrails()
    print()
    e = test_angled()
    print()
    f = test_fov_alignment()
    print()
    p3 = test_predict3d()
    print()
    g = test_pipeline_blocks()
    print()
    h = test_radius_anchor()
    print()
    w = test_warmup_no_false_alarm()
    print()
    j = test_joint_refine()
    print()
    jh = test_joint_refine_hardening()
    print()
    fh = test_fov_align_hardening()
    print()
    cl = test_cli_entrypoint_contract()
    print()
    rr = test_realtime_recording_reliability()
    print()
    ng = test_async_writer_and_finite_guards()
    print()
    results = [a, sa, ms, b, c, d, dg, e, f, p3, g, h, w, j, jh, fh,
               cl, rr, ng]
    allok = all(results)
    print(f"合计 {len(results)} 项：通过 {sum(1 for r in results if r)}，"
          f"不达标 {sum(1 for r in results if not r)}")
    print("判定结果：" + ("全部通过" if allok else "有不达标项"))
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
