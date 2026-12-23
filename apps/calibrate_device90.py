"""中轴 90° 装置标定 CLI（模式 B）：只吃 A/B 板正对图 + 已知内参。

用法::

    python apps/calibrate_device90.py \
        --left-dir sessions/d90/a_board   # 相机 1 拍，板正对相机 1（板 A）
        --right-dir sessions/d90/b_board  # 相机 2 拍，板正对相机 2（板 B）
        --intrinsics config/calib/<rig>   # StereoRig.load 能读的基名（.npz/.json）
        --rot-axis y --rot-angle 90 \
        --expected-baseline-mm 707 --baseline-tolerance 0.05

装置模型（见 `calib/device90_calib.py`）：同一块板绕自身中轴转 90°，两板中心重合；
`T_AB=[R_AB|0]` 是纯旋转；外参 `T_{C_B←C_A}=T_camB_B·T_AB·inv(T_camA_A)`，不需要
两路共视、也不需要同框图。

本脚本**独立可跑**，不改 `apps/calibrate_stereo.py` / `apps/_actions.py` /
`apps/_gui_stereo.py`，也不注册 `calib/methods.py` 插件。

退出码：0 成功；1 质量不可用且未 `--force-save`；2 输入/参数错误。
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

# --- 让脚本在任意目录深度都能找到项目根 ---
for _parent in Path(__file__).resolve().parents:
    if (_parent / "src" / "sphere_tracker").is_dir():
        if str(_parent) not in sys.path:
            sys.path.insert(0, str(_parent))
        _src = str(_parent / "src")
        if _src not in sys.path:
            sys.path.insert(0, _src)
        break

import cv2
import numpy as np

from apps._common import current_calibration, ensure_utf8_stdio
from apps.calibrate_axial import (          # 复用同一份只读 helper（不碰 calibrate_stereo 私有函数）
    _backup_before_force,
    _best_frame,
    _bypass_out,
    _list_images,
    _save_res,
    _write_report,
)
from calib import BoardSpec, CalibConfig, StereoRig, detect_board
from calib.device90_calib import solve_device90, solve_device90_sequence_from_session
from calib.device90_session import Device90SessionError, load_device90_session
from calib.params import optical_axis_angle_deg
from calib.stereo_calib import calibrate_mono_points
from stereo.profiles import get_active

__all__ = ["build_parser", "main"]


def _active_profile_name() -> str:
    try:
        prof = get_active()
    except Exception:                                      # noqa: BLE001
        return ""
    return prof.name if prof is not None else ""


def _calibrate_dir_intrinsics(root: Path, spec: BoardSpec):
    """从双路多姿态棋盘图目录标定 ``(K1, D1, K2, D2)``。"""
    left_dir = root / "left"
    right_dir = (root / "board_b") if (root / "board_b").is_dir() else (root / "right")
    if not left_dir.is_dir() or not right_dir.is_dir():
        return None, (
            f"内参目录缺少 left/ 或 board_b|right/ 子目录：{root}"
        )
    objp = spec.object_points()

    def _fit_side(side_dir: Path, label: str):
        paths = _list_images(side_dir)
        if not paths:
            return None, f"{label} 目录没有图像：{side_dir}"
        pts: list[np.ndarray] = []
        size: tuple[int, int] | None = None
        for p in paths:
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            wh = (int(g.shape[1]), int(g.shape[0]))
            if size is not None and wh != size:
                return None, f"{label} 目录图像尺寸不一致：{size} vs {wh}"
            obs = detect_board(g, spec)
            if obs.found and obs.corners is not None:
                size = wh
                pts.append(obs.corners.reshape(-1, 2))
        if len(pts) < 8 or size is None:
            return None, (
                f"{label} 有效棋盘图只有 {len(pts)} 张（至少需要 8 张多姿态图）：{side_dir}"
            )
        mono = calibrate_mono_points(objp, pts, size)
        return (mono, size, len(pts)), ""

    res_l, err_l = _fit_side(left_dir, "left")
    if res_l is None:
        return None, err_l
    res_r, err_r = _fit_side(right_dir, right_dir.name)
    if res_r is None:
        return None, err_r
    ml, size_l, n_l = res_l
    mr, size_r, n_r = res_r
    if size_l != size_r:
        return None, f"内参目录左右图尺寸不一致：{size_l} vs {size_r}"
    print(f"[内参] 从目录标定完成：left {n_l} 张 RMS={ml['rms']:.3f} px，"
          f"{right_dir.name} {n_r} 张 RMS={mr['rms']:.3f} px（{size_l[0]}x{size_l[1]}）")
    return (
        np.asarray(ml["K"], np.float64), np.asarray(ml["D"], np.float64),
        np.asarray(mr["K"], np.float64), np.asarray(mr["D"], np.float64),
    ), ""


def _load_single_intrinsics(path: Path, side: str):
    """读取单路内参（支持单目标定 ``.json`` 或 ``.npz``）。

    返回 ``((K, D, image_size), "")`` 或 ``(None, 原因)``。
    ``image_size`` 为 ``(w, h)`` 或 ``None``（文件未记录时）。
    """
    side_cn = "左相机" if side == "left" else "右相机"
    p = Path(path)
    if not p.is_file():
        return None, f"找不到{side_cn}内参文件：{p}"

    suf = p.suffix.lower()
    if suf == ".json":
        from calib.mono_calib import load_mono

        try:
            m = load_mono(p, strict=True)
        except ValueError as exc:
            return None, f"读取{side_cn}单目内参失败：{exc}"
        if not bool(m.get("usable", True)):
            grade = str(m.get("grade") or "不可用")
            return None, (
                f"{side_cn}单目内参不可用（usable=False, grade={grade}）：{p}"
            )
        K = np.array(
            [
                [float(m["fx"]), 0.0, float(m["cx"])],
                [0.0, float(m["fy"]), float(m["cy"])],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        D = np.asarray(m["dist"], dtype=np.float64)
        if D.size < 4:
            return None, f"{side_cn}单目内参缺畸变系数（长度不足 4）：{p}"
        raw_sz = m.get("image_size") or []
        img_size = (
            (int(raw_sz[0]), int(raw_sz[1]))
            if len(raw_sz) >= 2 and int(raw_sz[0]) > 0 and int(raw_sz[1]) > 0
            else None
        )
        return (K, D, img_size), ""

    if suf == ".npz":
        k_keys = ("K", "K1") if side == "left" else ("K", "K2")
        d_keys = ("D", "dist", "D1") if side == "left" else ("D", "dist", "D2")
        try:
            with np.load(p, allow_pickle=False) as z:
                K = next(
                    (np.asarray(z[k], dtype=np.float64) for k in k_keys if k in z),
                    None,
                )
                D = next(
                    (np.asarray(z[k], dtype=np.float64) for k in d_keys if k in z),
                    None,
                )
                img_size = None
                if "image_size" in z:
                    sz = np.asarray(z["image_size"]).ravel()
                    if sz.size >= 2 and int(sz[0]) > 0 and int(sz[1]) > 0:
                        img_size = (int(sz[0]), int(sz[1]))
        except Exception as exc:                           # noqa: BLE001
            return None, f"读取{side_cn}内参 .npz 失败（{type(exc).__name__}: {exc}）：{p}"
        if K is None:
            return None, f"{side_cn}内参文件缺 {'/'.join(k_keys)}：{p}"
        if D is None or np.size(D) < 4:
            return None, (
                f"{side_cn}内参文件缺 {'/'.join(d_keys)}（或长度不足 4）：{p}；"
                f"本入口不做 D=0 兜底"
            )
        return (K, D, img_size), ""

    return None, f"不支持的{side_cn}内参文件格式（仅支持 .json 或 .npz）：{p}"


def _load_dual_intrinsics(left_path: str | Path, right_path: str | Path):
    """成对读取左右相机单路内参（.json 或 .npz），并校验两者 image_size 一致。"""
    lp_s = str(left_path or "").strip()
    rp_s = str(right_path or "").strip()
    if not lp_s or not rp_s:
        return None, "--left-intrinsics 与 --right-intrinsics 必须成对同时提供"
    res_l, err_l = _load_single_intrinsics(Path(lp_s), "left")
    if res_l is None:
        return None, err_l
    res_r, err_r = _load_single_intrinsics(Path(rp_s), "right")
    if res_r is None:
        return None, err_r
    K1, D1, size_l = res_l
    K2, D2, size_r = res_r
    if size_l is not None and size_r is not None and size_l != size_r:
        return None, (
            f"左右相机内参图像尺寸不一致：{size_l[0]}x{size_l[1]} vs "
            f"{size_r[0]}x{size_r[1]}"
        )
    return (K1, D1, K2, D2), ""


def _load_intrinsics(path: str, spec: BoardSpec | None = None):
    """读 StereoRig 内参（或从双路多姿态图目录标定）；缺 K1/K2 或 D1/D2 时返回 (None, 原因)，**不做 D=0 兜底**。"""
    p = Path(path)
    if p.is_dir() and not (p.with_suffix(".npz").is_file() or (p / "stereo_calib.npz").is_file()):
        has_sub = (p / "left").is_dir() or (p / "board_b").is_dir() or (p / "right").is_dir()
        if has_sub:
            return _calibrate_dir_intrinsics(p, spec or BoardSpec())
    try:
        rig = StereoRig.load(path)
    except FileNotFoundError:
        return None, f"找不到内参文件：{path}（.npz 必须存在，.json 可选，也可传含 left/+board_b/ 的多姿态目录）"
    except Exception as exc:                               # noqa: BLE001
        return None, f"读取内参失败（{type(exc).__name__}: {exc}）：{path}"
    if rig.K1 is None or rig.K2 is None:
        return None, f"内参文件缺 K1/K2：{path}"
    if rig.D1 is None or rig.D2 is None or np.size(rig.D1) < 4 or np.size(rig.D2) < 4:
        return None, (f"内参文件缺 D1/D2（或长度不足 4）：{path}；本入口不做 D=0 兜底，"
                      f"请用模式 A 或常规双目标定产出一份带畸变的标定文件")
    return (np.asarray(rig.K1, np.float64), np.asarray(rig.D1, np.float64),
            np.asarray(rig.K2, np.float64), np.asarray(rig.D2, np.float64)), ""


def _check_intrinsics_hard(K1, D1, K2, D2) -> str:
    """读入内参后的**硬错误**（不继续）：K 非 3x3、fx/fy/cx/cy 非有限或焦距非正。

    返回原因字符串；空串 = 通过。device90 完全依赖外部内参，这里守住"根本不能用"
    的情况，避免 `solvePnP` 拿到 NaN/0 焦距后给出看似收敛的错解。
    """
    for name, K in (("K1", K1), ("K2", K2)):
        arr = np.asarray(K, np.float64)
        if arr.shape != (3, 3):
            return f"{name} 不是 3x3（实际 {arr.shape}）"
        fx, fy, cx, cy = arr[0, 0], arr[1, 1], arr[0, 2], arr[1, 2]
        vals = np.array([fx, fy, cx, cy], np.float64)
        if not np.all(np.isfinite(vals)):
            return f"{name} 含 NaN/inf（fx={fx}, fy={fy}, cx={cx}, cy={cy}）"
        if fx <= 0.0 or fy <= 0.0:
            return f"{name} 焦距非正（fx={fx}, fy={fy}）"
    return ""


def _intrinsics_sanity_reasons(K1, D1, K2, D2, width=None, height=None) -> list[str]:
    """内参**软告警**（不阻止求解）：返回可疑项说明列表，空 = 无可疑。

    只进 warnings / 报告 / meta，**不影响 ok**（内参可疑不等于外参几何错）。
    真实产物实测：`实验性质大角度1.npz` 的 K1 fx=2304、K2 fx=1541（差 33%），
    而两份平行装置只差 0.7% / 0.26%。左右相差过大通常意味着两台相机型号不同，
    或内参标定本身有误 —— device90 吃外部内参，外参会直接受其影响。
    """
    reasons: list[str] = []
    fx1, fx2 = float(np.asarray(K1)[0, 0]), float(np.asarray(K2)[0, 0])
    denom = max(abs(fx1), abs(fx2), 1e-12)
    rel = abs(fx1 - fx2) / denom
    if rel > 0.30:
        reasons.append(
            f"左右相机 fx 相差 {rel * 100:.1f}%（K1={fx1:.2f}, K2={fx2:.2f}）："
            f"可能两台相机型号不同，或内参标定有误；device90 完全依赖外部内参，"
            f"结果会直接受其影响")
    dmax = 0.0
    for D in (D1, D2):
        d = np.asarray(D, np.float64).ravel()
        if d.size:
            dmax = max(dmax, float(np.max(np.abs(d))))
    if dmax > 1.0:
        reasons.append(f"畸变系数绝对值超过 1.0（max|D|={dmax:.3f}），异常，请先复核内参")
    if width or height:
        lim_x = 2.0 * float(width if width else height)
        lim_y = 2.0 * float(height if height else width)
        for name, K in (("K1", K1), ("K2", K2)):
            cx, cy = float(np.asarray(K)[0, 2]), float(np.asarray(K)[1, 2])
            if not (0.0 <= cx <= lim_x and 0.0 <= cy <= lim_y):
                reasons.append(
                    f"{name} 主点 ({cx:.1f}, {cy:.1f}) 超出 [0, {lim_x:.0f}]x"
                    f"[0, {lim_y:.0f}]（width={width}, height={height}）")
    return reasons


def _resolve_intrinsics(left_intr: str, right_intr: str, comb_intr: str, spec: BoardSpec):
    """读内参（双路单目 or 合并），返回 ``((K1,D1,K2,D2), source, reason)``。

    ``reason`` 非空表示失败，此时返回 ``(None, None, reason)``。旧单张模式与
    schema 2 模式共用这一份，避免两处各写一遍。
    """
    if left_intr or right_intr:
        if not (left_intr and right_intr):
            return None, None, "--left-intrinsics 与 --right-intrinsics 必须成对同时提供"
        loaded, reason = _load_dual_intrinsics(left_intr, right_intr)
        if loaded is None:
            return None, None, reason
        return loaded, {"left": str(Path(left_intr)), "right": str(Path(right_intr))}, ""
    if comb_intr:
        loaded, reason = _load_intrinsics(comb_intr, spec)
        if loaded is None:
            return None, None, reason
        return loaded, str(comb_intr), ""
    return None, None, ("缺少内参输入：请成对提供 --left-intrinsics 与 --right-intrinsics，"
                        "或提供合并内参 --intrinsics")


def _intrinsics_image_size(left_intr: str, right_intr: str, comb_intr: str):
    """内参标定时记录的图像尺寸（``(w,h)`` 或 ``None``），用于与会话分辨率对账。"""
    if left_intr and right_intr:
        rl = _load_single_intrinsics(Path(left_intr), "left")
        rr = _load_single_intrinsics(Path(right_intr), "right")
        if rl[0] is not None and rr[0] is not None:
            sl, sr = rl[0][2], rr[0][2]
            # 只要任一单目内参文件记录了图像尺寸，就拿来与实际序列对账；
            # 两侧都记录且相等时与旧行为一致；只有一侧记录时也能拦住错档内参。
            if sl is not None and sr is not None:
                if sl == sr:
                    return tuple(sl)
                return None
            if sl is not None:
                return tuple(sl)
            if sr is not None:
                return tuple(sr)
        return None
    if comb_intr:
        try:
            rig = StereoRig.load(comb_intr)
        except Exception:                                  # noqa: BLE001
            return None
        if rig.image_size and tuple(rig.image_size) != (0, 0):
            return tuple(rig.image_size)
    return None


def _main_session(args, explicit: set[str] | None = None) -> int:
    """schema 2 会话路径：逐站读图检测 + `solve_device90_sequence()`。"""
    if args.z_a is not None or args.z_b is not None:
        print("\n[错误] schema 2 会话不接受 --z-a/--z-b 覆盖深度"
              "（步距 step_mm 已由会话记录；绝对深度不是采集输入）")
        return 2
    try:
        session = load_device90_session(args.session)
    except Device90SessionError as exc:
        print(f"\n[错误] 会话校验失败：{exc}")
        return 2
    # 显式给了与会话记录矛盾的几何/板参数时**不许静默忽略**：schema 2 以
    # 会话记录为准，但用户手敲的 --rot-axis/--rot-angle/--cols/--rows/--square
    # 若与他以为的不一样，必须当面说清（未显式给则照常用会话记录，不误报）。
    explicit = set(explicit or ())
    if "rot_axis" in explicit and str(args.rot_axis) != session.rotation_axis:
        print(f"\n[错误] 会话记录的 rotation_axis={session.rotation_axis!r}，"
              f"与显式 --rot-axis {args.rot_axis!r} 不一致；schema 2 会话以采集"
              "时记录的几何为准（请改回一致，或用正确角度重新采集）")
        return 2
    if "rot_angle" in explicit and not math.isclose(
            float(args.rot_angle), float(session.rotation_angle_deg),
            rel_tol=0.0, abs_tol=1e-6):
        print(f"\n[错误] 会话记录的 rotation_angle_deg={session.rotation_angle_deg:g}，"
              f"与显式 --rot-angle {args.rot_angle:g} 不一致；schema 2 会话以采集"
              "时记录的几何为准")
        return 2
    if "origin_shift_mm" in explicit and not math.isclose(
            float(args.origin_shift_mm), float(session.origin_shift_mm),
            rel_tol=0.0, abs_tol=1e-3):
        print(f"\n[错误] 会话记录的 origin_shift_mm={session.origin_shift_mm:g}，"
              f"与显式 --origin-shift-mm {args.origin_shift_mm:g} 不一致；"
              "schema 2 会话以采集时记录的几何为准")
        return 2
    if "rail_mode" in explicit and str(args.rail_mode) != str(session.rail_mode):
        print(f"\n[错误] 会话记录的 rail_mode={session.rail_mode!r}，"
              f"与显式 --rail-mode {args.rail_mode!r} 不一致；"
              "schema 2 会话以采集时记录的几何为准")
        return 2
    if any(k in explicit for k in ("cols", "rows", "square")):
        _sb = session.board_spec
        _mismatch = (
            ("cols" in explicit and int(args.cols) != int(_sb.cols))
            or ("rows" in explicit and int(args.rows) != int(_sb.rows))
            or ("square" in explicit
                and not math.isclose(float(args.square), float(_sb.square_mm),
                                     rel_tol=0.0, abs_tol=1e-9))
        )
        if _mismatch:
            print(f"\n[错误] 会话记录的板规格是 {_sb.cols}x{_sb.rows} / "
                  f"{_sb.square_mm:g} mm，与显式 --cols/--rows/--square "
                  f"({args.cols}x{args.rows} / {args.square:g} mm) 不一致；"
                  "schema 2 以会话记录为准")
            return 2

    spec = session.board_spec

    loaded, intrinsics_source, reason = _resolve_intrinsics(
        str(args.left_intrinsics or "").strip(),
        str(args.right_intrinsics or "").strip(),
        str(args.intrinsics or "").strip(), spec)
    if loaded is None:
        print(f"\n[错误] {reason}")
        return 2
    K1, D1, K2, D2 = loaded
    hard = _check_intrinsics_hard(K1, D1, K2, D2)
    if hard:
        print(f"\n[错误] 内参非法：{hard}")
        return 2

    print(f"[会话] {args.session}")
    print(f"  步距 step_mm={session.step_mm:g}  motion_axis={session.motion_axis_device!r}  "
          f"origin_shift_mm={session.origin_shift_mm:g}  rail_mode={session.rail_mode}  "
          f"axis={session.rotation_axis} angle={session.rotation_angle_deg:g}°  "
          f"站位 {session.position_indices}")

    cfg = CalibConfig(expected_baseline_mm=args.expected_baseline_mm,
                      baseline_tolerance=float(args.baseline_tolerance))
    intr_img_size = _intrinsics_image_size(
        str(args.left_intrinsics or "").strip(),
        str(args.right_intrinsics or "").strip(),
        str(args.intrinsics or "").strip())
    try:
        res = solve_device90_sequence_from_session(
            session, K1, D1, K2, D2, spec, cfg=cfg,
            intrinsics_image_size=intr_img_size)
    except Device90SessionError as exc:
        print(f"\n[错误] 会话校验失败：{exc}")
        return 2
    except Exception as exc:                               # noqa: BLE001 - 输入/数值错误
        print(f"\n[错误] 中轴 90° 逐站求解失败（{type(exc).__name__}: {exc}）")
        return 2

    # 内参软告警：附加到 res.warnings（**不改 ok**）
    reso = session.stages["A"].resolution or session.stages["B"].resolution
    if reso:
        width, height = reso[0], reso[1]
    elif res.image_size and int(res.image_size[0]) > 0 and int(res.image_size[1]) > 0:
        width, height = int(res.image_size[0]), int(res.image_size[1])
    else:
        width, height = None, None
    intr_reasons = _intrinsics_sanity_reasons(
        K1, D1, K2, D2, width=width, height=height)
    if intr_reasons:
        res.warnings = list(res.warnings) + intr_reasons

    print(f"\n[中轴90°逐站] 站位 {len(session.position_indices)} 个  基线={res.baseline_mm:.2f} mm  "
          f"判定={res.grade}  rectification={res.rectification}")
    for _st in res.consistency.get("stations", []):
        _na = str(_st.get("detection_note_a") or "")
        _nb = str(_st.get("detection_note_b") or "")
        print(
            f"  [检出] 站位 k={_st.get('position_index')} "
            f"A={_st.get('detection_mode_a')} "
            f"({_st.get('rms_a_px', float('nan')):.3f} px"
            + (f"；{_na}" if _na else "") + ")  "
            f"B={_st.get('detection_mode_b')} "
            f"({_st.get('rms_b_px', float('nan')):.3f} px"
            + (f"；{_nb}" if _nb else "") + ")")
    for w in res.warnings:
        print(f"  [注意] {w}")

    out = args.out or str(current_calibration(need_existing=False)[0])
    meta = {
        "profile": _active_profile_name(),
        "method": "device90_sequence",
        "calibration_mode": "device90_midaxis_sequence",
        "stereo_mode": "angled",
        "rectification": res.rectification,
        "angle_deg": round(float(optical_axis_angle_deg(res.R)), 2),
        "image_size": [int(res.image_size[0]), int(res.image_size[1])],
        "capture_size": [int(res.image_size[0]), int(res.image_size[1])],
        "board": spec.describe(),
        "board_spec": {"cols": int(spec.cols), "rows": int(spec.rows),
                       "square_mm": float(spec.square_mm)},
        "capture_schema": 2,
        "step_mm": float(session.step_mm),
        "motion_axis_device": session.motion_axis_device,
        "origin_marker": session.origin_marker,
        "origin_shift_mm": float(session.origin_shift_mm),
        "rail_mode": str(session.rail_mode),
        "rot_axis": session.rotation_axis,
        "rot_angle_deg": float(session.rotation_angle_deg),
        "session_file": str(args.session),
        "expected_baseline_mm": (None if args.expected_baseline_mm is None
                                 else float(args.expected_baseline_mm)),
        "baseline_tolerance": float(args.baseline_tolerance),
        "baseline_mm": float(res.baseline_mm),
        "intrinsics_source": intrinsics_source,
        "intrinsics_suspect": bool(intr_reasons),
        "intrinsics_suspect_reason": "；".join(intr_reasons),
        "warnings": list(res.warnings),
        "consistency": res.consistency,
        "partial_board_origin_uncertainty": bool(
            res.consistency.get("partial_board_origin_uncertainty", False)),
    }
    saved = _save_res(res, meta, out, bool(args.force_save))
    if saved is None:
        return 2
    npz, js, bypassed = saved
    print(f"[保存] {npz}\n[保存] {js}")

    if args.report:
        report = {
            "method": "device90_sequence",
            "calibration_mode": "device90_midaxis_sequence",
            "baseline_mm": float(res.baseline_mm),
            "grade": res.grade,
            "ok": bool(res.ok),
            "verdict": res.verdict,
            "rectification": res.rectification,
            "rot_axis": session.rotation_axis,
            "rot_angle_deg": float(session.rotation_angle_deg),
            "origin_shift_mm": float(session.origin_shift_mm),
            "rail_mode": str(session.rail_mode),
            "step_mm": float(session.step_mm),
            "capture_schema": 2,
            "expected_baseline_mm": meta["expected_baseline_mm"],
            "baseline_tolerance": float(args.baseline_tolerance),
            "intrinsics_suspect": bool(intr_reasons),
            "intrinsics_suspect_reason": "；".join(intr_reasons),
            "consistency": res.consistency,
            "warnings": list(res.warnings),
            "bypassed": bool(bypassed),
            "saved_npz": str(npz),
            "saved_json": str(js),
        }
        try:
            _write_report(args.report, report)
        except (OSError, TypeError, ValueError) as exc:
            print(f"\n[错误] 写不出报告 {args.report}：{exc}")
            return 1
        print(f"[报告] {args.report}")

    if (not res.ok) and (not args.force_save):
        return 1
    return 0


class _CliParser(argparse.ArgumentParser):
    """命令行参数错误统一给中文前缀，退出码仍为 2。"""

    def error(self, message):
        self.print_usage(sys.stderr)
        print(f"[参数错误] {message}", file=sys.stderr)
        raise SystemExit(2)


def build_parser() -> argparse.ArgumentParser:
    ap = _CliParser(
        description="中轴 90° 装置标定（模式 B）：A/B 板正对图 + 已知内参，不共视、无同框图")
    ap.add_argument("--session", default=None,
                    help="schema 2 会话文件（session.json）：逐站读取并 solve_device90_sequence；"
                         "此时不接受 --z-a/--z-b")
    ap.add_argument("--left-dir", default=None,
                    help="A 板图目录（相机 1 拍，板正对相机 1；旧单张模式用）")
    ap.add_argument("--right-dir", default=None,
                    help="B 板图目录（相机 2 拍，板正对相机 2；旧单张模式用）")
    ap.add_argument("--intrinsics", default="",
                    help="合并内参来源（StereoRig 基名，含 K1/D1/K2/D2，或含 left/+board_b/ 的多姿态目录）")
    ap.add_argument("--left-intrinsics", default="",
                    help="左相机单目内参文件（.json 或 .npz，须与 --right-intrinsics 成对提供）")
    ap.add_argument("--right-intrinsics", default="",
                    help="右相机单目内参文件（.json 或 .npz，须与 --left-intrinsics 成对提供）")
    ap.add_argument("--rot-axis", default="y", choices=("x", "y", "z", "-x", "-y", "-z"),
                    help="板中轴方向（默认 y）")
    ap.add_argument("--rot-angle", type=float, default=90.0,
                    help="绕中轴旋转角，度（默认 90）")
    ap.add_argument("--origin-shift-mm", type=float, default=0.0,
                    help="A 段机械原点沿棋盘底线移动到 B 段原点的距离 mm，"
                         "A 视角向右为正、向左为负（默认 0）")
    ap.add_argument("--rail-mode", choices=("perpendicular_back", "shared"),
                    default="perpendicular_back",
                    help="导轨方式：perpendicular_back=A/B 各沿各自相机后移（默认）；"
                         "shared=旧共轨后移")
    ap.add_argument("--z-a", type=float, default=None,
                    help="板 A 中心深度 mm（可选；给了就覆盖 solvePnP 的 z）")
    ap.add_argument("--z-b", type=float, default=None,
                    help="板 B 中心深度 mm（可选；给了就覆盖 solvePnP 的 z）")
    ap.add_argument("--cols", type=int, default=8, help="内角点列数（默认 8）")
    ap.add_argument("--rows", type=int, default=5, help="内角点行数（默认 5）")
    ap.add_argument("--square", type=float, default=15.0, help="方格边长 mm（默认 15）")
    ap.add_argument("--out", default=None,
                    help="输出基名（无扩展名）；缺省用当前装置档案的标定路径")
    ap.add_argument("--expected-baseline-mm", type=float, default=None,
                    help="机械基线 mm（强烈建议给：装反/尺度错的唯一自动信号）")
    ap.add_argument("--baseline-tolerance", type=float, default=0.05,
                    help="基线相对容差（默认 0.05；注意 joint/chain 全局默认是 0.20）")
    ap.add_argument("--force-save", action="store_true",
                    help="质量未达自动门限时由用户确认采用，备份旧标定后写正式路径")
    ap.add_argument("--report", default=None, help="写一份人读 JSON 摘要到该路径")
    return ap


def _normalize_argv(argv: list[str]) -> list[str]:
    """把带负值/负向轴的值拼成 ``--flag=value``（argparse 会把裸的 ``-x`` /
    ``-85`` 当成选项而不是取值）。命令行两种写法都可用，不靠调用方自觉。"""
    out: list[str] = []
    i = 0
    neg = ("-x", "-y", "-z")
    while i < len(argv):
        if argv[i] == "--rot-axis" and i + 1 < len(argv) and argv[i + 1] in neg:
            out.append("--rot-axis=" + argv[i + 1])
            i += 2
            continue
        if argv[i] == "--origin-shift-mm" and i + 1 < len(argv):
            nxt = argv[i + 1]
            try:
                _neg_num = nxt.startswith("-") and math.isfinite(float(nxt))
            except ValueError:
                _neg_num = False
            if _neg_num:
                out.append("--origin-shift-mm=" + nxt)
                i += 2
                continue
        out.append(argv[i])
        i += 1
    return out


def _join_axis_value(argv: list[str]) -> list[str]:
    """向后兼容旧名：与 :func:`_normalize_argv` 同一实现。"""
    return _normalize_argv(argv)


def _flag_was_given(argv: list[str], flag: str) -> bool:
    return any(a == flag or a.startswith(flag + "=") for a in argv)


def _explicit_flags(argv: list[str]) -> set[str]:
    names = {
        "--rot-axis": "rot_axis", "--rot-angle": "rot_angle",
        "--cols": "cols", "--rows": "rows", "--square": "square",
        "--origin-shift-mm": "origin_shift_mm",
        "--rail-mode": "rail_mode",
    }
    return {dest for flag, dest in names.items() if _flag_was_given(argv, flag)}


def main(argv=None) -> int:
    ensure_utf8_stdio()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(_normalize_argv(raw_argv))

    # 数值参数门（先于读会话/读图）：nan/inf/负数会让基线核对与旋转几何
    # 静默失效或产生 NaN 标定。与 calibrate_axial 同一口径（中文 + 退出码 2）。
    if not (math.isfinite(args.baseline_tolerance)
            and args.baseline_tolerance >= 0):
        print(f"\n[错误] --baseline-tolerance 必须是有限非负数，"
              f"收到 {args.baseline_tolerance!r}")
        return 2
    if args.expected_baseline_mm is not None and not (
            math.isfinite(args.expected_baseline_mm)
            and args.expected_baseline_mm > 0):
        print(f"\n[错误] --expected-baseline-mm 必须是有限正数（毫米），"
              f"收到 {args.expected_baseline_mm!r}")
        return 2
    if not math.isfinite(args.rot_angle) or float(args.rot_angle) == 0.0:
        print(f"\n[错误] --rot-angle 必须是有限的非零角度（度），"
              f"收到 {args.rot_angle!r}")
        return 2
    if not math.isfinite(args.origin_shift_mm):
        print(f"\n[错误] --origin-shift-mm 必须是有限数字（可正/负/0），"
              f"收到 {args.origin_shift_mm!r}")
        return 2
    for _name, _value in (("--z-a", args.z_a), ("--z-b", args.z_b)):
        if _value is not None and not (
                math.isfinite(_value) and float(_value) > 0):
            print(f"\n[错误] {_name} 必须是有限正数（毫米），收到 {_value!r}")
            return 2

    # schema 2 会话路径：与旧单张路径分离，语义完全不同。
    if args.session:
        return _main_session(args, explicit=_explicit_flags(raw_argv))

    try:
        spec = BoardSpec(cols=args.cols, rows=args.rows, square_mm=args.square)
    except ValueError as exc:
        print(f"\n[错误] 板规格非法：{exc}")
        return 2

    # ---- 1. 读内参 ----
    loaded, intrinsics_source, reason = _resolve_intrinsics(
        str(args.left_intrinsics or "").strip(),
        str(args.right_intrinsics or "").strip(),
        str(args.intrinsics or "").strip(), spec)
    if loaded is None:
        print(f"\n[错误] {reason}")
        return 2
    K1, D1, K2, D2 = loaded
    hard = _check_intrinsics_hard(K1, D1, K2, D2)
    if hard:
        print(f"\n[错误] 内参非法：{hard}")
        return 2

    # ---- 2. 读 A/B 目录各取最佳帧 ----
    if not args.left_dir or not args.right_dir:
        print("\n[错误] 旧单张模式需要 --left-dir 与 --right-dir（或改用 --session）")
        return 2
    a_paths = _list_images(Path(args.left_dir))
    b_paths = _list_images(Path(args.right_dir))
    if not a_paths:
        print(f"\n[错误] --left-dir 里没有图像：{args.left_dir}")
        return 2
    if not b_paths:
        print(f"\n[错误] --right-dir 里没有图像：{args.right_dir}")
        return 2
    fa = _best_frame(a_paths, spec)
    fb = _best_frame(b_paths, spec)
    if fa is None:
        print(f"\n[错误] --left-dir 里检不出完整棋盘（{spec.describe()}）：{args.left_dir}")
        return 2
    if fb is None:
        print(f"\n[错误] --right-dir 里检不出完整棋盘（{spec.describe()}）：{args.right_dir}")
        return 2
    corners_a, size_a, path_a, focus_a = fa
    corners_b, size_b, path_b, focus_b = fb
    if size_a != size_b:
        print(f"\n[错误] A/B 图分辨率不一致：{size_a[0]}x{size_a[1]} vs {size_b[0]}x{size_b[1]}")
        return 2
    print(f"[读图] A: {path_a.name}（{size_a[0]}x{size_a[1]}, focus={focus_a:.0f}）")
    print(f"[读图] B: {path_b.name}（{size_b[0]}x{size_b[1]}, focus={focus_b:.0f}）")
    intr_reasons = _intrinsics_sanity_reasons(
        K1, D1, K2, D2, width=size_a[0], height=size_a[1])

    # ---- 3. 求解 ----
    cfg = CalibConfig(expected_baseline_mm=args.expected_baseline_mm,
                      baseline_tolerance=float(args.baseline_tolerance))
    Z_A = None if args.z_a is None else float(args.z_a) / 1000.0
    Z_B = None if args.z_b is None else float(args.z_b) / 1000.0
    try:
        res = solve_device90(corners_a, corners_b, K1, D1, K2, D2, spec, size_a,
                             axis=args.rot_axis, angle_deg=float(args.rot_angle),
                             origin_shift_mm=float(args.origin_shift_mm),
                             Z_A=Z_A, Z_B=Z_B, cfg=cfg)
    except Exception as exc:                               # noqa: BLE001 - 输入/数值错误
        print(f"\n[错误] 中轴 90° 求解失败（{type(exc).__name__}: {exc}）")
        return 2

    # 内参软告警：附加到 res.warnings（**不改 ok**：几何是否成立由 solver 判）
    if intr_reasons:
        res.warnings = list(res.warnings) + intr_reasons

    print(f"\n[中轴90°] 基线={res.baseline_mm:.2f} mm  判定={res.grade}  "
          f"axis={args.rot_axis} angle={args.rot_angle:g}°  "
          f"origin_shift_mm={args.origin_shift_mm:g}  rail_mode={args.rail_mode}  "
          f"rectification={res.rectification}")
    for w in res.warnings:
        print(f"  [注意] {w}")

    # ---- 4. 落盘 ----
    out = args.out or str(current_calibration(need_existing=False)[0])
    meta = {
        "profile": _active_profile_name(),
        "method": "device90",
        "calibration_mode": "device90_midaxis",
        "stereo_mode": "angled",
        "rectification": res.rectification,
        "angle_deg": round(float(optical_axis_angle_deg(res.R)), 2),
        "image_size": [int(size_a[0]), int(size_a[1])],
        "capture_size": [int(size_a[0]), int(size_a[1])],
        "board": spec.describe(),
        "board_spec": {"cols": int(spec.cols), "rows": int(spec.rows),
                       "square_mm": float(spec.square_mm)},
        "rot_axis": args.rot_axis,
        "rot_angle_deg": float(args.rot_angle),
        "origin_shift_mm": float(args.origin_shift_mm),
        "rail_mode": str(args.rail_mode),
        "z_a_mm": (None if args.z_a is None else float(args.z_a)),
        "z_b_mm": (None if args.z_b is None else float(args.z_b)),
        "expected_baseline_mm": (None if args.expected_baseline_mm is None
                                 else float(args.expected_baseline_mm)),
        "baseline_tolerance": float(args.baseline_tolerance),
        "baseline_mm": float(res.baseline_mm),
        "intrinsics_source": intrinsics_source,
        "intrinsics_suspect": bool(intr_reasons),
        "intrinsics_suspect_reason": "；".join(intr_reasons),
        "warnings": list(res.warnings),
        "consistency": res.consistency,
        "chosen_frames": {"A": path_a.name, "B": path_b.name},
    }
    saved = _save_res(res, meta, out, bool(args.force_save))
    if saved is None:
        return 2
    npz, js, bypassed = saved
    print(f"[保存] {npz}\n[保存] {js}")

    if args.report:
        report = {
            "method": "device90",
            "calibration_mode": "device90_midaxis",
            "baseline_mm": float(res.baseline_mm),
            "grade": res.grade,
            "ok": bool(res.ok),
            "verdict": res.verdict,
            "rectification": res.rectification,
            "rot_axis": args.rot_axis,
            "rot_angle_deg": float(args.rot_angle),
            "origin_shift_mm": float(args.origin_shift_mm),
            "rail_mode": str(args.rail_mode),
            "z_a_mm": meta["z_a_mm"],
            "z_b_mm": meta["z_b_mm"],
            "expected_baseline_mm": meta["expected_baseline_mm"],
            "baseline_tolerance": float(args.baseline_tolerance),
            "intrinsics_suspect": bool(intr_reasons),
            "intrinsics_suspect_reason": "；".join(intr_reasons),
            "chosen_frames": meta["chosen_frames"],
            "warnings": list(res.warnings),
            "bypassed": bool(bypassed),
            "saved_npz": str(npz),
            "saved_json": str(js),
        }
        try:
            _write_report(args.report, report)
        except (OSError, TypeError, ValueError) as exc:
            print(f"\n[错误] 写不出报告 {args.report}：{exc}")
            return 1
        print(f"[报告] {args.report}")

    if (not res.ok) and (not args.force_save):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
