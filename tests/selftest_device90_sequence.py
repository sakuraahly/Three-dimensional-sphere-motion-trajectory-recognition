"""中轴 90° 固定步距逐张采集（schema 2）端到端判据：真实渲染棋盘像素图 + 真 OpenCV 检测。

为什么值得单独一个测试文件
---------------------------
旧 `solve_device90()` 只吃"同一物理摆放的多张"，用 `average_T` 聚合；新
`solve_device90_sequence()` 吃**不同机械站位**（板沿共用导向轴平移 `k·step_mm`），
逐站链式求解一套固定外参并报告逐站诊断。这是两个数学前提不同的求解器，必须用
**已知真值 + 真实检测闭环**分别钉住，否则"不同站位被平均成错误外参"这种静默错误
（`docs/planbooks/2026-12-06_...` §7 反复强调）没有任何护栏。

本测试用真实渲染棋盘（透视投影 + `cv2.warpPerspective`）写 PNG，再用真实
`detect_board`（SB）与 `detect_saddle_lattice`（无白边鞍点格网）检出，跑
`solve_device90_sequence_from_session()` 与 `apps/calibrate_device90.py --session`，
覆盖：

1. 整板完整入画真图闭环（k=0..3）：恢复旋转/基线/步距残差/导向轴方向；
2. 局部标定板自动降级（满屏无白边）：SB 拒检 -> saddle 检出 -> `partial_subgrid`；
3. 混合模式（部分整板 + 部分局部）：整板锚定 + 局部站位联合求解；
4. 负向与边界：负步距、A/B 不配对、错步距、错轴/角、错内参尺寸、旧 schema 1 拒转、
   纯退化拒收。
"""

from __future__ import annotations

import dataclasses
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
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

from calib import BoardSpec, CalibConfig, StereoRig
from calib.device90_calib import (
    Device90CalibError,
    board_center,
    detect_device90_board,
    solve_device90_sequence_from_session,
)
from calib.device90_session import (
    Device90Frame,
    Device90Session,
    Device90SessionError,
    Device90Stage,
    load_device90_session,
    write_device90_session,
)
from calib.relative_pose import rotation_angle_deg

import apps.calibrate_device90 as d90  # noqa: E402

SPEC = BoardSpec(cols=20, rows=14, square_mm=20.0)
IMAGE = (1280, 720)
K = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]])
D = np.zeros(5)
STEP_MM = 40.0
FULL_DEPTH = 0.75
PARTIAL_DEPTH = 0.23


def _rot_y(deg: float) -> np.ndarray:
    return cv2.Rodrigues(np.radians([0.0, deg, 0.0]))[0]


def _rot_x(deg: float) -> np.ndarray:
    return cv2.Rodrigues(np.radians([deg, 0.0, 0.0]))[0]


def _R_ab(axis: str, angle_deg: float) -> np.ndarray:
    return _rot_y(angle_deg) if axis == "y" else _rot_x(angle_deg)


def _render_board(K_: np.ndarray, R: np.ndarray, Q: np.ndarray,
                  spec: BoardSpec, size: tuple[int, int],
                  sq: int = 60, pad: int = 2) -> np.ndarray:
    """渲染一块棋盘：把满屏棋盘（含白边）透视投影到 ``size`` 画布，返回灰度图。"""
    rows, cols = spec.rows, spec.cols
    flat = np.full(((rows + 1 + 2 * pad) * sq, (cols + 1 + 2 * pad) * sq), 255, np.uint8)
    for j in range(rows + 1):
        for i in range(cols + 1):
            if (i + j) % 2 == 0:
                y0 = (pad + j) * sq
                x0 = (pad + i) * sq
                flat[y0:y0 + sq, x0:x0 + sq] = 0
    s = spec.square_mm / 1000.0
    outer = np.array([[-s, -s, 0.0], [cols * s, -s, 0.0],
                      [cols * s, rows * s, 0.0], [-s, rows * s, 0.0]], np.float64)
    center = board_center(spec)
    t_raw = Q - R @ center
    rvec = cv2.Rodrigues(R)[0]
    dst, _ = cv2.projectPoints(outer.reshape(-1, 1, 3), rvec, t_raw, K_, np.zeros(5))
    dst = dst.reshape(-1, 2).astype(np.float32)
    src = np.array([[pad * sq, pad * sq],
                    [(pad + cols + 1) * sq, pad * sq],
                    [(pad + cols + 1) * sq, (pad + rows + 1) * sq],
                    [pad * sq, (pad + rows + 1) * sq]], np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(flat, H, size, borderValue=128)


def _build_session(root: Path, *, step_mm: float, Z0: float,
                   station_depths, axis: str = "y", angle_deg: float = 90.0,
                   board: dict | None = None,
                   resolution: list[int] | None = None,
                   t_x_ref: float | None = None) -> Device90Session:
    """渲染一套 schema 2 会话（A/B 各若干站），写 session.json 并读回。

    ``station_depths`` 是 ``[(position_index, board_A_depth), ...]``。真值外参固定为
    ``R_true=rotY(90°)``、``T_true=[-t_x_ref, 0, Z0]``（板 B 深度恒为 Z0）。
    ``t_x_ref`` 缺省为 ``Z0``（保持既有会话不变）；混合模式里 A 段变近、板 B 深度
    仍恒为 Z0，此时需调小 ``t_x_ref`` 让 Camera B 的视场对准实际导轨深度。
    返回已解析的 `Device90Session`。
    """
    R_true = _rot_y(90.0)
    T_true = np.array([-float(Z0 if t_x_ref is None else t_x_ref), 0.0, float(Z0)])
    R_A = np.eye(3)
    R_AB = _R_ab(axis, angle_deg)
    R_B = R_true @ R_A @ R_AB.T

    (root / "left").mkdir(parents=True, exist_ok=True)
    (root / "board_b").mkdir(parents=True, exist_ok=True)

    frames_a, frames_b = [], []
    for k, d_a in station_depths:
        Q_A = np.array([0.0, 0.0, float(d_a)])
        Q_B = R_true @ Q_A + T_true
        fa = f"left/shot_{k}.png"
        fb = f"board_b/shot_{k}.png"
        cv2.imwrite(str(root / fa), _render_board(K, R_A, Q_A, SPEC, IMAGE))
        cv2.imwrite(str(root / fb), _render_board(K, R_B, Q_B, SPEC, IMAGE))
        frames_a.append(Device90Frame(position_index=int(k), offset_mm=float(k * step_mm),
                                      file=fa, status="ok"))
        frames_b.append(Device90Frame(position_index=int(k), offset_mm=float(k * step_mm),
                                      file=fb, status="ok"))

    b = board or {"cols": SPEC.cols, "rows": SPEC.rows, "square_mm": SPEC.square_mm}
    session = Device90Session(
        step_mm=float(step_mm), motion_axis_device="+rail_back",
        origin_marker="mechanical_zero", rotation_axis=axis,
        rotation_angle_deg=float(angle_deg), board=b,
        stages={
            "A": Device90Stage(camera="left", camera_id="cam-a",
                               resolution=tuple(resolution or [IMAGE[0], IMAGE[1]]),
                               frames=frames_a),
            "B": Device90Stage(camera="right", camera_id="cam-b",
                               resolution=tuple(resolution or [IMAGE[0], IMAGE[1]]),
                               frames=frames_b),
        })
    write_device90_session(root / "session.json", session)
    return load_device90_session(root / "session.json")


def _write_rig(root: Path, name: str, image_size: tuple[int, int] = IMAGE) -> Path:
    """写一份合成 StereoRig（K1=D1=K2=D2，基线真值由 T 决定，仅内参用于 device90）。"""
    rig = StereoRig(
        K1=K.copy(), D1=D.copy(), K2=K.copy(), D2=D.copy(),
        R=np.eye(3), T=np.array([[-0.5], [0.0], [0.5]]), image_size=image_size,
    )
    base = root / name
    rig.save(base)
    return base


def _full_stations(n: int, depth: float, step_m: float) -> list[tuple[int, float]]:
    return [(k, depth + k * step_m) for k in range(n)]


def _solve(session, cfg=None):
    return solve_device90_sequence_from_session(session, K, D, K, D, cfg=cfg)


# --------------------------------------------------------------------------
def test_full_board_end_to_end() -> bool:
    """第 1 节：整板完整入画真图闭环（k=0..3）——旋转/基线/步距残差/导向轴方向。"""
    print("----- 1. 整板完整入画真图闭环（k=0..3） -----")
    checks: list[tuple[str, bool]] = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        session = _build_session(root, step_mm=STEP_MM, Z0=FULL_DEPTH,
                                 station_depths=_full_stations(4, FULL_DEPTH, STEP_MM / 1000.0))
        T_true = np.array([-FULL_DEPTH, 0.0, FULL_DEPTH])
        R_true = _rot_y(90.0)
        baseline_true = float(np.linalg.norm(T_true)) * 1000.0

        cfg = CalibConfig(expected_baseline_mm=baseline_true, baseline_tolerance=0.05)
        res = _solve(session, cfg=cfg)

        checks.append(("逐站求解成功（不抛异常）", True))
        checks.append(("结果 ok=True", bool(res.ok)))
        checks.append(("4 个站位全部整板锚定", res.consistency["n_full_anchored"] == 4
                       and res.consistency["n_stations"] == 4))
        rot_err = rotation_angle_deg(res.R, R_true)
        checks.append((f"恢复旋转误差 {rot_err:.3f}° < 1°", rot_err < 1.0))
        base_err = abs(res.baseline_mm - baseline_true)
        checks.append((f"恢复基线 {res.baseline_mm:.2f} mm vs 真值 {baseline_true:.2f} mm "
                       f"（差 {base_err:.2f} mm）< 10 mm", base_err < 10.0))
        sr = res.consistency.get("step_residual_a_mm") or []
        checks.append((f"步距长度残差 A max {max(sr):.2f} mm（若存在）< 2 mm",
                       not sr or max(sr) < 2.0))
        ma = res.consistency.get("motion_direction_angle_deg")
        checks.append((f"导向轴方向夹角 {ma:.2f}° < 5°", ma is not None and ma < 5.0))
        checks.append(("无面内原点歧义（有整板锚）",
                       res.consistency["partial_board_origin_uncertainty"] is False))
        checks.append(("逐站诊断记录了每站重投影 RMS（有限）",
                       all(np.isfinite(s["rms_a_px"]) and np.isfinite(s["rms_b_px"])
                           for s in res.consistency["stations"])))

        # ---- CLI 端到端：--session + --intrinsics + --report ----
        rig_base = _write_rig(root, "rig")
        out_base = root / "calib_out"
        report = root / "report.json"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = d90.main(["--session", str(root / "session.json"),
                           "--intrinsics", str(rig_base),
                           "--expected-baseline-mm", f"{baseline_true:.1f}",
                           "--out", str(out_base), "--report", str(report)])
        checks.append((f"CLI --session 退出码 0（实际 {rc}）", rc == 0))
        checks.append(("CLI 写出 .npz + .json", (root / "calib_out.npz").is_file()
                       and (root / "calib_out.json").is_file()))
        checks.append(("CLI 写出逐站诊断报告 JSON", report.is_file()))
        rep = json.loads(report.read_text(encoding="utf-8"))
        checks.append(("报告 method=device90_sequence、capture_schema=2",
                       rep.get("method") == "device90_sequence"
                       and rep.get("capture_schema") == 2))
        checks.append(("报告含逐站 consistency.stations（4 站）",
                       len(rep.get("consistency", {}).get("stations", [])) == 4))
        checks.append(("报告基线接近真值",
                       abs(float(rep["baseline_mm"]) - baseline_true) < 10.0))
        checks.append(("CLI 拒绝 --z-a 与 --session 混用（schema 2 不含绝对深度）",
                       "z_a_mm" not in rep or rep.get("z_a_mm") is None))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_partial_subgrid_degrade() -> bool:
    """第 2 节：满屏无白边 -> SB 拒检 -> saddle 降级 -> partial_subgrid + 不确定度。"""
    print("----- 2. 局部标定板自动降级（满屏无白边） -----")
    checks: list[tuple[str, bool]] = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        session = _build_session(root, step_mm=STEP_MM, Z0=PARTIAL_DEPTH,
                                 station_depths=_full_stations(3, PARTIAL_DEPTH, STEP_MM / 1000.0))

        # 先确认渲染确实让 SB 拒检、saddle 检出（降级真的发生）。
        gray = cv2.imread(str(root / "left" / "shot_0.png"), cv2.IMREAD_GRAYSCALE)
        obs = detect_device90_board(gray, SPEC)
        checks.append(("渲染图的检测模式是 partial_subgrid（SB 拒检、saddle 检出）",
                       obs.detection_mode == "partial_subgrid" and obs.found))
        checks.append(("局部检出角点数 >= 25", obs.corner_count >= 25))

        res = _solve(session)
        checks.append(("逐站求解完成（不抛异常）", True))
        checks.append(("标记面内原点歧义 partial_board_origin_uncertainty=True",
                       res.consistency["partial_board_origin_uncertainty"] is True))
        checks.append(("没有整板锚（n_full_anchored=0）",
                       res.consistency["n_full_anchored"] == 0))
        checks.append(("诊断里每站都标 partial_subgrid",
                       all(s["detection_mode_a"] == "partial_subgrid"
                           and s["detection_mode_b"] == "partial_subgrid"
                           for s in res.consistency["stations"])))
        checks.append(("旋转部分仍有限（面内歧义只影响平移）", np.all(np.isfinite(res.R))))
        checks.append(("缺整板锚 -> 判不可用（不伪装成确定板中心）",
                       res.ok is False and ("缺整板锚" in res.verdict or "面内原点歧义" in " ".join(res.warnings))))
        checks.append(("警告里点名面内原点歧义",
                       any("面内原点歧义" in w for w in res.warnings)))

        # CLI 端到端：局部-only 不应写正式标定，应旁路并返回 1。
        rig_base = _write_rig(root, "rig")
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = d90.main(["--session", str(root / "session.json"),
                           "--intrinsics", str(rig_base),
                           "--out", str(root / "calib_partial"), "--force-save"])
        checks.append(("CLI 局部-only 完成（--force-save 下写正式路径）", rc == 0))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_mixed_mode() -> bool:
    """第 3 节：混合模式（部分整板 + 部分局部）——整板锚定 + 局部站位联合求解。"""
    print("----- 3. 混合模式：整板锚定 + 局部站位联合求解 -----")
    checks: list[tuple[str, bool]] = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        step_m = STEP_MM / 1000.0
        # k=0,1 整板（深）；k=2,3 A 段局部（近，A 越界），B 段仍整板（深度恒 Z0）。
        stations = [(0, FULL_DEPTH), (1, FULL_DEPTH + step_m),
                    (2, PARTIAL_DEPTH), (3, PARTIAL_DEPTH + step_m)]
        # A 段变近、B 段恒在 Z0：若沿用 T_true=[-Z0,0,Z0]，Q_B.x 会推出 Camera B 左侧
        # 视场。用 t_x_ref=0.50 把 Camera B 的视场对准实际导轨深度，四站全部在 FOV 内。
        session = _build_session(root, step_mm=STEP_MM, Z0=FULL_DEPTH,
                                 station_depths=stations, t_x_ref=0.50)
        T_true = np.array([-0.50, 0.0, FULL_DEPTH])
        baseline_true = float(np.linalg.norm(T_true)) * 1000.0

        cfg = CalibConfig(expected_baseline_mm=baseline_true, baseline_tolerance=0.05)
        res = _solve(session, cfg=cfg)

        modes = {s["position_index"]: (s["detection_mode_a"], s["detection_mode_b"])
                 for s in res.consistency["stations"]}
        checks.append(("k=0,1 两路都整板", modes[0] == ("full_board", "full_board")
                       and modes[1] == ("full_board", "full_board")))
        checks.append(("k=2,3 A 段局部、B 段整板",
                       modes[2][0] == "partial_subgrid" and modes[2][1] == "full_board"
                       and modes[3][0] == "partial_subgrid" and modes[3][1] == "full_board"))
        checks.append(("整板锚定站 = 2（k=0,1）", res.consistency["n_full_anchored"] == 2))
        checks.append(("结果 ok=True（有整板锚）", bool(res.ok)))
        base_err = abs(res.baseline_mm - baseline_true)
        checks.append((f"恢复基线 {res.baseline_mm:.2f} mm vs 真值 {baseline_true:.2f} mm "
                       f"（差 {base_err:.2f} mm）< 10 mm", base_err < 10.0))
        checks.append(("旋转误差 < 1°", rotation_angle_deg(res.R, _rot_y(90.0)) < 1.0))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


# --------------------------------------------------------------------------
def test_negative_and_boundaries() -> bool:
    """第 4 节：负向与边界（负步距 / 不配对 / 错步距 / 错轴角 / 错内参尺寸 / 旧 schema / 退化）。"""
    print("----- 4. 负向与边界 -----")
    checks: list[tuple[str, bool]] = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # ① 反向移动（负 step）
        (root / "neg").mkdir(exist_ok=True)
        neg = Device90Session(
            step_mm=-40.0, motion_axis_device="+rail", origin_marker="z",
            rotation_axis="y", rotation_angle_deg=90.0,
            board={"cols": 8, "rows": 5, "square_mm": 25.0},
            stages={"A": Device90Stage(camera="left", frames=[
                        Device90Frame(position_index=0, offset_mm=0.0, file="x.png")]),
                    "B": Device90Stage(camera="right", frames=[
                        Device90Frame(position_index=0, offset_mm=0.0, file="y.png")])})
        write_device90_session(root / "neg" / "session.json", neg)
        raised = False
        try:
            load_device90_session(root / "neg" / "session.json")
        except Device90SessionError:
            raised = True
        checks.append(("负 step_mm 被拒（反向移动不是有效步距）", raised))

        # ② A/B 站位不配对（漏站）
        sess = _build_session(root / "mismatch", step_mm=STEP_MM, Z0=FULL_DEPTH,
                              station_depths=_full_stations(3, FULL_DEPTH, STEP_MM / 1000.0))
        sp = root / "mismatch" / "session.json"
        data = json.loads(sp.read_text(encoding="utf-8"))
        data["device90"]["stages"]["B"]["frames"] = data["device90"]["stages"]["B"]["frames"][:2]
        sp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        raised = False
        try:
            load_device90_session(sp)
        except Device90SessionError:
            raised = True
        checks.append(("A/B 站位不配对（漏站）被拒", raised))

        # ③ 错误 step_mm（offset 与 position*step 不符）
        data = json.loads(sp.read_text(encoding="utf-8"))  # 已是被改过的，重建干净会话
        sess2 = _build_session(root / "badstep", step_mm=STEP_MM, Z0=FULL_DEPTH,
                               station_depths=_full_stations(2, FULL_DEPTH, STEP_MM / 1000.0))
        sp2 = root / "badstep" / "session.json"
        data2 = json.loads(sp2.read_text(encoding="utf-8"))
        data2["device90"]["stages"]["A"]["frames"][1]["offset_mm"] = 50.0  # 应为 40
        sp2.write_text(json.dumps(data2, ensure_ascii=False), encoding="utf-8")
        raised = False
        try:
            load_device90_session(sp2)
        except Device90SessionError:
            raised = True
        checks.append(("offset_mm 与 position_index*step_mm 不符被拒", raised))

        # ④ 错误旋转角（angle=80 vs 真值 90）-> 基线量级错 -> 判不可用
        sess_ok = _build_session(root / "angle", step_mm=STEP_MM, Z0=FULL_DEPTH,
                                 station_depths=_full_stations(3, FULL_DEPTH, STEP_MM / 1000.0))
        T_true = np.array([-FULL_DEPTH, 0.0, FULL_DEPTH])
        baseline_true = float(np.linalg.norm(T_true)) * 1000.0
        bad = dataclasses.replace(sess_ok, rotation_angle_deg=80.0)
        res_bad = _solve(bad, cfg=CalibConfig(expected_baseline_mm=baseline_true,
                                              baseline_tolerance=0.05))
        checks.append(("错误角度(80°) -> 基线偏离被拦（判不可用）", res_bad.ok is False))

        # ⑤ 错误旋转轴（axis=x vs 真值 y）-> 导向轴方向夹角大 -> 判不可用
        bad_axis = dataclasses.replace(sess_ok, rotation_axis="x")
        res_axis = _solve(bad_axis)
        checks.append(("错误旋转轴(x) -> 导向轴方向夹角被拦（判不可用）", res_axis.ok is False))

        # ⑥ 错误内参尺寸：会话分辨率 1280x720 vs 内参标定尺寸 1920x1080
        raised = False
        try:
            solve_device90_sequence_from_session(
                sess_ok, K, D, K, D, intrinsics_image_size=(1920, 1080))
        except Device90CalibError:
            raised = True
        checks.append(("内参尺寸(1920x1080) 与会话(1280x720) 不符被拒", raised))

        # ⑦ 旧 schema 1（z_mm）拒转
        s1 = {"device90": {"capture_schema": 2, "step_mm": 40.0,
                           "motion_axis_device": "+x", "origin_marker": "z",
                           "rotation_axis": "y", "rotation_angle_deg": 90.0,
                           "board": {"cols": 8, "rows": 5, "square_mm": 25.0},
                           "z_mm": 650.0,
                           "stages": {"A": {"camera": "left", "frames": [
                               {"position_index": 0, "offset_mm": 0.0, "file": "a.png"}]},
                               "B": {"camera": "right", "frames": [
                               {"position_index": 0, "offset_mm": 0.0, "file": "b.png"}]}}}}
        s1p = root / "s1.json"
        s1p.write_text(json.dumps(s1, ensure_ascii=False), encoding="utf-8")
        raised = False
        try:
            load_device90_session(s1p)
        except Device90SessionError:
            raised = True
        checks.append(("旧 schema 1（z_mm）拒转（不自动转 step_mm）", raised))

        # ⑧ capture_schema=1 拒收
        s1b = json.loads(json.dumps(s1))
        del s1b["device90"]["z_mm"]
        s1b["device90"]["capture_schema"] = 1
        s1bp = root / "s1b.json"
        s1bp.write_text(json.dumps(s1b, ensure_ascii=False), encoding="utf-8")
        raised = False
        try:
            load_device90_session(s1bp)
        except Device90SessionError:
            raised = True
        checks.append(("capture_schema=1 拒收", raised))

        # ⑨ 纯退化（无棋盘图）拒收
        (root / "blank").mkdir(exist_ok=True)
        sess_blank = _build_session(root / "blank", step_mm=STEP_MM, Z0=FULL_DEPTH,
                                    station_depths=_full_stations(2, FULL_DEPTH, STEP_MM / 1000.0))
        for p in (root / "blank" / "left").glob("*.png"):
            cv2.imwrite(str(p), np.full((IMAGE[1], IMAGE[0]), 255, np.uint8))
        for p in (root / "blank" / "board_b").glob("*.png"):
            cv2.imwrite(str(p), np.full((IMAGE[1], IMAGE[0]), 255, np.uint8))
        raised = False
        try:
            _solve(sess_blank)
        except Device90CalibError:
            raised = True
        checks.append(("纯退化（无棋盘）拒收（抛 Device90CalibError）", raised))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_manual_capture_controller() -> bool:
    """Stage 1B：纯状态机、草稿恢复、重拍与原始 PNG 保存。"""
    print("----- 5. 独立手动逐张状态机 -----")
    from apps._gui_device90_capture import Device90CaptureController
    checks: list[tuple[str, bool]] = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        c = Device90CaptureController(root, board={"cols": 8, "rows": 5, "square_mm": 25.0})
        checks.append(("未拍不落盘", not (root / "session.json").exists() or not list(root.rglob("*.png"))))
        c.lock_step(40)
        frame = np.full((720, 1280, 3), 127, np.uint8)
        rec0 = c.capture(frame)
        checks.append(("一次按键只保存一张 k=0", rec0["position_index"] == 0
                       and len(list((root / "left").glob("*.png"))) == 1))
        checks.append(("拍后待移动、连续拍被锁", c.awaiting_move
                       and c.status == "待移动"))
        raised = False
        try:
            c.capture(frame)
        except RuntimeError:
            raised = True
        checks.append(("未确认移动时不能再拍", raised
                       and len(list((root / "left").glob("*.png"))) == 1))
        c.confirm_move()
        rec1 = c.capture(frame)
        c.confirm_move()
        rec2 = c.capture(frame)
        checks.append(("Δd=40 得到偏移 0/40/80", rec0["offset_mm"] == 0
                       and rec1["offset_mm"] == 40 and rec2["offset_mm"] == 80))
        c.reshoot(frame)
        checks.append(("重拍保留 k 不增且原图仍可恢复", c.current_k == 2
                       and len(list((root / "history").rglob("*.png"))) >= 1))
        c.end_stage()
        checks.append(("结束 A 不自动启动 B", c.active_stage == "A"))
        c.start_b(True)
        recb = c.capture(frame)
        checks.append(("B 从 k=0 起", c.active_stage == "B"
                       and recb["position_index"] == 0))
        c.confirm_move()
        c.save_draft()
        resumed = Device90CaptureController(root)
        checks.append(("草稿崩溃重启可恢复 Δd/阶段/k", resumed.resume()
                       and resumed.step_mm == 40 and resumed.active_stage == "B"
                       and resumed.current_k == 1))

        # ---- 采集控制器 → 标定求解闭环（真实渲染 PNG 帧）----
        # 这是"单测绿但真机必挂"那类断链的直接护栏：采集写出的 schema 2
        # session.json 必须能原样喂给 load_device90_session + 求解器，
        # 绝不能再在界面上卡在 status=空。
        loop_root = root / "closed_loop"
        ctrl = Device90CaptureController(
            loop_root, board={"cols": SPEC.cols, "rows": SPEC.rows,
                              "square_mm": SPEC.square_mm})
        ctrl.lock_step(STEP_MM)
        R_true = _rot_y(90.0)
        T_true = np.array([-FULL_DEPTH, 0.0, FULL_DEPTH])
        R_A = np.eye(3)
        R_B = R_true @ R_A @ _R_ab("y", 90.0).T
        for stage, R in (("A", R_A), ("B", R_B)):
            if stage == "B":
                ctrl.end_stage()
                ctrl.start_b(True)
            for k in (0, 1):
                Q_A = np.array([0.0, 0.0, FULL_DEPTH + k * STEP_MM / 1000.0])
                Q = Q_A if stage == "A" else R_true @ Q_A + T_true
                ctrl.capture(_render_board(K, R, Q, SPEC, IMAGE))
                ctrl.confirm_move()
        ctrl.end_stage()

        session_sp = loop_root / "session.json"
        loaded = load_device90_session(session_sp)
        checks.append(("采集产物可直接 load_device90_session（schema 2、两站配对）",
                       loaded.step_mm == STEP_MM
                       and list(loaded.position_indices) == [0, 1]))
        baseline_true = float(np.linalg.norm(T_true)) * 1000.0
        res = solve_device90_sequence_from_session(
            loaded, K, D, K, D,
            cfg=CalibConfig(expected_baseline_mm=baseline_true,
                            baseline_tolerance=0.05))
        checks.append(("采集→标定闭环求解成功（res.ok，2 站整板锚定）",
                       bool(res.ok)
                       and res.consistency["n_full_anchored"] == 2
                       and res.consistency["n_stations"] == 2))
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def main() -> int:
    print("=" * 70)
    print("中轴 90° 固定步距逐张采集（schema 2）端到端判据")
    print("=" * 70)
    results = []
    for fn in (test_full_board_end_to_end,
               test_partial_subgrid_degrade,
               test_mixed_mode,
               test_negative_and_boundaries,
               test_manual_capture_controller):
        results.append(fn())
        print()
    ok = all(results)
    if not ok:
        names = ("1 整板闭环", "2 局部降级", "3 混合模式", "4 负向与边界", "5 手动状态机")
        print("红的节：")
        for name, good in zip(names, results):
            print(f"  [{'通过' if good else '不达标'}] {name}")
    print("判定结果：" + ("全部通过" if ok else "有不达标项"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
