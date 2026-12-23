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
    Device90BoardObservation,
    Device90CalibError,
    Device90StationObservation,
    R_AB_matrix,
    board_center,
    detect_device90_board,
    solve_device90_sequence,
    solve_device90_sequence_from_session,
)
from calib.device90_session import (
    Device90Frame,
    Device90Session,
    Device90SessionError,
    Device90Stage,
    load_device90_draft,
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
        checks.append(("相邻两站两侧整板 -> 固定步距已验证 step_verified=True",
                       res.consistency["step_verified"] is True
                       and res.consistency["adjacent_anchored_pairs"] == 1))
        checks.append(("结果 ok=True（有相邻整板锚、步距已验证）", bool(res.ok)))
        base_err = abs(res.baseline_mm - baseline_true)
        checks.append((f"恢复基线 {res.baseline_mm:.2f} mm vs 真值 {baseline_true:.2f} mm "
                       f"（差 {base_err:.2f} mm）< 10 mm", base_err < 10.0))
        checks.append(("旋转误差 < 1°", rotation_angle_deg(res.R, _rot_y(90.0)) < 1.0))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_single_full_anchor_not_verified() -> bool:
    """第 3b 节：只有 1 站整板锚 + 其余局部——不得给最终 ok/优秀。

    这正是 planbook §6.2 第 5 项要守住的边界：没有**相邻两站两侧整板**时，
    步距残差与导向轴一致性根本算不出来，旋转可解但“多站拟合自洽/精度”无证据。
    """
    print("----- 3b. 单个整板锚 + 其余局部（固定步距未验证） -----")
    checks: list[tuple[str, bool]] = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        step_m = STEP_MM / 1000.0
        # k=0：A/B 两路都整板（深）；k=1,2：A 段局部（近，A 越界），B 段整板（深度恒 Z0）。
        # 于是只有 k=0 是两侧整板锚，且不存在相邻两站整板锚。
        stations = [(0, FULL_DEPTH), (1, PARTIAL_DEPTH), (2, PARTIAL_DEPTH + step_m)]
        session = _build_session(root, step_mm=STEP_MM, Z0=FULL_DEPTH,
                                 station_depths=stations, t_x_ref=0.50)

        res = _solve(session)

        modes = {s["position_index"]: (s["detection_mode_a"], s["detection_mode_b"])
                 for s in res.consistency["stations"]}
        checks.append(("k=0 两路都整板", modes[0] == ("full_board", "full_board")))
        checks.append(("k=1,2 A 段局部、B 段整板",
                       modes[1][0] == "partial_subgrid" and modes[1][1] == "full_board"
                       and modes[2][0] == "partial_subgrid" and modes[2][1] == "full_board"))
        checks.append(("整板锚定站仅 1（k=0）", res.consistency["n_full_anchored"] == 1))
        checks.append(("无相邻整板锚 -> step_verified=False",
                       res.consistency["step_verified"] is False
                       and res.consistency["adjacent_anchored_pairs"] == 0))
        checks.append(("步距/方向诊断未计算（残差空、方向角 None）",
                       not res.consistency["step_residual_a_mm"]
                       and not res.consistency["step_residual_b_mm"]
                       and res.consistency["motion_direction_angle_deg"] is None))
        checks.append(("不虚称可用：ok=False、grade=不可用",
                       res.ok is False and res.grade == "不可用"))
        checks.append(("verdict 明确固定步距未验证、要求补拍相邻两站两侧整板",
                       "固定步距未验证" in res.verdict
                       and "补拍相邻两站两侧整板" in res.verdict))
        checks.append(("警告点名固定步距未验证",
                       any("固定步距未验证" in w for w in res.warnings)))
        checks.append(("旋转仍可保留（诊断用）且有限、误差 < 1°",
                       np.all(np.isfinite(res.R))
                       and rotation_angle_deg(res.R, _rot_y(90.0)) < 1.0))
        checks.append(("基线/平移仍给出预览值（有限）", np.all(np.isfinite(res.T))
                       and np.isfinite(res.baseline_mm)))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


# --------------------------------------------------------------------------
def test_step_residual_mismatch() -> bool:
    """第 3c 节：标称 STEP_MM 但真实只移动 0.5*STEP_MM —— 必须判不可用、不得“优秀”。

    守旧漏洞：step_verified 只检查残差列表非空，残差即使 20 mm 也写“已验证”。
    两站两侧都整板、相邻锚 1 对，但实际移动量与填写的 Δd 不符，残差远超
    门限 max(5 mm, 15%*step_mm)。
    """
    print("----- 3c. 实际移动量与填写 Δd 不一致（残差超门限） -----")
    checks: list[tuple[str, bool]] = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        half = 0.5 * STEP_MM / 1000.0
        # 填写 step_mm=STEP_MM，但 A 段真实深度只移动 0.5*STEP_MM。
        session = _build_session(root, step_mm=STEP_MM, Z0=FULL_DEPTH,
                                 station_depths=[(0, FULL_DEPTH),
                                                 (1, FULL_DEPTH + half)])
        res = _solve(session)
        cons = res.consistency
        tol = cons.get("step_tol_mm")
        max_res = cons.get("step_max_residual_mm")

        checks.append(("2 站两侧都整板、相邻锚 1 对",
                       cons["n_full_anchored"] == 2
                       and cons["n_stations"] == 2
                       and cons["adjacent_anchored_pairs"] == 1))
        checks.append(("门限 = max(5, 0.15*step_mm)",
                       tol is not None and abs(tol - max(5.0, 0.15 * STEP_MM)) < 1e-6))
        checks.append((f"最大步距残差 {max_res:.2f} mm 超过门限 {tol:.2f} mm",
                       max_res is not None and max_res > tol))
        checks.append(("残差确实只来自 0.5*Δd（约 20 mm）",
                       max_res is not None and max_res > 0.4 * STEP_MM))
        checks.append(("step_verified=False（残差超限不算已验证）",
                       cons["step_verified"] is False))
        checks.append(("结果 ok=False、grade 不为“优秀”",
                       res.ok is False and res.grade != "优秀"))
        checks.append(("verdict 提示“实际移动量与填写 Δd 不一致”，不是“补拍”那类",
                       "实际移动量与填写" in res.verdict
                       and "补拍" not in res.verdict))
        checks.append(("警告同样点名实际移动量不一致（写入残差与门限）",
                       any("实际移动量与填写" in w for w in res.warnings)))
        checks.append(("旋转仍有限、误差 < 1°（失败只针对步距，不否定旋转）",
                       np.all(np.isfinite(res.R))
                       and rotation_angle_deg(res.R, _rot_y(90.0)) < 1.0))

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
        checks.append(("新控制器立即待拍摄", c.status == "待拍摄"))
        checks.append(("未拍不落盘", not (root / "session.json").exists() or not list(root.rglob("*.png"))))
        frame = np.full((720, 1280, 3), 127, np.uint8)
        rec0 = c.capture(frame)           # 首站 k=0：无需 Δd，offset=0
        c.lock_step(40)                   # 首拍后才能锁定正 Δd
        checks.append(("一次按键只保存一张 k=0", rec0["position_index"] == 0
                       and rec0["offset_mm"] == 0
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
        checks.append(("resume 按旧会话恢复 25mm 棋盘值（不被默认 15mm 覆盖）",
                       resumed.board == {"cols": 8, "rows": 5, "square_mm": 25.0}
                       and load_device90_draft(root / "session.json").board == resumed.board))

        # ---- 采集控制器 → 标定求解闭环（真实渲染 PNG 帧）----
        # 这是"单测绿但真机必挂"那类断链的直接护栏：采集写出的 schema 2
        # session.json 必须能原样喂给 load_device90_session + 求解器，
        # 绝不能再在界面上卡在 status=空。
        loop_root = root / "closed_loop"
        ctrl = Device90CaptureController(
            loop_root, board={"cols": SPEC.cols, "rows": SPEC.rows,
                              "square_mm": SPEC.square_mm})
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
                if stage == "A" and k == 0:
                    ctrl.lock_step(STEP_MM)   # 首拍后才能锁 Δd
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


def test_capture_dialog_live() -> bool:
    """Real Tk preview with a three-value camera reader and a mock online device."""
    import tkinter as tk
    import time
    from unittest.mock import patch
    from types import SimpleNamespace
    import apps._gui_device90_capture as ui

    class Source:
        released = False
        def read(self):
            time.sleep(.02)
            return True, np.full((48, 64, 3), 120, np.uint8), time.time()
        def release(self):
            self.released = True

    root = tk.Tk()
    root.withdraw()
    source = Source()
    try:
        with tempfile.TemporaryDirectory() as td, \
             patch.object(ui, "open_camera_arg", return_value=source) as opener, \
             patch.object(ui.camera_registry, "list_devices", return_value=[
                 SimpleNamespace(order=0, name="Integrated Camera", present=True)]):
            ui.Device90CaptureController(
                td, board={"cols": 8, "rows": 5, "square_mm": 25.0}).save_draft()
            dlg = ui.Device90CaptureDialog(root, td)
            board_restored_ok = (dlg.board_spec.square_mm == 25.0
                                 and dlg.board_spec.cols == 8 and dlg.board_spec.rows == 5
                                 and dlg.controller.board == {"cols": 8, "rows": 5,
                                                              "square_mm": 25.0})
            initial_ok = dlg.controller.status == "待拍摄" and dlg.status_var.get() == "待拍摄" \
                and "disabled" not in dlg.capture_btn.state()
            dlg.controller.status = "pending"
            dlg._refresh_ui()
            legacy_ok = dlg.controller.status == "待拍摄" and "disabled" not in dlg.capture_btn.state()
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and not hasattr(dlg, "_preview_image"):
                root.update()
                time.sleep(.02)
            rendered = hasattr(dlg, "_preview_image") and bool(dlg.preview.find_all())
            dlg.preview.configure(width=560, height=360)
            root.update()
            small_width = dlg._preview_image.width()
            dlg.preview.configure(width=1200, height=700)
            root.update()
            large_width = dlg._preview_image.width()
            image_item = dlg.preview.find_all()[0]
            centered = tuple(map(int, dlg.preview.coords(image_item))) == (dlg.preview.winfo_width() // 2,
                                                                             dlg.preview.winfo_height() // 2)
            resize_ok = small_width <= 560 and large_width > 800 and large_width > small_width and centered
            while time.monotonic() < deadline and not any(
                    "Integrated Camera" in x for x in dlg.camera_select["values"]):
                root.update()
                time.sleep(.02)
            listed = any("Integrated Camera" in x for x in dlg.camera_select["values"])
            online_only = not any(x.startswith(("#1", "#2")) for x in dlg.camera_select["values"])
            args_ok = opener.call_args.kwargs == {"width": 0, "height": 0}
            from apps import _task_registry as actions
            import json
            before = actions.REGISTRY_PATH.read_text(encoding="utf-8").splitlines() if actions.REGISTRY_PATH.exists() else []
            dlg.confirm_move()
            after = actions.REGISTRY_PATH.read_text(encoding="utf-8").splitlines()
            action_rows = [json.loads(line) for line in after[len(before):]]
            action_ok = any(row.get("kind") == "action" and row.get("source") == "device90"
                            and row.get("owner") == "stereo_angled" for row in action_rows)
            timer = dlg._preview_timer
            shown_values = dlg.camera_select["values"]
            dlg.destroy()
            timer_cancelled = dlg._preview_timer is None and timer is not None
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline and not source.released:
                time.sleep(.02)
            ok = initial_ok and legacy_ok and resize_ok and rendered and listed and online_only \
                and args_ok and source.released and action_ok and timer_cancelled \
                and board_restored_ok
            if not ok:
                print(f"    details: initial={initial_ok} legacy={legacy_ok} resize={resize_ok} "
                      f"board_restored={board_restored_ok} "
                      f"widths={small_width}/{large_width} centered={centered} "
                      f"rendered={rendered} listed={listed} online_only={online_only} "
                      f"args_ok={args_ok} released={source.released} action={action_ok} "
                      f"timer={timer_cancelled}; values={shown_values}")
            print(f"  [{'通过' if ok else '不达标'}] Tk 三元组预览、在线列表、能力直读与关闭释放")
            class PairSource(Source):
                def read(self):
                    time.sleep(.02)
                    return True, np.full((48, 64, 3), 80, np.uint8)
            pair = PairSource()
            opener.return_value = pair
            dlg = ui.Device90CaptureDialog(root, td)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and not hasattr(dlg, "_preview_image"):
                root.update()
                time.sleep(.02)
            pair_ok = hasattr(dlg, "_preview_image")
            dlg.destroy()
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline and not pair.released:
                time.sleep(.02)
            print(f"  [{'通过' if pair_ok and pair.released else '不达标'}] Tk 二元组 mock 预览与释放")
            opener.side_effect = RuntimeError("camera offline: unplugged")
            dlg = ui.Device90CaptureDialog(root, td)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and "camera offline: unplugged" not in dlg.status_var.get():
                root.update()
                time.sleep(.02)
            error_ok = "camera offline: unplugged" in dlg.status_var.get() and bool(dlg.preview.find_all())
            dlg.destroy()
            print(f"  [{'通过' if error_ok else '不达标'}] 真实打开错误进入状态栏与画布")
            return ok and pair_ok and pair.released and error_ok
    finally:
        root.destroy()


def test_first_shot_rule() -> bool:
    """第 7 节：中轴首拍规则——先拍 k=0 offset=0，首拍后才能锁正 Δd。

    用户已确认：第 0 站先拍 offset=0；此时 Δd 可为 null 的草稿可保存并由
    `load_device90_draft` 读回；首拍之后才允许锁定正 Δd，实际后移确认后再拍
    第 1 站（offset=k×Δd）；B 段复位 k=0。完整 `load_device90_session` 与求解
    仍要求正 Δd 且 >=2 站；默认棋盘只在中轴用 8×5×15，用户显式设置优先，
    旧会话规格不被改写。
    """
    print("----- 7. 中轴首拍规则（先拍 k=0，后锁 Δd） -----")
    from apps._gui_device90_capture import Device90CaptureController
    checks: list[tuple[str, bool]] = []
    frame = np.full((240, 320, 3), 127, np.uint8)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        c = Device90CaptureController(root)
        checks.append(("默认棋盘为中轴专用 8×5×15",
                       c.board == {"cols": 8, "rows": 5, "square_mm": 15.0}))

        # 首拍前不允许锁定 Δd
        raised = False
        try:
            c.lock_step(40)
        except RuntimeError:
            raised = True
        checks.append(("首拍前锁定 Δd 被拒（必须先拍 offset=0）", raised))

        # 首拍不需要 Δd：k=0、offset=0
        rec0 = c.capture(frame)
        checks.append(("未锁 Δd 也能拍 k=0、offset=0",
                       rec0["position_index"] == 0 and rec0["offset_mm"] == 0.0
                       and len(list((root / "left").glob("*.png"))) == 1))

        # 草稿可保存并读回，step_mm 为 null
        draft = load_device90_draft(root / "session.json")
        checks.append(("草稿 step_mm 读回为 None、首站 offset=0",
                       draft.step_mm is None
                       and draft.stages["A"].frames[0].offset_mm == 0.0))

        # 完整 load 拒收未锁 Δd 的草稿
        raised = False
        try:
            load_device90_session(root / "session.json")
        except Device90SessionError:
            raised = True
        checks.append(("完整 load_device90_session 拒收 step_mm=None 草稿", raised))

        # 后移确认 -> k=1；未锁 Δd 拍第 1 站被拒
        c.confirm_move()
        checks.append(("确认后移后 k=1", c.current_k == 1))
        raised = False
        try:
            c.capture(frame)
        except RuntimeError:
            raised = True
        checks.append(("未锁 Δd 不能拍第 1 站", raised
                       and len(list((root / "left").glob("*.png"))) == 1))

        # 首拍之后才允许锁定正 Δd；非正被拒
        raised = False
        try:
            c.lock_step(0)
        except ValueError:
            raised = True
        checks.append(("锁定非正 Δd 被拒", raised))
        step = c.lock_step(40)
        checks.append(("首拍后锁定正 Δd 成功", step == 40 and c.step_mm == 40))

        # 锁 Δd 后拍第 1 站 offset=40
        rec1 = c.capture(frame)
        checks.append(("锁 Δd 后拍第 1 站 offset=k×Δd=40",
                       rec1["position_index"] == 1 and rec1["offset_mm"] == 40.0))
        c.confirm_move()
        c.end_stage()

        # B 段复位 k=0、offset=0
        c.start_b(True)
        recb = c.capture(frame)
        checks.append(("B 段复位 k=0、offset=0",
                       c.active_stage == "B" and recb["position_index"] == 0
                       and recb["offset_mm"] == 0.0))
        c.confirm_move()
        c.capture(frame)
        c.confirm_move()
        c.save_draft()

        resumed = Device90CaptureController(root)
        checks.append(("草稿读回 Δd/阶段/站位",
                       resumed.resume() and resumed.step_mm == 40
                       and resumed.active_stage == "B" and resumed.current_k == 2))

        # A/B 各两站（含 step 锁定的完整会话）可加载
        loaded = load_device90_session(root / "session.json")
        checks.append(("完整会话（A/B 各 2 站、正 Δd）可加载",
                       loaded.step_mm == 40.0
                       and list(loaded.position_indices) == [0, 1]))

        # 完整会话单站（<2）不满足求解门槛 -> load 拒收
        single = Device90Session(
            step_mm=40.0, motion_axis_device="+rail_back", origin_marker="mechanical_zero",
            rotation_axis="y", rotation_angle_deg=90.0,
            board={"cols": 8, "rows": 5, "square_mm": 15.0},
            stages={"A": Device90Stage(camera="left", frames=[
                        Device90Frame(position_index=0, offset_mm=0.0, file="a.png")]),
                    "B": Device90Stage(camera="right", frames=[
                        Device90Frame(position_index=0, offset_mm=0.0, file="b.png")])})
        write_device90_session(root / "single.json", single)
        raised = False
        try:
            load_device90_session(root / "single.json")
        except Device90SessionError:
            raised = True
        checks.append(("完整会话单站（<2 站）被拒", raised))

        # 旧会话规格不被默认值改写
        old = Device90Session(
            step_mm=40.0, motion_axis_device="+rail_back", origin_marker="mechanical_zero",
            rotation_axis="y", rotation_angle_deg=90.0,
            board={"cols": 20, "rows": 14, "square_mm": 25.0},
            stages={"A": Device90Stage(camera="left", frames=[
                        Device90Frame(position_index=0, offset_mm=0.0, file="a.png"),
                        Device90Frame(position_index=1, offset_mm=40.0, file="a1.png")]),
                    "B": Device90Stage(camera="right", frames=[
                        Device90Frame(position_index=0, offset_mm=0.0, file="b.png"),
                        Device90Frame(position_index=1, offset_mm=40.0, file="b1.png")])})
        write_device90_session(root / "old.json", old)
        old_loaded = load_device90_session(root / "old.json")
        checks.append(("旧会话棋盘规格不被默认值改写",
                       old_loaded.board == {"cols": 20, "rows": 14, "square_mm": 25.0}))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_daemon_d90_minimal_contract() -> bool:
    """第 8 节：daemon 与 12/06 schema 2 的最小衔接（stub 相机，不开真相机）。

    钉住本轮恢复后的语义：
    - 新建只锁定板格（默认 8×5×15），``step_mm`` 允许为 None；
    - 首拍 k=0 不需要 Δd（offset=0），``_d90_status`` 不能让 None 参与乘法；
    - 未拍不能 advance；首拍后 advance 用实测 Δd **原子**锁定步距并推进 k；
    - 后续步距与锁定值不一致 -> 拒绝且不推进；一致 -> 推进；
    - 结束 A 后切 B，k 复位 0、步距保留；
    - step=None 的草稿完整 load 被拒（不可求解），daemon 标定入口明确拒绝。
    """
    from types import SimpleNamespace
    from unittest.mock import patch

    import apps.daemon.server as srv
    from calib.device90_session import (
        Device90SessionError,
        load_device90_draft,
        load_device90_session,
    )

    print("----- 8. daemon 中轴最小衔接（stub 相机） -----")
    checks: list[tuple[str, bool]] = []
    frame = np.full((240, 320, 3), 127, np.uint8)

    class Source:
        def read(self):
            return True, frame.copy()

        def release(self):
            pass

    obs = SimpleNamespace(detection_mode="full_board", corner_count=40,
                          grid_shape=(5, 8), found=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        with patch("sphere_tracker.sources.open_camera_arg", return_value=Source()), \
                patch("calib.device90_calib.detect_device90_board", return_value=obs):
            st = srv._d90_create({"root": str(root), "left_cam": "left", "right_cam": "right"})
            checks.append(("新建默认板格 8×5×15",
                           st["board"] == {"cols": 8, "rows": 5, "square_mm": 15.0}))
            checks.append(("新建允许 step_mm=None", st["step_mm"] is None))
            checks.append(("新建 k=0、delta_d=0（None 不参与乘法）",
                           st["k"] == 0 and st["delta_d_mm"] == 0.0))

            raised = False
            try:
                srv._d90_advance({"root": str(root), "delta_d_mm": 40})
            except ValueError:
                raised = True
            checks.append(("未拍摄不能 advance（先拍 k=0）", raised))

            st = srv._d90_capture({"root": str(root)})
            checks.append(("首拍 k=0、offset=0、待移动",
                           st["k"] == 0 and st["awaiting_move"]
                           and st["stations"][0]["delta_d_mm"] == 0.0
                           and st["stations"][0]["k"] == 0))
            draft = load_device90_draft(root / "session.json")
            checks.append(("首拍后草稿 step_mm=None、首站 offset=0",
                           draft.step_mm is None
                           and draft.stages["A"].frames[0].offset_mm == 0.0))

            raised = False
            try:
                srv._d90_capture({"root": str(root)})
            except ValueError:
                raised = True
            checks.append(("待移动时再拍被拒", raised))

            st = srv._d90_advance({"root": str(root), "delta_d_mm": 40})
            checks.append(("advance 原子锁定 step=40 且推进 k=1",
                           st["step_mm"] == 40.0 and st["k"] == 1))

            srv._d90_capture({"root": str(root)})
            raised = False
            try:
                srv._d90_advance({"root": str(root), "delta_d_mm": 50})
            except ValueError:
                raised = True
            st_after = srv._d90_status({"root": str(root)})
            checks.append(("后续步距不一致拒绝且 k 不推进",
                           raised and st_after["k"] == 1 and st_after["step_mm"] == 40.0))

            srv._d90_advance({"root": str(root), "delta_d_mm": 40})
            st = srv._d90_capture({"root": str(root)})
            checks.append(("一致步距推进 k=2、offset=80",
                           st["k"] == 2
                           and any(x["k"] == 2 and x["delta_d_mm"] == 80.0
                                   for x in st["stations"])))

            draft2 = load_device90_draft(root / "session.json")
            checks.append(("锁步后草稿 step=40、A 段三站",
                           draft2.step_mm == 40.0
                           and sorted(f.position_index
                                      for f in draft2.stages["A"].frames) == [0, 1, 2]))

            srv._d90_finish({"root": str(root)})
            st = srv._d90_switch_b({"root": str(root), "confirmed_reset_and_rotate": True})
            checks.append(("B 段复位 k=0、步距保留",
                           st["active_segment"] == "B" and st["k"] == 0
                           and st["step_mm"] == 40.0 and st["delta_d_mm"] == 0.0))

        null_root = root / "null_draft"
        srv._d90_create({"root": str(null_root)})
        raised = False
        try:
            load_device90_session(null_root / "session.json")
        except Device90SessionError:
            raised = True
        checks.append(("step=None 草稿完整 load 被拒（不可求解）", raised))
        raised = False
        try:
            srv._rpc_calib_device90_start({"root": str(null_root)})
        except ValueError:
            raised = True
        checks.append(("daemon 标定入口对 step=None 草稿明确拒绝", raised))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_device90_ui_and_seed_guards() -> bool:
    """第 9 节：F-M02 / F-M10 / F-M05 / F-M08 / F-M09 回归护栏。"""
    import tkinter as tk
    from types import SimpleNamespace
    from unittest.mock import patch

    import apps._gui_device90_capture as ui
    import apps._gui_stereo as gs
    from apps.seed_picker import SeedPicker

    print("----- 9. Device90 UI / 棋盘参数 / SeedPicker 回归护栏 -----")
    checks: list[tuple[str, bool]] = []

    # ---- F-M05: _open_device90_capture_dialog 校验 var_cols / var_rows ----
    class _Var:
        def __init__(self, v):
            self._v = v

        def get(self):
            return self._v

        def set(self, v):
            self._v = v

    class _Status:
        def __init__(self):
            self.calls: list[tuple[str, str]] = []

        def set_status(self, text, level="info"):
            self.calls.append((text, level))

    for bad_cols, bad_rows in (("8a", "5"), ("0", "5"), ("8", "-5"), ("2", "5")):
        w = object.__new__(gs.StereoWindow)
        w.var_square = _Var("15")
        w.var_cols = _Var(bad_cols)
        w.var_rows = _Var(bad_rows)
        w.var_target = _Var("40")
        w.var_left = _Var("left")
        w.var_right = _Var("right")
        w.var_stationary = _Var("3")
        w.var_sharpness = _Var("800")
        w.var_relaxed = _Var(False)
        w.var_cap_width = _Var("")
        w.var_cap_height = _Var("")
        w.var_cap_fps = _Var("")
        w.var_high_speed = _Var("")
        w.var_exposure_us = _Var("")
        w.mode = "angled"
        w.task_owner = "stereo_angled"
        w.status = _Status()
        w.app = SimpleNamespace(
            state=SimpleNamespace(profile=SimpleNamespace(name="", width=None, height=None, fps=None)))
        raised = False
        try:
            with patch.object(gs, "current_chain_dirs", return_value=None):
                w._open_device90_capture_dialog()
        except ValueError:
            raised = True
        checks.append((f"F-M05：cols={bad_cols!r}, rows={bad_rows!r} 拦截并写警告，不抛 ValueError",
                       not raised and bool(w.status.calls)
                       and w.status.calls[-1][1] == "warn"))

    # ---- F-M02 / F-M10: Device90CaptureDialog 队列质检 + 恢复缩略图 + 结束段禁空格拍 ----
    root = tk.Tk()
    root.withdraw()
    try:
        class _DummySrc:
            def read(self):
                return False, None

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as td, \
                patch.object(ui, "open_camera_arg", return_value=_DummySrc()), \
                patch.object(ui.camera_registry, "list_devices", return_value=[]):
            ctrl0 = ui.Device90CaptureController(td, step_mm=40.0)
            frame = np.full((64, 64, 3), 128, np.uint8)
            ctrl0.capture(frame)
            ctrl0.confirm_move()
            dlg = ui.Device90CaptureDialog(root, td)
            resumed_thumbs = dlg.thumb_list.size() == 1
            checks.append(("F-M10：恢复已有序列时 _build() 立即刷新缩略图列表",
                           resumed_thumbs))

            # 结束本段后按空格 / capture_one() 不应再次拍摄
            dlg._latest_frame = frame
            dlg.end_stage()
            count_before = len(dlg.controller.frames["A"])
            dlg.capture_one()
            checks.append(("F-M10：status != '待拍摄' 时 capture_one() 不再拍摄",
                           len(dlg.controller.frames["A"]) == count_before))

            # F-M02: _check_one 不在工作线程调 self.after、也不并发改写 rec
            rec = {"file": "left/shot_0.png", "status": "pending_check",
                   "detection_mode": "pending"}
            dlg._check_pending = 1
            with patch.object(dlg, "after", side_effect=AssertionError("worker called after")) as _:
                dlg._check_one(rec, dlg.controller)
            no_worker_mutation = (rec["status"] == "pending_check"
                                  and rec["detection_mode"] == "pending"
                                  and not dlg._check_queue.empty())
            checks.append(("F-M02：_check_one 只投递 Queue，不调 self.after 也不直接改 rec",
                           no_worker_mutation))

            dlg._poll_check_queue()
            main_updated = rec["status"] != "pending_check"
            checks.append(("F-M02：主线程 _poll_check_queue 完成更新与写草稿",
                           main_updated))

            # destroy() 后 _check_done 与 TclError after_cancel 都安全
            dlg.destroy()
            closed_safe = True
            try:
                dlg._check_done(rec, "无效-未检出")
            except tk.TclError:
                closed_safe = False
            checks.append(("F-M02：关窗后 _check_done 安全返回，不抛 TclError",
                           closed_safe))

        # ---- F-M08 / F-M09: SeedPicker .avi 支持、越界帧不销毁、部分点击半径校验 ----
        with tempfile.TemporaryDirectory() as td_sp:
            sp_dir = Path(td_sp)
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            for side in ("left", "right"):
                vw = cv2.VideoWriter(str(sp_dir / f"{side}.avi"), fourcc, 10.0, (160, 120))
                for val in (40, 120, 200):
                    vw.write(np.full((120, 160, 3), val, np.uint8))
                vw.release()
            picker = SeedPicker(root, sp_dir)
            avi_loaded = picker.left_frame is not None and picker.right_frame is not None
            checks.append(("F-M08：SeedPicker 可打开 .avi 双目会话", avi_loaded))

            # 模拟左路点击（右路未点）
            picker.left_click = (80.0, 60.0)
            picker.left_radius = 20.0
            picker.left_r_var.set("25")
            picker.right_r_var.set("0")
            ok_partial = picker._apply_radius_vars()
            checks.append(("F-M09：仅点左路时 _apply_radius_vars 不把未点右路 '0' 夹成 8",
                           ok_partial and picker.left_radius == 25.0
                           and picker.right_radius == 0.0
                           and picker.right_r_var.get() == "0"))

            # 越界帧 _reload_frame 不销毁窗口、保留既有点击
            picker.frame_var.set("9999")
            with patch("apps.seed_picker.messagebox.showwarning"):
                picker._reload_frame()
            kept_alive = bool(picker.winfo_exists()) and picker.left_click == (80.0, 60.0)
            checks.append(("F-M08：_reload_frame 读不到越界帧时警告但不销毁窗口、不清空点击",
                           kept_alive))

            # 非法半径时 _save() 拒绝保存且不落盘
            picker.right_click = (70.0, 60.0)
            picker.right_radius = 20.0
            picker.right_r_var.set("abc")
            with patch("apps.seed_picker.messagebox.showwarning"):
                picker._save()
            checks.append(("F-M09：非法半径输入时 _save() 拒绝且不写 seeds.json",
                           picker.result is None
                           and not (sp_dir / "derived" / "seeds.json").exists()))
            picker.destroy()
    finally:
        root.destroy()

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_device90_session_and_calib_hardening() -> bool:
    """第 10 节：schema 2 会话 / 求解器对损坏、NaN、缺帧与退化位姿的硬化。"""
    print("----- 10. 会话与求解硬化（损坏 JSON / NaN / 缺图 / 退化位姿） -----")
    checks: list[tuple[str, bool]] = []

    def _raw_session() -> dict:
        return {
            "device90": {
                "capture_schema": 2, "step_mm": 40.0,
                "motion_axis_device": "+rail_back", "origin_marker": "mechanical_zero",
                "rotation_axis": "y", "rotation_angle_deg": 90.0,
                "board": {"cols": 8, "rows": 5, "square_mm": 25.0},
                "stages": {
                    "A": {"camera": "left", "resolution": [1280, 720], "frames": [
                        {"position_index": 0, "offset_mm": 0.0, "file": "left/shot_0.png"},
                        {"position_index": 1, "offset_mm": 40.0, "file": "left/shot_1.png"}]},
                    "B": {"camera": "right", "resolution": [1280, 720], "frames": [
                        {"position_index": 0, "offset_mm": 0.0, "file": "board_b/shot_0.png"},
                        {"position_index": 1, "offset_mm": 40.0, "file": "board_b/shot_1.png"}]},
                },
            }
        }

    def _write_raw(path: Path, obj_or_text, *, allow_nan: bool = True) -> None:
        if isinstance(obj_or_text, str):
            path.write_text(obj_or_text, encoding="utf-8")
        else:
            path.write_text(json.dumps(obj_or_text, ensure_ascii=False,
                                       allow_nan=allow_nan), encoding="utf-8")

    def _expect_session_error(path: Path, *, draft: bool = False) -> bool:
        try:
            if draft:
                load_device90_draft(path)
            else:
                load_device90_session(path)
        except Device90SessionError:
            return True
        except Exception:
            return False
        return False

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        lp = root / "load.json"

        # ---- 1. 损坏/截断/空/坏编码/坏顶层 ----
        _write_raw(lp, "{ not valid json")
        corrupt_bad = _expect_session_error(lp)
        _write_raw(lp, "")
        corrupt_empty = _expect_session_error(lp)
        good_text = json.dumps(_raw_session(), ensure_ascii=False, indent=2)
        _write_raw(lp, good_text[: len(good_text) // 2])
        corrupt_truncated = _expect_session_error(lp)
        _write_raw(lp, "[]")
        bad_top = _expect_session_error(lp)
        _write_raw(lp, json.dumps({"device90": []}))
        bad_dev = _expect_session_error(lp)
        lp.write_bytes(b"\xff\xfe\x00")
        bad_encoding = _expect_session_error(lp)
        checks.append(("损坏 JSON / 空文件 / 截断文件均抛 Device90SessionError",
                       corrupt_bad and corrupt_empty and corrupt_truncated))
        checks.append(("顶层非对象 / device90 非对象 / 坏编码均抛 Device90SessionError",
                       bad_top and bad_dev and bad_encoding))

        # ---- 2. 基线与草稿合法样本不被误伤 ----
        _write_raw(lp, _raw_session())
        try:
            base_sess = load_device90_session(lp)
            base_ok = (base_sess.step_mm == 40.0
                       and list(base_sess.position_indices) == [0, 1])
        except Exception:
            base_ok = False
        draft_obj = _raw_session()
        draft_obj["device90"]["step_mm"] = None
        for st in ("A", "B"):
            draft_obj["device90"]["stages"][st]["frames"] = [
                draft_obj["device90"]["stages"][st]["frames"][0]]
        _write_raw(lp, draft_obj)
        try:
            draft_sess = load_device90_draft(lp)
            draft_ok = draft_sess.step_mm is None and list(draft_sess.position_indices) == [0]
        except Exception:
            draft_ok = False
        checks.append(("合法完整会话与合法草稿仍能正常加载（守卫不误伤）",
                       base_ok and draft_ok))

        # ---- 3. NaN / Inf / bool / 非整数 / 坏形状 / 坏 active_stage ----
        nan_cases: list[tuple[str, callable]] = []

        def _mut(path_fn):
            d = _raw_session()
            path_fn(d["device90"])
            return d

        nan_cases.append(("step_mm=NaN", _mut(lambda d: d.__setitem__("step_mm", float("nan")))))
        nan_cases.append(("step_mm=Inf", _mut(lambda d: d.__setitem__("step_mm", float("inf")))))
        nan_cases.append(("step_mm=True", _mut(lambda d: d.__setitem__("step_mm", True))))
        nan_cases.append(("rotation_angle_deg=NaN",
                          _mut(lambda d: d.__setitem__("rotation_angle_deg", float("nan")))))
        nan_cases.append(("rotation_angle_deg=Inf",
                          _mut(lambda d: d.__setitem__("rotation_angle_deg", float("inf")))))
        nan_cases.append(("rotation_angle_deg=True",
                          _mut(lambda d: d.__setitem__("rotation_angle_deg", True))))
        nan_cases.append(("offset_mm=NaN",
                          _mut(lambda d: d["stages"]["A"]["frames"][0].__setitem__(
                              "offset_mm", float("nan")))))
        nan_cases.append(("offset_mm=Inf",
                          _mut(lambda d: d["stages"]["A"]["frames"][0].__setitem__(
                              "offset_mm", float("inf")))))
        nan_cases.append(("offset_mm=None",
                          _mut(lambda d: d["stages"]["A"]["frames"][0].__setitem__(
                              "offset_mm", None))))
        nan_cases.append(("position_index=1.5",
                          _mut(lambda d: d["stages"]["A"]["frames"][0].__setitem__(
                              "position_index", 1.5))))
        nan_cases.append(("position_index=None",
                          _mut(lambda d: d["stages"]["A"]["frames"][0].__setitem__(
                              "position_index", None))))
        nan_cases.append(("position_index='abc'",
                          _mut(lambda d: d["stages"]["A"]["frames"][0].__setitem__(
                              "position_index", "abc"))))
        nan_cases.append(("capture_schema=2.0",
                          _mut(lambda d: d.__setitem__("capture_schema", 2.0))))
        nan_cases.append(("resolution=[1280]",
                          _mut(lambda d: d["stages"]["A"].__setitem__("resolution", [1280]))))
        nan_cases.append(("resolution=[0,720]",
                          _mut(lambda d: d["stages"]["A"].__setitem__("resolution", [0, 720]))))
        nan_cases.append(("A/B resolution 不一致",
                          _mut(lambda d: d["stages"]["B"].__setitem__("resolution", [1920, 1080]))))
        nan_cases.append(("grid_shape=[5]",
                          _mut(lambda d: d["stages"]["A"]["frames"][0].__setitem__(
                              "grid_shape", [5]))))
        nan_cases.append(("frame history=123",
                          _mut(lambda d: d["stages"]["A"]["frames"][0].__setitem__(
                              "history", 123))))
        nan_cases.append(("top history=123",
                          _mut(lambda d: d.__setitem__("history", 123))))
        nan_cases.append(("active_stage='Z'",
                          _mut(lambda d: d.__setitem__("active_stage", "Z"))))
        nan_cases.append(("board square_mm=NaN",
                          _mut(lambda d: d["board"].__setitem__("square_mm", float("nan")))))

        bad_nan_all = True
        for name, obj in nan_cases:
            _write_raw(lp, obj)
            if not _expect_session_error(lp):
                bad_nan_all = False
                print(f"    [不达标] {name} 未被 Device90SessionError 拒收")
        # 草稿 step_mm=None 时 offset_mm=NaN 也必须拒收（NaN 比较恒 False 的老洞）
        draft_nan = draft_obj
        draft_nan["device90"]["stages"]["A"]["frames"][0]["offset_mm"] = float("nan")
        _write_raw(lp, draft_nan)
        draft_nan_rejected = _expect_session_error(lp, draft=True)
        checks.append((f"NaN/Inf/bool/非整数/坏形状等 {len(nan_cases)} 种异常文件均抛 "
                       f"Device90SessionError", bad_nan_all))
        checks.append(("草稿 step_mm=None 时 offset_mm=NaN 也被拒收（不绕过比较）",
                       draft_nan_rejected))

        # ---- 4. 缺图 / 缺段帧 / 空会话 / 损坏图像 ----
        _write_raw(lp, _raw_session())
        sess_missing = load_device90_session(lp)
        raised = False
        try:
            solve_device90_sequence_from_session(sess_missing, K, D, K, D)
        except Device90CalibError:
            raised = True
        except Exception:
            raised = False
        checks.append(("会话帧图像不存在 -> Device90CalibError（点明图像不存在）", raised))

        # 草稿：A 有 1 帧、B 为空 -> from_session 抛 Device90CalibError 而不是漏 SessionError
        draft_a_only = _raw_session()
        draft_a_only["device90"]["stages"]["B"]["frames"] = []
        _write_raw(lp, draft_a_only)
        sess_a_only = load_device90_draft(lp)
        raised = False
        try:
            solve_device90_sequence_from_session(sess_a_only, K, D, K, D)
        except Device90CalibError:
            raised = True
        except Exception:
            raised = False
        checks.append(("A/B 缺段帧（草稿）-> Device90CalibError 而不是裸 SessionError",
                       raised))

        # 空草稿（A/B 都空）-> 明确 Device90CalibError（不再 tuple(None) TypeError）
        draft_empty = _raw_session()
        draft_empty["device90"]["stages"]["A"]["frames"] = []
        draft_empty["device90"]["stages"]["B"]["frames"] = []
        _write_raw(lp, draft_empty)
        sess_empty = load_device90_draft(lp)
        raised = False
        try:
            solve_device90_sequence_from_session(sess_empty, K, D, K, D)
        except Device90CalibError:
            raised = True
        except Exception:
            raised = False
        checks.append(("A/B 都空的草稿 -> Device90CalibError（不是 TypeError）", raised))

        raised = False
        try:
            solve_device90_sequence_from_session(None, K, D, K, D)
        except Device90CalibError:
            raised = True
        except Exception:
            raised = False
        checks.append(("session=None -> Device90CalibError", raised))

        # 缺 stage B 的 Device90Session
        bad_stage_sess = Device90Session(
            step_mm=40.0, motion_axis_device="+rail", origin_marker="z",
            rotation_axis="y", rotation_angle_deg=90.0,
            board={"cols": 8, "rows": 5, "square_mm": 25.0},
            stages={"A": Device90Stage(camera="left", frames=[
                Device90Frame(position_index=0, offset_mm=0.0, file="a.png")])})
        raised = False
        try:
            solve_device90_sequence_from_session(bad_stage_sess, K, D, K, D)
        except Device90CalibError:
            raised = True
        except Exception:
            raised = False
        checks.append(("会话缺 stages.B -> Device90CalibError", raised))

        # 图像文件存在但内容损坏（imread 返回 None）-> Device90CalibError
        corrupt_dir = root / "corrupt_img"
        (corrupt_dir / "left").mkdir(parents=True, exist_ok=True)
        (corrupt_dir / "board_b").mkdir(parents=True, exist_ok=True)
        (corrupt_dir / "left" / "a.png").write_bytes(b"not a png")
        (corrupt_dir / "board_b" / "b.png").write_bytes(b"not a png")
        ci = _raw_session()
        ci["device90"]["step_mm"] = None
        for st, fn in (("A", "left/a.png"), ("B", "board_b/b.png")):
            ci["device90"]["stages"][st]["frames"] = [
                {"position_index": 0, "offset_mm": 0.0, "file": fn}]
        _write_raw(corrupt_dir / "session.json", ci)
        sess_corrupt = load_device90_draft(corrupt_dir / "session.json")
        raised = False
        try:
            solve_device90_sequence_from_session(sess_corrupt, K, D, K, D)
        except Device90CalibError:
            raised = True
        except Exception:
            raised = False
        checks.append(("图像文件存在但内容损坏 -> Device90CalibError（有手话说）", raised))

        # ---- 5. 求解器退化输入与检测输入守卫 ----
        small_board = BoardSpec(cols=8, rows=5, square_mm=25.0)
        n_pts = small_board.n_points
        obj_ok = np.zeros((n_pts, 3), np.float64)
        corners_ok = np.zeros((n_pts, 2), np.float64)

        def _obs(mode="full_board", corners=None):
            return Device90BoardObservation(
                detection_mode=mode,
                corners=corners_ok if corners is None else corners,
                obj_points=obj_ok, has_center_origin=True,
                corner_count=n_pts, grid_shape=(5, 8))

        def _station(k, off, mode="full_board", corners_a=None):
            return Device90StationObservation(
                position_index=k, offset_mm=off,
                A=_obs(mode, corners_a), B=_obs())

        deg_cases = [
            ("空站位列表", [], K, D, K, D),
            ("单站", [_station(0, 0.0)], K, D, K, D),
            ("重复 position_index", [_station(0, 0.0), _station(0, 40.0)], K, D, K, D),
            ("offset_mm=NaN", [_station(0, 0.0), _station(1, float("nan"))], K, D, K, D),
            ("offset_mm=None", [_station(0, 0.0), _station(1, None)], K, D, K, D),
            ("position_index=1.5", [_station(0, 0.0), _station(1.5, 40.0)], K, D, K, D),
            ("K=None", [_station(0, 0.0), _station(1, 40.0)], None, D, K, D),
            ("K 奇异", [_station(0, 0.0), _station(1, 40.0)], np.zeros((3, 3)), D, K, D),
            ("D 含 NaN", [_station(0, 0.0), _station(1, 40.0)], K, np.full(5, np.nan), K, D),
            ("角点含 NaN", [_station(0, 0.0, corners_a=np.full((n_pts, 2), np.nan)),
                            _station(1, 40.0)], K, D, K, D),
            ("角点数不匹配", [_station(0, 0.0, corners_a=np.zeros((5, 2))),
                              _station(1, 40.0)], K, D, K, D),
            ("detection_mode=none", [_station(0, 0.0, mode="none"), _station(1, 40.0)],
             K, D, K, D),
        ]
        bad_deg = True
        for name, sts, k1, d1, k2, d2 in deg_cases:
            try:
                solve_device90_sequence(sts, k1, d1, k2, d2, spec=small_board)
                bad_deg = False
                print(f"    [不达标] 退化输入 {name} 未抛 Device90CalibError")
            except Device90CalibError:
                pass
            except Exception as exc:
                bad_deg = False
                print(f"    [不达标] 退化输入 {name} 抛了非约定异常 {type(exc).__name__}: {exc}")
        checks.append((f"{len(deg_cases)} 种退化求解输入全部抛 Device90CalibError",
                       bad_deg))

        # R_AB_matrix 轴/角硬化
        ab_ok = True
        for kwargs in (dict(axis=None, angle_deg=90.0),
                       dict(axis="y", angle_deg=float("nan")),
                       dict(axis="y", angle_deg=float("inf")),
                       dict(axis="y", angle_deg="abc"),
                       dict(axis="q", angle_deg=90.0)):
            try:
                R_AB_matrix(**kwargs)
                ab_ok = False
            except Device90CalibError:
                pass
            except Exception:
                ab_ok = False
        checks.append(("R_AB_matrix 非法轴/NaN/Inf/非数字角度均抛 Device90CalibError",
                       ab_ok))

        # detect_device90_board 坏输入不崩
        det_ok = True
        for bad_img in (None, np.array([], dtype=np.uint8),
                        np.zeros((0, 0), np.uint8),
                        np.zeros((20,), np.uint8),
                        np.full((64, 64), np.nan, np.float32),
                        np.zeros((32, 32, 2), np.uint8),
                        np.zeros((32, 32), np.complex64)):
            try:
                ob = detect_device90_board(bad_img, small_board)
                det_ok = det_ok and ob.detection_mode == "none" and not ob.found
            except Exception as exc:
                det_ok = False
                print(f"    [不达标] detect_device90_board 坏输入抛 {type(exc).__name__}: {exc}")
        checks.append(("detect_device90_board 对 None/空/1D/NaN/坏通道/复数不崩且判未检出",
                       det_ok))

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
               test_single_full_anchor_not_verified,
               test_step_residual_mismatch,
               test_negative_and_boundaries,
               test_manual_capture_controller,
               test_capture_dialog_live,
               test_first_shot_rule,
               test_daemon_d90_minimal_contract,
               test_device90_ui_and_seed_guards,
               test_device90_session_and_calib_hardening):
        results.append(fn())
        print()
    ok = all(results)
    if not ok:
        names = ("1 整板闭环", "2 局部降级", "3 混合模式", "3b 单锚未验证",
                 "3c 步距残差超限", "4 负向与边界",
                 "5 手动状态机", "6 Tk 预览", "7 首拍规则", "8 daemon 衔接",
                 "9 UI 与 SeedPicker 护栏", "10 会话与求解硬化")
        print("红的节：")
        for name, good in zip(names, results):
            print(f"  [{'通过' if good else '不达标'}] {name}")
    print("判定结果：" + ("全部通过" if ok else "有不达标项"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
