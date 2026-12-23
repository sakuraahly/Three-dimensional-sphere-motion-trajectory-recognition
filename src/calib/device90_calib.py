"""模式 B：中轴 90° 装置约束标定（同一块板绕自身中轴转 90°，分别正对互成 90° 的两相机）。

## 装置模型（用户已确认）

- 旋转轴 = 板的一条**中轴**（过板几何中心、平行板系 x 或 y 轴），不是板边。
- 板 A 绕该中轴转 90° 得到板 B → 两板**几何中心重合**。忽略板厚时，在
  **以板中心为原点的板坐标系**下

      T_AB = [R_AB | 0]

  是**纯旋转**，不需要板间距/共边长度作为输入（这是相对"绕板边"模型的关键差异）。
- `R_AB` 是绕板系中轴 `±90°` 的旋转；`axis`（"x"/"y"）与 `angle_deg` 由装置
  安装决定，本模块以参数传入（默认 `axis="y", angle_deg=90`），共 4 个候选。
- 两相机光轴互成 90° 是装置保证，它决定旋转轴方向 = `normalize(n_A × n_B)`，
  从而决定 `R_AB` 走哪个候选；它**不直接进入**下面的链式公式。

## 关键约定：板中心原点

`BoardSpec.object_points()` 的原点是**角点**（0,0,0），不是板中心。若直接用角点
原点，`T_AB` 的平移为 `(I − R_AB)·c ≠ 0`（c 为板中心，约半块板宽）。本模块内部
**统一把物体点平移到板中心**（`objc = objp − c_board`），于是 `T_AB` 是纯旋转，
`T_camA_A` / `T_camB_B` 的平移就是**板中心在两相机系的坐标** `QA` / `QB`——这正是
用户所说的 `d1` / `d2`（板中心深度）。最终 `T_{C_B←C_A}` 与原点选择无关。

## 链式解（已在合成数据上严格自验）

    T_{C_B←C_A} = T_camB_B · T_AB · inv(T_camA_A)

其中 `T_camA_A`、`T_camB_B` 是两板各自 `solvePnP`（板中心原点）的正向位姿。展开
平移（`T_camX_X = [R_X | Q_X]`，`T_AB = [R_AB | 0]`）：

    t = Q_B − (R_B · R_AB · R_A^T) · Q_A

⚠️ **不能**把 `R_B·R_AB·R_A^T` 简化成 `R_AB`：只有在 `R_A = R_B = I`（无 roll）时
才相等。自验：roll=0/180° 时简化式与严格式都精确；roll=7° 时简化式差 0.62 mm、
roll=20° 时差 10.27 mm。装置要求"板正对各自相机"，roll 实际应接近 0/180°，但
本模块**始终用严格式**，并对 roll 偏离给出诊断。

## d1 / d2 的角色

`d1`、`d2` 就是 `Z_A`、`Z_B`（板中心在两相机系的深度）。它们

- **不进入 `T_AB`**（纯旋转）；
- 只经 `t` 的平移进入相机相对位姿：`Q_A`、`Q_B` 的 z 分量被 `Z_A`、`Z_B` 覆盖。

不给 `Z_A/Z_B` 时用 `solvePnP` 反解的 z；给了则**强制覆盖**（自验：`Z_B` 加
50 mm，`t` 的对应分量正好加 50 mm——证明它真的进入结果、不是硬编码）。

## 诚实边界

- 依赖**内参 `K/D` 已知**（来自模式 A 或既有标定）。
- 若实际旋转轴走的是另一个候选（x vs y，或符号反了），链式旋转会明显偏离
  "两光轴 ≈90°"的物理事实——`roll_diagnostic` 与 `baseline` 会暴露，但本模块
  **不会**自动猜轴：静默猜错轴比明确失败更贵。
- 不改现有求解器任何分支/门限，不注册 `calib_method`（GUI/CLI 接入留给后续 worker）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import relative_pose
from .board import BoardSpec, _iter_enhancements, detect_board
from .device90_session import Device90SessionError
from .stereo_calib import (
    CalibConfig,
    StereoCalibrationResult,
    _board_area_fraction,
    _essential_fundamental,
    _parallel_map,
)
from .subgrid_axial import detect_saddle_lattice

__all__ = [
    "Device90CalibError",
    "Device90Diagnostics",
    "Device90BoardObservation",
    "Device90StationObservation",
    "board_center",
    "R_AB_matrix",
    "T_AB_matrix",
    "solve_device90",
    "detect_device90_board",
    "solve_device90_sequence",
    "solve_device90_sequence_from_session",
]

_AXES = {"z": np.array([0.0, 0.0, 1.0]),
         "-x": np.array([-1.0, 0.0, 0.0]),
         "-y": np.array([0.0, -1.0, 0.0]),
         "-z": np.array([0.0, 0.0, -1.0]),
         "x": np.array([1.0, 0.0, 0.0]),
         "y": np.array([0.0, 1.0, 0.0])}


class Device90CalibError(ValueError):
    """90° 中轴装置的输入/前提不成立。"""


def board_center(spec: BoardSpec | None = None) -> np.ndarray:
    """板几何中心在 BoardSpec 坐标系下的坐标（米）。"""
    spec = spec or BoardSpec()
    op = spec.object_points()
    return (op.min(axis=0) + op.max(axis=0)) / 2.0


def R_AB_matrix(axis: str = "y", angle_deg: float = 90.0) -> np.ndarray:
    """板 A 系 → 板 B 系的纯旋转：绕**板系中轴** `axis` 转 `angle_deg`。

    这是"绕板中心的中轴旋转"的旋转部分；平移在中心原点下为 0，所以整个
    `T_AB = [R_AB | 0]`。`angle_deg` 保留为浮点，便于自验里把 90° 改成 80°
    观察结果变化（生产默认 90°）。
    """
    key = str(axis).lower() if axis is not None else ""
    if key not in _AXES:
        raise Device90CalibError(f"axis 必须是 x/y/z/-x/-y/-z，实际 {axis!r}")
    if isinstance(angle_deg, bool):
        raise Device90CalibError(f"angle_deg 非法：{angle_deg!r}")
    try:
        ang = float(angle_deg)
    except (TypeError, ValueError):
        raise Device90CalibError(f"angle_deg 非法：{angle_deg!r}") from None
    if not math.isfinite(ang):
        raise Device90CalibError(f"angle_deg 非法：{angle_deg}")
    rvec = np.radians(ang) * _AXES[key]
    R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
    return R


def T_AB_matrix(axis: str = "y", angle_deg: float = 90.0,
                origin_shift_mm: float = 0.0) -> np.ndarray:
    """板 A 系 → 板 B 系的刚体变换 `T_AB = [R_AB | -R_AB·s_A]`。

    B 机械原点由 A 机械原点沿棋盘底线（板 A 系 `+x`，A 视角向右为正、向左为负）
    平移 ``origin_shift_mm`` 后，再绕板中轴旋转 ``angle_deg``；故平移部分是
    ``-R_AB @ [origin_shift_mm/1000, 0, 0]``（旧版 ``origin_shift_mm=0`` 退化为
    纯旋转）。
    """
    if isinstance(origin_shift_mm, bool):
        raise Device90CalibError(f"origin_shift_mm 非法：{origin_shift_mm!r}")
    try:
        shift = float(origin_shift_mm)
    except (TypeError, ValueError):
        raise Device90CalibError(f"origin_shift_mm 非法：{origin_shift_mm!r}") from None
    if not math.isfinite(shift):
        raise Device90CalibError(f"origin_shift_mm 必须是有限数字：{origin_shift_mm!r}")
    R_AB = R_AB_matrix(axis, angle_deg)
    s_A = np.array([shift / 1000.0, 0.0, 0.0], dtype=np.float64)
    return relative_pose.rt_to_T(R_AB, -R_AB @ s_A)


def _center_object_points(spec: BoardSpec) -> tuple[np.ndarray, np.ndarray]:
    op = spec.object_points()
    c = (op.min(axis=0) + op.max(axis=0)) / 2.0
    return (op - c).astype(np.float64), c


def _as_corners(corners, spec: BoardSpec, tag: str) -> np.ndarray:
    try:
        arr = np.asarray(corners, dtype=np.float64)
    except (TypeError, ValueError):
        raise Device90CalibError(f"{tag}: 角点无法解析为数值") from None
    if arr.ndim == 0 or arr.size == 0 or arr.size % 2 != 0:
        raise Device90CalibError(f"{tag}: 角点为空或形状非法（shape={arr.shape}）")
    try:
        pts = arr.reshape(-1, 2)
    except ValueError:
        raise Device90CalibError(f"{tag}: 角点形状非法（shape={arr.shape}）") from None
    if pts.shape[0] != spec.n_points:
        raise Device90CalibError(
            f"{tag}: 角点数 {pts.shape[0]} 与板规格 {spec.n_points} 不一致")
    if not np.all(np.isfinite(pts)):
        raise Device90CalibError(f"{tag}: 角点含 NaN/inf")
    return pts


def _pnp_center(pts: np.ndarray, K: np.ndarray, D: np.ndarray,
                objc: np.ndarray) -> tuple[np.ndarray, float]:
    try:
        ok, rvec, tvec = cv2.solvePnP(
            objc.astype(np.float64), pts.reshape(-1, 1, 2), K, D,
            flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error as exc:
        head = (str(exc).splitlines() or [""])[0][:120]
        raise Device90CalibError(f"solvePnP 抛错（{head}）：检查内参/角点/BoardSpec") from exc
    if not ok:
        raise Device90CalibError(
            "solvePnP 失败：角点与板模型不匹配（检查行列数/角点顺序/BoardSpec）")
    R, _ = cv2.Rodrigues(rvec)
    T = relative_pose.rt_to_T(R, np.asarray(tvec, np.float64).ravel())
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(T))):
        raise Device90CalibError("solvePnP 给出非有限位姿（NaN/inf）：角点可能退化")
    proj, _ = cv2.projectPoints(objc, rvec, tvec, K, D)
    rms = float(np.sqrt(np.mean(np.sum(
        (proj.reshape(-1, 2) - pts) ** 2, axis=1))))
    if not np.isfinite(rms):
        raise Device90CalibError("solvePnP 残差非有限（NaN/inf）：角点可能退化")
    return T, rms


def _roll_deg_y(R: np.ndarray) -> float:
    """板 y 轴相对相机 y 轴的滚转角（度），用于诊断 roll 是否接近 0/180。

    板正对相机时板法向（板系 z）≈ 相机 z。板 y 轴在相机 xy 平面的投影与相机
    y 轴的夹角即 roll。范围 (-90, 90]。
    """
    y_axis = R[:, 1]
    ang = np.degrees(np.arctan2(y_axis[0], y_axis[1]))
    # 折到 (-90, 90]
    while ang > 90.0:
        ang -= 180.0
    while ang <= -90.0:
        ang += 180.0
    return float(ang)


@dataclass
class Device90Diagnostics:
    """给报告/排障用的中间量（不进 StereoCalibrationResult 也能复现）。"""

    Z_A: float = float("nan")            # 板 A 中心在相机 A 系的深度
    Z_B: float = float("nan")
    Q_A: np.ndarray | None = None        # 板 A 中心在相机 A 系坐标
    Q_B: np.ndarray | None = None
    roll_A_deg: float = float("nan")
    roll_B_deg: float = float("nan")
    rms_A_px: float = float("nan")
    rms_B_px: float = float("nan")
    n_A: int = 0
    n_B: int = 0
    notes: list[str] = field(default_factory=list)


def solve_device90(
    corners_A, corners_B, K1, D1, K2, D2,
    spec: BoardSpec | None = None,
    image_size: tuple[int, int] = (0, 0),
    *,
    axis: str = "y",
    angle_deg: float = 90.0,
    origin_shift_mm: float = 0.0,
    Z_A: float | None = None,
    Z_B: float | None = None,
    cfg: CalibConfig | None = None,
    diagnostics: Device90Diagnostics | None = None,
) -> StereoCalibrationResult:
    """中轴 90° 装置的外参求解（不需要两路共视，也不需要同框图）。

    Parameters
    ----------
    corners_A, corners_B : 每项是一帧角点（`(N,2)`/`(N,1,2)`）。`_A` 是相机 A
        拍到正对 A 的板 A；`_B` 是相机 B 拍到正对 B 的板 B（板 A 绕中轴转 90°）。
        多帧时用 `average_T` 聚合（要求每帧描述**同一物理摆放**）。
    K1,D1 / K2,D2 : 两路内参（**必须已知**）。
    spec : 板规格。
    axis, angle_deg : 装置中轴与旋转角（默认 y / 90°）。
    origin_shift_mm : A 段机械原点沿棋盘底线到 B 段机械原点的偏移（mm，
        沿板 A 系 +x，向右为正、向左为负；默认 0 退化为旧纯旋转模型）。
    Z_A, Z_B : 可选的板中心深度（米）。给出则覆盖 solvePnP 的 z 分量；None 用
        solvePnP 反解。它们**只影响平移**，不影响 `T_AB`（纯旋转）。
    diagnostics : 传入一个 `Device90Diagnostics` 实例可拿到中间量（原地填充）。

    Returns
    -------
    StereoCalibrationResult，`rectification="none_raw"`、`stereo_mode="angled"`，
    `P1=K1[I|0]`、`P2=K2[R|T]`，可直接喂
    `stereo/angled_geometry.py::triangulate_pixels`。

    装反检测的灵敏度边界：合成装置实测，axis 装错只让基线模长偏约 7.8%，
    angle 反向偏约 16.9%，因此调用方必须：
      (a) 传 `expected_baseline_mm`（机械尺寸，强烈建议卷尺实测）；
      (b) 把 `cfg.baseline_tolerance` 设到 0.05 量级；
    默认 0.20 会漏掉这两种装错。
    """
    spec = spec or BoardSpec()
    cfg = cfg or CalibConfig()
    diag = diagnostics if diagnostics is not None else Device90Diagnostics()

    list_a = list(corners_A) if isinstance(corners_A, (list, tuple)) else [corners_A]
    list_b = list(corners_B) if isinstance(corners_B, (list, tuple)) else [corners_B]
    if not list_a or not list_b:
        raise Device90CalibError("至少需要各一张 A/B 板观测")

    objc, c_board = _center_object_points(spec)
    T_AB = T_AB_matrix(axis, angle_deg, origin_shift_mm)

    # Z_A/Z_B 只允许单帧覆盖（多帧时每帧深度可能不同，标量含义不明）
    if (Z_A is not None or Z_B is not None) and (len(list_a) != 1 or len(list_b) != 1):
        raise Device90CalibError(
            "Z_A/Z_B 是标量深度，只在 A、B 各 1 帧时可用；多帧请分别用列表或设 None")

    K1, D1, K2, D2 = _coerce_intrinsics(K1, D1, K2, D2)

    ta_list, tb_list = [], []
    rms_a, rms_b = [], []
    for i, ca in enumerate(list_a):
        pts = _as_corners(ca, spec, f"corners_A[{i}]")
        Ta, r = _pnp_center(pts, K1, D1, objc)
        ta_list.append(Ta); rms_a.append(r)
    for j, cb in enumerate(list_b):
        pts = _as_corners(cb, spec, f"corners_B[{j}]")
        Tb, r = _pnp_center(pts, K2, D2, objc)
        tb_list.append(Tb); rms_b.append(r)

    # 单帧：可选 Z 覆盖（Z 是板中心深度 = t 的 z 分量；板在相机前方 z>0）
    if Z_A is not None:
        try:
            z_a = float(Z_A)
        except (TypeError, ValueError):
            raise Device90CalibError(f"Z_A={Z_A!r} 必须是正深度（米）") from None
        if not (math.isfinite(z_a) and z_a > 0):
            raise Device90CalibError(f"Z_A={Z_A} 必须是正深度（米）")
        ta_list[0] = ta_list[0].copy()
        ta_list[0][2, 3] = z_a
    if Z_B is not None:
        try:
            z_b = float(Z_B)
        except (TypeError, ValueError):
            raise Device90CalibError(f"Z_B={Z_B!r} 必须是正深度（米）") from None
        if not (math.isfinite(z_b) and z_b > 0):
            raise Device90CalibError(f"Z_B={Z_B} 必须是正深度（米）")
        tb_list[0] = tb_list[0].copy()
        tb_list[0][2, 3] = z_b

    # ---- 逐帧链 + 聚合 ----
    samples: list[np.ndarray] = []
    for Ta in ta_list:
        for Tb in tb_list:
            samples.append(relative_pose.compose(Tb, T_AB, relative_pose.invert(Ta)))
    T_mean, agg = relative_pose.average_T(samples)
    R = T_mean[:3, :3].copy()
    T = T_mean[:3, 3].reshape(3, 1).copy()

    # ---- 诊断 ----
    Ta0, Tb0 = ta_list[0], tb_list[0]
    diag.Q_A = Ta0[:3, 3].copy()
    diag.Q_B = Tb0[:3, 3].copy()
    diag.Z_A = float(Ta0[2, 3])
    diag.Z_B = float(Tb0[2, 3])
    diag.roll_A_deg = _roll_deg_y(Ta0[:3, :3])
    diag.roll_B_deg = _roll_deg_y(Tb0[:3, :3])
    diag.rms_A_px = float(np.mean(rms_a))
    diag.rms_B_px = float(np.mean(rms_b))
    diag.n_A, diag.n_B = len(ta_list), len(tb_list)

    res = StereoCalibrationResult(
        image_size=image_size, board_desc=spec.describe(),
        n_pairs_in=len(samples), n_pairs_used=len(samples), method="device90",
        stereo_mode="angled",
        K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T,
        rectification="none_raw",
    )
    res.E, res.F = _essential_fundamental(K1, K2, R, T)
    res.R1 = res.R2 = np.eye(3)
    res.P1 = K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    res.P2 = K2 @ np.hstack([R, T])
    res.Q = None
    res.roi1 = res.roi2 = ()
    res.epipolar_rms = res.epipolar_max = float("nan")
    res.rms = float("nan")
    res.err_left = diag.rms_A_px
    res.err_right = diag.rms_B_px
    res.baseline_mm = float(np.linalg.norm(T)) * 1000.0
    res.board_area_l = _board_area_fraction(
        [np.asarray(c).reshape(-1, 2) for c in list_a], image_size)
    res.board_area_r = _board_area_fraction(
        [np.asarray(c).reshape(-1, 2) for c in list_b], image_size)
    res.std1 = res.std2 = None
    res.T_AB = T_AB.copy()
    res.n_views_left, res.n_views_right = len(ta_list), len(tb_list)
    res.consistency = {
        "n": int(agg["n"]),
        "used": int(agg["used"]),
        "n_outliers": int(agg["n_outliers"]),
        "rot_max_deg": float(agg.get("rot_spread_deg", 0.0)),
        "trans_max_mm": float(agg.get("trans_spread_mm", 0.0)),
        "baseline_mm": res.baseline_mm,
        "origin_shift_mm": float(origin_shift_mm),
        "used_aggregate": bool(int(agg["n"]) >= 2),
    }

    warns: list[str] = []
    if not (np.isfinite(diag.rms_A_px) and np.isfinite(diag.rms_B_px)
            and diag.rms_A_px <= cfg.ok_rms and diag.rms_B_px <= cfg.ok_rms):
        warns.append(
            f"两板 solvePnP 残差偏大（A {diag.rms_A_px:.2f} px / B {diag.rms_B_px:.2f} px）"
            f"—— 内参不准、板没正对，或角点顺序错")
    # roll 诊断：装置要求板正对各自相机，roll 应接近 0°
    for tag, roll in (("A", diag.roll_A_deg), ("B", diag.roll_B_deg)):
        # _roll_deg_y 已把角度折到 (-90, 90]，180° 与 0° 等价，无需再单独判
        deg_off = abs(roll)
        if np.isfinite(roll) and deg_off > 5.0:
            warns.append(
                f"板 {tag} 的滚转 {roll:.1f}° 明显偏离 0°：板可能没有严格正对"
                f"相机；严格链仍成立，但若改用解析 Z 反解会失准")
    baseline_bad = False
    baseline_msg = ""
    if cfg.expected_baseline_mm:
        rel = abs(res.baseline_mm - cfg.expected_baseline_mm) / cfg.expected_baseline_mm
        if rel > cfg.baseline_tolerance:
            baseline_bad = True
            baseline_msg = (
                f"基线 {res.baseline_mm:.1f} mm 与预期 {cfg.expected_baseline_mm:.1f} mm "
                f"相差 {rel * 100:.0f}%，疑似 axis/angle 与装置不符或 A/B 接反")
            warns.append(baseline_msg)

    ok = bool(np.isfinite(diag.rms_A_px) and np.isfinite(diag.rms_B_px)
              and diag.rms_A_px <= cfg.ok_rms and diag.rms_B_px <= cfg.ok_rms
              and np.all(np.isfinite(R)) and np.all(np.isfinite(T)))
    if ok and baseline_bad:
        # 板正对时角点残差照样很小，装错 axis/angle 只会让基线的**量级**错。
        # expected_baseline_mm 是现场唯一能自动发现这件事的信号 -> 强制降级。
        res.ok = False
        res.grade = "不可用"
        res.verdict = ("不可用 —— " + baseline_msg +
                       "；请先用卷尺核对基线再重拍（板正对时残差看不出这个错）")
    elif ok:
        good = (diag.rms_A_px <= cfg.good_rms and diag.rms_B_px <= cfg.good_rms)
        res.grade = "优秀" if good else "可用"
        res.ok = True
        res.verdict = ("优秀 —— 中轴 90° 链式外参，两板拟合自洽" if good
                       else "可用 —— 中轴 90° 链式外参已解出；两板残差只到「可用」档")
    else:
        res.grade = "不可用"
        res.ok = False
        res.verdict = ("不可用 —— 中轴 90° 链式外参不可信：两板 solvePnP 残差超门限或"
                       "结果含非有限值；先查内参/角点顺序/板是否正对")
    res.warnings = warns
    res.cv = {"skipped": "device90 不需要共视，无 joint 式交叉验证"}
    res.suggestions = [
        "P1/P2 是 none_raw（未做极线校正）；三角测量可直接用 "
        "stereo/angled_geometry.py::triangulate_pixels，但依赖极线水平/视差的方法不适用。",
        "axis/angle 必须与装置实际中轴/转向一致；装错会给出基线量级明显不对的'好看'解，"
        "请用卷尺核对基线。",
    ]
    diag.notes = warns
    return res


# --------------------------------------------------------------------------
# schema 2：固定步距逐张采集的逐站求解（2026-12-06）
#
# 设计依据见 `docs/planbooks/2026-12-06_中轴90度固定步距逐张采集_实施规格.md` §7。
# 关键不变量：
#   * 每个站位的刚体链 `T_{C_B←C_A}(k) = T_camB_B(k) · T_AB · inv(T_camA_A(k))`
#     描述**同一台固定相机对**，所以不同 `k` 应给同一套外参；
#   * 旋转 `R_k = R_Bk · R_AB · R_Ak^T` 只依赖两路姿态，与板中心的**平移/原点歧义无关**，
#     因此 full_board 与 partial_subgrid 对旋转的贡献同等可信；
#   * 平移 `t_k = Q_Bk − R·Q_Ak` 需要**两侧都是 full_board** 才有确定的板中心 `Q`；
#     partial_subgrid 只作为旋转证据与步距差分验证，**不作平移锚点**。
# --------------------------------------------------------------------------

#: 少于这个不同站位数无法验证步距与移动方向，直接拒收（§7.2）。
_MIN_STATIONS = 2

#: 相邻站位位移方向与平均方向的夹角门限（度），超过判“导向轴方向不一致”。
_MOTION_DIR_TOL_DEG = 25.0


def _check_camera_matrices(K1, K2, D1, D2) -> None:
    """内参/畸变必须是有限且可逆的 3x3 内参；否则给出点名的 Device90CalibError。"""
    for tag, arr in (("K1", K1), ("K2", K2)):
        a = np.asarray(arr, np.float64)
        if a.shape != (3, 3) or not np.all(np.isfinite(a)):
            raise Device90CalibError(f"{tag} 必须是有限的 3x3 内参矩阵，实际 {a.shape}")
        if abs(float(np.linalg.det(a))) <= 1e-12:
            raise Device90CalibError(f"{tag} 奇异（det≈0），无法用于 PnP/投影")
    for tag, arr in (("D1", D1), ("D2", D2)):
        a = np.asarray(arr, np.float64).ravel()
        if a.size == 0 or not np.all(np.isfinite(a)):
            raise Device90CalibError(f"{tag} 畸变系数为空或含 NaN/Inf")


def _coerce_intrinsics(K1, D1, K2, D2):
    """把内参/畸变收成 float64 数组并校验；任何解析失败都包成 Device90CalibError。"""
    try:
        K1a = np.asarray(K1, dtype=np.float64).reshape(3, 3)
        K2a = np.asarray(K2, dtype=np.float64).reshape(3, 3)
    except (TypeError, ValueError):
        raise Device90CalibError("K1/K2 必须是有限的 3x3 内参矩阵") from None
    try:
        D1a = np.asarray(D1, dtype=np.float64).ravel() if D1 is not None else np.zeros(5)
        D2a = np.asarray(D2, dtype=np.float64).ravel() if D2 is not None else np.zeros(5)
    except (TypeError, ValueError):
        raise Device90CalibError("D1/D2 畸变系数无法解析为数值") from None
    _check_camera_matrices(K1a, K2a, D1a, D2a)
    return K1a, D1a, K2a, D2a


def _canonical_corners(corners, cols: int, rows: int) -> np.ndarray:
    """把整板角点重排成 `BoardSpec.object_points()` 的顺序（x 向右、y 向下）。

    `findChessboardCornersSB` 返回的角点可能是整体反序（取决于棋盘起始色），
    直接喂 `solvePnP` 会得到差 180° 的位姿。这里按几何方向校正。
    """
    raw = np.asarray(corners, np.float64)
    if raw.size != 2 * cols * rows or not np.all(np.isfinite(raw)):
        raise Device90CalibError(
            f"整板角点数量/数值不合法：需要 {cols}x{rows}={cols * rows} 个有限点，"
            f"实际 shape={raw.shape}")
    g = raw.reshape(rows, cols, 2).copy()
    if g[0, -1, 0] - g[0, 0, 0] < 0.0:      # 行内 x 向左 -> 翻列
        g = g[:, ::-1]
    if g[-1, 0, 1] - g[0, 0, 1] < 0.0:      # 行间 y 向上 -> 翻行
        g = g[::-1]
    return g.reshape(-1, 2)


@dataclass
class Device90BoardObservation:
    """一帧的检测结果：整板或局部（满屏无白边）降级。"""

    detection_mode: str = "none"            # "full_board" | "partial_subgrid" | "none"
    corners: np.ndarray | None = None       # (N,2) float64
    obj_points: np.ndarray | None = None    # (N,3) float64，PnP 用（中心原点或居中子格网）
    has_center_origin: bool = False         # True=obj 原点就是物理板中心
    corner_count: int = 0
    grid_shape: tuple[int, int] | None = None
    note: str = ""                          # 检测路径/失败原因（排障日志用）

    @property
    def found(self) -> bool:
        return self.detection_mode in ("full_board", "partial_subgrid")


def _validate_saddle_lattice(ij: np.ndarray, uv: np.ndarray) -> bool:
    """局部鞍点格网的几何安全校验：不允许退化/折叠/歪斜误检放行。

    校验四件事：
    1. 两个坐标方向都至少跨一格（纯一维点串不能用于 PnP）；
    2. 索引 (i, j) 唯一，相邻格（至少一个 2x2 单元）步长非零；
    3. 所有 2x2 单元的叉积方向一致（不发生镜面/折叠），相邻步长不突变；
    4. 单应拟合残差不超过中位格距的 0.35（中位）/1.0（最大），容纳强透视与畸变。
    """
    try:
        ij_a = np.asarray(ij, np.float64)
        uv_a = np.asarray(uv, np.float64)
    except (TypeError, ValueError):
        return False
    if (ij_a.ndim != 2 or ij_a.shape[1] != 2 or uv_a.shape != ij_a.shape
            or len(ij_a) < 4
            or not (np.all(np.isfinite(ij_a)) and np.all(np.isfinite(uv_a)))):
        return False
    try:
        ij_i = np.rint(ij_a).astype(np.int64)
    except (ValueError, OverflowError):
        return False
    if not np.allclose(ij_a, ij_i.astype(np.float64), atol=1e-6):
        return False
    if len(np.unique(ij_i, axis=0)) != len(ij_i):
        return False
    span_i = int(ij_i[:, 0].max() - ij_i[:, 0].min())
    span_j = int(ij_i[:, 1].max() - ij_i[:, 1].min())
    if span_i < 1 or span_j < 1:
        return False
    index = {(int(a), int(b)): n for n, (a, b) in enumerate(ij_i)}
    steps: list[float] = []
    cross_sign = 0
    for (a, b), n in index.items():
        if (a + 1, b) not in index or (a, b + 1) not in index:
            continue
        p0 = uv_a[n]
        d1 = uv_a[index[(a + 1, b)]] - p0
        d2 = uv_a[index[(a, b + 1)]] - p0
        s1 = float(np.linalg.norm(d1))
        s2 = float(np.linalg.norm(d2))
        if s1 <= 1e-6 or s2 <= 1e-6:
            return False
        cross = float(d1[0] * d2[1] - d1[1] * d2[0])
        if abs(cross) <= 1e-6 * s1 * s2:
            return False
        sign = 1 if cross > 0 else -1
        if cross_sign == 0:
            cross_sign = sign
        elif sign != cross_sign:
            return False
        steps.extend([s1, s2])
    if not steps:
        return False
    med = float(np.median(steps))
    if med <= 1e-6:
        return False
    if max(steps) / med > 4.0 or min(steps) / med < 0.25:
        return False
    try:
        H, _ = cv2.findHomography(ij_a, uv_a, 0)
    except cv2.error:
        return False
    if H is None or not bool(np.all(np.isfinite(H))):
        return False
    ph = np.concatenate([ij_a, np.ones((len(ij_a), 1), np.float64)], axis=1) @ H.T
    den = ph[:, 2]
    if bool(np.any(np.abs(den) < 1e-12)):
        return False
    proj = ph[:, :2] / den[:, None]
    err = np.linalg.norm(proj - uv_a, axis=1)
    if not bool(np.all(np.isfinite(err))):
        return False
    if float(np.median(err)) > 0.35 * med or float(err.max()) > 1.0 * med:
        return False
    return True


def _maybe_refine_saddle_uv(
    original_gray: np.ndarray,
    ij: np.ndarray,
    uv: np.ndarray,
) -> tuple[np.ndarray, str]:
    """增强图上检出的鞍点格网在可能时回到原图做亚像素精修。

    只有原图棋盘区域动态范围足够（无大面积过曝/截断）才回原图；否则保留
    增强图上 `detect_saddle_lattice` 已做的 cornerSubPix 亚像素结果。精修后
    位移超过 0.35 格或格网校验不过就回退，绝不接受歪掉的角点。
    """
    pts = np.asarray(uv, np.float64).reshape(-1, 1, 2)
    if (not isinstance(original_gray, np.ndarray)
            or original_gray.dtype != np.uint8 or original_gray.ndim != 2
            or pts.size == 0):
        return np.asarray(uv, np.float64), ""
    try:
        x, y, w, h = cv2.boundingRect(pts.reshape(-1, 2).astype(np.int32))
        x0, y0 = max(0, x), max(0, y)
        x1 = min(original_gray.shape[1], x + w)
        y1 = min(original_gray.shape[0], y + h)
        roi = original_gray[y0:y1, x0:x1]
        if roi.size < 100:
            return np.asarray(uv, np.float64), ""
        lo, hi = np.percentile(roi, [1.0, 99.0])
        clipped = float(np.mean((roi <= 2) | (roi >= 253)))
        if float(hi) - float(lo) < 32.0 or clipped >= 0.5:
            return np.asarray(uv, np.float64), ""
    except (cv2.error, ValueError, TypeError):
        return np.asarray(uv, np.float64), ""
    ij_i = np.rint(np.asarray(ij, np.float64)).astype(np.int64)
    index = {(int(a), int(b)): n for n, (a, b) in enumerate(ij_i)}
    steps: list[float] = []
    for (a, b), n in index.items():
        for nb in ((a + 1, b), (a, b + 1)):
            if nb in index:
                steps.append(float(np.linalg.norm(pts[index[nb], 0] - pts[n, 0])))
    if not steps:
        return np.asarray(uv, np.float64), ""
    step = float(np.median(steps))
    if step <= 0.0:
        return np.asarray(uv, np.float64), ""
    win = int(np.clip(round(step * 0.25), 3, 7))
    try:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4)
        refined = cv2.cornerSubPix(original_gray, pts.copy(), (win, win),
                                   (-1, -1), criteria)
    except cv2.error:
        return np.asarray(uv, np.float64), ""
    if (refined is None or refined.shape != pts.shape
            or not bool(np.all(np.isfinite(refined)))):
        return np.asarray(uv, np.float64), ""
    move = float(np.max(np.linalg.norm(
        refined.reshape(-1, 2) - pts.reshape(-1, 2), axis=1)))
    if move > 0.35 * step:
        return np.asarray(uv, np.float64), ""
    refined_2d = refined.reshape(-1, 2)
    if not _validate_saddle_lattice(ij_i, refined_2d):
        return np.asarray(uv, np.float64), ""
    return refined_2d, "原图精修"


def _saddle_observation(
    ij_raw, uv_raw, spec: BoardSpec, note: str,
) -> Device90BoardObservation | None:
    """把 `detect_saddle_lattice` 的结果做安全校验并封装成观测。"""
    try:
        ij = np.asarray(ij_raw, dtype=np.float64)
        uv = np.asarray(uv_raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if (ij.ndim != 2 or ij.shape[1] != 2 or uv.shape != ij.shape
            or ij.shape[0] < 4
            or not (np.all(np.isfinite(ij)) and np.all(np.isfinite(uv)))):
        return None
    if not _validate_saddle_lattice(ij, uv):
        return None
    s = spec.square_mm / 1000.0
    obj_xy = (ij - ij.mean(axis=0)) * s
    obj = np.hstack([obj_xy, np.zeros((len(obj_xy), 1), dtype=np.float64)])
    gi = int(ij[:, 0].max() - ij[:, 0].min()) + 1
    gj = int(ij[:, 1].max() - ij[:, 1].min()) + 1
    return Device90BoardObservation(
        detection_mode="partial_subgrid", corners=uv,
        obj_points=obj, has_center_origin=False, corner_count=int(len(uv)),
        grid_shape=(gj, gi), note=note,
    )


def detect_device90_board(gray: np.ndarray, spec: BoardSpec) -> Device90BoardObservation:
    """检出一帧标定板：先整板（SB，含亮度/对比度增强回退），
    失败自动降级满屏无白边鞍点格网（原图失败时也走增强回退）。

    返回 ``Device90BoardObservation``；整板失败且局部也失败时
    ``detection_mode == "none"``（**不抛**，由调用方决定拒收）。
    """
    if gray is None or not isinstance(gray, np.ndarray) or gray.size == 0:
        return Device90BoardObservation()
    if gray.ndim == 3:
        if gray.shape[2] not in (1, 3, 4):
            return Device90BoardObservation()
        try:
            if gray.shape[2] == 1:
                gray = gray[:, :, 0]
            elif gray.shape[2] == 3:
                gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
            else:
                gray = cv2.cvtColor(gray, cv2.COLOR_BGRA2GRAY)
        except cv2.error:
            return Device90BoardObservation()
    elif gray.ndim != 2:
        return Device90BoardObservation()
    if gray.size == 0:
        return Device90BoardObservation()
    try:
        if np.issubdtype(gray.dtype, np.floating):
            if not np.all(np.isfinite(gray)):
                return Device90BoardObservation()
            # 有限浮点图按 8 位处理，避免 cv2 检测器对 float 输入抛断言。
            float_gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            gray = float_gray
        elif gray.dtype != np.uint8:
            if np.issubdtype(gray.dtype, np.complexfloating) or gray.dtype == object:
                return Device90BoardObservation()
            gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    except (cv2.error, TypeError, ValueError):
        return Device90BoardObservation()

    # ---- 1. 整板（findChessboardCornersSB，需四周留白；detect_board 内部
    #          原图直检成功时零额外开销，失败才走亮度/对比度增强回退）----
    full_fail_note = "整板未检出"
    try:
        obs = detect_board(gray, spec, exhaustive=True)
    except cv2.error:
        obs = None
    if obs is not None and obs.found and obs.corners is not None:
        try:
            corners = _canonical_corners(obs.corners.reshape(-1, 2),
                                         spec.cols, spec.rows)
            objc, _ = _center_object_points(spec)
            return Device90BoardObservation(
                detection_mode="full_board", corners=corners, obj_points=objc,
                has_center_origin=True, corner_count=int(corners.shape[0]),
                grid_shape=(spec.rows, spec.cols),
                note=str(getattr(obs, "note", "") or ""),
            )
        except Device90CalibError as exc:
            full_fail_note = f"整板角点非法（{exc}）"
    elif obs is not None and getattr(obs, "note", ""):
        full_fail_note = str(obs.note)

    # ---- 2. 局部降级：满屏无白边 X 型鞍点 2D 整数格网 ----
    attempts: list[tuple[str, np.ndarray, bool]] = [("原图", gray, False)]
    for name, enh in _iter_enhancements(gray):
        attempts.append((name, enh, True))
    last_err = ""
    for name, img, is_enhanced in attempts:
        try:
            ij_raw, uv_raw = detect_saddle_lattice(img)
        except (ValueError, cv2.error, TypeError) as exc:
            last_err = str(exc)
            continue
        # 几何一致性校验：不允许歪斜/折叠格网或纯点串冒充有效局部板
        try:
            ij_f = np.asarray(ij_raw, dtype=np.float64)
            uv_f = np.asarray(uv_raw, dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if not _validate_saddle_lattice(ij_f, uv_f):
            last_err = "鞍点格网几何校验未通过（拓扑/单应不一致）"
            continue
        uv_use = uv_f
        how = "亚像素"
        if is_enhanced:
            uv_use, ref_label = _maybe_refine_saddle_uv(gray, ij_f, uv_f)
            if ref_label:
                how = ref_label
            note = f"{full_fail_note}；{name} 增强后检出局部鞍点格网（{how}）"
        else:
            note = f"{full_fail_note}；原图局部鞍点格网检出（{how}）"
        out = _saddle_observation(ij_raw, uv_use, spec, note)
        if out is not None:
            return out
    return Device90BoardObservation(
        note=f"{full_fail_note}；局部鞍点格网也未检出"
             + (f"（{last_err[:80]}）" if last_err else ""))


def _pnp_pose(obj: np.ndarray, pts: np.ndarray, K: np.ndarray, D: np.ndarray,
              tag: str) -> tuple[np.ndarray, float]:
    """对**任意中心化物体点**做 solvePnP，返回 `(T, rms_px)`。"""
    try:
        obj = np.asarray(obj, dtype=np.float64)
        pts_arr = np.asarray(pts, dtype=np.float64)
    except (TypeError, ValueError):
        raise Device90CalibError(f"{tag}: 物体点或角点无法解析为数值") from None
    if pts_arr.ndim == 0 or pts_arr.size == 0 or pts_arr.size % 2 != 0:
        raise Device90CalibError(f"{tag}: 角点为空或形状非法（shape={pts_arr.shape}）")
    try:
        pts = pts_arr.reshape(-1, 2)
    except ValueError:
        raise Device90CalibError(f"{tag}: 角点形状非法（shape={pts_arr.shape}）") from None
    if obj.ndim != 2 or obj.shape[1] != 3:
        raise Device90CalibError(f"{tag}: 物体点应为 (N,3)，实际 {obj.shape}")
    if obj.shape[0] != pts.shape[0]:
        raise Device90CalibError(f"{tag}: 物体点 {obj.shape} 与角点 {pts.shape} 不对应")
    if obj.shape[0] < 4:
        raise Device90CalibError(f"{tag}: 只有 {obj.shape[0]} 个点，至少需要 4 个才能解位姿")
    if not (np.all(np.isfinite(obj)) and np.all(np.isfinite(pts))):
        raise Device90CalibError(f"{tag}: 物体点或角点含 NaN/inf")
    Ka = np.asarray(K, np.float64)
    Da = np.asarray(D, np.float64).ravel()
    if not (np.all(np.isfinite(Ka)) and np.all(np.isfinite(Da))):
        raise Device90CalibError(f"{tag}: 内参 K/D 含 NaN/inf")
    try:
        ok, rvec, tvec = cv2.solvePnP(
            obj, pts.reshape(-1, 1, 2), Ka, Da, flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error as exc:
        head = (str(exc).splitlines() or [""])[0][:120]
        raise Device90CalibError(f"{tag}: solvePnP 抛错（{head}）") from exc
    if not ok:
        raise Device90CalibError(f"{tag}: solvePnP 失败（角点与物体点不匹配）")
    R, _ = cv2.Rodrigues(rvec)
    T = relative_pose.rt_to_T(R, np.asarray(tvec, np.float64).ravel())
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(T))):
        raise Device90CalibError(f"{tag}: solvePnP 给出非有限位姿（NaN/inf）")
    proj, _ = cv2.projectPoints(obj, rvec, tvec, Ka, Da)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts) ** 2, axis=1))))
    if not np.isfinite(rms):
        raise Device90CalibError(f"{tag}: solvePnP 残差非有限（NaN/inf）")
    return T, rms


@dataclass
class Device90StationObservation:
    """一个机械站位的 A/B 两路观测（已检测）。"""

    position_index: int
    offset_mm: float
    A: Device90BoardObservation
    B: Device90BoardObservation


def _robust_rotation(rotations: list[np.ndarray]) -> tuple[np.ndarray, dict]:
    """对若干旋转矩阵做 SE(3) 鲁棒平均（复用 `relative_pose.average_T` 的旋转路径）。"""
    Ts = [relative_pose.rt_to_T(R, np.zeros(3)) for R in rotations]
    T_mean, agg = relative_pose.average_T(Ts)
    return T_mean[:3, :3].copy(), agg


def solve_device90_sequence(
    stations,
    K1, D1, K2, D2,
    spec: BoardSpec | None = None,
    image_size: tuple[int, int] = (0, 0),
    *,
    axis: str = "y",
    angle_deg: float = 90.0,
    origin_shift_mm: float = 0.0,
    rail_mode: str = "perpendicular_back",
    cfg: CalibConfig | None = None,
) -> StereoCalibrationResult:
    """中轴 90° 装置**逐站序列**外参求解（schema 2 数据契约）。

    与 :func:`solve_device90` 的区别：输入是**多个不同机械站位**（每个站 A/B 各一帧，
    板沿导向轴平移 ``k·step_mm``），而不是"同一物理摆放的多张"。绝不把不同站位
    直接送进 `average_T` 当同一位姿，也绝不只挑一张丢掉步距数据。

    Parameters
    ----------
    stations : `Device90StationObservation` 列表（不同 `position_index`）。
    K1,D1 / K2,D2 : 两路内参（**必须已知**）。
    spec : 板规格。
    axis, angle_deg : 装置中轴与旋转角。
    origin_shift_mm : A 段机械原点沿棋盘底线（板 A 系 +x，右正左负）到
        B 段机械原点的偏移（mm）。
    rail_mode : ``"perpendicular_back"``（A/B 各自沿相机法向后移，默认）或
        ``"shared"``（旧共轨模型，向后兼容）。
    cfg : `CalibConfig`（`expected_baseline_mm` 是装反/尺度错的唯一自动信号）。

    Returns
    -------
    StereoCalibrationResult，`stereo_mode="angled"`、`rectification="none_raw"`；
    逐站诊断在 `res.consistency`（含 `partial_board_origin_uncertainty`）。
    """
    spec = spec or BoardSpec()
    cfg = cfg or CalibConfig()
    if rail_mode not in ("perpendicular_back", "shared"):
        raise Device90CalibError(
            f"rail_mode 只能是 'perpendicular_back' 或 'shared'，收到 {rail_mode!r}")
    if isinstance(origin_shift_mm, bool):
        raise Device90CalibError(f"origin_shift_mm 非法：{origin_shift_mm!r}")
    try:
        shift_mm = float(origin_shift_mm)
    except (TypeError, ValueError):
        raise Device90CalibError(
            f"origin_shift_mm 必须是有限数字，收到 {origin_shift_mm!r}") from None
    if not math.isfinite(shift_mm):
        raise Device90CalibError(
            f"origin_shift_mm 必须是有限数字，收到 {origin_shift_mm!r}")

    if not stations:
        raise Device90CalibError("没有可用的站位观测")
    if len(stations) < _MIN_STATIONS:
        raise Device90CalibError(
            f"至少需要 {_MIN_STATIONS} 个不同站位的有效配对，实际 {len(stations)} 个"
            f"—— 单站无法验证步距与移动方向一致")

    seen: set[int] = set()
    for s in stations:
        k_raw = getattr(s, "position_index", None)
        if isinstance(k_raw, bool) or not isinstance(k_raw, (int, np.integer)):
            raise Device90CalibError(
                f"站位 position_index 必须是整数，收到 {k_raw!r}")
        k_idx = int(k_raw)
        if k_idx in seen:
            raise Device90CalibError(f"position_index={k_idx} 重复")
        seen.add(k_idx)
        if getattr(s, "A", None) is None or getattr(s, "B", None) is None:
            raise Device90CalibError(f"站位 k={k_idx} 缺少 A 或 B 观测")
        offset_raw = getattr(s, "offset_mm", None)
        if isinstance(offset_raw, bool) or offset_raw is None:
            raise Device90CalibError(
                f"站位 k={k_idx} 的 offset_mm 非法（{offset_raw!r}）")
        try:
            offset_val = float(offset_raw)
        except (TypeError, ValueError):
            raise Device90CalibError(
                f"站位 k={k_idx} 的 offset_mm 非法（{offset_raw!r}）") from None
        if not math.isfinite(offset_val):
            raise Device90CalibError(
                f"站位 k={k_idx} 的 offset_mm 非有限（{offset_raw!r}）")

    K1, D1, K2, D2 = _coerce_intrinsics(K1, D1, K2, D2)

    T_AB = T_AB_matrix(axis, angle_deg, shift_mm)
    t_AB = T_AB[:3, 3]

    # ---- 逐站解两路位姿 ----
    poses: list[dict] = []
    for s in stations:
        for tag, side_obs, K, D in (("A", s.A, K1, D1), ("B", s.B, K2, D2)):
            if not side_obs.found or side_obs.corners is None or side_obs.obj_points is None:
                raise Device90CalibError(
                    f"站位 k={s.position_index} 的 {tag} 段没有有效检测"
                    f"（detection_mode={side_obs.detection_mode}）")
        Ta, rms_a = _pnp_pose(s.A.obj_points, s.A.corners, K1, D1, f"k={s.position_index}/A")
        Tb, rms_b = _pnp_pose(s.B.obj_points, s.B.corners, K2, D2, f"k={s.position_index}/B")
        poses.append({
            "k": int(s.position_index), "offset_mm": float(s.offset_mm),
            "Ta": Ta, "Tb": Tb, "rms_a": rms_a, "rms_b": rms_b,
            "mode_a": s.A.detection_mode, "mode_b": s.B.detection_mode,
            "note_a": str(getattr(s.A, "note", "") or ""),
            "note_b": str(getattr(s.B, "note", "") or ""),
            "full_a": s.A.has_center_origin, "full_b": s.B.has_center_origin,
        })

    # ---- 旋转：所有站位等权（与平移/原点歧义无关）----
    R_ks = [relative_pose.compose(p["Tb"], T_AB, relative_pose.invert(p["Ta"]))[:3, :3]
            for p in poses]
    R, rot_agg = _robust_rotation(R_ks)

    # ---- 平移：只在“两侧都整板”的锚定站上解 ----
    # 机械模型：A/B 沿各自相机法向向后移 k·Δd，因此先把每站板位姿还原到
    # 各自机械原点 k=0（减掉 R_X·(off·e_z)），再链式求外参；旧 shared 共轨
    # 模式保持原平移口径（只补上 T_AB 的平移项）。
    _e_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def _station_origin_t(p: dict) -> np.ndarray:
        Ta, Tb = p["Ta"], p["Tb"]
        Q_A = Ta[:3, 3]
        Q_B = Tb[:3, 3]
        if rail_mode == "perpendicular_back":
            off_m = float(p["offset_mm"]) / 1000.0
            R_A = Ta[:3, :3]
            R_B = Tb[:3, :3]
            Q_A0 = Q_A - R_A @ (off_m * _e_z)
            Q_B0 = Q_B - R_B @ (off_m * _e_z)
        else:
            Q_A0, Q_B0 = Q_A, Q_B
        return Q_B0 - R @ Q_A0 + Tb[:3, :3] @ t_AB

    anchored = [p for p in poses if p["full_a"] and p["full_b"]]
    t_samples: list[np.ndarray] = []
    for p in anchored:
        t_samples.append(_station_origin_t(p))
    if t_samples:
        T_tmp, trans_agg = relative_pose.average_T(
            [relative_pose.rt_to_T(R, t) for t in t_samples])
        T = T_tmp[:3, 3].reshape(3, 1).copy()
    else:
        # 无整板锚：仍给一个“种子点”平移，但显式标记面内原点歧义，绝不自称等于真值。
        # 用最靠近中位的站位的 seed 平移做初值，仅供链路/报告，不进入“可用”判定之外。
        p0 = poses[0]
        T = _station_origin_t(p0).reshape(3, 1).copy()
        trans_agg = {"n": 0, "used": 0, "n_outliers": 0,
                     "rot_spread_deg": 0.0, "trans_spread_mm": float("nan")}

    # ---- 逐站诊断 ----
    rot_dist = [relative_pose.rotation_angle_deg(Rk, R) for Rk in R_ks]
    t_mean_vec = T.ravel()
    station_diag: list[dict] = []
    for p, rd in zip(poses, rot_dist):
        Q_A = p["Ta"][:3, 3]
        Q_B = p["Tb"][:3, 3]
        t_res = None
        if p["full_a"] and p["full_b"]:
            t_res = float(np.linalg.norm(_station_origin_t(p) - t_mean_vec)) * 1000.0
        station_diag.append({
            "position_index": int(p["k"]),
            "offset_mm": float(p["offset_mm"]),
            "detection_mode_a": p["mode_a"],
            "detection_mode_b": p["mode_b"],
            "detection_note_a": p["note_a"],
            "detection_note_b": p["note_b"],
            "rms_a_px": float(p["rms_a"]),
            "rms_b_px": float(p["rms_b"]),
            "rot_spread_deg": float(rd),
            "trans_residual_mm": t_res,
            "board_depth_a_mm": float(Q_A[2]) * 1000.0,
            "board_depth_b_mm": float(Q_B[2]) * 1000.0,
        })

    # ---- 步距差分与导向轴方向诊断（只用两侧都整板的连续锚定站）----
    step_m = None
    step_res_a: list[float] = []
    step_res_b: list[float] = []
    motion_angle_deg = float("nan")
    motion_angle_a_deg = float("nan")
    motion_angle_b_deg = float("nan")
    rail_cross_angle_deg = float("nan")
    adjacent_anchored_pairs = 0

    def _vec_angle_deg(u: np.ndarray, v: np.ndarray) -> float:
        nu = float(np.linalg.norm(u))
        nv = float(np.linalg.norm(v))
        if nu <= 1e-12 or nv <= 1e-12:
            return float("nan")
        c = float(np.dot(u, v)) / (nu * nv)
        return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))

    if len(anchored) >= 2:
        # step_mm 由站位 offset 差分取（应与 session.step_mm 一致）
        ks = sorted(p["k"] for p in anchored)
        offs = {p["k"]: p["offset_mm"] for p in anchored}
        step_deltas = [offs[ks[i + 1]] - offs[ks[i]] for i in range(len(ks) - 1)]
        step_m = float(np.median([abs(d) for d in step_deltas]))
        dA, dB = [], []
        ang_a_list: list[float] = []
        ang_b_list: list[float] = []
        for i in range(len(ks) - 1):
            if ks[i + 1] - ks[i] != 1:
                continue
            adjacent_anchored_pairs += 1
            pa = next(p for p in anchored if p["k"] == ks[i])
            pb = next(p for p in anchored if p["k"] == ks[i + 1])
            vA = pb["Ta"][:3, 3] - pa["Ta"][:3, 3]   # k 递增方向的实际位移
            vB = pb["Tb"][:3, 3] - pa["Tb"][:3, 3]
            if step_m and step_m > 0:
                step_res_a.append(abs(float(np.linalg.norm(vA)) * 1000.0 - step_m))
                step_res_b.append(abs(float(np.linalg.norm(vB)) * 1000.0 - step_m))
            ang_a_list.append(_vec_angle_deg(vA, pa["Ta"][:3, 2]))
            ang_b_list.append(_vec_angle_deg(vB, pb["Tb"][:3, 2]))
            nA = np.linalg.norm(vA)
            nB = np.linalg.norm(vB)
            if nA > 1e-9 and nB > 1e-9:
                dA.append(vA / nA)
                dB.append(vB / nB)
        if ang_a_list and all(np.isfinite(a) for a in ang_a_list):
            motion_angle_a_deg = float(max(ang_a_list))
        if ang_b_list and all(np.isfinite(b) for b in ang_b_list):
            motion_angle_b_deg = float(max(ang_b_list))
        if dA and dB:
            uA = np.mean(dA, axis=0)
            uB = np.mean(dB, axis=0)
            nuA = float(np.linalg.norm(uA))
            nuB = float(np.linalg.norm(uB))
            if nuA > 1e-9 and nuB > 1e-9:
                uA /= nuA
                uB /= nuB
                rail_cross_angle_deg = _vec_angle_deg(uB, R @ uA)

    if rail_mode == "perpendicular_back":
        if (np.isfinite(motion_angle_a_deg)
                and np.isfinite(motion_angle_b_deg)
                and np.isfinite(rail_cross_angle_deg)):
            motion_angle_deg = float(max(
                motion_angle_a_deg,
                motion_angle_b_deg,
                abs(float(rail_cross_angle_deg) - abs(float(angle_deg)))))
    else:
        # 旧 shared 共轨模型：方向判据只比较共轨方向与旋转外参（向后兼容）。
        motion_angle_deg = rail_cross_angle_deg

    # 固定步距长度一致性门限（保守初版，不声称测量精度保证）：
    # max(5 mm, 15% 填写的 step_mm)。两侧所有相邻整板站的残差都不得超过它。
    has_adjacent = adjacent_anchored_pairs >= 1
    step_m_valid = bool(step_m is not None and np.isfinite(step_m) and step_m > 0)
    step_tol_mm = None
    step_max_res_mm = None
    step_has_res = bool(step_res_a and step_res_b)
    if step_m_valid:
        step_tol_mm = max(5.0, 0.15 * float(step_m))
    if step_has_res:
        step_max_res_mm = float(max(step_res_a + step_res_b))
    step_len_ok = bool(step_tol_mm is not None and step_max_res_mm is not None
                       and step_max_res_mm <= step_tol_mm)
    angle_ok = bool(np.isfinite(motion_angle_deg)
                    and motion_angle_deg <= _MOTION_DIR_TOL_DEG)

    # “固定步距已验证”的硬条件：必须存在**相邻**的两站、且两站两侧都是整板锚定，
    # 所有相邻整板站的步距长度残差都在门限内，且导向轴方向夹角不超过
    # _MOTION_DIR_TOL_DEG。只有一站整板锚（其余为局部）时，旋转仍可信，但
    # “多站拟合自洽 / 精度”超出了实际证据，不能给最终 ok/优秀。
    step_verified = bool(
        has_adjacent
        and step_m_valid
        and step_has_res
        and step_len_ok
        and angle_ok)

    # ---- 组装结果（复用 solve_device90 的结果口径）----
    rms_a = float(np.mean([p["rms_a"] for p in poses]))
    rms_b = float(np.mean([p["rms_b"] for p in poses]))
    res = StereoCalibrationResult(
        image_size=image_size, board_desc=spec.describe(),
        n_pairs_in=len(poses), n_pairs_used=len(poses), method="device90_sequence",
        stereo_mode="angled",
        K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T,
        rectification="none_raw",
    )
    res.E, res.F = _essential_fundamental(K1, K2, R, T)
    res.R1 = res.R2 = np.eye(3)
    res.P1 = K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    res.P2 = K2 @ np.hstack([R, T])
    res.Q = None
    res.roi1 = res.roi2 = ()
    res.epipolar_rms = res.epipolar_max = float("nan")
    res.rms = float("nan")
    res.err_left = rms_a
    res.err_right = rms_b
    res.baseline_mm = float(np.linalg.norm(T)) * 1000.0
    res.board_area_l = _board_area_fraction(
        [np.asarray(s.A.corners, np.float64).reshape(-1, 2) for s in stations], image_size)
    res.board_area_r = _board_area_fraction(
        [np.asarray(s.B.corners, np.float64).reshape(-1, 2) for s in stations], image_size)
    res.std1 = res.std2 = None
    res.T_AB = T_AB.copy()
    res.n_views_left = res.n_views_right = len(poses)

    partial_origin = len(anchored) == 0
    trans_spread = trans_agg.get("trans_spread_mm", float("nan"))
    res.consistency = {
        "n_stations": int(len(poses)),
        "n_full_anchored": int(len(anchored)),
        "rot_spread_deg": float(np.max(rot_dist)) if rot_dist else 0.0,
        "trans_spread_mm": (float(trans_spread) if np.isfinite(trans_spread) else None),
        "step_mm": step_m,
        "step_residual_a_mm": step_res_a,
        "step_residual_b_mm": step_res_b,
        "step_tol_mm": (float(step_tol_mm) if step_tol_mm is not None else None),
        "step_max_residual_mm": (float(step_max_res_mm) if step_max_res_mm is not None else None),
        "adjacent_anchored_pairs": int(adjacent_anchored_pairs),
        "step_verified": bool(step_verified),
        "origin_shift_mm": float(shift_mm),
        "rail_mode": str(rail_mode),
        "motion_angle_a_deg": (
            float(motion_angle_a_deg) if np.isfinite(motion_angle_a_deg) else None),
        "motion_angle_b_deg": (
            float(motion_angle_b_deg) if np.isfinite(motion_angle_b_deg) else None),
        "rail_cross_angle_deg": (
            float(rail_cross_angle_deg) if np.isfinite(rail_cross_angle_deg) else None),
        "motion_direction_angle_deg": (
            float(motion_angle_deg) if np.isfinite(motion_angle_deg) else None),
        "partial_board_origin_uncertainty": bool(partial_origin),
        "baseline_mm": res.baseline_mm,
        "stations": station_diag,
    }

    if rail_mode == "perpendicular_back":
        _dir_detail = (
            f"A/B 各沿各自相机后移方向或两导轨夹角与转角 {abs(float(angle_deg)):g}° 不符："
            f"A 偏差 {motion_angle_a_deg:.1f}°，B 偏差 {motion_angle_b_deg:.1f}°，"
            f"两导轨夹角 {rail_cross_angle_deg:.1f}°（综合 {motion_angle_deg:.1f}°）")
    else:
        _dir_detail = (
            f"共轨导向轴方向夹角 {motion_angle_deg:.1f}°：A/B 两路的移动方向与旋转外参不一致，"
            f"疑似旋转轴/角度装反或 A/B 接反")

    warns: list[str] = []
    if not (np.isfinite(rms_a) and np.isfinite(rms_b)
            and rms_a <= cfg.ok_rms and rms_b <= cfg.ok_rms):
        warns.append(
            f"两路 solvePnP 残差偏大（A {rms_a:.2f} px / B {rms_b:.2f} px）"
            f"—— 内参不准、板没正对，或角点顺序错")
    if partial_origin:
        warns.append(
            "序列里没有两侧都整板的锚定站位：平移部分受局部板面内原点歧义限制，"
            "只能作为参考，不能当成确定板中心的真值（partial_board_origin_uncertainty）")
    if not step_verified:
        if not has_adjacent:
            warns.append(
                "固定步距未验证：没有相邻两站两侧都是整板锚定，步距长度残差与导向轴方向"
                "一致性无法计算；当前只保留旋转/预览诊断，请补拍相邻两站两侧整板再判精度"
                "（step_verified=False）")
        elif not step_m_valid:
            warns.append(
                f"固定步距未验证：相邻整板站的 offset_mm 差分为 0 或非有限"
                f"（step_mm={step_m!r}），无法核对实际移动量；请核对 session 的 "
                f"step_mm / offset_mm 后重拍重跑（step_verified=False）")
        elif not step_len_ok:
            warns.append(
                f"实际移动量与填写 Δd 不一致：相邻整板站步距残差最大 "
                f"{step_max_res_mm:.2f} mm 超过门限 {step_tol_mm:.2f} mm"
                f"（A/B 两侧都已核对），说明实际移动量与填写的 step_mm 不符；"
                f"请核对导轨实际步距后重拍（step_verified=False）")
        elif not angle_ok:
            warns.append(
                f"导向轴方向验证未通过：{_dir_detail}，超过门限 "
                f"{_MOTION_DIR_TOL_DEG:.1f}°（step_verified=False）")
        else:
            warns.append(
                "固定步距未验证：步距长度残差与导向轴方向诊断无法给出可用结论，"
                "当前只保留旋转/预览诊断（step_verified=False）")
    baseline_bad = False
    baseline_msg = ""
    if cfg.expected_baseline_mm:
        rel = abs(res.baseline_mm - cfg.expected_baseline_mm) / cfg.expected_baseline_mm
        if rel > cfg.baseline_tolerance:
            baseline_bad = True
            baseline_msg = (
                f"基线 {res.baseline_mm:.1f} mm 与预期 {cfg.expected_baseline_mm:.1f} mm "
                f"相差 {rel * 100:.0f}%，疑似 axis/angle 与装置不符或 A/B 接反")
            warns.append(baseline_msg)

    ok = bool(np.isfinite(rms_a) and np.isfinite(rms_b)
              and rms_a <= cfg.ok_rms and rms_b <= cfg.ok_rms
              and np.all(np.isfinite(R)) and np.all(np.isfinite(T))
              and step_verified)
    if not step_verified:
        # step_verified 已涵盖“无相邻整板锚 / 步距残差超限 / 导向轴夹角超限”三种失败，
        # 这里分别给出不混称的结论。
        res.ok = False
        res.grade = "不可用"
        if not has_adjacent:
            res.verdict = ("不可用 —— 固定步距未验证，补拍相邻两站两侧整板："
                           "当前序列没有相邻两站两侧都整板锚定，步距残差与导向轴方向一致性"
                           "无法计算，仅保留旋转/预览诊断，不宣称精度")
        elif not step_m_valid:
            res.verdict = (
                f"不可用 —— 固定步距未验证：相邻整板站的 offset_mm 差分为 0 或非有限"
                f"（step_mm={step_m!r}），无法核对实际移动量；请核对 session 的 "
                f"step_mm / offset_mm 后重拍重跑")
        elif not step_len_ok:
            res.verdict = (
                f"不可用 —— 实际移动量与填写 Δd 不一致：相邻整板站步距残差最大 "
                f"{step_max_res_mm:.2f} mm > 门限 {step_tol_mm:.2f} mm"
                f"（step_mm={step_m:.2f} mm）；请核对导轨实际步距后重拍，当前不宣称精度")
        elif not angle_ok:
            res.verdict = (
                f"不可用 —— 导向轴方向验证未通过：{_dir_detail}，超过门限 "
                f"{_MOTION_DIR_TOL_DEG:.1f}°")
        else:
            res.verdict = ("不可用 —— 固定步距未验证：步距长度残差与导向轴方向诊断"
                           "无法给出可用结论，仅保留旋转/预览诊断，不宣称精度")
    elif ok and baseline_bad:
        res.ok = False
        res.grade = "不可用"
        res.verdict = ("不可用 —— " + baseline_msg +
                       "；请先用卷尺核对基线再重拍（板正对时残差看不出这个错）")
    elif ok:
        good = (rms_a <= cfg.good_rms and rms_b <= cfg.good_rms)
        res.grade = "优秀" if good else "可用"
        res.ok = True
        res.verdict = (
            "优秀 —— 中轴 90° 逐站链式外参，相邻两站步距与导向轴已验证" if good
            else "可用 —— 中轴 90° 逐站链式外参已解出，相邻两站步距已验证；残差只到「可用」档")
    else:
        res.grade = "不可用"
        res.ok = False
        res.verdict = ("不可用 —— 中轴 90° 逐站外参不可信：残差超门限、"
                       "导向轴方向不一致，或结果含非有限值；先查内参/角点顺序/板是否正对")
    res.warnings = warns
    res.cv = {"skipped": "device90 不需要共视，无 joint 式交叉验证"}
    res.suggestions = [
        "P1/P2 是 none_raw（未做极线校正）；三角测量可直接用 "
        "stereo/angled_geometry.py::triangulate_pixels，但依赖极线水平/视差的方法不适用。",
        "axis/angle 必须与装置实际中轴/转向一致；装错会给出基线量级明显不对的'好看'解，"
        "请用卷尺核对基线。",
        "若诊断里 partial_board_origin_uncertainty=true，请补拍至少一站两侧整板以锚定板中心。",
    ]
    return res


def _rotation_from_two_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """返回把单位向量 `a` 转到 `b` 的最小旋转（Rodrigues）。"""
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    a /= np.linalg.norm(a) + 1e-12
    b /= np.linalg.norm(b) + 1e-12
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        return np.eye(3) if c > 0 else -np.eye(3)
    vx = v / s
    R, _ = cv2.Rodrigues(np.arcsin(np.clip(s, -1.0, 1.0)) * vx.reshape(3, 1))
    return R if c >= 0 else -R


def solve_device90_sequence_from_session(
    session,
    K1, D1, K2, D2,
    spec: BoardSpec | None = None,
    *,
    cfg: CalibConfig | None = None,
    intrinsics_image_size: tuple[int, int] | None = None,
) -> StereoCalibrationResult:
    """读 schema 2 会话、逐站读图检测，再跑 :func:`solve_device90_sequence`。

    ``session`` 是 `Device90Session`（由 `device90_session.load_device90_session` 解析）。
    帧路径相对 ``session.source_path`` 所在目录解析；分辨率与内参尺寸不符抛错。
    ``intrinsics_image_size`` 是内参标定时记录的图像尺寸（若已知），与会话
    ``resolution`` 及实际图像尺寸不一致时抛 `Device90CalibError`。
    """
    import cv2 as _cv2
    from pathlib import Path as _Path

    if session is None:
        raise Device90CalibError("会话不能为空（需要 Device90Session）")
    if spec is None:
        try:
            spec = session.board_spec
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise Device90CalibError(f"会话 board 规格非法：{exc}") from exc
    stages_map = getattr(session, "stages", None)
    if not isinstance(stages_map, dict) or "A" not in stages_map or "B" not in stages_map:
        raise Device90CalibError("会话必须同时含 stages.A 与 stages.B")
    src_path = getattr(session, "source_path", None)
    session_dir = src_path.parent if src_path is not None else _Path(".")

    K1, D1, K2, D2 = _coerce_intrinsics(K1, D1, K2, D2)
    img_size: tuple[int, int] | None = None

    declared = stages_map["A"].resolution or stages_map["B"].resolution
    try:
        indices = list(session.position_indices)
    except (AttributeError, KeyError, TypeError) as exc:
        raise Device90CalibError(f"会话缺少可读取的站位帧：{exc}") from exc
    if not indices:
        raise Device90CalibError(
            "会话没有任何站位帧（A/B 均为空）；请先采集至少 2 个配对站位")

    # 读图 + 尺寸校验保持串行（毫秒级，报错顺序与原实现逐字一致）；
    # 真正的大头是逐帧 detect_device90_board（1920x1080 单帧 SB 约 s 级），
    # 它是帧级独立计算（cv2/鞍点检测都在 C++/原生侧释放 GIL）→ 线程池并行；
    # pool.map 按站位顺序返回，异常也在首个出错站位抛出。
    frames: list[tuple[int, float, np.ndarray, np.ndarray]] = []
    for k in indices:
        try:
            fa = session.frame_of("A", k)
            fb = session.frame_of("B", k)
        except Device90SessionError as exc:
            raise Device90CalibError(f"会话站位不完整：{exc}") from exc
        for tag, f in (("A", fa), ("B", fb)):
            try:
                p = session_dir / f.file
                exists = p.is_file()
            except (TypeError, ValueError, OSError) as exc:
                raise Device90CalibError(
                    f"stage {tag} 站位 k={k} 的帧路径非法：{getattr(f, 'file', None)!r}"
                    f"（{exc}）") from exc
            if not exists:
                raise Device90CalibError(f"stage {tag} 站位 k={k} 的图像不存在：{p}")
        try:
            gray_a = _cv2.imread(str(session_dir / fa.file), _cv2.IMREAD_GRAYSCALE)
            gray_b = _cv2.imread(str(session_dir / fb.file), _cv2.IMREAD_GRAYSCALE)
        except _cv2.error as exc:
            head = (str(exc).splitlines() or [""])[0][:120]
            raise Device90CalibError(
                f"站位 k={k} 读图失败（{head}）：检查图像文件是否损坏") from exc
        if gray_a is None or gray_b is None or gray_a.size == 0 or gray_b.size == 0:
            raise Device90CalibError(f"站位 k={k} 有图像打不开（A/B）")
        size = (int(gray_a.shape[1]), int(gray_a.shape[0]))
        if img_size is None:
            img_size = size
        if size != (int(gray_b.shape[1]), int(gray_b.shape[0])) or size != img_size:
            raise Device90CalibError(
                f"站位 k={k} 图像尺寸不一致：A {size} / B "
                f"{(gray_b.shape[1], gray_b.shape[0])} / 首个 {img_size}")
        frames.append((int(k), float(fa.offset_mm), gray_a, gray_b))

    def _detect_item(item):
        k, offset_mm, gray_a, gray_b = item
        obs_a = detect_device90_board(gray_a, spec)
        obs_b = detect_device90_board(gray_b, spec)
        if not obs_a.found or not obs_b.found:
            detail_a = obs_a.detection_mode + (f"（{obs_a.note}）" if obs_a.note else "")
            detail_b = obs_b.detection_mode + (f"（{obs_b.note}）" if obs_b.note else "")
            raise Device90CalibError(
                f"站位 k={k} 检不出标定板（A={detail_a}, B={detail_b}）")
        return Device90StationObservation(
            position_index=k, offset_mm=offset_mm, A=obs_a, B=obs_b)

    stations = _parallel_map(_detect_item, frames, max_workers=4)

    if declared is not None:
        try:
            declared_t = tuple(int(v) for v in declared)
        except (TypeError, ValueError):
            raise Device90CalibError(f"会话声明分辨率非法：{declared!r}") from None
        if declared_t != tuple(img_size):
            raise Device90CalibError(
                f"会话声明分辨率 {declared_t} 与实际图像尺寸 {img_size} 不符；"
                f"请核对会话 resolution 或重拍")
    if intrinsics_image_size is not None:
        try:
            intr_t = tuple(int(v) for v in intrinsics_image_size)
        except (TypeError, ValueError):
            raise Device90CalibError(
                f"内参标定图像尺寸非法：{intrinsics_image_size!r}") from None
        if intr_t != tuple(img_size):
            raise Device90CalibError(
                f"内参标定图像尺寸 {intr_t} 与序列图像尺寸 {img_size} 不符；"
                f"请用与录制相同分辨率/焦距的内参")

    return solve_device90_sequence(
        stations, K1, D1, K2, D2, spec, img_size,
        axis=session.rotation_axis, angle_deg=session.rotation_angle_deg,
        origin_shift_mm=float(getattr(session, "origin_shift_mm", 0.0)),
        rail_mode=str(getattr(session, "rail_mode", "perpendicular_back")),
        cfg=cfg)
