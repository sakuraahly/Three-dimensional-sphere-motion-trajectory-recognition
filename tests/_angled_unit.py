"""大角度三模块（stereo.angled / stereo.angled_geometry / calib.angled_quality）的纯几何单元测试。

2026-12-03 架构阶段 1A：从三个生产算法模块底部抽离出来，贯彻「测试代码与业务代码严格分离」
（见 AGENTS.md §7.5 与 docs/planbooks/2026-12-03_项目代码管理架构重构计划.md）。
由 tests/selftest_stereo_branch.py 与 tests/selftest_stereo_calib.py 调用。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from calib.angled_quality import *  # noqa: F403
from stereo.angled import *  # noqa: F403
from stereo.angled_geometry import *  # noqa: F403
from stereo.angled_geometry import _project_pixel  # noqa: PLC2701


# ---------------------------------------------------------------------------
# Self-test: `python stereo/angled.py` (no cameras, no calibration files).
# ---------------------------------------------------------------------------
def _require(condition: bool, message: str) -> None:
    """Raise ``AssertionError`` independently of ``python -O``."""
    if not condition:
        raise AssertionError(message)


def test_angled() -> None:
    """Synthetic end-to-end checks with a known 3D point cloud."""
    import cv2

    from sphere_tracker.types import Detection

    @dataclass
    class FakeRig:
        """Minimal stand-in for ``calib.StereoRig`` (no calibration needed)."""

        K1: np.ndarray
        D1: np.ndarray
        K2: np.ndarray
        D2: np.ndarray
        R: np.ndarray
        T: np.ndarray
        F: np.ndarray | None = None

    # "Zero" fake rig: K = I (unit focal, zero principal point) and D = 0
    # (no distortion).  A literally all-zero K is singular, so the identity is
    # the smallest pinhole matrix that still defines projection/undistortion.
    # R = +90 deg about Y, T = (0.4, 0, 0): the right camera centre is at
    # (0, 0, -0.4) in the left frame, so points need x < 0.4 to be seen by both.
    K = np.eye(3, dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)
    R = cv2.Rodrigues(
        np.array([0.0, np.deg2rad(90.0), 0.0], dtype=np.float64)
    )[0]
    T = np.array([0.4, 0.0, 0.0], dtype=np.float64)
    F_expected = fundamental_from_pose(K, D, K, D, R, T)

    def project(xyz: np.ndarray) -> np.ndarray:
        """Project a point with the rig's K/D into original pixels."""
        image_points, _ = cv2.projectPoints(
            np.asarray(xyz, dtype=np.float64).reshape(1, 1, 3),
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            K,
            D,
        )
        return np.asarray(image_points, dtype=np.float64).reshape(2)

    ball_radius_px = 5.0

    def detection(pixel: np.ndarray, radius: float = ball_radius_px) -> Detection:
        return Detection(
            x=float(pixel[0]), y=float(pixel[1]), radius=float(radius)
        )

    def unit_normal(line: np.ndarray) -> np.ndarray:
        normal = np.asarray(line[:2], dtype=np.float64)
        unit_tol = 1e-12
        _require(
            abs(float(np.linalg.norm(normal)) - 1.0) < unit_tol,
            "epipolar line normal is not unit length",
        )
        return normal

    rig = FakeRig(K1=K, D1=D, K2=K, D2=D, R=R, T=T)

    default_cfg = AngledMatchConfig()
    _require(
        (default_cfg.max_epipolar_px, default_cfg.min_angle_deg,
         default_cfg.max_reproj_px) == (8.0, 5.0, 3.0),
        "AngledMatchConfig defaults changed",
    )
    print("PASS config: max_epipolar_px=8.0, min_angle_deg=5.0, max_reproj_px=3.0")

    # 1) Match + triangulate known points, with an off-line distractor first.
    truth = np.array(
        [
            [-0.20, 0.00, 0.30],
            [-0.10, 0.06, 0.35],
            [-0.24, -0.05, 0.25],
        ],
        dtype=np.float64,
    )
    rec = AngledReconstructor(rig)
    _require(rec.f_source == "pose", "missing rig.F should be rebuilt from pose")
    np.testing.assert_array_equal(rec.F, F_expected)
    _require(rec.as_array().shape == (0, 4), "empty as_array shape")
    _require("\n" not in rec.summary(), "empty summary must be one line")

    max_error = 0.0
    for index, xyz_true in enumerate(truth):
        pixel_left = project(xyz_true)
        pixel_right = project(R @ xyz_true + T)
        normal = unit_normal(epipolar_line(F_expected, pixel_left))
        distractor = pixel_right + 20.0 * normal
        point = rec.update(
            t=0.1 * index,
            det_left=detection(pixel_left),
            right_dets=[
                detection(distractor),
                detection(pixel_right, radius=4.5),
            ],
        )
        _require(point is not None, f"point {index} was not reconstructed")
        error = float(np.linalg.norm(point.xyz - xyz_true))
        max_error = max(max_error, error)
        _require(error < 1e-6, f"3D error {error} m for point {index}")
        _require(
            point.u_right == (float(pixel_right[0]), float(pixel_right[1])),
            f"point {index} matched the wrong candidate",
        )
        _require(
            point.u_left == (float(pixel_left[0]), float(pixel_left[1])),
            f"u_left changed for point {index}",
        )
        _require(
            point.epipolar_px < 1e-9,
            f"epipolar distance {point.epipolar_px} px for point {index}",
        )
        _require(
            point.residual_px < 1e-6,
            f"reprojection residual {point.residual_px} px for point {index}",
        )
        _require(
            point.angle_deg > default_cfg.min_angle_deg,
            f"angle {point.angle_deg} deg for point {index}",
        )
        _require(point.confident, "synthetic point should be confident")
        _require(
            abs(point.distance_m - float(np.linalg.norm(xyz_true))) < 1e-9,
            f"distance_m wrong for point {index}",
        )
        _require(
            point.radius_left == ball_radius_px, "radius_left not copied"
        )
        _require(point.t == 0.1 * index, "t not copied")

    _require(rec.n_matched == 3, f"n_matched={rec.n_matched}, expected 3")
    _require(rec.n_no_left == 0 and rec.n_no_right == 0, "unexpected side errors")
    _require(rec.n_rejected == 0, f"n_rejected={rec.n_rejected}, expected 0")
    _require(rec.n_frames == 3, f"n_frames={rec.n_frames}, expected 3")
    _require(rec.match_rate == 1.0, "match_rate should be 1.0")
    array = rec.as_array()
    _require(array.shape == (3, 4), f"as_array shape {array.shape}")
    _require(array.dtype == np.float64, "as_array dtype")
    expected_array = np.column_stack(
        [0.1 * np.arange(3, dtype=np.float64), truth]
    )
    np.testing.assert_allclose(array, expected_array, rtol=0.0, atol=1e-9)
    _require("\n" not in rec.summary(), "summary must be one line")
    print(
        f"PASS match+triangulate: 3/3 points, max 3D error={max_error:.2e} m, "
        "counters clean"
    )

    # 2) Adapter to the parallel pipeline's data type.
    held = rec.trajectory[0]
    stereo = held.as_stereo_point()
    _require(type(stereo).__name__ == "StereoPoint", "as_stereo_point type")
    _require(
        stereo.t == held.t and stereo.epipolar_px == held.epipolar_px,
        "as_stereo_point scalars",
    )
    _require(
        stereo.u_left == held.u_left and stereo.u_right == held.u_right,
        "as_stereo_point pixels",
    )
    _require(
        stereo.residual_px == held.residual_px
        and stereo.radius_left == held.radius_left,
        "as_stereo_point residual/radius",
    )
    np.testing.assert_array_equal(stereo.xyz, held.xyz)
    print("PASS as_stereo_point: StereoPoint fields copied (angle_deg dropped)")

    # 3) `confident` only looks at the residual (the config is not reachable).
    from dataclasses import replace

    _require(replace(held, residual_px=2.0).confident, "boundary 2.0 should pass")
    _require(
        not replace(held, residual_px=2.0001).confident,
        "2.0001 px should not be confident",
    )
    _require(
        not replace(held, residual_px=float("nan")).confident,
        "NaN residual should not be confident",
    )
    print("PASS confident: residual <= 2.0 px, NaN is not confident")

    # 4) Missing left / missing right counters.
    pixel_left = project(truth[0])
    pixel_right = project(R @ truth[0] + T)
    det_left = detection(pixel_left)
    rec_missing = AngledReconstructor(rig)
    _require(
        rec_missing.update(0.0, None, [detection(pixel_right)]) is None,
        "missing left should return None",
    )
    _require(
        rec_missing.n_no_left == 1 and rec_missing.n_frames == 1,
        "n_no_left counter",
    )
    _require(
        rec_missing.update(0.1, det_left, []) is None,
        "missing right should return None",
    )
    _require(
        rec_missing.n_no_right == 1 and rec_missing.n_frames == 2,
        "n_no_right counter",
    )
    _require(rec_missing.match_rate == 0.0, "missing-side match_rate")
    _require("\n" not in rec_missing.summary(), "missing summary one line")
    print("PASS missing side: None -> n_no_left, [] -> n_no_right, match_rate=0")

    # 5) Epipolar gate: 20 px off the line > 8 px -> n_rejected.
    line = epipolar_line(F_expected, pixel_left)
    normal = unit_normal(line)
    off_line = pixel_right + 20.0 * normal
    off_line_px = point_line_distance(line, off_line)
    _require(
        off_line_px > default_cfg.max_epipolar_px,
        f"candidate distance {off_line_px} px should exceed the gate",
    )
    rec_epipolar = AngledReconstructor(rig)
    _require(
        rec_epipolar.update(0.0, det_left, [detection(off_line)]) is None,
        "epipolar reject should return None",
    )
    _require(
        rec_epipolar.n_rejected == 1 and rec_epipolar.n_matched == 0,
        "epipolar reject counter",
    )
    _require(rec_epipolar.n_frames == 1, "epipolar reject frame count")
    print(
        f"PASS epipolar reject: {off_line_px:.1f} px > "
        f"{default_cfg.max_epipolar_px:.1f} px -> n_rejected"
    )

    # 6) Angle gate: a 10 m point is on the epipolar line and reprojects well,
    # but the rays are nearly parallel (0.002 deg), so only the angle can fail.
    # 兼容两种核层实现：老版 triangulate_pixels 会返回这个三角解，由上层
    # min_angle_deg 拒收；新版（B3）核层自己就按最小交会角拒收并返回 None。
    # 两条路都必须落进 n_rejected、绝不产出三维点 —— 这才是本用例的契约。
    far_xyz = np.array([-0.01, 0.0, 10.0], dtype=np.float64)
    far_left = project(far_xyz)
    far_right = project(R @ far_xyz + T)
    far_line = epipolar_line(F_expected, far_left)
    far_tri = triangulate_pixels(K, D, K, D, R, T, far_left, far_right)
    if far_tri is not None:
        _require(
            far_tri.angle_deg < default_cfg.min_angle_deg,
            f"far angle {far_tri.angle_deg} deg should be below the gate",
        )
        _require(
            max(far_tri.reproj_left_px, far_tri.reproj_right_px)
            <= default_cfg.max_reproj_px,
            "far point reprojection should pass (angle must be the reject reason)",
        )
    _require(
        point_line_distance(far_line, far_right)
        <= default_cfg.max_epipolar_px,
        "far point epipolar distance should pass",
    )
    rec_angle = AngledReconstructor(rig)
    _require(
        rec_angle.update(0.0, detection(far_left), [detection(far_right)])
        is None,
        "angle reject should return None",
    )
    _require(rec_angle.n_rejected == 1, "angle reject counter")
    angle_txt = (f"{far_tri.angle_deg:.4f} deg < "
                 f"{default_cfg.min_angle_deg:.1f} deg"
                 if far_tri is not None else "核层最小交会角已拒（<5°）")
    print(f"PASS angle reject: {angle_txt} -> n_rejected")

    # 7) Reproj gate: 1 px off the line passes the epipolar gate, but the
    # triangulated midpoint reprojects 5.9 px away -> only reproj can fail.
    decoy = pixel_right + 1.0 * normal
    decoy_px = point_line_distance(line, decoy)
    decoy_tri = triangulate_pixels(K, D, K, D, R, T, pixel_left, decoy)
    _require(decoy_tri is not None, "decoy should still triangulate")
    decoy_reproj = max(decoy_tri.reproj_left_px, decoy_tri.reproj_right_px)
    _require(
        decoy_px <= default_cfg.max_epipolar_px,
        f"decoy epipolar {decoy_px} px should pass",
    )
    _require(
        decoy_tri.angle_deg >= default_cfg.min_angle_deg,
        f"decoy angle {decoy_tri.angle_deg} deg should pass",
    )
    _require(
        decoy_reproj > default_cfg.max_reproj_px,
        f"decoy reprojection {decoy_reproj} px should fail",
    )
    rec_reproj = AngledReconstructor(rig)
    _require(
        rec_reproj.update(0.0, det_left, [detection(decoy)]) is None,
        "reproj reject should return None",
    )
    _require(
        rec_reproj.n_rejected == 1 and rec_reproj.n_matched == 0,
        "reproj reject counter",
    )
    print(
        f"PASS reproj reject: epipolar {decoy_px:.2f} px ok, "
        f"reproj {decoy_reproj:.2f} px > {default_cfg.max_reproj_px:.1f} px "
        "-> n_rejected"
    )

    # 8) F provenance: valid rig.F is used as-is; unusable ones are rebuilt.
    for bad_f in (
        None,
        np.zeros((3, 3), dtype=np.float64),
        np.eye(3, dtype=np.float64),
        np.full((3, 3), np.nan),
        np.zeros((2, 2), dtype=np.float64),
    ):
        rebuilt = AngledReconstructor(
            FakeRig(K1=K, D1=D, K2=K, D2=D, R=R, T=T, F=bad_f)
        )
        _require(rebuilt.f_source == "pose", "unusable rig.F should be rebuilt")
        np.testing.assert_array_equal(rebuilt.F, F_expected)
    scaled = 2.5 * F_expected
    kept = AngledReconstructor(
        FakeRig(K1=K, D1=D, K2=K, D2=D, R=R, T=T, F=scaled)
    )
    _require(kept.f_source == "rig", "valid rig.F should be used")
    np.testing.assert_array_equal(kept.F, scaled)
    _require(rig.F is None, "constructor must not mutate rig.F")
    print(
        "PASS F resolution: rank-2 rig.F kept; None/zeros/rank-3/NaN/"
        "wrong-shape rebuilt from pose"
    )

    print("PASS angled self-test")


def test_angled_geometry() -> None:
    """Synthetic checks with known 3D points; no calibration files needed."""
    K = np.array(
        [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    D = np.zeros(5, dtype=np.float64)
    baseline_m = 0.4
    right_center_in_left = np.array([baseline_m, 0.0, 0.0], dtype=np.float64)

    cases = (
        (
            60.0,
            np.array(
                [
                    [0.00, 0.00, 0.30],
                    [-0.05, 0.05, 0.36],
                    [0.06, -0.04, 0.42],
                ],
                dtype=np.float64,
            ),
        ),
        (
            90.0,
            np.array(
                [
                    [0.04, 0.00, 0.14],
                    [0.06, 0.03, 0.16],
                    [0.02, -0.02, 0.18],
                ],
                dtype=np.float64,
            ),
        ),
    )

    axis_errors = []
    axis_values = []
    normalized_checked = False
    for angle_deg, points in cases:
        R = cv2.Rodrigues(
            np.array([0.0, np.deg2rad(angle_deg), 0.0], dtype=np.float64)
        )[0]
        # The right camera centre is +X in the left frame; the pose
        # parameter is the translation in X_right = R @ X_left + T.
        T = -R @ right_center_in_left

        axis_angle = optical_axes_angle_deg(R)
        axis_errors.append(abs(axis_angle - angle_deg))
        axis_values.append(axis_angle)
        F = fundamental_from_pose(K, D, K, D, R, T)
        assert F.shape == (3, 3)

        max_3d_error = 0.0
        max_epipolar_px = 0.0
        ray_angles = []
        for X in points:
            X_right = R @ X + T
            p_left = _project_pixel(X, K, D)
            p_right = _project_pixel(X_right, K, D)

            result = triangulate_pixels(K, D, K, D, R, T, p_left, p_right)
            assert result is not None, f"triangulation returned None at {angle_deg} deg"
            assert result.xyz.shape == (3,)
            error_m = float(np.linalg.norm(result.xyz - X))
            max_3d_error = max(max_3d_error, error_m)
            assert error_m < 1e-6, f"3D error {error_m} m at {angle_deg} deg"
            assert 10.0 < result.angle_deg < 120.0, (
                f"implausible ray angle {result.angle_deg} deg at {angle_deg} deg"
            )
            assert result.reproj_left_px < 1e-6
            assert result.reproj_right_px < 1e-6
            ray_angles.append(result.angle_deg)

            line = epipolar_line(F, p_left)
            assert abs(float(np.hypot(line[0], line[1])) - 1.0) < 1e-12
            epi_px = point_line_distance(line, p_right)
            max_epipolar_px = max(max_epipolar_px, epi_px)

            if not normalized_checked:
                ray = normalized_ray(K, D, p_left)
                assert ray.shape == (3,) and ray.dtype == np.float64
                np.testing.assert_allclose(
                    ray,
                    X / X[2],
                    rtol=0.0,
                    atol=1e-12,
                )
                normalized_checked = True

        assert max_epipolar_px < 1e-6, (
            f"epipolar distance {max_epipolar_px} px at {angle_deg} deg"
        )
        print(
            f"PASS triangulation @ {angle_deg:.0f} deg rotation: "
            f"3 points, max 3D error={max_3d_error:.3e} m, "
            f"ray angle={min(ray_angles):.3f}-{max(ray_angles):.3f} deg"
        )
        print(
            f"PASS epipolar @ {angle_deg:.0f} deg rotation: "
            f"max pixel distance={max_epipolar_px:.3e} px"
        )

    assert normalized_checked
    print("PASS normalized_ray: shape=(3,), dtype=float64, normalized x/y")
    assert max(axis_errors) < 1e-9
    print(
        "PASS optical_axes_angle_deg: "
        f"{axis_values[0]:.6f} / {axis_values[1]:.6f} deg"
    )

    identity = np.eye(3, dtype=np.float64)
    zero_translation = np.zeros(3, dtype=np.float64)
    parallel = triangulate_pixels(
        K,
        D,
        K,
        D,
        identity,
        zero_translation,
        np.array([320.0, 240.0]),
        np.array([320.0, 240.0]),
    )
    assert parallel is None
    print("PASS degenerate parallel rays rejected with None")
    print("PASS angled_geometry self-test")


def test_angled_quality() -> None:
    """Noise-free synthetic 90° rig + edge cases; no calibration files."""
    image_width, image_height = 640, 480
    K = np.array(
        [
            [250.0, 0.0, image_width / 2.0],
            [0.0, 250.0, image_height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    D = np.zeros(5, dtype=np.float64)

    # +90° about Y: the right camera sits at +X and looks back along -X.
    # R is exactly orthogonal; R.T @ [0, 0, 1] = [-1, 0, 0].
    R = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    baseline_m = 0.4
    # Right camera centre is +X in the left frame; pose is X_r = R X_l + T.
    T = np.array([0.0, 0.0, baseline_m], dtype=np.float64)

    right_axis = R.T @ np.array([0.0, 0.0, 1.0])
    cos_axis = float(
        np.clip(right_axis[2] / np.linalg.norm(right_axis), -1.0, 1.0)
    )
    axis_angle_deg = float(np.degrees(np.arccos(cos_axis)))
    assert abs(axis_angle_deg - 90.0) < 1e-9, axis_angle_deg

    xs = np.linspace(0.17, 0.23, 5)
    ys = np.linspace(-0.02, 0.02, 3)
    zs = np.linspace(0.19, 0.21, 2)
    points = np.array(
        [[x, y, z] for x in xs for y in ys for z in zs],
        dtype=np.float64,
    )

    def project(xyz: np.ndarray, *, right: bool) -> np.ndarray:
        xyz_cam = R @ xyz + T if right else xyz
        return K[:2, :2] @ (xyz_cam[:2] / xyz_cam[2]) + K[:2, 2]

    left_pixels = np.array([project(X, right=False) for X in points])
    right_pixels = np.array([project(X, right=True) for X in points])
    for pixels, label in ((left_pixels, "left"), (right_pixels, "right")):
        assert np.all(np.isfinite(pixels)), label
        assert np.all(pixels[:, 0] >= 0.0), label
        assert np.all(pixels[:, 0] < image_width), label
        assert np.all(pixels[:, 1] >= 0.0), label
        assert np.all(pixels[:, 1] < image_height), label
    assert len(points) == 30
    print(
        "PASS synthetic 90° pose: "
        f"optical-axis angle={axis_angle_deg:.3f}°, "
        f"{len(points)} point pairs inside {image_width}x{image_height}"
    )

    q = evaluate_angled(
        K, D, K, D, R, T, left_pixels, right_pixels, reproj_rms_px=0.42
    )
    assert q.n_pairs == 30, q.n_pairs
    assert q.line_rms_px < 1e-6, q.line_rms_px
    assert q.line_max_px < 1e-6, q.line_max_px
    assert 60.0 <= q.median_angle_deg <= 100.0, q.median_angle_deg
    assert q.min_angle_deg >= 30.0, q.min_angle_deg
    assert q.reproj_rms_px == 0.42, q.reproj_rms_px
    assert q.warnings == (), q.warnings
    print(
        "PASS evaluate_angled: "
        f"n_pairs={q.n_pairs}, line RMS={q.line_rms_px:.3e} px, "
        f"line max={q.line_max_px:.3e} px, "
        f"median angle={q.median_angle_deg:.3f}°, "
        f"min angle={q.min_angle_deg:.3f}°"
    )

    grade, verdict = grade_angled(q)
    assert grade != "不可用", verdict
    print(f"PASS grade_angled: {verdict}")

    payload = q.as_dict()
    assert isinstance(payload, dict)
    assert payload["n_pairs"] == 30 and isinstance(payload["n_pairs"], int)
    assert payload["warnings"] == [] and isinstance(payload["warnings"], list)
    assert payload["reproj_rms_px"] == 0.42
    print("PASS as_dict: int n_pairs, list warnings, all fields present")

    empty = evaluate_angled(K, D, K, D, R, T, [], [])
    assert empty.n_pairs == 0
    assert math.isnan(empty.line_rms_px)
    assert math.isnan(empty.line_max_px)
    assert math.isnan(empty.median_angle_deg)
    assert math.isnan(empty.min_angle_deg)
    assert math.isnan(empty.reproj_rms_px)
    assert any("没有可用的像素对" in w for w in empty.warnings)
    assert grade_angled(empty)[0] == "不可用"
    print(
        "PASS empty input: n_pairs=0, metrics=NaN, "
        f"{len(empty.warnings)} warning(s), grade=不可用"
    )

    left_with_nan = left_pixels.copy()
    right_with_inf = right_pixels.copy()
    left_with_nan[0, 0] = np.nan
    right_with_inf[1, 1] = np.inf
    q_skipped = evaluate_angled(
        K, D, K, D, R, T, left_with_nan, right_with_inf
    )
    assert q_skipped.n_pairs == 28, q_skipped.n_pairs
    assert any(
        "2" in warning and "非有限" in warning
        for warning in q_skipped.warnings
    ), q_skipped.warnings
    print(
        "PASS non-finite rows: 2 skipped, "
        f"n_pairs={q_skipped.n_pairs}, warning present"
    )

    def expect_value_error(func, label: str) -> None:
        try:
            func()
        except ValueError:
            print(f"PASS invalid input: {label} -> ValueError")
            return
        raise AssertionError(f"{label}: expected ValueError")

    expect_value_error(
        lambda: evaluate_angled(
            K, D, K, D, R, T, np.zeros((5, 3)), np.zeros((5, 3))
        ),
        "pixel array with 3 columns",
    )
    expect_value_error(
        lambda: evaluate_angled(
            K, D, K, D, R, T, np.zeros((5, 2)), np.zeros((4, 2))
        ),
        "unequal pixel counts",
    )
    expect_value_error(
        lambda: evaluate_angled(
            np.eye(2), D, K, D, R, T, left_pixels, right_pixels
        ),
        "K1 not 3x3",
    )

    print("PASS angled_quality self-test")
