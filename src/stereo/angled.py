"""Angled stereo: fundamental-matrix matching + unrectified ray triangulation.

The parallel pipeline (``stereo.triangulate.StereoReconstructor``) matches on
rectified images, where epipolar lines are horizontal.  When the two optical
axes are far from parallel (the "angled" mode, roughly a right angle),
rectification crops/rotates most of the overlap, so this module matches the
**original** pixels with the fundamental matrix and triangulates the two rays
directly.

Geometry is delegated to :mod:`stereo.angled_geometry`; this module only owns
the per-frame policy:

* pick the right candidate with the smallest distance to the left point's
  epipolar line (:func:`stereo.angled_geometry.epipolar_line`);
* reject pairs whose epipolar distance, ray-intersection angle or reprojection
  error is outside :class:`AngledMatchConfig`;
* accumulate accepted points into a trajectory and expose frame counters.

Conventions (identical to ``angled_geometry``)
----------------------------------------------
* OpenCV camera frame: +X right, +Y down, +Z forward.
* ``X_right = R @ X_left + T``; ``T`` is in metres.
* ``AngledPoint.xyz`` is in the **original** left camera frame (metres), not
  in the rectified frame that ``StereoPoint.xyz`` uses.

Counter / match-rate contract
-----------------------------
Every :meth:`AngledReconstructor.update` call increments exactly one of
``n_matched`` / ``n_no_left`` / ``n_no_right`` / ``n_rejected``.  Hence
``n_frames`` (their sum) equals the number of calls and
``match_rate == n_matched / n_frames``.

Candidates that exist but fail the epipolar gate are counted in
``n_rejected``, **not** in ``n_no_right``: "the right camera supplied no
candidates" and "the candidates did not match" are different failures and
need different fixes (right-camera coverage vs. gate/calibration).  The same
counter covers a degenerate epipolar line, a failed triangulation, a
too-small ray angle and a too-large reprojection error.

Distortion caveat
-----------------
``fundamental_from_pose`` builds ``F`` from ``K``/``R``/``T`` only; a 3x3
matrix cannot represent lens distortion (that helper documents this
explicitly).  The epipolar gate below is therefore exact for distortion-free
pixels and approximate for strongly distorted ones.  Metric triangulation
(:func:`stereo.angled_geometry.triangulate_pixels`) undistorts internally and
is not affected.  The looser default ``max_epipolar_px=8.0`` (parallel mode
uses 2.5 px) leaves room for that approximation.

Performance (2026-12-14)
------------------------
The per-frame path triangulates exactly **one** pair per call, on purpose:
the candidate is chosen purely by epipolar distance, so batching would mean
triangulating candidates the policy rejects.  Batch triangulation therefore
has no place here; it is used by ``calib.angled_quality.evaluate_angled``
(many pairs per call).  The only O(N) per-pair loop in this module is the F
scoring in :func:`_fundamental_quality`, which now goes through
:func:`_epipolar_distances_batch` (same formula, same skip rules, one NumPy
pass instead of a Python loop).

Typical use::

    from stereo.angled import AngledReconstructor

    rec = AngledReconstructor(rig)     # rig.K1/D1/K2/D2/R/T (and optional F)
    pt = rec.update(t, det_left, dets_right)
    if pt is not None:
        print(pt.xyz, pt.epipolar_px, pt.angle_deg, pt.residual_px)

Run ``python stereo/angled.py`` for a self-test (synthetic rig, no cameras).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if __package__:
    from .angled_geometry import (
        epipolar_line,
        fundamental_from_pose,
        point_line_distance,
        triangulate_pixels,
    )
else:  # `python stereo/angled.py`: no package context, run the self-test.
    _ROOT = next(p for p in Path(__file__).resolve().parents
                 if (p / "src" / "sphere_tracker").is_dir())
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from angled_geometry import (  # noqa: E402  (path bootstrapped just above)
        epipolar_line,
        fundamental_from_pose,
        point_line_distance,
        triangulate_pixels,
    )

if TYPE_CHECKING:
    from sphere_tracker.types import Detection

    from .triangulate import StereoPoint

__all__ = ["AngledMatchConfig", "AngledPoint", "AngledReconstructor",
           "refine_fundamental"]

# Same "trust this measurement" threshold as ``StereoPoint.confident``.  A
# data object cannot reach the reconstructor's config, so this is a fixed
# heuristic; callers that need the configured gate can use ``rec.cfg``.
_CONFIDENT_RESIDUAL_PX = 2.0


@dataclass(frozen=True)
class AngledMatchConfig:
    """Thresholds for one frame of angled matching.

    Values exactly on a limit are accepted (rejection is strict: ``>`` for
    distances/errors, ``<`` for the angle).

    Attributes
    ----------
    max_epipolar_px:
        Maximum distance (pixels) from a right candidate to the epipolar line
        of the left detection.
    min_angle_deg:
        Minimum angle between the two viewing rays.  Small angles make depth
        ill-conditioned (far points / nearly parallel rays).
    max_reproj_px:
        Maximum of the **two** reprojection errors after triangulation (the
        larger one, not the mean).  Catches "on the epipolar line but at the
        wrong place" mismatches that a first-order epipolar distance cannot
        see.
    """

    max_epipolar_px: float = 8.0
    min_angle_deg: float = 5.0
    max_reproj_px: float = 3.0


@dataclass
class AngledPoint:
    """One reconstructed 3D point in the original left camera frame.

    Attributes
    ----------
    t:
        Timestamp (seconds), copied from the caller.
    xyz:
        ``(3,)`` metres, original left camera frame (not rectified).
    u_left / u_right:
        Original (distorted) pixel coordinates used for the triangulation.
    epipolar_px:
        Distance of ``u_right`` from the left point's epipolar line.
    residual_px:
        Mean of the left/right reprojection errors, the same convention as
        ``StereoPoint.residual_px``.  The acceptance gate uses the **max** of
        the two; rejected points are never stored.
    angle_deg:
        Angle between the two viewing rays (small = poor depth).
    radius_left:
        Left detection radius, for mono/stereo consistency checks.
    """

    t: float
    xyz: np.ndarray
    u_left: tuple[float, float]
    u_right: tuple[float, float]
    epipolar_px: float
    residual_px: float
    angle_deg: float
    radius_left: float = float("nan")

    @property
    def distance_m(self) -> float:
        """Distance from the left camera centre, in metres."""
        return float(np.linalg.norm(self.xyz))

    @property
    def confident(self) -> bool:
        """Whether the reprojection residual alone looks trustworthy.

        The configured thresholds are not reachable from a data object, so
        this mirrors ``StereoPoint.confident`` and only checks
        ``residual_px <= 2.0``.  ``angle_deg`` is kept for callers that want
        to apply their own angle policy.
        """
        return self.residual_px <= _CONFIDENT_RESIDUAL_PX

    def as_stereo_point(self) -> "StereoPoint":
        """Return the equivalent ``stereo.triangulate.StereoPoint``.

        This is an adapter for code that already consumes ``StereoPoint``
        (smoothed trajectories, export).  It is **lossy and frame-shifted**:

        * ``StereoPoint.xyz`` is documented in the *rectified* left camera
          frame, while this point is in the *original* left camera frame.
          Do not mix the two frames in one trajectory.
        * ``angle_deg`` has no field in ``StereoPoint`` and is dropped.

        ``StereoPoint`` is imported here, not at module import time, because
        ``stereo.triangulate`` pulls in ``calib`` + ``sphere_tracker`` (and so
        cv2), which this module's geometry path does not need.
        """
        if __package__:
            from .triangulate import StereoPoint
        else:  # `python stereo/angled.py` (self-test) bootstrapped the root.
            from stereo.triangulate import StereoPoint

        return StereoPoint(
            t=self.t,
            xyz=np.asarray(self.xyz, dtype=np.float64),
            u_left=self.u_left,
            u_right=self.u_right,
            epipolar_px=self.epipolar_px,
            residual_px=self.residual_px,
            radius_left=self.radius_left,
        )


def _as_fundamental(F: object) -> np.ndarray | None:
    """Return a usable 3x3 fundamental matrix, or ``None`` if unusable."""
    if F is None:
        return None
    try:
        arr = np.asarray(F, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.shape != (3, 3) or not bool(np.all(np.isfinite(arr))):
        return None
    try:
        # A fundamental matrix is rank 2 by definition.  Rank 0/1 cannot even
        # define a line for every left pixel (all-zero F gives a == b == 0),
        # and rank 3 is not a fundamental matrix at all.  A real calibrated F
        # passes this easily (measured sigma3/sigma1 ~ 1e-18); rebuilding from
        # the pose is safer than using a malformed matrix.
        if np.linalg.matrix_rank(arr) != 2:
            return None
    except np.linalg.LinAlgError:
        return None
    return arr


def _epipolar_line_or_none(
    F: np.ndarray, pixel: tuple[float, float]
) -> np.ndarray | None:
    """Return the epipolar line, or ``None`` for an unusable pixel."""
    try:
        return epipolar_line(F, pixel)
    except (TypeError, ValueError):
        return None


def _epipolar_distance_or_none(
    line: np.ndarray, pixel: tuple[float, float]
) -> float | None:
    """Return the pixel distance to ``line``, or ``None`` when unusable."""
    try:
        return point_line_distance(line, pixel)
    except (TypeError, ValueError):
        return None


def _finite_detection(det: object | None) -> bool:
    """Fast guard: ``(x, y, radius)`` must all be finite.

    One NaN/Inf detection must not reach ``epipolar_line`` / the
    triangulation kernel nor be stored in the trajectory.  ``radius`` is
    checked too because downstream radius/ratio policies divide by it.
    """
    if det is None:
        return False
    try:
        return (math.isfinite(float(getattr(det, "x")))
                and math.isfinite(float(getattr(det, "y")))
                and math.isfinite(float(getattr(det, "radius"))))
    except (AttributeError, TypeError, ValueError, OverflowError):
        return False


def _hartley_normalize(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley normalize 2D points: centroid at origin, mean distance sqrt(2).

    Returns the normalized ``(N, 2)`` points and the ``(3, 3)`` transform ``T``
    such that ``[x_n, y_n, 1] = T @ [x, y, 1]``.  A Fitted fundamental matrix
    in normalized coordinates is brought back with ``T_right.T @ F_n @ T_left``.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    centroid = pts.mean(axis=0)
    shifted = pts - centroid
    mean_dist = float(np.linalg.norm(shifted, axis=1).mean())
    scale = np.sqrt(2.0) / mean_dist if mean_dist > 1e-12 else 1.0
    T = np.array(
        [[scale, 0.0, -scale * float(centroid[0])],
         [0.0, scale, -scale * float(centroid[1])],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    hom = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)])
    norm = (T @ hom.T).T[:, :2]
    return norm, T


def _epipolar_distances_batch(
    F: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    """Corresponding-pair epipolar distances, keeping only measurable ones.

    Same formula and same rejection policy as calling
    :func:`_epipolar_line_or_none` + :func:`_epipolar_distance_or_none` per
    pair: non-finite pixels, a non-finite ``F`` and degenerate lines
    (``a == b == 0``) are skipped instead of raising.  Only
    :func:`_fundamental_quality` consumes this (the per-frame
    :meth:`AngledReconstructor.update` keeps the single-pair helpers, where
    a Python loop over a handful of candidates is cheaper than NumPy).
    """
    l = np.asarray(left, dtype=np.float64).reshape(-1, 2)
    r = np.asarray(right, dtype=np.float64).reshape(-1, 2)
    if l.shape != r.shape or l.size == 0:
        return np.zeros(0, dtype=np.float64)
    F_arr = np.asarray(F, dtype=np.float64)
    if F_arr.shape != (3, 3) or not bool(np.all(np.isfinite(F_arr))):
        return np.zeros(0, dtype=np.float64)

    hom = np.concatenate([l, np.ones((l.shape[0], 1), dtype=np.float64)], axis=1)
    lines = hom @ F_arr.T
    # 与 `epipolar_line()` **逐位同构**：法向量有限且 >0 才归一化；
    # 归一化结果非有限时保留原始系数（随后由 point_line_distance 的有限性检查拒绝）。
    normals = np.hypot(lines[:, 0], lines[:, 1])
    safe_normals = np.where(np.isfinite(normals) & (normals > 0.0), normals, 1.0)
    normalized = lines / safe_normals[:, None]
    use_norm = (np.isfinite(normals) & (normals > 0.0)
                & np.isfinite(normalized).all(axis=1))
    lines = np.where(use_norm[:, None], normalized, lines)
    # `point_line_distance()` 再除一次自己的 hypot(a,b)（归一化后≈1，但不是精确 1）。
    # 为了与逐对路径逐位一致，这里也除第二次。
    denom = np.hypot(lines[:, 0], lines[:, 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        dists = np.abs(lines[:, 0] * r[:, 0] + lines[:, 1] * r[:, 1]
                       + lines[:, 2]) / denom
    ok = (
        np.isfinite(l).all(axis=1)
        & np.isfinite(r).all(axis=1)
        & np.isfinite(lines).all(axis=1)
        & (denom > 0.0)
        & np.isfinite(dists)
    )
    return dists[ok]


def _fundamental_quality(
    F: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    inlier_px: float,
) -> tuple[float, float]:
    """Return ``(inlier_ratio, epipolar_median_px)`` for a candidate F.

    The median is deliberately robust: a handful of wrong correspondences
    must not decide whether one F is better than another.  Non-matchable
    pairs (degenerate epipolar line) are simply dropped from the statistic.

    The per-pair distance loop was vectorized (:func:`_epipolar_distances_batch`):
    ``refine_fundamental`` scores two candidate matrices over every
    correspondence, so this is O(N) per candidate.  The formula and the
    skip rules are identical; parity is asserted against the per-pair
    helpers in ``tests/selftest_stereo_branch.py``.
    """
    dists = _epipolar_distances_batch(F, left, right)
    if dists.size == 0:
        return 0.0, float("inf")
    return float(np.mean(dists <= inlier_px)), float(np.median(dists))


def refine_fundamental(
    F_base: np.ndarray,
    pts_left: np.ndarray,
    pts_right: np.ndarray,
    *,
    inlier_px: float = 3.0,
) -> tuple[np.ndarray, dict] | None:
    """Re-estimate ``F`` from correspondences with Hartley + ``FM_RANSAC``.

    ``pts_left`` / ``pts_right`` are corresponding original (distorted) pixel
    pairs, each shaped ``(N, 2)``.  ``F_base`` is the calibrated/pipe F used as
    the quality baseline.  Returns ``(F_refined, info)`` or ``None`` when the
    input is too small, degenerate, or OpenCV fails.

    ``info`` carries ``n_points``, ``inlier_ratio``, ``base_inlier_ratio``,
    ``epipolar_median_px`` and ``base_epipolar_median_px`` so the caller can
    decide whether to adopt the refined F.  ``cv2.findFundamentalMat`` uses an
    internal RANSAC whose randomness is **not** controlled by
    ``cv2.setRNGSeed`` (see ``tests/selftest_calib_facts.py``), so adoption is
    judged on "not worse" rather than on exact reproduction.
    """
    try:
        import cv2  # lazy: the matching-only path needs no cv2 at import time

        left = np.asarray(pts_left, dtype=np.float64).reshape(-1, 2)
        right = np.asarray(pts_right, dtype=np.float64).reshape(-1, 2)
        if left.shape != right.shape or len(left) < 8:
            return None
        if not (np.all(np.isfinite(left)) and np.all(np.isfinite(right))):
            return None

        n_left, T_left = _hartley_normalize(left)
        n_right, T_right = _hartley_normalize(right)
        # 0.004 is in Hartley-normalised units (points ~sqrt(2) from origin),
        # roughly 3 px on a typical ~800 px-wide sensor.
        F_n, mask = cv2.findFundamentalMat(
            n_left, n_right, cv2.FM_RANSAC, 0.004, 0.99,
        )
        if F_n is None or np.asarray(F_n).size != 9:
            return None
        F_n = np.asarray(F_n, dtype=np.float64).reshape(3, 3)
        if not bool(np.all(np.isfinite(F_n))):
            return None
        # RANSAC 用最小集合估 F，对中位残差并非最优；在它的内点上再做一次
        # 8 点最小二乘，既更稳也保证 refined 不会比 pose-F 在对应点上更差。
        mask_arr = np.asarray(mask, dtype=np.uint8).reshape(-1)
        if mask_arr.size == len(n_left) and int(mask_arr.sum()) >= 8:
            F_fit, _ = cv2.findFundamentalMat(
                n_left[mask_arr == 1], n_right[mask_arr == 1], cv2.FM_8POINT,
            )
            if F_fit is not None and np.asarray(F_fit).size == 9:
                F_fit = np.asarray(F_fit, dtype=np.float64).reshape(3, 3)
                if bool(np.all(np.isfinite(F_fit))):
                    F_n = F_fit
        F_refined = _as_fundamental(T_right.T @ F_n @ T_left)
        if F_refined is None:
            return None

        ratio_r, median_r = _fundamental_quality(F_refined, left, right, inlier_px)
        ratio_b, median_b = _fundamental_quality(F_base, left, right, inlier_px)
        info = {
            "n_points": int(len(left)),
            "inlier_ratio": ratio_r,
            "base_inlier_ratio": ratio_b,
            "epipolar_median_px": median_r,
            "base_epipolar_median_px": median_b,
        }
        return F_refined, info
    except Exception:  # noqa: BLE001 -- refinement is strictly best-effort
        return None


def _resolve_fundamental(
    rig: object,
    *,
    f_source: str = "auto",
    correspondences: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, str]:
    """Use ``rig.F`` when valid, otherwise rebuild it from the pose.

    The rig object is never mutated (``rig.F`` is left exactly as supplied);
    the matrix actually used is returned together with its provenance
    (``"rig"`` or ``"pose"``).

    With ``f_source="refined"`` a third path is available: re-estimate ``F``
    from ``correspondences`` (left/right original pixel arrays) via Hartley
    normalization + ``cv2.FM_RANSAC``, and adopt it **only** when it is not
    worse than the calibrated/pipe F on both inlier ratio and epipolar median.
    The default ``"auto"`` keeps the historical behaviour byte-for-byte.
    """
    given = _as_fundamental(getattr(rig, "F", None))
    if given is not None and f_source != "refined":
        return given, "rig"

    try:
        computed = fundamental_from_pose(
            rig.K1, rig.D1, rig.K2, rig.D2, rig.R, rig.T,
        )
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "rig.F 不可用，且 K1/K2 奇异，无法由 K/D/R/T 构造 F"
        ) from exc
    resolved = _as_fundamental(computed)
    if resolved is None:
        raise ValueError(
            "rig.F 不可用，且由 K1/D1/K2/D2/R/T 构造出的 F 不是有效的 rank-2 矩阵"
            "（检查 T 是否为零、K/R 是否有效）"
        )
    base, base_source = (
        (given, "rig") if given is not None else (resolved, "pose")
    )
    if f_source != "refined":
        return base, base_source

    # ---- B4: refined F，默认不启用；任何失败都静默回退，不碰产物/退出码 ----
    if correspondences is None:
        print("[refined-F] 未给对应点，继续使用 " + base_source + "-F")
        return base, base_source
    try:
        result = refine_fundamental(base, correspondences[0], correspondences[1])
        if result is None:
            print("[refined-F] 对应点不足/RANSAC 失败，继续使用 " + base_source + "-F")
            return base, base_source
        F_refined, info = result
        adopt = (
            info["inlier_ratio"] >= info["base_inlier_ratio"] - 1e-9
            and info["epipolar_median_px"] <= info["base_epipolar_median_px"] + 1e-9
        )
        if adopt:
            print(
                f"[refined-F] 已采用：{info['n_points']} 点，内点占比 "
                f"{info['inlier_ratio'] * 100:.0f}%（基线 "
                f"{info['base_inlier_ratio'] * 100:.0f}%），极线中位 "
                f"{info['epipolar_median_px']:.3f}px（基线 "
                f"{info['base_epipolar_median_px']:.3f}px）"
            )
            return F_refined, "refined"
        print(
            "[refined-F] 不优于基线（内点 "
            f"{info['inlier_ratio'] * 100:.0f}% vs "
            f"{info['base_inlier_ratio'] * 100:.0f}%，极线中位 "
            f"{info['epipolar_median_px']:.3f} vs "
            f"{info['base_epipolar_median_px']:.3f}px），继续使用 "
            f"{base_source}-F"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[refined-F] 重估异常（{type(exc).__name__}: {exc}），继续使用 "
              + base_source + "-F")
    return base, base_source


class AngledReconstructor:
    """Match left/right detections with ``F`` and triangulate raw pixels.

    Parameters
    ----------
    rig:
        Anything exposing ``K1, D1, K2, D2, R, T`` (e.g. ``calib.StereoRig``)
        and optionally ``F``.  A valid ``rig.F`` is used as-is; otherwise
        ``F`` is computed from the pose once and cached in :attr:`F`.
    cfg:
        Thresholds; defaults to ``AngledMatchConfig()``.
    f_source:
        ``"auto"`` (default) keeps the historical behaviour: valid ``rig.F``,
        else rebuilt from the pose.  ``"refined"`` additionally tries to
        re-estimate F from ``correspondences`` (Hartley + RANSAC) and adopts it
        only if it is not worse than the calibrated/pipe F; any failure falls
        back silently.  Off by default because it needs real correspondences.
    correspondences:
        Optional ``(left_pixels, right_pixels)`` ``(N, 2)`` arrays; only read
        when ``f_source="refined"``.

    Attributes
    ----------
    F:
        The 3x3 fundamental matrix actually used (left pixels -> right
        epipolar lines).
    f_source:
        ``"rig"`` when ``rig.F`` was used, ``"pose"`` when :attr:`F` was
        derived from ``K/D/R/T``, ``"refined"`` when a RANSAC re-estimate from
        correspondences was adopted.  Useful when a calibration file and the
        pose disagree.
    trajectory:
        Accepted :class:`AngledPoint` values, in call order.
    n_matched / n_no_left / n_no_right / n_rejected:
        Mutually exclusive per-call counters (see the module docstring).
    """

    def __init__(
        self,
        rig: object,
        cfg: AngledMatchConfig | None = None,
        *,
        f_source: str = "auto",
        correspondences: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        if rig is None:
            raise ValueError(
                "AngledReconstructor 需要一个 rig（含 K1/D1/K2/D2/R/T）"
            )
        self.rig = rig
        self.cfg = cfg if cfg is not None else AngledMatchConfig()
        self.F, self.f_source = _resolve_fundamental(
            rig, f_source=f_source, correspondences=correspondences,
        )

        self.trajectory: list[AngledPoint] = []
        self.n_matched = 0
        self.n_no_left = 0
        self.n_no_right = 0
        self.n_rejected = 0

    @property
    def n_frames(self) -> int:
        """Number of ``update`` calls (= sum of the four counters)."""
        return self.n_matched + self.n_no_left + self.n_no_right + self.n_rejected

    @property
    def match_rate(self) -> float:
        """Fraction of ``update`` calls that produced a 3D point."""
        frames = self.n_frames
        return self.n_matched / frames if frames else 0.0

    def update(
        self,
        t: float,
        det_left: Detection | None,
        right_dets: list[Detection],
    ) -> AngledPoint | None:
        """Consume one frame and return the reconstructed point, or ``None``.

        Exactly one counter is incremented per call.  ``det_left is None``
        means the left camera saw nothing; an empty ``right_dets`` means the
        right camera had no candidates.  Every other failure (degenerate
        epipolar line, candidates outside the epipolar gate, triangulation
        returning ``None``, too-small ray angle, too-large reprojection error)
        increments ``n_rejected``.
        """
        if det_left is None:
            self.n_no_left += 1
            return None
        if not right_dets:
            self.n_no_right += 1
            return None
        # Fast finite guard: ONE NaN/Inf detection must not reach the
        # epipolar line / triangulation kernel or the trajectory history.
        if not _finite_detection(det_left):
            self.n_rejected += 1
            return None

        line = _epipolar_line_or_none(self.F, (det_left.x, det_left.y))
        if line is None:
            # A malformed left pixel (e.g. NaN) gives no line at all.  Count
            # the frame instead of raising, so one bad detection cannot kill
            # a whole offline run.
            self.n_rejected += 1
            return None
        # Per-frame allocations removed from the candidate loop: the line and
        # its normal length are constant for all candidates, so hoist them to
        # plain floats once.  Same formula/rounding as
        # ``point_line_distance`` (verified bit-equal in
        # ``tests/selftest_stereo_branch.py``).
        a, b, c = float(line[0]), float(line[1]), float(line[2])
        normal_length = float(np.hypot(a, b))
        if not (math.isfinite(normal_length) and normal_length > 0.0):
            # Degenerate line (a == b == 0): no candidate can be measured.
            self.n_rejected += 1
            return None

        best: Detection | None = None
        best_epipolar_px = float("inf")
        for cand in right_dets:
            if not _finite_detection(cand):
                # A non-finite candidate cannot be matched; skip it.  If every
                # candidate is like this, the frame ends up in ``n_rejected``.
                continue
            distance = abs(a * float(cand.x) + b * float(cand.y) + c) / normal_length
            if not math.isfinite(distance):
                continue
            if distance < best_epipolar_px:
                best, best_epipolar_px = cand, distance

        if best is None:
            self.n_rejected += 1
            return None
        if best_epipolar_px > self.cfg.max_epipolar_px:
            self.n_rejected += 1
            return None

        p_left = (float(det_left.x), float(det_left.y))
        p_right = (float(best.x), float(best.y))
        tri = triangulate_pixels(
            self.rig.K1, self.rig.D1, self.rig.K2, self.rig.D2,
            self.rig.R, self.rig.T, p_left, p_right,
        )
        if tri is None:
            self.n_rejected += 1
            return None

        reproj_max = max(tri.reproj_left_px, tri.reproj_right_px)
        if (
            tri.angle_deg < self.cfg.min_angle_deg
            or reproj_max > self.cfg.max_reproj_px
        ):
            self.n_rejected += 1
            return None

        point = AngledPoint(
            t=float(t),
            xyz=np.asarray(tri.xyz, dtype=np.float64),
            u_left=p_left,
            u_right=p_right,
            epipolar_px=float(best_epipolar_px),
            residual_px=0.5 * (tri.reproj_left_px + tri.reproj_right_px),
            angle_deg=float(tri.angle_deg),
            radius_left=float(getattr(det_left, "radius", float("nan"))),
        )
        self.trajectory.append(point)
        self.n_matched += 1
        return point

    def low_match_diagnostic(self, low_rate: float = 0.10) -> list[str]:
        """配对率低于 ``low_rate`` 时给出几何一致性诊断，否则返回空列表。

        与 ``StereoReconstructor.low_match_diagnostic`` **同名同形**，因为
        ``run_stereo_video`` 对两种重建器都无条件调用它（2026-11-04 之前
        angled 没有这个方法，跑完直接 AttributeError）。
        返回几行"该看什么"，不做自动放宽 —— 拒了多少就是多少，
        那是"这段录像和它的标定对不上"的结论，不是待修的 bug。
        """
        if self.n_frames == 0 or self.match_rate >= low_rate:
            return []
        lines = [
            f"[诊断] 配对率 {self.match_rate * 100:.1f}%"
            f"（{self.n_matched}/{self.n_frames}）："
            f"无左 {self.n_no_left} / 无右 {self.n_no_right} / 被拒 {self.n_rejected}",
            f"  本质几何来自 {self.f_source}（F 的来源决定拒收口径）",
        ]
        if self.n_rejected and self.n_matched == 0:
            lines.append(
                "  拒绝集中在极线/交会角/重投影：录制时的实际几何与标定不一致"
                "（相机被碰动/改对焦/换装置），先重新标定，别调 --max-epipolar")
        elif self.n_rejected:
            lines.append(
                f"  {self.n_rejected} 帧被极线/交会角/重投影拒掉；"
                f"先看标定自报的极线误差，与这里对不上就是几何漂了")
        return lines

    def as_array(self) -> np.ndarray:
        """``(N, 4)`` float64 ``[t, X, Y, Z]``, same layout as StereoReconstructor."""
        if not self.trajectory:
            return np.zeros((0, 4), dtype=np.float64)
        return np.array(
            [[p.t, *p.xyz] for p in self.trajectory], dtype=np.float64
        )

    def summary(self) -> str:
        """One-line human-readable status (never contains a newline)."""
        frames = self.n_frames
        if frames == 0:
            return "大角度重建：还没有处理任何帧"
        head = (
            f"大角度配对率 {self.match_rate * 100:.1f}%  "
            f"({self.n_matched}/{frames})"
        )
        if not self.trajectory:
            return (
                f"{head}  左路缺 {self.n_no_left} 帧 / "
                f"右路无候选 {self.n_no_right} 帧 / 被拒 {self.n_rejected} 帧"
            )

        epipolar = np.array(
            [p.epipolar_px for p in self.trajectory], dtype=np.float64
        )
        residual = np.array(
            [p.residual_px for p in self.trajectory], dtype=np.float64
        )
        angle = np.array([p.angle_deg for p in self.trajectory], dtype=np.float64)
        depth = np.array([p.xyz[2] for p in self.trajectory], dtype=np.float64)
        return (
            f"{head}  "
            f"极线 中位 {np.median(epipolar):.2f} px / 最大 {epipolar.max():.2f} px  "
            f"交会角 {angle.min():.1f}–{angle.max():.1f}°  "
            f"重投影 中位 {np.median(residual):.3f} px  "
            f"深度 {depth.min():.2f}–{depth.max():.2f} m"
        )
