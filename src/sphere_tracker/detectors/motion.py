"""背景差分检测器（含相机运动补偿）。"""

from __future__ import annotations

import cv2
import math
import numpy as np
from .base import BaseDetector
from .. import _native_core
from ..camera_motion import warp_to_current
from ..config import DetectorConfig
from ..geometry import (
    contour_circularity,
    fit_circle_robust,
    radial_consistency,
)
from ..types import Detection


def _frame_problem(frame) -> str:
    """Motion 输入合法性（坏帧返回原因，绝不把异常抛给主循环）。"""
    if frame is None:
        return "帧为空（None）"
    if not isinstance(frame, np.ndarray):
        return f"帧类型不支持：{type(frame).__name__}"
    if frame.ndim != 3 or frame.shape[2] != 3:
        return f"帧形状不支持：{tuple(frame.shape)}（需要 HxWx3 BGR）"
    if frame.dtype != np.uint8:
        return f"帧类型不支持：{frame.dtype}（需要 uint8）"
    if frame.size == 0:
        return "帧为空（0 像素）"
    return ""


def _morph_open_close(mask: np.ndarray, open_ksize: int, close_ksize: int) -> np.ndarray:
    """ELLIPSE 开/闭（v8 优先 Rust 逐位等价融合核，不支持时回退 OpenCV）。

    稀疏掩膜（低光噪声路径的单个球斑）只在非零包围盒 + 核宽 padding 的
    子块上做形态学并贴回全零画布（前景远离块边 → 与整帧结果逐位相同）；
    空掩膜直接返回零画布，省掉两次整帧扫描/形态学。
    """
    if (isinstance(mask, np.ndarray) and mask.ndim == 2
            and mask.dtype == np.uint8 and mask.size > 0):
        try:
            nz = cv2.findNonZero(mask)
        except cv2.error:
            nz = None
        if nz is None:
            return np.zeros_like(mask)
        x, y, w, h = cv2.boundingRect(nz)
        try:
            pad = max(int(open_ksize), int(close_ksize)) + 1
        except (TypeError, ValueError, OverflowError):
            pad = 0
        if (pad > 0 and x >= pad and y >= pad
                and x + w + pad <= mask.shape[1]
                and y + h + pad <= mask.shape[0]):
            crop = mask[y - pad:y + h + pad, x - pad:x + w + pad]
            rc = _native_core.binary_morph_open_close(
                crop, _native_core.MORPH_SHAPE_ELLIPSE, open_ksize, close_ksize)
            if rc is not None:
                out = np.zeros_like(mask)
                out[y - pad:y + h + pad, x - pad:x + w + pad] = rc
                return out
    native = _native_core.binary_morph_open_close(
        mask, _native_core.MORPH_SHAPE_ELLIPSE, open_ksize, close_ksize)
    if native is not None:
        return native
    if open_ksize >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    if close_ksize >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def _morph_single(mask: np.ndarray, erode: bool, ksize: int) -> np.ndarray:
    """ELLIPSE 单次腐蚀/膨胀（v8 优先 Rust，不支持时回退 OpenCV）。"""
    op = (_native_core.MORPH_OP_ERODE if erode
          else _native_core.MORPH_OP_DILATE)
    native = _native_core.binary_morph_u8(
        mask, op, _native_core.MORPH_SHAPE_ELLIPSE, ksize)
    if native is not None:
        return native
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.erode(mask, k) if erode else cv2.dilate(mask, k)


def _finite_motion(value, default=None):
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return v if math.isfinite(v) else default


class _FastGrayBackground:
    """Warm up a MOG2 background, freeze it, then run a fast Rust abs-diff.

    Why not keep calling OpenCV MOG2 every frame: on this host MOG2 takes
    ~5.5 ms per 1080p gray frame (4.6 ms with 16 threads) even after the
    compensated-warp bug is fixed — far too slow for a real-time loop. The
    static-camera fast path (``GlobalMotionEstimator`` -> ``static_fast``)
    still needs a foreground mask every frame, so:

    1. For the first ``WARMUP_FRAMES`` frames (MotionDetector suppresses
       detections for ``_frames < 5`` anyway) run the configured MOG2 and
       snapshot ``getBackgroundImage()`` as a single-channel 8.8 fixed-point
       background (``uint16``, ``gray * 256``).
    2. For every later frame run ``_native_core.gray_bg_diff_mask_u8``:
       one parallel pass computing ``|gray - bg| > threshold`` and nudging
       background pixels toward the current gray with an EMA coefficient
       ``alpha_q = round(65536 / motion_history)`` (NumPy fallback with the
       exact same integer math if the DLL is unavailable).

    The diff threshold derives from ``motion_var_threshold`` (default 24 ->
    40 gray levels, measured best on the synthetic clean/realistic motion
    scenarios: 91% detect rate vs 85% for raw MOG2). Calling
    ``apply(frame, learningRate=...)`` resets the warmup (used by
    ``MotionDetector`` when the camera comes back to rest).
    """

    #: 4 warmup calls build the snapshot before MotionDetector's own
    #: `_frames < 5` suppression ends, so frame 5 already uses the fast mask.
    WARMUP_FRAMES = 4

    def __init__(self, mog_factory, cfg: DetectorConfig) -> None:
        self._mog_factory = mog_factory
        try:
            hist = int(cfg.motion_history)
        except (TypeError, ValueError, OverflowError):
            hist = 300
        if hist <= 0:
            hist = 300
        try:
            vt = float(cfg.motion_var_threshold)
        except (TypeError, ValueError, OverflowError):
            vt = 24.0
        if not math.isfinite(vt) or vt <= 0.0:
            vt = 24.0
        try:
            dmin = float(cfg.motion_diff_min_threshold)
        except (TypeError, ValueError, OverflowError):
            dmin = 12.0
        if not math.isfinite(dmin) or dmin <= 0.0:
            dmin = 12.0
        self.diff_min_threshold = dmin
        self.history = hist
        self.var_threshold = vt
        self.diff_thr = float(max(8.0, min(200.0, 1.5 * vt + 4.0)))
        self.alpha_q = int(max(1, min(65535, round(65536.0 / float(hist)))))
        self._mog = mog_factory()
        self._frames = 0
        self._bg16: np.ndarray | None = None
        self._bg8: np.ndarray | None = None
        self._noisy_fast_count = 0
        self._zero: np.ndarray | None = None
        #: True when the last returned mask came from the fast abs-diff path
        #: (0/255 only, no 127 shadow labels) so MotionDetector can skip the
        #: separate `cv2.threshold(fg, 200, 255)` pass.
        self.last_mask_shadowless = False

    def _make_mog(self):
        return self._mog_factory()

    def apply(self, frame: np.ndarray, learningRate: float | None = None,
              diff_thr_scale: float = 1.0, noise_sigma: float = 0.0) -> np.ndarray:
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = int(frame.shape[0]), int(frame.shape[1])
        if learningRate is not None:
            # Start a relearn sequence: first call resets, following calls
            # accumulate the warmup frames.
            self.last_mask_shadowless = False
            if self._frames == 0 or self._bg16 is not None:
                self._mog = self._make_mog()
                self._frames = 0
                self._bg16 = None
                self._bg8 = None
                self._noisy_fast_count = 0
            try:
                self._mog.apply(frame, learningRate=float(learningRate))
            except Exception:                              # noqa: BLE001
                self._mog.apply(frame)
            self._frames += 1
            if self._zero is None or self._zero.shape != (h, w):
                self._zero = np.zeros((h, w), dtype=np.uint8)
            return self._zero
        if self._frames < self.WARMUP_FRAMES:
            mask = self._mog.apply(frame)
            self._frames += 1
            self.last_mask_shadowless = False
            if self._frames == self.WARMUP_FRAMES:
                self._build_snapshot(h, w)
            return mask
        bg16 = self._bg16
        if bg16 is None or bg16.shape != (h, w):
            self.last_mask_shadowless = True
            if self._zero is None or self._zero.shape != (h, w):
                self._zero = np.zeros((h, w), dtype=np.uint8)
            return self._zero
        gray = frame if frame.flags["C_CONTIGUOUS"] else np.ascontiguousarray(frame)
        thr = self.diff_thr
        scale = _finite_motion(diff_thr_scale, 1.0)
        if scale is not None and scale < 0.999:
            thr = max(4.0, thr * max(0.25, scale))
        noise = _finite_motion(noise_sigma, 0.0) or 0.0
        if noise >= 2.0:
            # v11 噪声低光快路径：3x3 二项降噪 + 噪声门限阈值 + 曝光归一化差分。
            # 原始 8-bit 阈值在 N(0,6) 暗场里要么把整帧噪声当球、要么只截到球顶
            # 亮部（圆心偏 ~10 px）；融合核先把两边降噪再按 2.6*sigma 设门。
            ref8 = self._bg8
            if not (isinstance(ref8, np.ndarray) and ref8.shape == gray.shape):
                try:
                    ref8 = np.right_shift(bg16, 8).astype(np.uint8, copy=False)
                except (TypeError, ValueError):
                    ref8 = None
            if ref8 is not None and ref8.shape == gray.shape:
                min_diff = max(
                    4.0,
                    float(self.diff_min_threshold)
                    * max(0.25, min(1.0, scale if scale is not None else 1.0)))
                photo = _native_core.photometric_diff_mask_u8(
                    gray, ref8, 1.0, 0.0, min_diff, noise)
                if photo is not None:
                    # 背景 8.8 定点 EMA 每 16 个噪声帧刷新一次并同步 _bg8（每帧都
                    # 更新会白付 ~0.8 ms，且低光噪声路径用冻结快照更干净）。
                    self._noisy_fast_count += 1
                    if self._noisy_fast_count >= 16:
                        self._noisy_fast_count = 0
                        if _native_core.gray_bg_diff_mask_u8(
                                gray, bg16, thr, self.alpha_q) is not None:
                            self._bg8 = np.ascontiguousarray(
                                np.right_shift(bg16, 8).astype(np.uint8))
                    self.last_mask_shadowless = True
                    return photo
        native = _native_core.gray_bg_diff_mask_u8(
            gray, bg16, thr, self.alpha_q)
        if native is not None:
            self.last_mask_shadowless = True
            return native
        self.last_mask_shadowless = True
        # NumPy fallback: same integer fixed-point arithmetic as the Rust kernel.
        g = np.ascontiguousarray(frame, dtype=np.uint8).astype(np.int64) << 8
        bg = bg16.astype(np.int64)
        diff = g - bg
        thr_fx = int(round(thr * 256.0))
        fg = np.abs(diff) > thr_fx
        out = np.where(fg, 255, 0).astype(np.uint8)
        upd = ~fg
        if self.alpha_q > 0 and upd.any():
            delta = (diff[upd] * int(self.alpha_q)) >> 16
            bg16[upd] = np.clip(bg[upd] + delta, 0, 65535).astype(np.uint16)
        return out

    def _build_snapshot(self, h: int, w: int) -> None:
        try:
            bi = self._mog.getBackgroundImage()
        except Exception:                                  # noqa: BLE001
            bi = None
        if bi is None or not isinstance(bi, np.ndarray) or bi.size == 0:
            self._bg16 = None
            self._bg8 = None
            return
        bg = bi if bi.ndim == 2 else cv2.cvtColor(bi, cv2.COLOR_BGR2GRAY)
        if bg.dtype != np.uint8:
            bg = np.clip(bg, 0, 255).astype(np.uint8)
        if bg.shape != (h, w):
            self._bg16 = None
            self._bg8 = None
            return
        contiguous = np.ascontiguousarray(bg, dtype=np.uint8)
        self._bg8 = contiguous
        self._bg16 = contiguous.astype(np.uint16) << 8
        self._noisy_fast_count = 0


class MotionDetector(BaseDetector):
    """运动检测。相机固定时用 MOG2 背景建模；相机在动时自动切换成"对齐后再差分"。

    为什么需要两套：
      MOG2 假设背景静止，相机一平移整幅画面都变成"前景"，误检会瞬间爆炸。
      所以先估计相邻帧的全局运动（相机自运动），把上一帧对齐到当前帧再相减，
      这样即使相机手持移动，运动物体依然能被分离出来。
    """

    name = "motion"
    #: 本检测器**真的读** ``ctx.motion``（要用矩阵 warp 上一帧）。`SpherePipeline`
    #: 据此决定相机运动要不要按全分辨率算 —— 这是"精度档位"的唯一声明处，
    #: 别在 pipeline 里按名字字符串判（`fusion` 的成员也会转发 ctx）。
    consumes_camera_motion = True
    #: 连续同档偏离参考曝光达到该帧数才认定真实曝光切换并提交新基线。
    _EXPOSURE_COMMIT_FRAMES = 3
    #: 连续帧视为"同一档曝光"的 luma 容差（防把 +25/+45 跳变误当持续新档）。
    _EXPOSURE_SAME_LEVEL = 10.0

    def _new_subtractor(self):
        """Create MOG2 with config-derived parameters, sanitising bad values so
        a corrupt config can never crash construction; `_config_problem` still
        reports the bad config from `detect()`."""
        try:
            hist = int(self.cfg.motion_history)
        except (TypeError, ValueError, OverflowError):
            hist = 300
        if hist <= 0:
            hist = 300
        try:
            vt = float(self.cfg.motion_var_threshold)
        except (TypeError, ValueError, OverflowError):
            vt = 24.0
        if not math.isfinite(vt) or vt <= 0.0:
            vt = 24.0
        shadows = bool(self.cfg.motion_detect_shadows)
        try:
            return cv2.createBackgroundSubtractorMOG2(
                history=hist, varThreshold=vt, detectShadows=shadows)
        except Exception:  # noqa: BLE001 - fall back to OpenCV defaults
            return cv2.createBackgroundSubtractorMOG2()

    def _config_problem(self) -> str:
        cfg = self.cfg
        try:
            mr = float(cfg.min_radius)
            xr = float(cfg.max_radius)
            if not (math.isfinite(mr) and math.isfinite(xr)) or mr <= 0.0 or xr < mr:
                return (f"检测器配置无效：min_radius={cfg.min_radius!r}, "
                        f"max_radius={cfg.max_radius!r}")
            for name in ("min_circularity", "min_fill_ratio", "min_score"):
                val = float(getattr(cfg, name))
                if not math.isfinite(val):
                    return f"检测器配置无效：{name}={val!r}（需要有限数）"
            hist_f = float(cfg.motion_history)
            hist_i = int(hist_f)
            if (not math.isfinite(hist_f) or float(hist_i) != hist_f
                    or hist_i <= 0):
                return f"运动配置无效：motion_history={cfg.motion_history!r}"
            vt = float(cfg.motion_var_threshold)
            if not math.isfinite(vt) or vt <= 0.0:
                return f"运动配置无效：motion_var_threshold={cfg.motion_var_threshold!r}"
            for name in ("motion_diff_min_threshold", "motion_contrast_min"):
                val = float(getattr(cfg, name))
                if not math.isfinite(val):
                    return f"运动配置无效：{name}={val!r}（需要有限数）"
            if cfg.motion_compensation not in ("off", "auto", "force"):
                return f"运动配置无效：motion_compensation={cfg.motion_compensation!r}"
        except (TypeError, ValueError, OverflowError, AttributeError) as exc:
            return f"检测器配置无效：{exc}"
        return ""

    def _new_bg_model(self):
        return _FastGrayBackground(self._new_subtractor, self.cfg)

    def __init__(self, cfg: DetectorConfig) -> None:
        super().__init__(cfg)
        self._bg = self._new_bg_model()
        self._frames = 0
        # v10: compensated mode warps a single-channel uint8 previous frame
        # (warpAffine on gray is ~3x cheaper than BGR) and reuses `ctx.gray`
        # so no extra full-frame BGR2GRAY is needed. `_prev_frame` is kept as
        # a compatibility reference for callers/docs that mention it.
        self._prev_frame: np.ndarray | None = None
        self._prev_gray: np.ndarray | None = None
        self._zero_mask: np.ndarray | None = None
        self._bg_stale = 0          # 相机移动期间累计的帧数（背景模型已失效）
        self.last_mode = "bg"       # 便于调试：本帧用的是哪种模式
        self.last_error = ""
        self._frame_shape: tuple[int, ...] | None = None
        # ---- 光度曝光跳变/频闪抑制（Wave 14）：参考帧均值/标准差 ----
        self._prev_frame_luma: float | None = None
        self._prev_frame_std: float | None = None
        self._exp_streak = 0
        self._last_raw_luma: float | None = None
        self.last_exposure_compensated = False

    def _reset_stream_state(self) -> None:
        """Reset background model + previous frame (used by reset() and on
        mid-stream resolution/channel changes)."""
        self._bg = self._new_bg_model()
        self._frames = 0
        self._prev_frame = None
        self._prev_gray = None
        self._zero_mask = None
        self._bg_stale = 0
        self._prev_frame_luma = None
        self._prev_frame_std = None
        self._exp_streak = 0
        self._last_raw_luma = None
        self.last_exposure_compensated = False

    def reset(self) -> None:
        self._reset_stream_state()
        self.last_mode = "bg"
        self.last_error = ""
        self._frame_shape = None

    # ------------------------------------------------------------------
    def _blank_mask(self, shape: tuple[int, int]) -> np.ndarray:
        """Lazily allocated all-zero mask (reused read-only for empty results)."""
        h, w = int(shape[0]), int(shape[1])
        zm = self._zero_mask
        if zm is None or zm.shape != (h, w):
            zm = np.zeros((h, w), dtype=np.uint8)
            self._zero_mask = zm
        return zm

    @staticmethod
    def _sample_luma_stats(gray: np.ndarray):
        """1/8 抽样灰度均值/标准差（1080p ~0.02 ms），用于侦测全局曝光跳变。"""
        try:
            s = gray[::8, ::8]
            if s.size == 0:
                return None, None
            mean_arr, std_arr = cv2.meanStdDev(s)
            return float(mean_arr[0, 0]), float(std_arr[0, 0])
        except Exception:                                        # noqa: BLE001
            return None, None

    def _rescale_background_and_prev_gray(
        self, cur_mean: float, cur_std: float,
        ref_mean: float, ref_std: float,
    ) -> None:
        """真实曝光切换提交新基线时，把背景模型/上一帧灰度搬到新曝光档。"""
        gain = cur_std / max(ref_std, 1.0)
        if not math.isfinite(gain):
            gain = 1.0
        gain = max(0.5, min(2.0, gain))
        offset = cur_mean - gain * ref_mean
        try:
            lut = np.clip(
                np.arange(256, dtype=np.float32) * float(gain)
                + float(offset) + 0.5, 0.0, 255.0).astype(np.uint8)
        except Exception:                                        # noqa: BLE001
            return
        if isinstance(self._bg, _FastGrayBackground):
            bg16 = self._bg._bg16
            if bg16 is None:
                # 背景还在预热期：旧曝光帧的 MOG 快照不能带进新档，重建。
                self._bg = self._new_bg_model()
            else:
                try:
                    mapped = np.clip(
                        bg16.astype(np.float32) * float(gain)
                        + float(offset) * 256.0 + 0.5, 0.0, 65535.0)
                    self._bg._bg16 = mapped.astype(np.uint16)
                except Exception:                                # noqa: BLE001
                    pass
        prev_gray = self._prev_gray
        if isinstance(prev_gray, np.ndarray) and prev_gray.dtype == np.uint8:
            try:
                self._prev_gray = cv2.LUT(prev_gray, lut)
            except Exception:                                    # noqa: BLE001
                pass

    def _normalize_exposure(self, gray: np.ndarray, light):
        """光度曝光跳变/交流频闪抑制：把当前帧均值/方差对齐到参考帧。

        为什么需要：MOG2/快速背景模型与逐帧差分都假设曝光稳定。房间灯突然变亮
        或相机自动曝光跳一档时，整幅画面灰度整体平移/缩放 → 每像素都超过差分
        阈值 → 前景掩膜全屏爆白，真球反而被大团块吞掉。这里只做一次 256 项
        ``cv2.LUT`` 仿射对齐（均值 + 标准差），约 0.1~0.3 ms，几乎无成本，却把
        背景模型和上一帧拉回同一曝光基准，球与背景之间的局部差异保留。

        瞬态保护（Wave 14b）：
        - ``light.flash_spike`` 为真（标定闪光 1~2 帧）时仍把当前帧对齐到闪光前
          基线，但**绝不**用闪光帧统计覆盖 ``_prev_frame_luma/_std``；
        - 无 ``ctx`` 的独立调用也按同一档连续帧计数：1~2 帧尖峰只是被 LUT 拉回，
          参考基线保持不动；连续 >=3 帧同档偏离才认定为真实光照切换，提交新基线
          并把背景模型/上一帧按同一映射搬到新曝光档（避免背景与画面错档爆白）。
        """
        cur_mean, cur_std = self._sample_luma_stats(gray)
        if cur_mean is None or cur_std is None:
            return gray, None, None, False
        prev_mean = self._prev_frame_luma
        prev_std = self._prev_frame_std
        if prev_mean is None or prev_std is None:
            self._prev_frame_luma = cur_mean
            self._prev_frame_std = cur_std
            self._exp_streak = 0
            self._last_raw_luma = cur_mean
            return gray, cur_mean, cur_std, False
        flash_spike = bool(getattr(light, "flash_spike", False))
        delta_hint = None
        if light is not None:
            delta_hint = _finite_motion(getattr(light, "delta_luma", None), None)
        deviation = abs(cur_mean - float(prev_mean))
        # delta_luma 提示只在抽样均值也确实偏离基线时才生效：闪光帧结束后
        # delta_luma 会从 +90 跳回 -90，但画面本身已回到基线，此时不该再 LUT。
        hint_jump = (delta_hint is not None and abs(delta_hint) >= 4.0
                     and deviation >= 1.0)
        sample_jump = deviation >= 4.0
        if not (flash_spike or hint_jump or sample_jump):
            # 缓慢变化（<4 luma/帧）交给背景模型自己的 EMA 跟随
            self._prev_frame_luma = cur_mean
            self._prev_frame_std = cur_std
            self._exp_streak = 0
            self._last_raw_luma = cur_mean
            return gray, cur_mean, cur_std, False
        same_level = (
            self._exp_streak > 0 and self._last_raw_luma is not None
            and abs(cur_mean - self._last_raw_luma) <= self._EXPOSURE_SAME_LEVEL)
        self._exp_streak = (self._exp_streak + 1) if same_level else 1
        self._last_raw_luma = cur_mean
        ref_mean = float(prev_mean)
        ref_std = float(prev_std)
        if (not flash_spike
                and self._exp_streak >= self._EXPOSURE_COMMIT_FRAMES):
            # 真实光照切换（连续 >=3 帧同档偏离）：提交新基线并热搬背景模型。
            self._prev_frame_luma = cur_mean
            self._prev_frame_std = cur_std
            self._exp_streak = 0
            self._rescale_background_and_prev_gray(
                cur_mean, cur_std, ref_mean, ref_std)
            return gray, cur_mean, cur_std, False
        gain = ref_std / max(cur_std, 1.0)
        if not math.isfinite(gain):
            gain = 1.0
        gain = max(0.5, min(2.0, gain))
        offset = ref_mean - gain * cur_mean
        if abs(gain - 1.0) < 1e-4 and abs(offset) < 0.5:
            return gray, cur_mean, cur_std, False
        try:
            lut = np.clip(
                np.arange(256, dtype=np.float32) * float(gain) + float(offset) + 0.5,
                0.0, 255.0).astype(np.uint8)
            out = cv2.LUT(gray, lut)
            if not isinstance(out, np.ndarray) or out.shape != gray.shape:
                raise ValueError("cv2.LUT shape mismatch")
        except Exception:                                        # noqa: BLE001
            # 对齐失败也不能把闪光/瞬态帧统计写进参考基线。
            return gray, cur_mean, cur_std, False
        return out, cur_mean, cur_std, True

    def _compensated_mask(
        self, frame: np.ndarray, motion, gray: np.ndarray | None = None,
        thr_scale: float = 1.0,
    ) -> np.ndarray:
        """相机移动时的替代方案：对齐上一帧后做"有符号差分"，再剔除残影。

        为什么不能直接对 |差分| 取轮廓：
          差分图里同时有"物体旧位置"和"新位置"两块，叠加起来是被切过的月牙，
          圆度和径向一致性全不合格，检不出来。
        怎么区分：
          有符号差分 curr - aligned > 0 表示"这里变亮了" = 物体刚出现在这；
          < 0 表示"这里变暗了" = 物体刚从这离开（残影）。
          但物体也可能是暗的，所以两个方向都要试；
          最终用"当前帧在该区域内部与周围是否有明显反差"来判定：
          真位置 -> 内部是物体、周围是背景 -> 反差大；
          残影   -> 内部已经是背景了       -> 反差小，丢掉。

        v10 fast path: warp the cached single-channel previous gray frame,
        run the fused Rust `signed_diff_otsu_pair_u8` kernel (both polarities +
        exact OpenCV Otsu thresholds/masks in one call; falls back to OpenCV
        when the DLL is absent), and allocate the output mask only when a
        candidate actually passes the area / current-position gates.
        """
        h, w = int(frame.shape[0]), int(frame.shape[1])
        prev_gray = self._prev_gray
        if prev_gray is None and self._prev_frame is not None:
            prev_gray = cv2.cvtColor(self._prev_frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is None or prev_gray.shape[:2] != (h, w):
            return self._blank_mask((h, w))
        if gray is None or gray.shape[:2] != (h, w):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        aligned = warp_to_current(prev_gray, motion)
        if aligned.shape[:2] != (h, w):
            return self._blank_mask((h, w))
        scale = _finite_motion(thr_scale, 1.0)
        if scale is None:
            scale = 1.0
        if scale != 1.0:
            min_thr = float(max(4.0, float(self.cfg.motion_diff_min_threshold) * scale))
        else:
            min_thr = float(self.cfg.motion_diff_min_threshold)
        native = _native_core.signed_diff_otsu_pair_u8(
            gray, aligned, min_threshold=min_thr)
        if native is not None:
            masks = (native[0], native[1])
        else:
            masks = []
            for signed in (cv2.subtract(gray, aligned), cv2.subtract(aligned, gray)):
                thr, _ = cv2.threshold(signed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                thr = max(float(thr), min_thr)
                _, m = cv2.threshold(signed, thr, 255, cv2.THRESH_BINARY)
                masks.append(m)
        out: np.ndarray | None = None
        min_area = math.pi * self.cfg.min_radius ** 2 * 0.35
        max_area = math.pi * self.cfg.max_radius ** 2 * 2.5
        contrast_min = None
        if scale != 1.0:
            contrast_min = max(4.0, float(self.cfg.motion_contrast_min) * scale)

        for mask in masks:
            m = _morph_open_close(mask, 3, 5)
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area or area > max_area:
                    continue
                if self._is_current_position(gray, cnt, contrast_min=contrast_min):
                    if out is None:
                        out = np.zeros_like(gray)
                    cv2.drawContours(out, [cnt], -1, 255, -1)
        if out is None:
            return self._blank_mask((h, w))
        return out

    def _is_current_position(self, gray: np.ndarray, cnt: np.ndarray,
                             contrast_min: float | None = None) -> bool:
        """判断这块差分区域是"物体当前所在"还是"物体刚离开的残影"。

        判据：在当前帧里，这块区域的内部与紧邻周围是否有明显反差。
        物体真在这 -> 内部是物体、外面是背景，反差大；
        残影       -> 内部早已是背景，内外接近，反差小。

        ## 为什么在**紧包围盒**里算，而不是整帧

        原实现每来一个轮廓就 ``np.zeros_like(gray)`` + 在整帧上 erode/dilate/
        bitwise_not/mean —— 1280x720 下每个候选约 1.2 ms，一帧几个候选就是
        好几毫秒，而且全部是"框外恒等于 0"的白算。这里只裁到
        ``bbox ± k_out/2``（膨胀核能伸到的最远处 + 1 px 余量）：

        * `inner = erode(mask, k_in)` 只在 mask 内部收缩，天然落在包围盒里；
        * `outer = dilate(mask, k_out) & ~mask` 最远只到包围盒外 ``k_out//2`` 像素；
        * `cv2.mean(gray_crop, mask=...)` 求的是同一批像素的均值。

        所以结果与整帧版**逐位一致**（不是"近似"）：同一组掩膜像素、同一组
        灰度值、同一个 ``cv2.mean``。本机对照实测（6 种轮廓：普通/贴四边/
        1×1 退化，1280x720）逐项一致；端到端仍由
        ``selftest_synthetic`` 的 motion / fusion 场景守着。
        """
        x, y, w, h = cv2.boundingRect(cnt)
        # 膨胀核在包围盒外最多伸 k_out//2 像素；+1 是整数取整的余量。
        margin = 5 // 2 + 1
        margin = max(margin, 15 // 2 + 1)
        x0 = max(0, x - margin)
        y0 = max(0, y - margin)
        x1 = min(gray.shape[1], x + w + margin)
        y1 = min(gray.shape[0], y + h + margin)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return False
        crop = gray[y0:y1, x0:x1]
        mask = np.zeros(crop.shape[:2], np.uint8)
        shifted = (cnt.reshape(-1, 2) - (x0, y0)).astype(np.int32).reshape(-1, 1, 2)
        cv2.drawContours(mask, [shifted], -1, 255, -1)
        inner = _morph_single(mask, True, 5)
        outer = _morph_single(mask, False, 15) & cv2.bitwise_not(mask)
        if cv2.countNonZero(inner) < 8 or cv2.countNonZero(outer) < 8:
            return False
        inner_mean = float(cv2.mean(crop, mask=inner)[0])
        outer_mean = float(cv2.mean(crop, mask=outer)[0])
        need = (float(self.cfg.motion_contrast_min) if contrast_min is None
                else float(contrast_min))
        return abs(inner_mean - outer_mean) >= need

    def _segment_object(self, gray: np.ndarray, proposal: np.ndarray):
        """把差分区域当"区域提议"，在当前帧里分割出真正的球并返回轮廓。

        为什么不能直接用差分的轮廓：物体移动时，差分得到的是"旧位置 ∪ 新位置"
        减掉重叠部分后的两块月牙 —— 形状根本不圆，圆度/径向一致性全不合格。
        差分只擅长回答"哪里发生了变化"，形状还得回到当前帧去量。
        做法：在提议区域外扩一圈做局部 Otsu（对亮球暗球都成立），
        取其中形状最像球的那一块，再交给统一的打分流程。
        """
        x, y, w, h = cv2.boundingRect(proposal)
        m = int(max(w, h) * 0.8) + 6
        x0 = max(0, x - m); y0 = max(0, y - m)
        x1 = min(gray.shape[1], x + w + m); y1 = min(gray.shape[0], y + h + m)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        crop = gray[y0:y1, x0:x1]
        thr, _ = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, binary = cv2.threshold(crop, thr, 255, cv2.THRESH_BINARY)
        min_area = math.pi * self.cfg.min_radius ** 2 * 0.5
        best = None
        best_area = 0.0
        for cand in (binary, cv2.bitwise_not(binary)):
            cand = _morph_open_close(cand, 3, 3)
            cnts, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for c in cnts:
                area = cv2.contourArea(c)
                if area < min_area:
                    continue
                (ccx, ccy), rr = cv2.minEnclosingCircle(c)
                if rr < self.cfg.min_radius or rr > self.cfg.max_radius:
                    continue
                if cv2.contourArea(c) / (math.pi * rr * rr) < self.cfg.min_fill_ratio:
                    continue
                if contour_circularity(c) < self.cfg.min_circularity:
                    continue
                # 必须落在提议区域附近，否则可能是画面里别的圆形物体
                gx, gy = ccx + x0, ccy + y0
                pad = 0.4 * max(w, h) + 6
                if not (x - pad <= gx <= x + w + pad and y - pad <= gy <= y + h + pad):
                    continue
                if area > best_area:
                    best_area = area
                    best = c + np.array([[[x0, y0]]], dtype=c.dtype)
        return best

    def detect(self, frame: np.ndarray, ctx=None) -> list[Detection]:
        problem = _frame_problem(frame)
        if problem:
            self.last_error = problem
            return []
        cfg_problem = self._config_problem()
        if cfg_problem:
            self.last_error = cfg_problem
            return []
        self.last_error = ""
        shape = (int(frame.shape[0]), int(frame.shape[1]), int(frame.shape[2]))
        if self._frame_shape is not None and shape != self._frame_shape:
            # 中途换分辨率/通道数：重建背景模型与上一帧，避免旧尺寸模型崩溃
            self._reset_stream_state()
            self.last_mode = "bg"
        self._frame_shape = shape
        self._frames += 1
        cfg = self.cfg
        motion = getattr(ctx, "motion", None) if ctx is not None else None
        moving = bool(getattr(ctx, "camera_moving", False)) if ctx is not None else False
        # Reuse the pipeline's single full-frame BGR2GRAY when available; direct
        # detector callers without ctx.gray still get a valid cached gray.
        gray = getattr(ctx, "gray", None) if ctx is not None else None
        if (
            not isinstance(gray, np.ndarray) or gray.dtype != np.uint8
            or gray.ndim != 2 or gray.shape != frame.shape[:2]
        ):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        light = getattr(ctx, "lighting", None) if ctx is not None else None
        # ---- 光度曝光跳变/交流频闪抑制（先用 LUT 把当前帧拉回参考曝光）----
        gray, cur_mean, cur_std, compensated = self._normalize_exposure(gray, light)
        self.last_exposure_compensated = bool(compensated)
        # ---- 低光/低对比：轻微放宽差分与内外反差门限（normal 不变）----
        thr_scale = 1.0
        noise_sigma = 0.0
        regime = "normal"
        if bool(getattr(cfg, "adaptive_lighting", True)):
            if light is not None:
                regime = str(getattr(light, "regime", "normal") or "normal")
                mean_l = _finite_motion(getattr(light, "mean_luma", None),
                                        cur_mean if cur_mean is not None else 110.0)
                std_l = _finite_motion(getattr(light, "std_luma", None),
                                       cur_std if cur_std is not None else 50.0)
                noise_sigma = max(
                    0.0,
                    _finite_motion(getattr(light, "noise_sigma", None), 0.0)
                    or 0.0)
                if regime == "low_light":
                    thr_scale = max(0.45, min(
                        0.85, 0.45 + 0.55 * max(0.0, min(1.0, mean_l / 110.0))))
                elif regime == "overexposed":
                    thr_scale = 0.78
                elif std_l < 20.0:
                    thr_scale = min(thr_scale, 0.75)
                # 强噪声暗场里特征点法会把传感器噪声当"相机在动"（实测 magnitude
                # ~1.5 px、response ~0.4），误入补偿分支还会重置背景导致 3 帧丢失。
                # 只拦"弱位移 + 低响应"的特征估计；真实平移/大幅度运动会放行。
                if (moving and motion is not None and noise_sigma >= 2.0
                        and regime == "low_light"):
                    _mm = str(getattr(motion, "method", "") or "")
                    _mag = _finite_motion(getattr(motion, "magnitude", None), 0.0) or 0.0
                    _resp = _finite_motion(getattr(motion, "response", 1.0), 1.0)
                    if (_mm not in ("static_fast", "static")
                            and _mag < 3.0 and _resp < 0.65):
                        moving = False
            elif cur_mean is not None:
                if cur_mean <= 36.0:
                    thr_scale = 0.65
                elif cur_std is not None and cur_std < 6.0:
                    thr_scale = 0.80
        mode = cfg.motion_compensation
        use_comp = (
            mode == "force"
            or (mode == "auto" and moving)
        ) and (self._prev_gray is not None
               and self._prev_gray.shape == gray.shape
               and motion is not None and motion.has_transform)

        pre_contours = None
        if use_comp:
            fg = self._compensated_mask(frame, motion, gray, thr_scale=thr_scale)
            self.last_mode = "compensated"
            self._bg_stale += 1
            # 差分区域只当"提议"，形状回到当前帧去量
            gray_seg = gray
            proposals, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            pre_contours = []
            for p in proposals:
                obj = self._segment_object(gray_seg, p)
                if obj is not None:
                    pre_contours.append(obj)
        else:
            # MOG2 on the single gray channel is ~1.8x faster than BGR at
            # 1080p and the pipeline already computes this gray frame.
            fg = self._bg.apply(
                gray, diff_thr_scale=thr_scale, noise_sigma=noise_sigma)
            self.last_mode = "bg"
            if cfg.motion_compensation != "off" and self._bg_stale > 0:
                # 相机刚从"移动"回到"静止"：背景模型早过期了，重学几帧，
                # 否则会吐出一大块假前景，把跟踪器带跑。
                for _ in range(3):
                    self._bg.apply(gray, learningRate=1.0)
                self._bg_stale = 0
        # 调用方（pipeline）与各视频源都不会原地改帧（render 自己 copy）；
        # 这里只读旧帧做相机运动补偿，省掉每帧 1.7 ms 的全帧 copy。
        self._prev_frame = frame
        self._prev_gray = gray

        if (cfg.motion_detect_shadows and self.last_mode == "bg"
                and not getattr(self._bg, "last_mask_shadowless", False)):
            _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)  # 去掉阴影(127)
        # 注意：形态学"闭"会把团块胀大，直接导致半径偏大 -> 测深偏小。
        # 所以只用 1 次闭运算，半径的精度靠后面的圆拟合找回来。
        fg = _morph_open_close(fg, 5, 5)
        if self._frames < 5 and pre_contours is None:  # 背景还没建好
            return []
        min_area = math.pi * self.cfg.min_radius ** 2 * 0.5
        out: list[Detection] = []
        blob_records = None
        contours = None
        if pre_contours is not None:
            contours = pre_contours
        else:
            # v9：优先 Rust 单遍 RLE + Moore 外轮廓提取；DLL 缺失 / 溢出时
            # 透明回退 OpenCV findContours 路径（与改造前逐项一致）。
            native = None
            if _native_core.available() and hasattr(_native_core, "binary_circle_blobs_u8"):
                native = _native_core.binary_circle_blobs_u8(
                    fg,
                    min_area=min_area,
                    min_radius=float(self.cfg.min_radius),
                    max_radius=float(self.cfg.max_radius),
                    want_contours=True,
                )
            if native is not None:
                blob_records = native[0]
            else:
                contours, _ = cv2.findContours(
                    fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if blob_records is not None:
            for b in blob_records:
                area = float(b["area"])
                if area < min_area:
                    continue
                radius = float(b["radius"])
                if radius < self.cfg.min_radius or radius > self.cfg.max_radius:
                    continue
                circ = float(b["circularity"])
                fill = float(b["fill_ratio"])
                if int(b["contour_npts"]) >= 5:
                    fx_, fy_, r2 = (float(b["fit_cx"]), float(b["fit_cy"]),
                                    float(b["fit_radius"]))
                else:
                    fx_, fy_, r2 = (float(b["mec_cx"]), float(b["mec_cy"]),
                                    radius)
                radial = float(b["radial_consistency"])
                score = self._score_candidate(r2, circ, fill, radial)
                if score <= 0:
                    continue
                out.append(
                    Detection(x=float(fx_), y=float(fy_), radius=float(r2),
                              score=score, method=self.name,
                              contour=b.get("contour"), mask=fg,
                              parts={"circularity": circ, "fill": fill,
                                     "radial": radial})
                )
        else:
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area:
                    continue
                (cx, cy), radius = cv2.minEnclosingCircle(cnt)
                if radius < self.cfg.min_radius or radius > self.cfg.max_radius:
                    continue
                circ = contour_circularity(cnt)
                fill = float(area / (math.pi * radius * radius)) if radius > 0 else 0.0
                pts = cnt.reshape(-1, 2)
                if pts.shape[0] >= 5:
                    fx_, fy_, r2 = fit_circle_robust(pts)
                else:
                    fx_, fy_, r2 = float(cx), float(cy), float(radius)
                radial = radial_consistency(pts, fx_, fy_, r2)
                score = self._score_candidate(r2, circ, fill, radial)
                if score <= 0:
                    continue
                out.append(
                    Detection(x=float(fx_), y=float(fy_), radius=float(r2), score=score,
                              method=self.name, contour=pts, mask=fg,
                              parts={"circularity": circ, "fill": fill, "radial": radial})
                )
        out.sort(key=lambda d: d.score, reverse=True)
        return out
