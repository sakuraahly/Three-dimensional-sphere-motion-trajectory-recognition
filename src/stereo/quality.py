"""双目「质量口径」唯一产地：覆盖率四态 + 用户可见状态（几何异常优先）。

为什么放在 ``src/stereo/`` 而不是某个入口里：离线入口
（``apps/run_stereo_video.py``）与实时入口（``apps/run_realtime_stereo.py``）
必须给出**同一套**语义 —— 有效帧数、匹配数、覆盖率四态、左右漏检 / 门限拒绝
计数。任何一处再写一遍阈值，两处迟早各说各话（本项目已因两套门限互相打架
翻过车，见 ``docs/交接文档.md``）。

本模块**只做纯计算**：不 import cv2 / scipy / apps，也不读写文件。这样判据
可以直接 import 它、入口也不需要为了用它去拉起重依赖。

四态判据（``coverage_block``）：
    - ``effective_frames < COVERAGE_MIN_EFFECTIVE`` -> ``insufficient_samples``
    - ``>= COVERAGE_MIN_EFFECTIVE`` 且 0 匹配       -> ``zero_match``
    - ``>= COVERAGE_MIN_EFFECTIVE`` 且匹配率偏低     -> ``low``
    - 其余                                          -> ``adequate``

``low`` / ``adequate`` 只是「匹配覆盖」的产品提示，**不是精度保证**：几何守卫
没判出问题也**不等于**结果可信。
"""

from __future__ import annotations

#: 有效帧少于此数就不下结论（样本太少，中位数 / 比率都会误导人）。
COVERAGE_MIN_EFFECTIVE = 30
#: 匹配率低于此线标 ``low``（「值得复查」的产品提示，非精度阈值）。
COVERAGE_LOW_RATE = 0.5

#: ``user_visible_status`` 视为「几何异常」的结论（优先级高于覆盖率）。
GEOMETRY_ANOMALY_STATUSES = ("geometry_mismatch", "detection_quality")


def coverage_block(n_matched, effective_frames, match_rate=None) -> dict:
    """把「最终配对覆盖度」翻成一个**独立**的复核标记。

    **只作标注**：不参与几何 ``verdict`` 判定，也不改动任何既有键 ——
    旧消费者读到的质量块一字不变，多出来的这个键可忽略。

    ``COVERAGE_LOW_RATE`` 这条线只表示「匹配率偏低、值得复查」，**不代表精度
    保证** —— 达标不等于结果可信，只是没低到该报警的程度。

    数据源是**最终** ``n_matched`` 与非负 ``effective_frames``（已扣预热期）。
    ``match_rate`` 显式给出时就以它为准（入口算好的最终值），否则按
    ``n_matched / effective_frames`` 现算。
    """
    eff = max(0, int(effective_frames or 0))
    nm = int(n_matched or 0)
    rate = nm / eff if eff > 0 else 0.0
    if match_rate is not None:
        rate = float(match_rate)
    if eff < COVERAGE_MIN_EFFECTIVE:
        status = "insufficient_samples"
    elif nm <= 0:
        status = "zero_match"
    elif rate < COVERAGE_LOW_RATE:
        status = "low"
    else:
        status = "adequate"
    return {
        "n_matched": nm,
        "effective_frames": eff,
        "match_rate": rate,
        "status": status,
    }


def quality_from_record(rec, *, match_rate: float | None = None) -> dict:
    """从一个「重建器 / 记录」对象读出与离线一致的质量字段（不重算统计量）。

    只读这些属性（缺省按 0 处理，不编数）：``n_frames`` / ``n_matched`` /
    ``warmup_frames`` / ``n_no_left`` / ``n_no_right`` / ``n_rejected``。
    分母按有效帧（扣预热期）计算，**不拿 samples 长度当分母** —— samples 会因
    平滑 / 滤波短于帧数。预热长于帧数时 ``effective_frames`` 夹到非负。
    """
    warmup = max(0, int(getattr(rec, "warmup_frames", 0) or 0))
    n_frames = max(0, int(getattr(rec, "n_frames", 0) or 0))
    effective = max(0, n_frames - warmup)
    n_matched = int(getattr(rec, "n_matched", 0) or 0)
    rate = (float(match_rate) if match_rate is not None
            else (n_matched / effective if effective > 0 else 0.0))
    return {
        "match_rate": rate,
        "n_matched": n_matched,
        "effective_frames": effective,
        "warmup_frames": warmup,
        "n_no_left": int(getattr(rec, "n_no_left", 0) or 0),
        "n_no_right": int(getattr(rec, "n_no_right", 0) or 0),
        "n_rejected": int(getattr(rec, "n_rejected", 0) or 0),
        "coverage": coverage_block(n_matched, effective, rate),
    }


def geometry_kind(verdict) -> str:
    """几何结论的三档字符串：``unknown`` / ``ok`` / ``geometry_mismatch``。

    ``unknown`` = 还没有几何证据（样本不足，或大角度模式本就不做极线判读）。
    这种情况**保持中性** —— 不冒充「几何 ok」，也不冒充「有问题」。
    ``verdict`` 只要带 ``suspect`` 属性即可（不 import 几何模块，保持轻依赖）。
    """
    if verdict is None:
        return "unknown"
    return "geometry_mismatch" if bool(getattr(verdict, "suspect", False)) else "ok"


def user_visible_status(*, coverage_status: str, geometry_status: str = "",
                         geometry_suspect: bool = False) -> str:
    """把覆盖率与几何结论合成**一个**用户可见状态（几何异常优先）。

    规则：

    - 几何判成异常（``geometry_suspect``）-> 取几何结论（``geometry_mismatch``
      或 ``geometry_status``），**优先于**覆盖率；
    - 否则一律回落到覆盖率四态 —— 于是「几何 ok / 无证据」**绝不掩盖**
      ``insufficient_samples`` / ``zero_match`` / ``low``。大角度没有几何证据时
      也是这条：直接给覆盖率状态，保持中性。
    """
    if geometry_suspect:
        return geometry_status or "geometry_mismatch"
    return coverage_status or "unknown"
