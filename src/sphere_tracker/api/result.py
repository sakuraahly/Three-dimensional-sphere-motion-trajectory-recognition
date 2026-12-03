"""结构化结果类型：把"人话判定"换成**机器可判定的 code + 数字**。

为什么需要它
------------
旧实现把判定结果放成**中文字符串**：

    calib/stereo_calib.py:865/887/891   res.grade = "不可用" / "优秀" / "可用"
    calib/stereo_calib.py:1474-1484     优秀 / 可用 / 勉强可用 / 不可用（joint）
    calib/params.py:499-505             quality["verdict"], quality["grade"]

于是**唯一**能做的判断是字符串比较：

    stereo/record_plan.py:130   return "仅链路测试" in str(quality.get("verdict"))
    apps/_workbench.py:103      re.search(r"平均亮度[：:]\\s*left=...")

这两处一旦碰上 i18n（`verdict` 被翻译）就**静默失效**：不报错、不抛异常，
只是判定从此恒为 False / 恒为 None。机器需要的不是人话，是 code。

本模块与旧实现的边界
--------------------
* 这里**不重新判定**标定好坏 —— 判定仍然是 `calib/stereo_calib.py` 的唯一职责
  （`_apply_chain_verdict` 与 `calibrate_stereo` 收尾处）。本模块只做两件事：
  ① 把已经落在 `res.grade` / `quality["grade"]` 里的中文映射成 `GRADE_CODES`；
  ② 把**数值**（rms / epipolar_rms / baseline_mm / board_area …）整理成 dict，
     并从数值与**配置常量**（不是从中文文本）推出机器可读的 reason id。
* `LEGACY_GRADE_TO_CODE` 是这张映射表的**唯一产地**。`tests/selftest_api_kernel.py`
  对它做双向断言与"故意改错一项必须变红"的反向自证。
* 中文原文不丢：放进 `CalibQuality.original`，由 `message()` 拼回人话。
  i18n 从此只需要覆盖 `message()` 里的模板，不需要覆盖**判定本身**。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

__all__ = [
    "GRADE_CODES",
    "LEGACY_GRADE_TO_CODE",
    "CODE_TO_LEGACY_GRADE",
    "grade_code_of",
    "CalibQuality",
    "FrameCheck",
    "PairEvent",
]


# --------------------------------------------------------------------------
# 等级编码：**只此一份**
# --------------------------------------------------------------------------
#: 全部合法等级码。顺序 = 从好到坏，调用方可以直接比下标排序。
GRADE_CODES: tuple[str, ...] = ("excellent", "usable", "marginal", "unusable",
                                "insufficient")

#: 旧实现的中文 grade -> 新 code。**这张表是唯一产地**，别处不许再写一份。
#:
#: ``""`` -> ``"insufficient"``：旧实现里 grade 为空只有一种含义 ——
#: 数据不足，判定根本没跑（`stereo_calib.py:1279` 的"数据不足或左右数量不一致"）。
#: 它不是"不可用"（那是算完了、物理上对不上），所以单列一档。
LEGACY_GRADE_TO_CODE: dict[str, str] = {
    "优秀": "excellent",
    "可用": "usable",
    "勉强可用": "marginal",
    "不可用": "unusable",
    "": "insufficient",
}

#: 上表的逆映射。`tests/selftest_api_kernel.py` 断言两者严格互逆。
CODE_TO_LEGACY_GRADE: dict[str, str] = {code: grade for grade,
                                        code in LEGACY_GRADE_TO_CODE.items()}


def grade_code_of(legacy_grade: Any) -> str:
    """旧中文 grade -> 等级码。**读的是模块级表**，不复制、不缓存。

    未知取值一律回落 ``"insufficient"`` 而**不抛异常**：这份函数会在读取
    历史 JSON 的路径上被调用，一份 2026-10 的老文件不该让新内核崩掉。
    调用方需要知道"是不是真的读到了"就查 ``CalibQuality.reasons`` 里的
    ``"legacy_grade_unknown"``。
    """
    text = "" if legacy_grade is None else str(legacy_grade).strip()
    return LEGACY_GRADE_TO_CODE.get(text, "insufficient")


# --------------------------------------------------------------------------
# 人话模板（i18n 只需要覆盖这几个短句）
# --------------------------------------------------------------------------
_CODE_TITLE: dict[str, str] = {
    "excellent": "优秀",
    "usable": "可用",
    "marginal": "勉强可用",
    "unusable": "不可用",
    "insufficient": "证据不足",
}

_REASON_TEXT: dict[str, str] = {
    "not_ok": "旧判定 ok=False",
    "forced_unusable": "强制保存的不可用测试标定（仅链路测试）",
    "legacy_grade_unknown": "旧记录里的 grade 不在已知取值内",
    "legacy_grade_missing": "旧记录里没有 grade，从 verdict 前缀推出",
    "no_grade_recorded": "这份记录里既没有 grade 也没有 verdict",
    "ok_derived": "ok 由等级推出（旧记录不存 ok）",
    "metric_not_finite": "有指标不是有限数（该值未测量，不是 0）",
    "board_area_below_good": "板占画面比例低于「优秀」下限",
    "below_target_precision": "精度只到「勉强可用」档",
    "cross_check_present": "记录带跨路一致性数据",
}


def _tr(t: Callable[[str], str] | None) -> Callable[[str], str]:
    """`t` 归一化：None -> 原样返回，保证 `message()` 在任何调用点都可用。"""
    return t if callable(t) else (lambda text: text)


# --------------------------------------------------------------------------
# CalibQuality
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class CalibQuality:
    """替代 `res.grade`(str, 中文) + `res.verdict`(str, 中文长句)。

    * ``code`` 是**唯一**可做逻辑判断的字段（取值见 ``GRADE_CODES``）；
    * ``ok`` 与旧判定逐项一致（`res.ok`；旧记录不存 ok 时由等级推出，
      并在 ``reasons`` 里记 ``"ok_derived"``，不假装是原值）；
    * ``metrics`` 是数值；缺测的量保留 ``nan`` 而**不填 0**
      （"没测到"与"测到 0"是两件事，填 0 是本项目栽过的坑）；
    * ``reasons`` 只放**机器可读的 id**，且只从数字 / 配置常量推出，
      **绝不从中文文本里正则抠** —— 那是旧实现 i18n 即失效的根因；
    * ``original`` 是旧实现的原样文本（中文 verdict），只为可追溯；
      任何判定都不许读它。
    """

    code: str
    ok: bool
    forced_unusable: bool
    metrics: dict[str, float] = field(default_factory=dict)
    reasons: tuple[str, ...] = ()
    #: 旧实现的原文（`quality["verdict"]` / `res.verdict`）。
    #: **不参与任何判定**，只给人看 / 给日志留证。
    original: str = ""

    def __post_init__(self) -> None:
        # frozen dataclass 也能保住"字段内容不被外部改写"：自持一份 dict 副本。
        object.__setattr__(self, "metrics", dict(self.metrics))
        if self.code not in GRADE_CODES:
            raise ValueError(
                f"CalibQuality.code={self.code!r} 非法：只支持 "
                f"{' / '.join(GRADE_CODES)}")

    # ------------------------------------------------------------------
    @property
    def legacy_grade(self) -> str:
        """对应的旧中文 grade（`CODE_TO_LEGACY_GRADE` 的逆查）。

        提供它是为了让**过渡期**的调用方（仍按中文比较的老代码）能一行接上，
        而不是各自再写一张映射表。
        """
        return CODE_TO_LEGACY_GRADE.get(self.code, "")

    def message(self, t: Callable[[str], str] | None = None) -> str:
        """人话。``t`` 是翻译函数（``apps/i18n.t`` 或任何 ``str -> str``）。

        结构刻意固定成三段，好让 i18n 只覆盖**模板**：
        「等级标题」+「；机器读到的原因」+「原判定：<旧中文>」。

        最后一段保留中文原文是**有意的**：那是历史记录里的原文，翻译它等于
        伪造记录。要在英文界面里隐藏它，传一个把该段吃掉的做法是
        ``t=lambda s: ""`` 的反面 —— 请改用 ``skeleton()`` 只取前两段。
        """
        tr = _tr(t)
        parts = [tr(_CODE_TITLE.get(self.code, self.code))]
        reasons = [tr(_REASON_TEXT[r]) for r in self.reasons if r in _REASON_TEXT]
        if reasons:
            parts.append("；".join(reasons))
        if self.original:
            parts.append(f"原判定：{self.original}")
        return " —— ".join(parts)

    def skeleton(self, t: Callable[[str], str] | None = None) -> str:
        """只要「等级 + 原因」两段（不带中文原文）—— 英文界面用这个。"""
        tr = _tr(t)
        reasons = [tr(_REASON_TEXT[r]) for r in self.reasons if r in _REASON_TEXT]
        head = tr(_CODE_TITLE.get(self.code, self.code))
        return f"{head} —— {'；'.join(reasons)}" if reasons else head


# --------------------------------------------------------------------------
# FrameCheck
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class FrameCheck:
    """单路一帧的画质结论：替代 `calib/capture.py:325` 附近那行 print 文案。

    旧路径（`calib/capture.py`）把指标算完就只打了半句话（而且只在"整组偏软"
    时才说），真正的数字全留在 `BoardObservation` 里没有出口 —— 于是消费方
    只能去正则反解 stdout（`apps/_workbench.py:103`）或去 `session.checks`
    里翻「平均亮度：left=…」（`apps/record_stereo.py:1333`）。

    **每个字段的口径都在 `sphere_tracker/api/kernel.check_frame` 的文档串里
    写明来源**，这里只约束语义：
    ``mean_brightness`` 是**整帧**灰度均值（与「平均亮度」那行同口径），
    ``board_area_ratio`` 是角点凸包面积 / 画面面积（与标定闸同口径）。
    ``ok`` 只覆盖**单路**结构性门限；成对判据仍在 ``calib.capture``。
    """

    side: str
    mean_brightness: float
    sharpness: float
    board_area_ratio: float
    ok: bool
    reasons: tuple[str, ...] = ()

    def message(self, t: Callable[[str], str] | None = None) -> str:
        """人话：``左：亮度 127.5，清晰度 4063，板占 31.8%（通过）``。"""
        tr = _tr(t)
        verdict = tr("通过") if self.ok else tr("不通过")
        why = ""
        if self.reasons:
            why = "（" + "；".join(self.reasons) + "）"
        return (f"{self.side}：" + tr("亮度") + f" {self.mean_brightness:.1f}，"
                + tr("清晰度") + f" {self.sharpness:.0f}，"
                + tr("板占") + f" {self.board_area_ratio * 100:.1f}%"
                f" —— {verdict}{why}")


# --------------------------------------------------------------------------
# PairEvent
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PairEvent:
    """替代 `stereo/pair_source.py` 里 27 处 print 的一个事件。

    ``code`` 是**稳定枚举**（"opening" / "opened" / "negotiated" / "fallback"
    / "failed" / …），``detail`` 是原文（可能含中文 / 数字 / 多行），
    ``data`` 是可选结构化补充。消费方判 ``code``，人读 ``detail``。

    放这里（而不是 ``events.py``）是因为它是一个**结果类型**：`open_pair`
    会把事件收进返回值。``events.py`` 负责"怎么产生/分发"，并且从这里
    re-export 同一个类对象（`isinstance` 在两处都成立）。
    """

    code: str
    level: str
    detail: str = ""
    data: Mapping[str, Any] | None = None
