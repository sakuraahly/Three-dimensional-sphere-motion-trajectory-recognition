"""统一信封：给 Python↔JS/Tk 的桥一个**带 schema / version / 错误码**的契约。

为什么需要它
------------
现有两个桥（`apps/tools/query_app_state.py:238`、`apps/tools/app_command.py:645`）
的信封只有 ``{"ok": ...}``：

    {ok: true,  data: ...}                                    # 成功
    {ok: false, error: "ValueError: params must be JSON: ..."} # 失败

三个后果，全部真实发生过：

1. **没有 schema / version** —— Python 侧改一个键名，JS 侧拿到 ``undefined``，
   界面显示 0 条、退出码 0、**无任何报错**（`docs/planbooks/` 那轮的就是这个）。
2. **没有错误码** —— 失败原因只有 ``f"{type(exc).__name__}: {exc}"`` 一个字符串。
   调用方要区分"参数错（该改输入）"和"硬件没有（该插相机）"只能正则匹配人话，
   i18n 一覆盖就失效 —— 与旧内核 `grade = "可用"` 是同一个病。
3. **没有 hint** —— 失败后下一步全靠猜。

本模块给出的替代是 ``Envelope``：``schema`` + ``version`` + ``ok`` + ``code``
（``ErrorCode`` 枚举）+ ``data`` + ``error`` + ``hint``。

与旧实现的边界
--------------
* **不动** `query_app_state.py` / `app_command.py` 一个字节，也不改 `main.js`。
  新信封是**并存**的第二套契约，`apps/tools/*` 想用它的那天才接。
* ``to_json()`` 只用标准库 ``json``，``ensure_ascii=False`` —— 中文数据原样，
  与旧桥现有的 ``json.dumps(..., ensure_ascii=False)`` 一致（否则中文路径会被转成
  Unicode 转义，JS 侧仍然解析得出来，但日志里没法读）。
* ``from_exception`` 的映射**只按异常类型**分档，**不看异常文本**：
  文本是给人看的，随时可能被翻译；类型是代码的一部分。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Mapping

__all__ = [
    "BRIDGE_SCHEMA",
    "BRIDGE_VERSION",
    "ErrorCode",
    "Envelope",
]

#: 信封的 schema 名。消费方必须校验它 —— 名字对不上说明拿到了别的东西。
BRIDGE_SCHEMA = "sphere-bridge"

#: 契约版本。**破坏性改动必须 +1**（键改名 / 语义变化），加字段不用。
BRIDGE_VERSION = 1


class ErrorCode(str, Enum):
    """失败/成功的**稳定**取值。``str`` 子类，``json`` 里直接是字符串。

    ``OK`` 也在枚举里（而不是 None）：成功与失败走同一套 code 查找逻辑，
    消费方不需要一路 ``if (code == null)``。

    取值刻意**粗**：调用方只需要据此决定"重试 / 改输入 / 报硬件"三选一。
    具体原因在 ``error``（人话）与 ``data``（可结构化的事实）里。
    """

    OK = "ok"
    BAD_PARAMS = "bad_params"                  # 参数不合法 / 缺参数 / JSON 坏
    NOT_FOUND = "not_found"                    # 路径、会话、任务 key 不存在
    PRECONDITION = "precondition_failed"       # 预检不通过（相机没绑 / 有任务在跑）
    TIMEOUT = "timeout"                        # 子进程 / 设备超时
    HARDWARE = "hardware_unavailable"          # 相机打不开 / 驱动挂了
    INTERNAL = "internal"                      # 其余：本侧代码的锅


#: 异常类型 -> 错误码。**顺序即优先级**（先命中先用）。
#:
#: 只按类型分档，不看文本：`RuntimeError` 在旧实现里同时承担"配置错"与
#: "硬件打不开"，所以它只能落到 `INTERNAL`；真要区分得靠 `data` 里的字段
#: （例如 `open_pair` 的 ``applied``）。
_EXC_TO_CODE: tuple[tuple[type, ErrorCode], ...] = (
    (ModuleNotFoundError, ErrorCode.INTERNAL),
    (FileNotFoundError, ErrorCode.NOT_FOUND),
    (KeyError, ErrorCode.NOT_FOUND),
    (TimeoutError, ErrorCode.TIMEOUT),
    (ValueError, ErrorCode.BAD_PARAMS),
    (TypeError, ErrorCode.BAD_PARAMS),
    (PermissionError, ErrorCode.HARDWARE),
    (OSError, ErrorCode.HARDWARE),
)


def _code_for(exc: BaseException) -> ErrorCode:
    for exc_type, code in _EXC_TO_CODE:
        if isinstance(exc, exc_type):
            return code
    return ErrorCode.INTERNAL


def _hint_for(exc: BaseException) -> str:
    """失败后**可执行**的下一步（人话，可能被翻译）。

    刻意只对几类常见异常给具体建议：给不出具体建议时说清"看日志哪一行"，
    比编一句套话有用。
    """
    code = _code_for(exc)
    if code is ErrorCode.BAD_PARAMS:
        return "检查参数名与取值：桥只接受白名单里的键（见 describe.commands()）"
    if code is ErrorCode.NOT_FOUND:
        return "先跑一次对应的查询命令确认这个对象真的存在"
    if code is ErrorCode.TIMEOUT:
        return "放宽超时，或先从 /ports 面板确认设备没有挂死"
    if code is ErrorCode.HARDWARE:
        return "python apps/tools/cameras.py list 看设备；拔插后重试"
    return "看 stderr 的完整堆栈；本侧的 bug 不要靠重试绕过"


@dataclass(frozen=True)
class Envelope:
    """一条桥应答。字段语义写在 `envelope.py` 模块文档串里。

    ``data`` 只在成功时有意义；``error``/``hint`` 只在失败时非空。
    **两者同时出现在一份信封上是允许的**：`app_command.preflight` 的
    "预检不通过"仍然是一次成功的调用（``ok=True``），结论在 ``data.ok`` 里 ——
    那是检查结论，不是桥坏了。
    """

    schema: str = BRIDGE_SCHEMA
    version: int = BRIDGE_VERSION
    ok: bool = True
    code: str = ErrorCode.OK.value
    data: Any = None
    error: str = ""
    hint: str = ""

    def __post_init__(self) -> None:
        allowed = {c.value for c in ErrorCode}
        if self.code not in allowed:
            raise ValueError(f"Envelope.code={self.code!r} 非法：只支持 "
                             f"{' / '.join(sorted(allowed))}")

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        """一行 JSON（UTF-8 原样，不转义中文）。"""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str | bytes) -> "Envelope":
        """解析回来。**缺 schema/version 就抛** —— 那是"拿到了别的东西"。"""
        doc = json.loads(raw)
        if not isinstance(doc, Mapping):
            raise ValueError("信封必须是一个 JSON 对象")
        if doc.get("schema") != BRIDGE_SCHEMA:
            raise ValueError(f"schema 不是 {BRIDGE_SCHEMA!r}：{doc.get('schema')!r}")
        version = doc.get("version")
        if version != BRIDGE_VERSION:
            raise ValueError(
                f"信封版本 {version!r} 与本侧 {BRIDGE_VERSION} 不一致 —— "
                "不要猜字段，先对齐两端（describe.py 能列出本侧全部命令）")
        return cls(schema=str(doc["schema"]), version=int(version),
                   ok=bool(doc.get("ok")), code=str(doc.get("code") or ""),
                   data=doc.get("data"), error=str(doc.get("error") or ""),
                   hint=str(doc.get("hint") or ""))

    # ------------------------------------------------------------------
    @classmethod
    def ok_with(cls, data: Any) -> "Envelope":
        return cls(ok=True, code=ErrorCode.OK.value, data=data)

    @classmethod
    def failure(cls, code: ErrorCode | str, error: str, *,
                hint: str = "", data: Any = None) -> "Envelope":
        value = code.value if isinstance(code, ErrorCode) else str(code)
        return cls(ok=False, code=value, data=data, error=error, hint=hint)

    @classmethod
    def from_exception(cls, exc: BaseException) -> "Envelope":
        """异常 -> 失败信封。

        ``error`` 是**非空**的（哪怕异常消息为空，也写出类型名）：
        一份 ``ok=False`` 但 ``error=""`` 的信封等于让调用方无从上手。
        """
        name = type(exc).__name__
        message = str(exc).strip()
        # 空消息 / 消息就是类型名（`FileNotFoundError()` 会打印成
        # "FileNotFoundError: FileNotFoundError"）都收敛成类型名一次。
        error = message if message and message != name else name
        return cls(ok=False, code=_code_for(exc).value,
                   error=f"{name}: {error}" if error != name else name,
                   hint=_hint_for(exc))
