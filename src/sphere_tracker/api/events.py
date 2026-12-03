"""把 `print` 变成事件回调：旧实现不改一个字节，新调用方拿到结构化事件流。

为什么需要它
------------
`stereo/pair_source.py` 有 **27 处 `print`**（`from_args` + `CameraPairReader`
全链），它们既是"给用户看的日志"，也是**唯一**的进度出口。库层不该有输出通道，
但在不动旧实现的前提下，新内核不能靠"再写一份取帧逻辑"来获得事件 ——
那样两份实现迟早分叉（本项目头号教训）。

所以这里做的是**最小侵入的桥**：`redirect_stdout` 到一块缓冲区，按行切出来，
再用**由调用方给出的规则**把每行归到一个稳定的 ``code``/``level``。

与旧实现的边界
--------------
* 本模块**不解析业务数字**（不去抠"亮度 127.5"），只做「行 -> (code, level)」。
* 规则表 `DEFAULT_RULES` 是**唯一产地**，且每条都带"为什么"；它**只匹配
  旧实现里实际存在的行前缀**（可从 `stereo/pair_source.py` 的 grep 结果逐个
  对上）。行不认识就归 ``"log"``/``"info"`` —— 宁可粗，不许丢。
* 线程安全：旧实现用 `threading.Thread` 并行开两路相机，多个线程会同时
  `print`。Python 的 `redirect_stdout` **只改 `sys.stdout` 一个属性**，
  对本进程所有线程都生效；这里再串行化写缓冲，避免行被劈开。
"""

from __future__ import annotations

import io
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Sequence

from .result import PairEvent

__all__ = [
    "PairEvent",
    "EVENT_CODES",
    "DEFAULT_RULES",
    "Rule",
    "classify",
    "capture_prints",
    "PrintToEvents",
]


#: 事件码全集。``open_pair`` 只产出这里的取值 —— 消费方按它写分支即可。
#: ``"log"`` 是兜底（不认识的行**不许丢**，丢日志等于让排障失明）。
EVENT_CODES: tuple[str, ...] = (
    "high_speed",     # 高速预设被应用
    "auto_pick",      # --left/--right = auto 时的自动挑选结果
    "backend",        # 后端锁定 / 显式编号的说明
    "opening",        # 开始一次打开尝试（并行开两路 / 成对自适应某一档）
    "opened",         # 两路都已打开
    "camera_info",    # 单台相机的分辨率 / 帧率描述
    "negotiated",     # 成对自适应定案（档位 + 帧率 + 历史）
    "fallback",       # 回退：MF->OpenCV、备用相机、时间戳配对回退索引配对
    "warning",        # 带 [警告] 前缀的行
    "pairing",        # 时间戳配对 / 金丝雀 / 同步偏移说明
    "video",          # 视频源信息
    "directory",      # 图片目录源信息
    "failed",         # 失败（本模块在异常路径上补发，见 `kernel.open_pair`）
    "log",            # 兜底
)

_LEVELS = ("info", "warning", "error")


@dataclass(frozen=True)
class Rule:
    """一条「行前缀 -> 事件码/级别」规则。

    ``prefixes`` 命中即算（`str.startswith`，大小写敏感 —— 旧实现的标签是
    固定的 ASCII 方括号或固定中文词，不需要模糊匹配）。``code`` 是产出的事件码，
    ``level`` 是级别。``contains`` 用于没有固定前缀、但有稳定关键词的行。
    """

    code: str
    level: str = "info"
    prefixes: tuple[str, ...] = ()
    contains: tuple[str, ...] = ()

    def match(self, line: str) -> bool:
        if self.prefixes and line.startswith(self.prefixes):
            return True
        return bool(self.contains) and any(k in line for k in self.contains)


#: 默认规则表 —— **顺序即优先级**（先命中先用）。
#:
#: 每条都对着 `stereo/pair_source.py` 里实际存在的行写：
#:   ``[警告]``                                   -> warning
#:   ``[成对自适应] 试 …`` / ``并行打开两路相机``   -> opening
#:   ``[成对自适应] 定案 …``                       -> negotiated
#:   ``[自动选择] 左 #…``                          -> auto_pick
#:   ``[后端] …``                                  -> backend
#:   ``[高速预设] …``                              -> high_speed
#:   ``[时间戳配对] …`` / ``[金丝雀] …`` / ``同步偏移 …`` -> pairing
#:   ``相机 #N: 1920x1080 @ …``                    -> camera_info
#:   ``视频：…`` / ``图片：…``                     -> video / directory
#:   回退类（MF 打不开 -> OpenCV、备用相机顶上、时间戳配对回退索引配对）
#:                                                 -> fallback（同时是 warning）
DEFAULT_RULES: tuple[Rule, ...] = (
    Rule("warning", "warning", prefixes=("[警告]",)),
    Rule("fallback", "warning",
         contains=("回退 OpenCV", "改用备用相机", "回退索引配对", "金丝雀未接管")),
    Rule("opening", "info", prefixes=("[成对自适应] 试",), contains=("并行打开两路相机",)),
    Rule("opened", "info", contains=("两路都已打开",)),
    Rule("negotiated", "info", prefixes=("[成对自适应] 定案",)),
    Rule("auto_pick", "info", prefixes=("[自动选择]",)),
    Rule("backend", "info", prefixes=("[后端]",)),
    Rule("high_speed", "info", prefixes=("[高速预设]",)),
    Rule("pairing", "info", prefixes=("[时间戳配对]", "[金丝雀]", "同步偏移 ")),
    Rule("camera_info", "info", prefixes=("相机 ",)),
    Rule("video", "info", prefixes=("视频：",)),
    Rule("directory", "info", prefixes=("图片：",)),
    Rule("log", "info"),
)


def classify(line: str, rules: Sequence[Rule] = DEFAULT_RULES) -> tuple[str, str]:
    """一行 -> ``(code, level)``。不认识的行走最后一条兜底规则。"""
    text = line.rstrip("\r\n")
    for rule in rules:
        if rule.match(text):
            return rule.code, rule.level
    return "log", "info"


# --------------------------------------------------------------------------
# 输出重定向
# --------------------------------------------------------------------------
class _LineBuffer(io.TextIOBase):
    """行式文本流：每写完一整行就回调一次。

    为什么要"行式"而不是"最后一次性取回"：旧实现在**打开相机的过程中**
    就会打印进度（单台可能等 20 秒以上），一次性交付等于让调用方在整个等待
    期间没有任何事件 —— 那和旧的"黑屏等待"没有区别。
    """

    def __init__(self, sink: Callable[[str], None]) -> None:
        self._sink = sink
        self._lock = threading.Lock()
        self._partial = ""

    # `print()` 会调 write() 写正文、再调 write() 写换行，所以要自己攒行。
    def write(self, text: str) -> int:                      # type: ignore[override]
        if not text:
            return 0
        with self._lock:
            buf = self._partial + text
            lines = buf.split("\n")
            self._partial = lines.pop()
            for line in lines:
                self._sink(line)
        return len(text)

    def flush(self) -> None:                                # type: ignore[override]
        with self._lock:
            rest, self._partial = self._partial, ""
        if rest:
            self._sink(rest)

    @property
    def encoding(self) -> str:                              # type: ignore[override]
        return "utf-8"

    def isatty(self) -> bool:                               # 旧代码里若有 tqdm / colorama 会问它
        return False


@contextmanager
def capture_prints(sink: Callable[[str], None]) -> Iterator[None]:
    """把 `sys.stdout` 换成行式缓冲，逐行交给 `sink`；退出时恢复并冲尾。

    **只换 `sys.stdout`**：`sys.stderr` 不动（旧实现的 argparse 报错走 stderr，
    那不属于事件流）。也不动 `logging` —— 库层的 logger 有自己的 handler。
    """
    buf = _LineBuffer(sink)
    prev = sys.stdout
    sys.stdout = buf                                        # type: ignore[assignment]
    try:
        yield
    finally:
        sys.stdout = prev                                   # type: ignore[assignment]
        buf.flush()


class PrintToEvents:
    """把事件交给 ``on_event`` 的适配器；``on_event=None`` 时安静地把事件收起来。

    为什么要"收起来"而不是"丢掉"：`open_pair` 在没有 ``on_event`` 的调用点
    也必须能回答"刚才发生了什么"（返回值里有 ``events``）。丢掉就等于
    回到了"库层吐 stdout、没有出口"的老问题。
    """

    def __init__(self,
                 on_event: Callable[[PairEvent], None] | None = None,
                 rules: Sequence[Rule] = DEFAULT_RULES) -> None:
        self.on_event = on_event
        self.rules = rules
        self.events: list[PairEvent] = []
        self._lock = threading.Lock()

    def emit(self, event: PairEvent) -> None:
        with self._lock:
            self.events.append(event)
        cb = self.on_event
        if cb is not None:
            cb(event)

    def feed(self, line: str) -> None:
        """一行原始 stdout -> 一条事件（走规则表）。"""
        code, level = classify(line, self.rules)
        self.emit(PairEvent(code=code, level=level, detail=line))

    # ------------------------------------------------------------------
    def codes(self) -> list[str]:
        """收到过的事件码（去重、保序）—— 判据里用来断言"该有的都出现了"。"""
        seen: list[str] = []
        for e in self.events:
            if e.code not in seen:
                seen.append(e.code)
        return seen

    def warnings(self) -> list[PairEvent]:
        return [e for e in self.events if e.level in ("warning", "error")]

    def lines(self) -> Iterable[str]:
        return (e.detail for e in self.events)
