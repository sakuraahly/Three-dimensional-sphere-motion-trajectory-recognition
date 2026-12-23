"""跨进程任务注册表：把"谁在跑"写到一个大家都能读的地方。

为什么需要它（2026-11-18 用户报"很多任务在执行的时候没有进入任务管理器"）
------------------------------------------------------------------------------
新 GUI 的 ``TaskRunner`` 只登记**它自己 spawn 的子进程**。但有一类任务根本
不经过它：

- ``apps/data_manager.py`` 是**独立进程**（由门厅 ``tasks.start`` 起的），
  它内部的 zip 导出在线程里跑、轨迹导出同步跑在 UI 线程 —— 父进程的
  ``TaskRunner`` 对这两件事**一无所知**；
- 数据管理里开的 3D 查看器是 ``Popen`` 后 fire-and-forget，关窗后是真孤儿。

项目里没有 socket / 共享内存 / 任务注册表，``logs/tasks/<日期>/*.log`` 是
**只写不读**的被动日志，不能当权威源。于是补这一份极小的 append-only 账本：
每个任务写一行 ``start``、结束时再写一行 ``end``；控制台把"仍 start 且 PID
还活着"的记录并进"正在运行"列表。

设计约束（与 ``apps/_task_runner.py`` 一致）
--------------------------------------------
- **零 Tk 依赖**：不 import tkinter；可以在无显示器环境（CI）里测试；
- **纯 stdlib**：``json`` / ``ctypes`` / ``os`` / ``time`` / ``pathlib``；
- **坏行不炸面板**：单行 JSON 解析失败就跳过，一条脏记录不该让整张表空白；
- **崩溃自动消失**：不靠"一定要写 end"。任务所在进程崩了，PID 探活自然
  判死，"正在运行"里就没有它；因此查看器那种 fire-and-forget 只要写
  ``start`` 就够了。

路径为什么是 ``logs/tasks/_registry.jsonl``
--------------------------------------------
唯一来源是 ``sphere_tracker.paths.log_dir("tasks")``，它按
``_LOG_GRANULARITY["tasks"] = "%Y-%m-%d"`` 返回 ``logs/tasks/<日期>/``。
注册表必须**跨日期共用一份**（否则零点一过，昨天还在跑的任务就从面板上
消失），所以取它的 ``parent`` 再接文件名，并**不调用 mkdir 到日期子目录**
—— 写的是 ``logs/tasks/_registry.jsonl``，不会污染 ``logs/tasks/<日期>/``
里的任务日志。

``key`` 为什么必须含 PID
------------------------
``tid`` 每次进程启动都从 1 重开，纯 tid 会让两个不同进程的"任务 1"撞车。
``"<pid>-<tid>"`` 才是进程生命周期内唯一、且跨进程不重名。
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

__all__ = ["REGISTRY_PATH", "register_start", "register_end",
           "external_running", "external_history", "pid_alive",
           "register_action_start", "register_action_end", "track_action",
           "request_action_cancel", "registry_stamp",
           "compact_registry", "update_action_status",
           "clear_finished_history"]

#: 按标记上溯（``sphere_tracker/`` 在哪，根就在哪），不数层数 —— 理由同
#: ``apps/_task_runner.py`` 的 ROOT。
ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "src" / "sphere_tracker").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sphere_tracker.paths import log_dir as _log_dir  # noqa: E402


def _default_registry_path() -> Path:
    """``logs/tasks/<日期>/`` 的父目录下放一份跨日期共用的账本。

    ``SPHERE_TASK_REGISTRY`` 环境变量优先：它会**被子进程继承**，所以测试
    harness 用一次环境变量注入就能同时覆盖自己与它 spawn 的 Python 进程
    （父进程里 monkeypatch 模块常量对子进程无效 —— 那是全新的解释器）。
    生产环境不设这个变量，路径仍唯一来源于 ``sphere_tracker.paths``。
    """
    override = os.environ.get("SPHERE_TASK_REGISTRY")
    if override:
        return Path(override)
    return _log_dir("tasks").parent / "_registry.jsonl"


#: 账本路径。进程内可 monkeypatch 这个常量（对已 import 的调用方即时生效）；
#: 跨进程用 ``SPHERE_TASK_REGISTRY`` 环境变量（子进程 import 时读到）。
REGISTRY_PATH: Path = _default_registry_path()

#: 账本超过这个大小后，写 end 时自动压缩；小测试账本（< 512 KiB）一律不动。
AUTO_COMPACT_BYTES = 512 * 1024
AUTO_COMPACT_MAX_HISTORY = 200
DEFAULT_COMPACT_MIN_BYTES = 256 * 1024
DEFAULT_COMPACT_MAX_HISTORY = 200

#: 增量读取时用于确认“前缀没被换掉”的指纹长度（字节）。
_FINGERPRINT_BYTES = 64

#: 账本读取缓存：``(path_key) -> _RegistryIndex``。用锁保护：GUI 读 / 后台写
#: / 测试 monkeypatch 都可能并发。RLock：同一线程里 register_end 可以先查索引
#: 再追加再自动压缩。
_CACHE_LOCK = threading.RLock()
_INDEX_CACHE: dict[str, "_RegistryIndex"] = {}


def _registry_path_key() -> str:
    """缓存键：把当前模块常量 ``REGISTRY_PATH`` 归一成绝对路径。

    必须每次现读模块全局 ``REGISTRY_PATH``，测试 monkeypatch 它时缓存才会
    自动换到新路径；不能用 ``_default_registry_path()`` 绕开 monkeypatch。
    """
    return os.path.normcase(os.path.abspath(str(REGISTRY_PATH)))


def _file_ident(st: os.stat_result) -> tuple[int, int]:
    """文件身份 ``(st_dev, st_ino)``；拿不到时退化成 (0, 0)。"""
    return (int(getattr(st, "st_dev", 0) or 0),
            int(getattr(st, "st_ino", 0) or 0))


class _RegistryIndex:
    """账本的内存索引：每个 key 的最后一条记录 + start 时间 + 已结束集合。

    只缓存“可解析的 dict 行”，坏行跳过 —— 与旧的 ``_read_latest_records``
    口径一致。增量读取时从上次提交到换行处的 ``scan_pos`` 继续，只解析新增
    的若干行；文件被替换/截断/前缀不对则回退整份重读。
    """

    __slots__ = ("path_key", "ident", "mtime_ns", "stat_size", "scan_pos",
                 "head", "tail", "latest", "started_by_key", "ended_keys")

    def __init__(self, path_key: str = "") -> None:
        self.path_key = path_key
        self.ident: tuple[int, int] = (0, 0)
        self.mtime_ns = 0
        self.stat_size = 0
        self.scan_pos = 0
        self.head = b""
        self.tail = b""
        self.latest: dict[str, dict] = {}
        self.started_by_key: dict[str, float] = {}
        self.ended_keys: set[str] = set()


def _parse_line(raw: bytes) -> dict | None:
    """解析一行 JSON；空行 / 坏行 / 非 dict 一律返回 None。"""
    try:
        text = raw.decode("utf-8", errors="replace").strip()
    except Exception:                                       # noqa: BLE001
        return None
    if not text:
        return None
    try:
        rec = json.loads(text)
    except (ValueError, TypeError):
        return None
    return rec if isinstance(rec, dict) else None


def _apply_record(idx: _RegistryIndex, rec: dict) -> None:
    """把一条记录并入索引（``progress`` 行按 patch 合并到该 key 的最近记录）。"""
    key = rec.get("key")
    if not (isinstance(key, str) and key):
        return
    op = rec.get("op")
    if op in ("progress", "status", "update") and key in idx.latest:
        base = dict(idx.latest[key])
        for field in ("status", "stage", "progress", "updated"):
            if field in rec:
                base[field] = rec[field]
        idx.latest[key] = base
        return
    idx.latest[key] = rec
    if op == "start":
        if key not in idx.started_by_key:
            try:
                idx.started_by_key[key] = float(rec.get("started"))
            except (TypeError, ValueError):
                pass
    elif op == "end":
        idx.ended_keys.add(key)


def _process_chunk(idx: _RegistryIndex, chunk: bytes, start_offset: int) -> None:
    """解析从 ``start_offset`` 起读到的字节块，并推进 ``scan_pos``。

    只有以换行结尾的完整行会推进 ``scan_pos``；文件末尾还没换行的半截行
    仍尝试解析一次供当前读取即时可见（比如手写的最后一行没加换行），但
    不提交偏移 —— 等它补全后从头再解析一次，幂等。
    """
    if not chunk:
        return
    last_nl = chunk.rfind(b"\n")
    if last_nl == -1:
        complete = b""
        pending = chunk
        new_scan = start_offset
    else:
        complete = chunk[:last_nl]
        pending = chunk[last_nl + 1:]
        new_scan = start_offset + last_nl + 1
    if complete:
        for raw in complete.split(b"\n"):
            rec = _parse_line(raw)
            if rec is not None:
                _apply_record(idx, rec)
    if pending:
        rec = _parse_line(pending)
        if rec is not None:
            _apply_record(idx, rec)
    idx.scan_pos = new_scan


def _fingerprint_from_fh(fh, idx: _RegistryIndex) -> None:
    """按已提交的 ``scan_pos`` 刷新首尾指纹（用于下次增量前的前缀校验）。"""
    if idx.scan_pos <= 0:
        idx.head = b""
        idx.tail = b""
        return
    n = min(_FINGERPRINT_BYTES, idx.scan_pos)
    fh.seek(0)
    idx.head = fh.read(n)
    fh.seek(idx.scan_pos - n)
    idx.tail = fh.read(n)


def _prefix_ok(fh, idx: _RegistryIndex) -> bool:
    """文件前缀是否还和上次索引时一致（防止同 inode 被改写/前置插入）。"""
    try:
        if idx.head:
            fh.seek(0)
            if fh.read(len(idx.head)) != idx.head:
                return False
        if idx.tail:
            fh.seek(idx.scan_pos - len(idx.tail))
            if fh.read(len(idx.tail)) != idx.tail:
                return False
    except OSError:
        return False
    return True


def _get_index() -> _RegistryIndex:
    """取当前 ``REGISTRY_PATH`` 的解析索引；命中缓存时只 stat 不重读。

    增量条件：同一路径 + 同文件身份 + 新文件更长 + 首尾前缀指纹未变。
    否则整份重读并替换缓存。文件不存在 / 读失败返回一个空索引（不缓存）。
    调用方须持有 ``_CACHE_LOCK``（内部也加锁，RLock 可重入）。
    """
    with _CACHE_LOCK:
        path = REGISTRY_PATH
        path_key = _registry_path_key()
        try:
            st = os.stat(path)
        except OSError:
            _INDEX_CACHE.pop(path_key, None)
            return _RegistryIndex(path_key)
        ident = _file_ident(st)
        cached = _INDEX_CACHE.get(path_key)

        # 完全命中：同一文件、没变长、mtime 未变。conftest / 测试里反复
        # 调 external_running() 时只有一次 stat 开销。
        if (cached is not None and cached.ident == ident
                and st.st_size == cached.stat_size
                and st.st_mtime_ns == cached.mtime_ns):
            return cached

        # 增量：同一文件，只增未减，mtime 变了（追加会改 mtime）也走这里。
        if (cached is not None and cached.ident == ident
                and st.st_size > cached.stat_size
                and st.st_size > cached.scan_pos):
            try:
                with open(path, "rb") as fh:
                    fst = os.fstat(fh.fileno())
                    if (_file_ident(fst) == cached.ident
                            and _prefix_ok(fh, cached)):
                        start = cached.scan_pos
                        fh.seek(start)
                        chunk = fh.read()
                        _process_chunk(cached, chunk, start)
                        cached.stat_size = start + len(chunk)
                        cached.mtime_ns = fst.st_mtime_ns
                        _fingerprint_from_fh(fh, cached)
                        return cached
            except OSError:
                pass
            # 前缀校验失败 / 读失败 → 落到下面整份重读

        # 整份重读
        try:
            with open(path, "rb") as fh:
                fst = os.fstat(fh.fileno())
                data = fh.read()
        except OSError:
            _INDEX_CACHE.pop(path_key, None)
            return _RegistryIndex(path_key)
        idx = _RegistryIndex(path_key)
        idx.ident = _file_ident(fst)
        idx.mtime_ns = fst.st_mtime_ns
        idx.stat_size = len(data)
        _process_chunk(idx, data, 0)
        if idx.scan_pos <= 0:
            idx.head = b""
            idx.tail = b""
        else:
            n = min(_FINGERPRINT_BYTES, idx.scan_pos)
            idx.head = data[:n]
            idx.tail = data[idx.scan_pos - n:idx.scan_pos]
        _INDEX_CACHE[path_key] = idx
        return idx


def _invalidate_index() -> None:
    """丢掉的账本缓存（压缩 / 清理 / os.replace 之后调用）。"""
    with _CACHE_LOCK:
        _INDEX_CACHE.pop(_registry_path_key(), None)


def _atomic_rewrite(rows: list[dict]) -> bool:
    """同目录临时文件 + fsync + ``os.replace`` 原子重写账本。"""
    path = REGISTRY_PATH
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    tmp_name = ""
    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=f".tmp-{os.getpid()}",
            dir=str(path.parent))
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            for rec in rows:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_name, str(path))
        tmp_name = ""
        _invalidate_index()
        return True
    except OSError:
        return False
    finally:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _started_value(rec: dict) -> float:
    try:
        return float(rec.get("started") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def compact_registry(max_history: int = DEFAULT_COMPACT_MAX_HISTORY,
                     min_bytes: int = DEFAULT_COMPACT_MIN_BYTES) -> bool:
    """把账本原子压缩成“仍在跑的任务 + 最近若干条历史”。

    保留：
      * 所有 ``op == "start"`` 且宿主/PID 仍判活的记录（**全部**，不管多老）；
      * 其余已结束/幽灵记录里，按 ``started`` 升序的最新 ``max_history`` 条。
    丢弃坏行与同一个 key 的中间重复行；最终按 ``started`` 升序写回。

    ``min_bytes`` 是调用方门限：文件小于它直接返回 False 且**不重写**；
    显式传 ``min_bytes=0`` 才会对任意小账本执行。文件不存在返回 False。
    """
    with _CACHE_LOCK:
        path = REGISTRY_PATH
        try:
            st = os.stat(path)
        except OSError:
            return False
        if st.st_size < int(min_bytes):
            return False
        idx = _get_index()
        active: list[dict] = []
        finished: list[dict] = []
        for rec in idx.latest.values():
            if rec.get("op") == "start" and _record_alive(rec):
                active.append(rec)
            elif rec.get("op") == "start":
                # 进程早没了却没写 end（崩溃/幽灵）：归入已结束，按读侧
                # external_history 的同一口径补出结束语义，别在压缩后
                # 继续以 op="start" 出现。
                ghost = dict(rec)
                ghost["op"] = "end"
                ghost["ended"] = None
                ghost["alive"] = False
                ghost["stop_reason"] = (ghost.get("stop_reason")
                                        or "exited_unrecorded")
                finished.append(ghost)
            else:
                finished.append(rec)
        finished.sort(key=_started_value)
        keep_n = max(0, int(max_history))
        kept_finished = finished[-keep_n:] if keep_n > 0 else []
        rows = active + kept_finished
        rows.sort(key=_started_value)
        return _atomic_rewrite(rows)


def clear_finished_history() -> int:
    """清掉账本里的**已结束历史**，只保留真正还活着的运行记录。

    返回被清掉的历史任务条数（按 key 计，即 latest 中非存活记录的个数）；
    压缩写盘失败或没有可清内容时返回 0。原子写，坏行也随重写一并消失。
    """
    with _CACHE_LOCK:
        path = REGISTRY_PATH
        try:
            if not path.is_file():
                return 0
            idx = _get_index()
        except OSError:
            return 0
        alive_rows: list[dict] = []
        pruned = 0
        for rec in idx.latest.values():
            if rec.get("op") == "start" and _record_alive(rec):
                alive_rows.append(rec)
            else:
                pruned += 1
        if pruned <= 0:
            return 0
        alive_rows.sort(key=_started_value)
        if not _atomic_rewrite(alive_rows):
            return 0
        return pruned


def _maybe_auto_compact() -> None:
    """写 end 之后：账本超过阈值就自动压缩；任何失败都吞掉，绝不影响调用方。"""
    try:
        if REGISTRY_PATH.stat().st_size > AUTO_COMPACT_BYTES:
            compact_registry(max_history=AUTO_COMPACT_MAX_HISTORY)
    except Exception:                                       # noqa: BLE001
        pass


def _key(pid: int, tid: int) -> str:
    return f"{pid}-{tid}"


def _append(record: dict[str, Any]) -> bool:
    """追加一行 JSON 并 flush；写不进去就静默跳过。

    为什么不让写失败冒泡：注册表是**额外登记**（用户要的是"看见任务"），
    不能因为磁盘满/权限不足把本来能跑的导出/任务一起搞挂 —— 那才是真的
    "任务没进管理器"。返回值只给同一模块里的进度补丁用（写失败就不改
    内存缓存），既有调用方忽略返回值即可。
    """
    with _CACHE_LOCK:
        try:
            REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
            # 上一次进程写到一半被杀会留下**没有结尾换行**的半截行。直接追加会把
            # 新记录粘在它后面，两行一起变成坏 JSON —— 新记录从此不可见（2026-12-14
            # 实测：文件尾是 `{"key": "1-1", "op": "sta` 时，下一条 start 完全读不到）。
            # 只在"上一行确实没写完"时补一个换行；正常路径不多写空行。
            try:
                if REGISTRY_PATH.is_file() and REGISTRY_PATH.stat().st_size > 0:
                    with REGISTRY_PATH.open("rb") as probe:
                        probe.seek(-1, os.SEEK_END)
                        if probe.read(1) != b"\n":
                            with REGISTRY_PATH.open("a", encoding="utf-8") as head:
                                head.write("\n")
            except OSError:
                pass                    # 探不到结尾就按正常追加（写失败会落到下面的兜底）
            with REGISTRY_PATH.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()
            return True
        except (OSError, TypeError, ValueError):
            return False


def register_start(task: Any, *, source: str = "") -> None:
    """登记一个任务开始。``task`` 只需有 ``proc.pid`` / ``tid`` / ``title``。

    ``started`` 用 **wall clock**（``time.time()``），不是 ``Task.started``
    的 ``time.monotonic()``：账本跨进程读，别的进程拿到的 monotonic 没法
    直接算"已运行多久"；而 ``data_manager`` 的线程任务压根没有 ``Task``。
    """
    try:
        pid = int(task.proc.pid)
        tid = int(task.tid)
        title = str(task.title)
    except (AttributeError, TypeError, ValueError):
        return
    _append({
        "key": _key(pid, tid),
        "op": "start",
        "pid": pid,
        "tid": tid,
        "title": title,
        "owner": str(getattr(task, "owner", "") or ""),
        "started": time.time(),
        "ended": None,
        "exit_code": None,
        "stop_reason": None,
        "source": str(source or ""),
    })


def register_end(task: Any, *, source: str = "") -> None:
    """登记一个任务结束；**同一个 key 只保留第一条 end**。

    为什么必须去重：`stop()` 确认停掉时写一次 end，紧接着读线程发现进程
    退出又写一次 —— 同一个 key 两条 end，账本无限膨胀，而且"被停了两次"
    是假语义（读侧虽按 key 取最新、面板不受影响）。

    选"写前查索引"而不是给 Task 加标志：无状态、跨进程也安全（两个进程
    先后写 end 同样只留一条）；查重与 start 时间继承都走上文的**增量缓存
    索引** ``_get_index()``，不再每次把整个 MB 级账本从磁盘重读重解析一遍。
    """
    try:
        pid = int(task.proc.pid)
        tid = int(task.tid)
        title = str(task.title)
    except (AttributeError, TypeError, ValueError):
        return
    key = _key(pid, tid)
    with _CACHE_LOCK:
        idx = _get_index()
        if key in idx.ended_keys or idx.latest.get(key, {}).get("op") == "end":
            return
        # 必须**继承 start 行的时间**：以前这里写 time.time()，于是
        # 账本里 end 行的 started 等于结束时间，任何按
        # `ended - started` 算耗时的读侧都得到 0（2026-11-28 任务管理器
        # 加历史行时发现）。
        started_at = idx.started_by_key.get(key)
        reason = str(getattr(task, "stop_reason", "") or "")
        _append({
            "key": key,
            "op": "end",
            "pid": pid,
            "tid": tid,
            "title": title,
            "owner": str(getattr(task, "owner", "") or ""),
            "started": started_at if started_at is not None else time.time(),
            # 必须用 wall clock：``Task.ended`` 是 ``time.monotonic()``（进程内算
            # 耗时用的），和上面的 ``started`` 不是同一个时钟。混着写，
            # `ended - started` 会算出巨大负数（2026-11-28 加历史行时抓到）。
            "ended": time.time(),
            "exit_code": getattr(task, "exit_code", None),
            "stop_reason": reason or None,
            "source": str(source or ""),
        })
    _maybe_auto_compact()


# --------------------------------------------------------------------------- #
# 进程内「行动任务」入口
# --------------------------------------------------------------------------- #
#: 同一进程里多个并发/顺序 action 不能共用 os.getpid() 当唯一标识 —— 那是
#: "任务管理器只显示一条"的根因。这里用进程内单调递增序号拼出 ``<pid>-A<seq>``：
#: 进程任务的 key 是 ``<pid>-<int tid>``，形式不同，**永不撞车**。
_ACTION_SEQ = itertools.count(1)
#: 可中断 action 的取消回调只在**本进程**有效（不能跨进 JSON 账本）。
_ACTION_CANCELS: dict[str, Callable[[], bool]] = {}


def register_action_start(title: str, *, owner: str = "", source: str = "",
                          meta: dict | None = None,
                          cancel_callback: Callable[[], bool] | None = None
                          ) -> dict:
    """登记一个**进程内行动任务**开始，返回 handle（同时就是账本 start 行）。

    与 :func:`register_start` 的区别：后者登记"另一个进程"，必须拿得到
    ``proc.pid``；这里登记的是**当前 GUI 进程自己正在做的一件事**（相机枚举、
    预览、角色绑定、导出、删会话……），这些事以前一个字都不写进账本，
    用户看到的就是"任务执行了、管理器里完全没有记录"。

    ``cancel_callback`` 可选：给了它这条 action 才可中断；Task Manager 点
    "中断"时会调用它。没给就是**不可中断的瞬时操作**，UI 会如实说明，
    绝不谎报"已停掉"。
    """
    seq = next(_ACTION_SEQ)
    pid = os.getpid()
    handle: dict[str, Any] = {
        "key": f"{pid}-A{seq}",
        "op": "start",
        "pid": pid,
        "tid": f"A{seq}",
        "kind": "action",
        "title": str(title),
        "owner": str(owner or ""),
        "started": time.time(),
        "ended": None,
        "exit_code": None,
        "stop_reason": None,
        "status": "",
        "source": str(source or "action"),
        "meta": dict(meta or {}),
        # 孤儿回收按 host_pid 判活：action 的 pid 是当前 GUI 进程，不是
        # 另一个进程的 PID。Stage 13 的 PID 复用守卫因此对 action 也成立。
        "host_pid": pid,
        "cancelable": bool(cancel_callback),
    }
    _append(handle)
    if cancel_callback is not None:
        _ACTION_CANCELS[handle["key"]] = cancel_callback
    return handle


def _rows_for_key(key: str) -> list[dict]:
    """账本里某个 key 的所有可解析记录（坏行跳过、顺序保留）。"""
    try:
        lines = REGISTRY_PATH.read_text(encoding="utf-8",
                                        errors="replace").splitlines()
    except (OSError, ValueError):
        return []
    out: list[dict] = []
    for line in lines:
        try:
            rec = json.loads(line)
        except (ValueError, TypeError):
            continue
        if isinstance(rec, dict) and rec.get("key") == key:
            out.append(rec)
    return out


def update_action_status(handle_or_key: dict | str, *, status: str = "",
                         stage: str = "", progress: float | None = None) -> bool:
    """更新一个仍在运行的行动任务的轻量进度快照。

    实现是往账本追加一行 ``op="progress"`` 的补丁（只带状态/阶段/进度与
    时间戳），读侧缓存把它合并进该 key 的最近记录里 —— 仍保持 ``op="start"``
    与原有 pid/host_pid，``external_running`` / ``external_history`` 不用改
    语义也能看到最新 stage/progress。已结束（已有 end）或 key 为空返回
    False 且不写盘；写入成功返回 True。
    """
    key = (handle_or_key.get("key") if isinstance(handle_or_key, dict)
           else str(handle_or_key))
    if not key:
        return False
    rec: dict[str, Any] = {"key": key, "op": "progress",
                           "updated": time.time()}
    if status != "":
        rec["status"] = str(status)
    if stage != "":
        rec["stage"] = str(stage)
    if progress is not None:
        try:
            rec["progress"] = float(progress)
        except (TypeError, ValueError):
            pass
    with _CACHE_LOCK:
        idx = _get_index()
        current = idx.latest.get(key)
        if current is not None and current.get("op") == "end":
            return False
        if key in idx.ended_keys:
            return False
        if current is None:
            return False
        if not _append(rec):
            return False
        # 让紧接着的读（如 GUI 轮询）不用等 stat 变化也能看到最新进度：
        # 直接把补丁合进内存里的最新记录（与读盘合并口径一致）。
        merged = dict(current)
        for field in ("status", "stage", "progress", "updated"):
            if field in rec:
                merged[field] = rec[field]
        idx.latest[key] = merged
        try:
            st = os.stat(REGISTRY_PATH)
            idx.stat_size = st.st_size
            idx.mtime_ns = st.st_mtime_ns
        except OSError:
            pass
        return True


def register_action_end(handle_or_key: dict | str, *, exit_code: int = 0,
                        stop_reason: str = "", status: str = "") -> None:
    """结束一个行动任务；**同一个 key 只保留第一条 end**。

    结束行的 ``started`` 继承 start 行：否则 `ended - started` 算出的耗时是 0
    （与 :func:`register_end` 同一个坑）。重复调用幂等 —— 各调用点的 finally
    可以放心再写一次。查重与找 start 走进度缓存索引（不再重读整份账本）。
    """
    key = (handle_or_key.get("key") if isinstance(handle_or_key, dict)
           else str(handle_or_key))
    if not key:
        return
    with _CACHE_LOCK:
        idx = _get_index()
        if key in idx.ended_keys or idx.latest.get(key, {}).get("op") == "end":
            _ACTION_CANCELS.pop(key, None)
            return
        start = idx.latest.get(key)
        if start is None or start.get("op") != "start":
            start = next((r for r in _rows_for_key(key)
                          if r.get("op") == "start"), None)
        if start is None:
            start = handle_or_key if isinstance(handle_or_key, dict) else {}
        _append({
            "key": key,
            "op": "end",
            "pid": int(start.get("pid") or os.getpid()),
            "tid": start.get("tid") or "",
            "kind": "action",
            "title": str(start.get("title") or ""),
            "owner": str(start.get("owner") or ""),
            "started": start.get("started") or time.time(),
            "ended": time.time(),
            "exit_code": exit_code,
            "stop_reason": stop_reason or None,
            "status": str(status or ""),
            "source": str(start.get("source") or "action"),
            "meta": dict(start.get("meta") or {}),
            "host_pid": int(start.get("host_pid") or os.getpid()),
            "cancelable": bool(start.get("cancelable")),
        })
    _ACTION_CANCELS.pop(key, None)
    _maybe_auto_compact()


@contextlib.contextmanager
def track_action(title: str, *, owner: str = "", source: str = "",
                 meta: dict | None = None,
                 cancel_callback: Callable[[], bool] | None = None,
                 ok_status: str = "完成"):
    """``with track_action("刷新设备列表")``：进来写 start、出去写 end。

    异常路径也算"结束"：exit_code=1、status 带异常类型，然后**原样把异常抛
    出去** —— 账本只是额外登记，绝不能吞掉业务错误。
    """
    handle = register_action_start(
        title, owner=owner, source=source, meta=meta,
        cancel_callback=cancel_callback)
    try:
        yield handle
    except BaseException as exc:                            # noqa: BLE001
        register_action_end(
            handle, exit_code=1, stop_reason="exception",
            status=f"失败：{type(exc).__name__}")
        raise
    else:
        register_action_end(handle, exit_code=0, status=ok_status)


def request_action_cancel(key: str) -> bool:
    """请求中断一个行动任务。返回 True = 真的有 cancel 回调接住了请求。

    没有回调（瞬时操作 / 已结束 / 别的进程的 action）返回 False —— 调用方据此
    说"这个任务不可中断"，而不是假装停掉了。
    """
    cb = _ACTION_CANCELS.get(str(key))
    if cb is None:
        return False
    try:
        return bool(cb())
    except Exception:                                       # noqa: BLE001
        return False


def registry_stamp() -> tuple[int, int]:
    """账本的 (mtime_ns, size)：控制台用它做"有新记录就自动刷新"的轮询。"""
    try:
        st = REGISTRY_PATH.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return (0, 0)


def _record_alive(rec: dict) -> bool:
    """一条账本记录的宿主还活着吗？action 看 host_pid，进程任务看 pid。"""
    try:
        if rec.get("kind") == "action":
            host = int(rec.get("host_pid") or rec.get("pid") or 0)
            # 当前 GUI 进程自己登记的 action 一定活着：不套 PID 复用守卫，
            # 否则长会话（>120s）里正在跑的 action 会被误判成"幽灵"清掉。
            if host == os.getpid():
                return True
            return pid_alive(host)
        pid = int(rec.get("pid") or 0)
    except (TypeError, ValueError):
        return False
    try:
        started = float(rec.get("started") or 0.0)
    except (TypeError, ValueError):
        started = 0.0
    return pid_alive(pid, started=(started if started > 0 else None))


def _read_latest_records() -> dict[str, dict]:
    """按 ``key`` 取账本里每个任务的最后一条记录；坏行一律跳过。

    走增量缓存索引（见 ``_get_index``）；返回值是浅拷贝，调用方改记录不会
    污染缓存。``progress`` 补丁行已合并进该 key 的最新记录。
    """
    with _CACHE_LOCK:
        idx = _get_index()
        return {k: dict(v) for k, v in idx.latest.items()}


def external_history(limit: int = 80) -> list[dict]:
    """所有外部任务的**最后一条**记录（含已结束），按开始时间倒序。

    为什么需要它（2026-11-28 用户报"很多新任务没有注册到管理器"）：
    ``external_running`` 只返回"PID 还活着"的，任务一结束就从面板消失 ——
    数据管理导出、Electron 的录制/标定/重建跑完就再也查不到，看起来就像
    "根本没注册"。本函数把账本里每个 key 的最终状态原样交出去。

    ``source == "runner"`` 的记录不返回：那些任务在本进程里有 ``Task`` 对象，
    主表已经有一行，重复显示等于同一个任务出现两次。
    """
    out: list[dict] = []
    for rec in _read_latest_records().values():
        if rec.get("source") == "runner":
            continue
        item = dict(rec)                       # 抄一份，不改账本原记录
        if item.get("op") == "start":
            alive = _record_alive(item)
            if alive:
                item["alive"] = True
            else:
                # 进程早没了却没人写 end（崩溃 / fire-and-forget）：补一份
                # 结束语义给读侧，别让它永远挂在"正在运行"里。
                item["alive"] = False
                item["op"] = "end"
                item["ended"] = None
                item["stop_reason"] = (item.get("stop_reason")
                                       or "exited_unrecorded")
        else:
            item["alive"] = False
        out.append(item)

    def _started(rec: dict) -> float:
        try:
            return float(rec.get("started") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    out.sort(key=_started, reverse=True)
    return out[:limit]


def pid_alive(pid: int, *, started: float | None = None) -> bool:
    """这个 PID 还活着吗？**判不出来一律算活着**（宁可多显示，不可漏显示）。

    Windows 用 ``OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)`` +
    ``GetExitCodeProcess``；259 是 ``STILL_ACTIVE``。必须显式声明
    ``restype = c_void_p`` —— 64 位 Python 默认把 HANDLE 当 32 位 int，
    句柄会被截断，查询必然失败，于是"活着的任务全被误判成死了"。

    非 Windows 用 ``os.kill(pid, 0)``：只探活、不发信号。

    已知限制：PID 被 OS 回收再分配给别的进程时，旧账本行会被误判成活着。
    注册表的记录量很小、进程重启很快，这个窗口在实际使用里可忽略；要彻底
    解决得给每行加启动时间并和进程创建时间比对，此处不做。
    """
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            class _FILETIME(ctypes.Structure):
                _fields_ = [
                    ("dwLowDateTime", ctypes.c_ulong),
                    ("dwHighDateTime", ctypes.c_ulong),
                ]

            k = ctypes.windll.kernel32
            k.OpenProcess.restype = ctypes.c_void_p
            k.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int,
                                      ctypes.c_ulong]
            k.GetExitCodeProcess.restype = ctypes.c_int
            k.GetExitCodeProcess.argtypes = [ctypes.c_void_p,
                                             ctypes.POINTER(ctypes.c_ulong)]
            k.CloseHandle.argtypes = [ctypes.c_void_p]
            k.GetProcessTimes.restype = ctypes.c_int
            k.GetProcessTimes.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(_FILETIME),
                ctypes.POINTER(_FILETIME), ctypes.POINTER(_FILETIME),
                ctypes.POINTER(_FILETIME),
            ]
            handle = k.OpenProcess(0x1000, False, pid)
            if not handle:
                return False
            try:
                code = ctypes.c_ulong()
                if k.GetExitCodeProcess(handle, ctypes.byref(code)):
                    if code.value != 259:              # STILL_ACTIVE
                        return False
                    if started is not None and started > 0:
                        ct, et, kt, ut = (_FILETIME(), _FILETIME(),
                                          _FILETIME(), _FILETIME())
                        if k.GetProcessTimes(
                                handle, ctypes.byref(ct), ctypes.byref(et),
                                ctypes.byref(kt), ctypes.byref(ut)):
                            # Windows FILETIME = 1601-01-01 起算的 100ns 滴答。
                            proc_started = (
                                (((ct.dwHighDateTime << 32)
                                  | ct.dwLowDateTime) / 10_000_000.0)
                                - 11644473600.0
                            )
                            if proc_started > float(started) + 120.0:
                                return False           # PID 已被 OS 回收再用
                    return True
                return True                            # 查不到 → 算活着
            finally:
                k.CloseHandle(handle)
        except Exception:                              # noqa: BLE001
            return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except Exception:                                  # noqa: BLE001
        return True


def external_running() -> list[dict]:
    """当前仍在跑的外部任务记录（``op == "start"`` 且 PID 还活着）。

    顺序读所有行 → 按 ``key`` 取**最后一条** → 筛出仍 start 且 PID 活着。
    单行坏 JSON / 非 dict / 缺字段一律跳过，绝不因为一条脏记录让面板炸掉。
    """
    out: list[dict] = []
    for rec in _read_latest_records().values():
        if rec.get("op") != "start":
            continue
        if not _record_alive(rec):
            continue
        out.append(rec)
    return out
