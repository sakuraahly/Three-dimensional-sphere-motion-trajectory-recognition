"""Electron 任务宿主：把一条命令托管成「有日志、有退出码、可被杀」的任务。

为什么需要它
------------
Electron 主进程按需 spawn 短命令；它不能自己 ``wait`` 一个几十分钟的录制，
也不该为了等任务而常驻。于是让本脚本做**一次性宿主**：

    短命令 start → 写 spec → spawn 宿主（detached）→ 立刻返回 key
    宿主 → spawn 真正的工作进程 → 日志落盘 → 结束写注册表 → 退出

这样没有常驻服务、没有端口，Electron 只轮询 ``tasklog``/``tasks``。
停止按钮按注册表里的 PID 杀**整棵树**（宿主 + 工作进程）。

注册表字段与 ``apps/_task_registry.py`` 保持一致（那边是 GUI 的权威写法）。
这里不 import 它，是因为它按 ``Task`` 对象取字段；宿主没有 ``Task``，硬造一个
替身反而更容易漂移。字段清单在下面 ``_ROW_START`` 里一目了然。

编码：工作进程统一 ``PYTHONUTF8=1`` + ``PYTHONIOENCODING=utf-8``，日志按 UTF-8
写。Windows 上不设这两个变量时子进程可能输出 GBK，中文日志会变乱码。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "src" / "sphere_tracker").is_dir())
for _root in (ROOT, ROOT / "src"):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from sphere_tracker.camera_registry import no_window_kwargs  # noqa: E402


def _registry_path() -> Path:
    override = os.environ.get("SPHERE_TASK_REGISTRY")
    if override:
        return Path(override)
    return ROOT / "logs" / "tasks" / "_registry.jsonl"


def _append(row: dict) -> None:
    """追加一行；写不进去不拖垮任务本身（注册表只是「让人看见」）。"""
    try:
        path = _registry_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
    except (OSError, TypeError, ValueError):
        pass


def _finish_mono_session(session: Path) -> None:
    from apps._mono_sessions import find_clip, sync_from_take

    clip = find_clip(session)
    if clip is None or not clip.stat().st_size or not sync_from_take(session):
        raise OSError(f"recorded clip or capture metadata is missing in {session}")


def main(argv: list[str] | None = None) -> int:
    # 宿主自己与被托管的工作进程都不能闪黑色终端；在解析 spec 前先装兜底。
    from sphere_tracker.camera_registry import install_no_window_subprocess_default
    install_no_window_subprocess_default()
    parser = argparse.ArgumentParser(description="Electron 任务宿主（内部使用）")
    parser.add_argument("--spec", required=True, help="任务 spec JSON 的路径")
    args = parser.parse_args(argv)

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    key = str(spec["key"])
    title = str(spec.get("title") or key)
    command = [str(part) for part in spec["argv"]]
    log_path = Path(spec["log"])
    log_path.parent.mkdir(parents=True, exist_ok=True)

    started = float(spec.get("started_at") or time.time())
    # ``start`` 已在 spawn 成功后替我们写了 start 行（否则界面第一次轮询会
    # 落在「宿主还没起来」的空窗里，把任务误判成已结束）。这里只补 end 行。
    if not spec.get("announced"):
        _append({
            "key": key, "op": "start", "pid": os.getpid(), "tid": 1,
            "title": title, "owner": "electron", "started": started,
            "ended": None, "exit_code": None, "stop_reason": None,
            "source": "electron",
        })

    env = {**os.environ,
           "PYTHONUTF8": "1",
           "PYTHONIOENCODING": "utf-8",
           # Electron 会把自己的运行变量带进环境；工作进程是纯 Python，
           # 留着只会让子进程误以为自己该跑 node。
           "ELECTRON_RUN_AS_NODE": "",
           "NODE_OPTIONS": ""}

    exit_code: int | None = None
    try:
        with log_path.open("a", encoding="utf-8", errors="replace") as log:
            log.write(f"[SphereMotion] start · {title}\n")
            log.write(f"[SphereMotion] cwd · {spec.get('cwd') or ROOT}\n")
            log.flush()
            try:
                child = subprocess.Popen(
                    command,
                    cwd=str(spec.get("cwd") or ROOT),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    env=env,
                    **no_window_kwargs(
                        extra_flags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)),
                )
                assert child.stdout is not None
                for raw in child.stdout:
                    log.write(raw.decode("utf-8", "replace"))
                    log.flush()
                exit_code = child.wait()
                if exit_code == 0 and spec.get("mono_session"):
                    try:
                        _finish_mono_session(Path(spec["mono_session"]))
                    except OSError as exc:
                        log.write(f"[SphereMotion] cannot finalize mono session: {exc}\n")
                        exit_code = 1
            except FileNotFoundError as exc:
                log.write(f"[SphereMotion] spawn failed: {exc}\n")
                exit_code = -1
            finally:
                if exit_code is None:
                    exit_code = -1
                log.write(f"\n[SphereMotion] exit {exit_code} · "
                          f"{time.time() - started:.1f}s\n")
                log.flush()
    except OSError as exc:
        # 连日志都开不了也要写 end 行，否则面板会永远显示「运行中」。
        print(f"task host: cannot open log: {exc}", file=sys.stderr)
        exit_code = -1

    _append({
        "key": key, "op": "end", "pid": os.getpid(), "tid": 1,
        "title": title, "owner": "electron", "started": started,
        "ended": time.time(), "exit_code": exit_code,
        "stop_reason": None, "source": "electron",
    })
    return 0 if exit_code == 0 else 0     # 宿主的退出码不代表任务结果


if __name__ == "__main__":
    raise SystemExit(main())
