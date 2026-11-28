"""Electron 原型的只读查询桥：把项目真实状态以 JSON 吐到 stdout。

为什么是短命令而不是常驻服务
----------------------------
Electron 主进程按需 spawn 本脚本，读 stdout JSON 就退出。没有端口、没有
常驻进程、没有生命周期管理；子进程崩了只影响这一次查询，不拖垮界面。
主进程必须带 ``CREATE_NO_WINDOW`` 启动它（见 ``electron/src/main.js``），
否则 Windows GUI 宿主会闪一个控制台黑框 —— 2026-11-28 已修过的同类问题。

输出契约
--------
成功：``{"ok": true, "data": ...}``；失败：``{"ok": false, "error": "..."}``。
退出码 0 / 1；stderr 只在 argparse 层使用，正常路径不往里写东西，
免得污染 JSON。

只读边界
--------
本脚本不写 config/、不启动相机、不跑标定 / 录制 / 三维重建。
它只枚举磁盘上已有的会话、读配置与任务注册表、跑只读自检。
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MAX_TASKS = 30


def _sessions() -> dict:
    """真实会话：唯一枚举口径在 sphere_tracker.discovery。"""
    from sphere_tracker.discovery import discover_session_dirs

    roots = [ROOT / "data"]
    dirs: list[Path] = []
    for base in roots:
        dirs.extend(discover_session_dirs(base, strict=False))

    items = []
    for path in dirs:
        meta: dict = {}
        meta_path = path / "session.json"
        if meta_path.is_file():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
            except (OSError, ValueError):
                pass                       # 坏 JSON 也要列出来给人修
        rel = path.relative_to(ROOT).as_posix()
        parts = rel.split("/")
        # 3D 页要挑「点最多」的会话做默认视图：有些历史 traj3d.json 只有 1 个
        # 有效点（当时跟踪失败），只按 has_traj3d 选会正好落在这种空壳上。
        traj_points = 0
        traj_path = path / "derived" / "traj3d.json"
        if traj_path.is_file():
            try:
                doc = json.loads(traj_path.read_text(encoding="utf-8"))
                samples = doc.get("samples") if isinstance(doc, dict) else []
                if isinstance(samples, list):
                    traj_points = sum(1 for s in samples
                                      if isinstance(s, dict) and s.get("xyz"))
            except (OSError, ValueError):
                traj_points = 0
        items.append({
            "id": meta.get("id") or path.name,
            "schema": meta.get("schema") or "unknown",
            "created": meta.get("created") or "",
            "label": meta.get("label") or "",
            "frames": meta.get("frame_count") or 0,
            "duration_s": meta.get("duration_s") or 0,
            "group": parts[1] if len(parts) > 2 else "mono",
            "rel": rel,
            "has_meta": bool(meta),
            # 3D 页据此决定「直接加载」还是「可以重建」；不让界面去猜文件路径。
            "has_traj3d": (path / "derived" / "traj3d.json").is_file(),
            "traj_points": traj_points,
        })
    return {"items": items, "total": len(items)}


def _status() -> dict:
    """配置 / 标定 / 运行时的真实状态。"""
    config = ROOT / "config"
    cameras_path = config / "cameras.json"
    roles: dict = {}
    if cameras_path.is_file():
        try:
            loaded = json.loads(cameras_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                roles = loaded.get("roles") or {}
        except (OSError, ValueError):
            pass
    if isinstance(roles, dict):
        bound = sorted(k for k, v in roles.items()
                       if isinstance(v, dict) and v.get("identity"))
    elif isinstance(roles, list):
        bound = sorted(str(r.get("role", "")) for r in roles
                       if isinstance(r, dict) and r.get("identity"))
    else:
        bound = []

    def calib(name: str) -> dict:
        p = config / name
        return {"present": p.is_file(),
                "mtime": int(p.stat().st_mtime) if p.is_file() else 0}

    versions: dict = {}
    for name in ("cv2", "numpy"):
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "unknown")
        except Exception as exc:                        # noqa: BLE001
            versions[name] = f"unavailable: {type(exc).__name__}"

    return {
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.release()}",
        "versions": versions,
        "camera_roles": bound,
        "camera_bound": len(bound) >= 2,
        "calibration": {
            "stereo": calib("stereo_calibration.json"),
            "mono": calib("mono_calibration.json"),
        },
    }


def _tasks() -> dict:
    """从任务注册表读最近记录，不启动任何任务。"""
    import time

    registry = ROOT / "logs" / "tasks" / "_registry.jsonl"
    events: list[dict] = []
    if registry.is_file():
        for line in registry.read_text(encoding="utf-8",
                                       errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                events.append(row)

    by_key: dict[str, dict] = {}
    for row in events:
        key = row.get("key")
        if not key:
            continue
        cur = by_key.setdefault(str(key), {})
        cur.update(row)

    items = []
    for row in sorted(by_key.values(),
                      key=lambda r: r.get("started") or 0, reverse=True)[:MAX_TASKS]:
        started = row.get("started")
        ended = row.get("ended")
        code = row.get("exit_code")
        # 注册表里有些历史行 ended 永远没回填；启动超过 1 小时还没结束的
        # 一律标 unknown，不冒充"运行中"——用户看的是真数据，不能误导。
        stale = bool(started) and (time.time() - float(started) > 3600)
        state = ("running" if ended is None and not stale else
                 ("unknown" if ended is None else
                  ("done" if code in (0, None) else "failed")))
        items.append({
            "key": row.get("key", ""),
            "title": row.get("title") or "(untitled)",
            "owner": row.get("owner") or "",
            "exit_code": code,
            "state": state,
            "elapsed_s": round(float(ended) - float(started), 1)
            if started and ended else None,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S",
                                        time.localtime(float(started)))
            if started else "",
        })
    return {"items": items, "total": len(items)}


def _diagnostics() -> dict:
    """只读自检；process 内调用，不 spawn 任何子进程。"""
    out: dict = {}
    try:
        from apps.tools import i18n_guard
        found = i18n_guard.scan_repo(registered=i18n_guard._registered())
        out["i18n"] = {"ok": not found, "findings": len(found)}
    except Exception as exc:                            # noqa: BLE001
        out["i18n"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        from apps.tools import check_standards
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = check_standards.main([])
        tail = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
        out["standards"] = {"ok": rc == 0, "tail": tail[-4:]}
    except Exception as exc:                            # noqa: BLE001
        out["standards"] = {
            "ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return out


COMMANDS = {
    "sessions": _sessions,
    "status": _status,
    "tasks": _tasks,
    "diagnostics": _diagnostics,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=sorted(COMMANDS))
    args = parser.parse_args(argv)
    try:
        payload = {"ok": True, "data": COMMANDS[args.command]()}
        code = 0
    except Exception as exc:                            # noqa: BLE001
        payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        code = 1
    print(json.dumps(payload, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
