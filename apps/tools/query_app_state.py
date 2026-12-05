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
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MAX_TASKS = 30


def _session_kind(meta: dict) -> str:
    """会话类别：**只信 session.json 的可信 schema**，不按目录名猜。

    旧档案只要带正确的 schema 仍然是 ``stereo``；缺文件 / 坏 JSON / 不认识的
    schema 一律 ``unknown`` —— 绝不能把"不知道是什么"当成双目，否则三维页会
    列出打不开的空壳。
    """
    schema = meta.get("schema") if isinstance(meta, dict) else None
    if schema == "sphere-stereo-session":
        return "stereo"
    if schema == "sphere-mono-session":
        return "mono"
    return "unknown"


def _collect_sessions(data_root: Path, *, with_traj_points: bool) -> dict:
    """枚举 + 分组 + 类别拼装的**唯一实现**；完整查询与轻量查询共用这一份。

    ``with_traj_points=False`` 时**不读** ``traj3d.json``、也不输出 ``traj_points``
    键 —— 这是首屏轻量列表的全部差异（``has_traj3d`` 只是 ``is_file()``，很便宜，
    两边都给）。取点数是完整查询里最贵的一段（P1 实测占 p50 的 63%），首屏并不需要
    它；三维页进入后再单独取。
    """
    from sphere_tracker.discovery import discover_session_dirs

    # 分组与枚举的唯一产地都从这里取；本函数只做拼装，不复制算法。
    from apps._session_index import (
        collection_map, group_of, load_collections, paths_for_root, sid_of,
    )

    dirs = discover_session_dirs(data_root, strict=False)

    # 集合配置放在数据根的同级（默认即 data/collections.json），与数据管理同源。
    collections, _warns = load_collections(paths_for_root(data_root / "stereo")[0])
    mapping = collection_map(collections)

    # 各类会话的扫描根：决定 group_of 的相对路径基准（与各自的数据管理根一致）。
    type_roots = (data_root / "stereo", data_root / "sessions", data_root / "mono")

    def group_rel(path: Path) -> str:
        # discover_session_dirs 返回的都是 data_root 的**结构化子路径**（绝对、
        # 由 iterdir 逐层拼出），relative_to 纯字符串比较即可 —— 旧实现每段会话
        # 都 resolve() 一次路径 + 每个根 resolve() 一次，再做一遍 rel_key，1000
        # 段合计 ~1 秒。分组口径仍只来自 group_of，这里只提供它的相对路径参数。
        for base in type_roots:
            try:
                return path.relative_to(base).as_posix()
            except ValueError:
                continue
        try:
            return path.relative_to(data_root).as_posix()
        except ValueError:
            return path.name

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
        # rel 仍是仓库根相对（Electron 拿它点开会话），与改动前逐字一致。
        try:
            rel = path.relative_to(data_root.parent).as_posix()
        except ValueError:
            rel = path.name
        item = {
            "id": meta.get("id") or path.name,
            "schema": meta.get("schema") or "unknown",
            # 稳定类别：三维页据此选候选，不再用 group 猜。
            "kind": _session_kind(meta),
            "created": meta.get("created") or "",
            "label": meta.get("label") or "",
            "frames": meta.get("frame_count") or 0,
            "duration_s": meta.get("duration_s") or 0,
            # 展示分组：group_of 唯一口径（虚拟集合优先、否则磁盘层级）。
            "group": group_of(sid_of(path), mapping, group_rel(path)),
            "rel": rel,
            "has_meta": bool(meta),
            # 3D 页据此决定「直接加载」还是「可以重建」；不让界面去猜文件路径。
            "has_traj3d": (path / "derived" / "traj3d.json").is_file(),
        }
        if with_traj_points:
            # 3D 页要挑「点最多」的会话做默认视图：有些历史 traj3d.json 只有 1 个
            # 有效点（当时跟踪失败），只按 has_traj3d 选会正好落在这种空壳上。
            # 轻量查询刻意不读这里（P1 证实它占完整 p50 的 63%）。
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
            item["traj_points"] = traj_points
        items.append(item)
    return {"items": items, "total": len(items)}


def _sessions() -> dict:
    """完整会话列表：含 ``traj_points``（会整份解析 traj3d.json）。契约保持不变。

    查询桥命令必须**零参**（``describe.commands()`` 把签名当 ``required`` 报给
    消费方）；数据根可覆盖只给测试用，测试直接调 ``_collect_sessions`` 指向隔离
    临时树，不在这里开口子。
    """
    return _collect_sessions(ROOT / "data", with_traj_points=True)


def _sessions_light() -> dict:
    """轻量会话列表：首屏 / 数据页用；只有 ``has_traj3d``，**不含** ``traj_points``。

    集合、顺序、``kind``、``group``、``has_traj3d`` 与 ``_sessions`` 逐项相同，
    唯一差别是不解析 ``traj3d.json``。三维页把它接到完整查询上取点数，见
    ``electron/src/app.js`` 的 ``loadSessionPoints``。零参见 ``_sessions``。
    """
    return _collect_sessions(ROOT / "data", with_traj_points=False)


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
    if isinstance(roles, dict) or isinstance(roles, list):
        # 「绑没绑」只有一处判据：`camera_registry.role_binding`。
        # 写 `v.get("identity")` 会把 **GenTL 角色判成没绑**（它们用
        # backend="gentl" + serial，identity 为空）—— 状态页于是显示
        # "left/right 未绑定"，而相机其实是好的（2026-12-02 评审抓出）。
        from sphere_tracker.camera_registry import role_binding  # noqa: PLC0415

        if isinstance(roles, dict):
            items = list(roles.items())
        else:
            items = [(str(r.get("role", "")), r) for r in roles
                     if isinstance(r, dict)]
        bound = sorted(name for name, info in items
                       if name and role_binding(info)[0])
    else:
        bound = []

    def calib(name: str) -> dict:
        p = config / name
        return {"present": p.is_file(),
                "mtime": int(p.stat().st_mtime) if p.is_file() else 0}

    # 装置档案 / 当前标定的元数据（2026-12-03）。三段各自 try：配置损坏只让
    # 对应字段留空，不许把整个 status 查询打成 ok=false —— Electron 首屏
    # 全靠它，一份坏 JSON 就白屏。
    profile_name = ""
    profile_mode = ""
    stereo_mode = ""
    intrinsics_only = False
    try:
        from stereo.profiles import get_active  # noqa: PLC0415

        active = get_active()
        if active is not None:
            profile_name = str(active.name or "")
            profile_mode = str(active.stereo_mode or "")
    except Exception:                                   # noqa: BLE001
        pass
    try:
        from apps._common import current_calibration  # noqa: PLC0415

        base = Path(current_calibration(need_existing=False)[0])
    except Exception:                                   # noqa: BLE001
        base = config / "stereo_calibration"
    try:
        meta_path = base.with_suffix(".json")
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                intrinsics_only = bool(meta.get("intrinsics_only", False))
                nested = meta.get("meta")
                stereo_mode = str(
                    meta.get("stereo_mode")
                    or (nested.get("stereo_mode") if isinstance(nested, dict) else "")
                    or "")
    except Exception:                                   # noqa: BLE001
        pass

    # 权限快照：唯一产地 apps/privilege.py。Electron 顶栏据此显示
    # ADMIN / 「管理员重启」，doctor 与 GUI 也读同一份判定。
    from apps import privilege  # noqa: PLC0415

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
            "stereo": {**calib("stereo_calibration.json"),
                       # 内参合并产物只有 K/D，R/T 是占位 —— 三维重建必须拦住它。
                       # 界面上要能看见"为什么不能用"，所以放进 status 而不是只在报错里。
                       "intrinsics_only": intrinsics_only},
            "mono": calib("mono_calibration.json"),
        },
        "profile_name": profile_name,
        "profile_mode": profile_mode,
        "stereo_mode": stereo_mode,
        "privilege": privilege.current_status().to_dict(),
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


def _guard() -> dict:
    """只跑多语言门禁（开发者诊断窗的「运行多语言门禁」）。"""
    from apps.tools import i18n_guard
    found = i18n_guard.scan_repo(registered=i18n_guard._registered())
    return {"ok": not found, "findings": len(found),
            # 渲染好的"文件:行号 原文"清单；GUI 自检窗直接显示，
            # 不用把 guard 的渲染逻辑再抄一份到 run_policy。
            "items": [f.render() for f in found[:30]]}


def _standards() -> dict:
    """只跑规范自查（开发者诊断窗的「运行规范自查」）。"""
    from apps.tools import check_standards
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = check_standards.main([])
    tail = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
    # rc==2 是"本环境没有开发文档，明确跳过"（交付包）。它不是通过，
    # 也不是失败 —— GUI 需要第三种显示，否则安装后自检永远一条红。
    return {"ok": rc == 0, "skipped": rc == 2, "rc": rc, "tail": tail[-8:]}


def _diagnostics() -> dict:
    """只读自检；process 内调用，不 spawn 任何子进程。

    2026-11-28：Tk 开发者模式也走这里，但**必须由 GUI 以子进程方式调用**
    （见 ``run_policy.Policy.startup_report``）。原因：``check_standards``
    是纯 Python 的文件/AST 扫描，长时间占着 GIL，放在 GUI 线程里会让
    Tk 主循环拿不到时间片，Windows 直接标记"停止交互"。
    """
    out: dict = {}
    try:
        out["i18n"] = _guard()
    except Exception as exc:                            # noqa: BLE001
        out["i18n"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        out["standards"] = _standards()
    except Exception as exc:                            # noqa: BLE001
        out["standards"] = {
            "ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return out


COMMANDS = {
    "sessions": _sessions,
    # 首屏轻量列表：只有列出会话所需的字段，不解析 traj3d.json（不含 traj_points）。
    # 与 `_sessions` 的唯一差别见 `_sessions_light`；完整契约逐字不动。
    "sessions-light": _sessions_light,
    "status": _status,
    "tasks": _tasks,
    "diagnostics": _diagnostics,
    "guard": _guard,
    "standards": _standards,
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
