"""Electron 的动作桥：预检 → 起任务 → 读日志 → 停任务，外加相机/标定/轨迹查询。

和 ``query_app_state.py`` 的分工
--------------------------------
- ``query_app_state.py`` 是**只读**：只看磁盘，不启动任何进程、不改任何状态；
- 本脚本是**受控动作**：只认下面 ``ACTIONS`` 里的四个动作，参数逐个白名单化，
  最终 argv 仍由 ``apps/_actions.py``（唯一产地）生成。

为什么没有常驻服务
------------------
Electron 按需 spawn 本脚本；``start`` 把 spec 交给 ``_task_host.py`` 后立刻返回，
宿主负责跑工作进程、写日志、写注册表。没有端口、没有长连接，Electron 崩了
任务也不会被带走，反之亦然。

无控制台
--------
本脚本自己 spawn ``cameras.py`` / 任务宿主，全部带 ``CREATE_NO_WINDOW``：
2026-11-28 用户报的「开发者模式黑色终端一闪」就是漏了这个标志，新桥不能再犯。

输出契约
--------
``{"ok": true, "data": ...}`` / ``{"ok": false, "error": "...", "data"?: ...}``。
``preflight`` 不通过时仍返回 ``ok: true`` + ``data.ok=false`` —— 那是**检查结论**，
不是桥坏了；``start`` 才会把它升级成 ``ok: false``。
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sphere_tracker.camera_registry import no_window_kwargs  # noqa: E402

APPS = ROOT / "apps"
TOOLS = APPS / "tools"
HOST = TOOLS / "_task_host.py"
DATA = ROOT / "data"
MAX_POINTS = 600
MAX_TAIL = 400


def _registry() -> Path:
    """与 ``apps/_task_registry.py`` 同一口径：环境变量优先，便于测试隔离。"""
    override = os.environ.get("SPHERE_TASK_REGISTRY")
    return Path(override) if override else ROOT / "logs" / "tasks" / "_registry.jsonl"


def _run_tool(script: Path, args: list[str], timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-B", str(script), *args],
        cwd=str(ROOT), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
        **no_window_kwargs(),
    )


# --------------------------------------------------------------------------- #
# 只读查询
# --------------------------------------------------------------------------- #
def _roles() -> dict:
    """``config/cameras.json`` 里的角色绑定（读不懂就当没绑）。

    原样返回配置里的字段，**不裁剪** —— 调用方要判断 ``backend``（gentl 还是
    opencv）与 ``serial``，这两个键一旦在这里被丢掉，下游就只能靠猜。
    """
    path = ROOT / "config" / "cameras.json"
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    roles = loaded.get("roles") if isinstance(loaded, dict) else None
    return roles if isinstance(roles, dict) else {}


def _cameras() -> dict:
    """相机页的数据源：PnP 设备 + 角色绑定 + GenTL 段。

    ## 为什么 GenTL 要单独一段透传（2026-11-29）

    `cameras.py list --json` 的 ``devices`` 是 **PnP 设备**（``order`` 是 PnP
    枚举位次）；GenTL 相机在另一套世界里（按 serial 打开，没有 cv2 编号），
    所以它是**并列**的 ``gentl`` 键。界面要能回答"我这台 Hikrobot 为什么不在
    设备列表里"，就必须看得到这一段 —— 但**绝对不能**把它并进 ``devices``：
    那会让 ``order`` 同时代表两种编号。

    角色绑定也把 ``backend``/``serial`` 带出来：gentl 角色没有 ``identity``，
    旧实现用 ``info.get("identity")`` 当过滤器，于是 GenTL 角色**一个都不会出现
    在「已绑定」里**（界面看着像没绑成功）。
    """
    proc = _run_tool(TOOLS / "cameras.py", ["list", "--json"], timeout=45)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        raise RuntimeError(f"cameras list failed: {detail[-1] if detail else proc.returncode}")
    payload = json.loads(proc.stdout)
    roles = _roles()
    bound = {}
    for role, info in roles.items():
        if not isinstance(info, dict):
            continue
        backend = str(info.get("backend") or "opencv").strip().lower() or "opencv"
        serial = str(info.get("serial") or "")
        identity = str(info.get("identity") or "")
        # 两条路都算"绑过"：opencv 靠 identity，gentl 靠 serial（它没有 identity）。
        if not identity and not (backend == "gentl" and serial):
            continue
        bound[str(role)] = {
            "identity": identity,
            "name": info.get("name", ""),
            "index": info.get("index"),
            "verified": bool(info.get("verified")),
            "backend": backend,
            "serial": serial,
        }
    gentl = payload.get("gentl") if isinstance(payload.get("gentl"), dict) else {}
    return {
        "devices": payload.get("devices", []),
        "bound": bound,
        "auto_bind_ready": len(bound) >= 2,
        # 原样透传（含 available/error/devices）；缺这个键的老输出当"未就绪"，
        # 绝不当成"后端正常但没插相机"。
        "gentl": gentl,
    }


def _pin_camera(role: str, value: str) -> dict:
    role = role.strip()
    value = value.strip()
    if not role or len(role) > 24 or not all(c.isalnum() or c in "-_" for c in role):
        raise ValueError("invalid role")
    if not value or len(value) > 200 or any(c in value for c in "\r\n"):
        raise ValueError("invalid camera value")
    proc = _run_tool(TOOLS / "cameras.py", ["pin", role, value], timeout=45)
    tail = [ln for ln in (proc.stdout or "").strip().splitlines() if ln.strip()]
    if proc.returncode != 0:
        raise RuntimeError(tail[-1] if tail else f"pin failed ({proc.returncode})")
    return {"role": role, "value": value, "tail": tail[-3:], "cameras": _cameras()}


def _calib_pairs() -> dict:
    root = DATA / "calib_pairs"
    suffixes = {".png", ".jpg", ".jpeg", ".bmp"}
    items = []
    if root.is_dir():
        for path in sorted(root.iterdir(), reverse=True):
            if not path.is_dir():
                continue
            counts = {}
            for side in ("left", "right"):
                folder = path / side
                counts[side] = sum(1 for p in folder.iterdir()
                                   if p.is_file() and p.suffix.lower() in suffixes) \
                    if folder.is_dir() else 0
            items.append({
                "id": path.name,
                "rel": path.relative_to(ROOT).as_posix(),
                "left": counts["left"],
                "right": counts["right"],
                "pairs": min(counts["left"], counts["right"]),
            })
    return {"items": items, "total": len(items)}


def _resolve_session(value: str) -> Path:
    """接受相对路径或会话 ID；只允许落在 ``data/`` 下。"""
    text = str(value or "").strip()
    if not text:
        raise ValueError("session is required")
    candidate = (ROOT / text).resolve()
    if candidate.is_dir():
        if DATA.resolve() not in candidate.parents and candidate != DATA.resolve():
            raise ValueError("session outside data/")
        return candidate
    if "/" not in text and "\\" not in text:
        for path in DATA.rglob(text):
            if path.is_dir():
                return path
    raise FileNotFoundError(f"session not found: {text}")


def _trajectory(session: str) -> dict:
    path = _resolve_session(session)
    source = path / "derived" / "traj3d.json"
    if not source.is_file():
        return {"session": path.name, "rel": path.relative_to(ROOT).as_posix(),
                "present": False, "points": [], "meta": {}}
    doc = json.loads(source.read_text(encoding="utf-8"))
    samples = doc.get("samples") if isinstance(doc, dict) else None
    samples = samples if isinstance(samples, list) else []
    points = []
    for sample in samples:
        xyz = sample.get("xyz") if isinstance(sample, dict) else None
        if not (isinstance(xyz, list) and len(xyz) == 3):
            continue
        try:
            points.append([round(float(v), 6) for v in xyz]
                          + [1 if sample.get("confident") else 0])
        except (TypeError, ValueError):
            continue
    stride = max(1, len(points) // MAX_POINTS)
    sampled = points[::stride]
    if points and sampled[-1] is not points[-1]:
        sampled.append(points[-1])
    bounds = doc.get("bounds") or {}
    if not bounds and points:
        axes = list(zip(*[p[:3] for p in points]))
        bounds = {"min": [min(a) for a in axes], "max": [max(a) for a in axes]}
    sync = doc.get("sync") if isinstance(doc.get("sync"), dict) else {}
    calib = doc.get("calibration") if isinstance(doc.get("calibration"), dict) else {}
    return {
        "session": path.name,
        "rel": path.relative_to(ROOT).as_posix(),
        "present": True,
        "points": sampled,
        "total_points": len(points),
        "bounds": bounds,
        "meta": {
            "created": doc.get("created", ""),
            "unit": doc.get("unit", ""),
            "coordinate_system": doc.get("coordinate_system", ""),
            "n_samples": doc.get("n_samples", len(samples)),
            "n_matched": doc.get("n_matched", len(points)),
            "sync": {"method": sync.get("method", ""),
                     "confidence": sync.get("confidence", None),
                     "offset": sync.get("offset", None)},
            "calibration": {"baseline_mm": calib.get("baseline_mm"),
                            "created": calib.get("created", ""),
                            "verdict": str(calib.get("verdict", ""))[:160]},
        },
    }


# --------------------------------------------------------------------------- #
# 动作定义
# --------------------------------------------------------------------------- #
ACTIONS = ("record-stereo", "record-mono", "calibrate-stereo", "reconstruct",
           "capture-board", "check-setup", "verify-calibration")


def _params(raw: str) -> dict:
    try:
        value = json.loads(raw or "{}")
    except ValueError as exc:
        raise ValueError(f"params must be JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("params must be an object")
    out = {}
    for key, item in value.items():
        if not isinstance(key, str) or len(key) > 40:
            continue
        out[key] = str(item)[:200] if not isinstance(item, bool) else item
    return out


def _number(value, *, low: float = 0.0, high: float | None = None) -> bool:
    """正数校验：空 / 非数字 / ≤low / >high 都是 False。"""
    text = str(value).strip() if value is not None else ""
    if not text:
        return False
    try:
        num = float(text)
    except ValueError:
        return False
    return num > low and (high is None or num <= high)


def _int_in(value, low: int, high: int) -> bool:
    text = str(value).strip() if value is not None else ""
    if not text:
        return False
    try:
        num = int(text)
    except ValueError:
        return False
    return low <= num <= high


def _board(params: dict) -> dict:
    """原样传用户填的板规格：**不替用户夹到合法区间**。

    以前这里会把 `cols=100` 悄悄改成 40，然后用错误的板规格去标定 ——
    那比直接报错危险得多。合法性由 preflight 拦住，非法值绝不进命令行。
    """
    return {
        "cols": str(params.get("cols") or "8"),
        "rows": str(params.get("rows") or "5"),
        "square": str(params.get("square") or "25"),
        "target": str(params.get("target") or "40"),
    }


def _without_preview(command: list[str]) -> list[str]:
    """去掉 Tk 预览相关开关：Electron 不需要再弹一个 Python 窗口。

    ``_actions.record_args`` 为了让**Tk 界面**能看见实时画面，固定带了
    ``--preview --wait-key space``。这两个参数在 Electron 里等于凭空多出一个
    Tk 窗口挡住界面，而且 ``--wait-key space`` 会让任务一直等人按键。
    这里只删这两个开关，其余参数原样保留 —— 参数表仍然只有一份。
    """
    out: list[str] = []
    skip = False
    for part in command:
        if skip:
            skip = False
            continue
        if part == "--wait-key":
            skip = True
            continue
        if part in ("--preview", "--no-preview"):
            continue
        out.append(part)
    return out


def _as_int(value) -> int:
    """界面传进来的数字是字符串；空/非数字一律当 0（= 不传该参数）。

    不抛异常：拍标定图时"采集尺寸留空"是合法操作（由 `capture_board` 用默认），
    为它报错只会让用户困惑。
    """
    try:
        return int(str(value or "0").strip() or 0)
    except (TypeError, ValueError):
        return 0


def _chain_dirs_for(stage: str) -> dict:
    """取当前链式标定会话的**完整目录表**（`capture_chain_frames` 要它整份）。

    为什么必须"先有会话"：`_actions.chain_dirs()` 的目录是**按会话**建的
    （`outputs/chain_frames/<时间戳>/left|right|ref_left|...`）。没有当前会话时
    落盘会退回根层 —— 而那正是 2026-11-09 修掉的缺陷（不同日子/不同相机的图
    混在一起，相机一移动旧图就是负资产）。所以这里**明确报错**，
    让界面先去新建会话，绝不替用户猜一个目录。
    """
    from apps import _actions

    dirs = _actions.current_chain_dirs()
    if dirs is None:
        raise RuntimeError(
            "还没有链式标定会话。下一步：先在标定页点「新建会话」"
            "（命令行等价：python apps/calibrate_stereo.py --new-session）。"
            "没有会话时不允许往根目录拍图 —— 那会把不同日子的图混在一起。")
    # stage → 该段实际要写的目录键。只用来**提前**确认键存在，
    # 真正传下去的是整份 dirs（`capture_chain_frames` 会自己取需要的那几个）。
    key = {"left": "left", "right": "right", "dual_b": "board_b",
           "ref": "ref_left", "ref_pair": "ref_pair_left"}.get(stage, stage)
    if key not in dirs:
        raise RuntimeError(
            f"当前会话里没有 {stage!r} 对应的目录（要找 {key!r}）。"
            f"会话现有目录：{', '.join(sorted(dirs))}")
    return dirs


def _mono_camera(value) -> str:
    return str(value or "").strip() or "main"


def _mono_output_problem(folder: Path) -> str:
    """Read-only check for a file in place of a directory."""
    for part in (folder, *folder.parents):
        try:
            if part.exists() and not part.is_dir():
                return f"recording path is not a directory: {part}"
        except OSError as exc:
            return f"cannot read recording path {part}: {exc}"
    return ""


def _build(action: str, params: dict, *, mono_out: Path | None = None) -> tuple[list[str], str]:
    """返回 (argv, 任务标题)。argv 的产生方式与 Tk 界面完全一致。"""
    from apps import _actions

    if action == "record-stereo":
        duration = params.get("duration") or "10"
        argv = _actions.record_args(
            left="left", right="right", duration=duration,
            out=str(DATA / "stereo"),
            label=params.get("label", ""),
            width=params.get("width", ""), height=params.get("height", ""),
            fps=params.get("fps", ""),
        )
        return _without_preview(argv), f"record-stereo · {duration}s"

    if action == "record-mono":
        if mono_out is None:
            raise ValueError("mono recording session is required")
        duration = params.get("duration") or "10"
        argv = _actions.record_mono(
            _mono_camera(params.get("camera")), duration, mono_out,
            width=params.get("width", ""), height=params.get("height", ""),
            fps=params.get("fps", ""),
        )
        if "--no-preview" not in argv:
            argv = [*argv, "--no-preview"]
        return argv, f"record-mono · {duration}s"

    if action == "capture-board":
        # 2026-11-29：Electron 的标定页以前**只能**离线标定（选图像对 → 开始），
        # 而"拍标定板图"这一步根本没有通道 —— 于是从 Electron 走标准流程时
        # 第一步就断了（必须回 Tk 或命令行）。
        #
        # argv 仍由 `_actions.capture_chain_frames()` 生成（argv 唯一产地），
        # 这里只把界面参数映射成它的形参。
        board = _board(params)
        stage = str(params.get("stage") or "left").strip().lower()
        if stage not in ("left", "right", "ref", "dual_b", "ref_pair"):
            raise ValueError(
                f"stage 只能是 left/right/ref/dual_b/ref_pair，收到 {stage!r}")
        # 取景张数：参考段默认 3（与 GUI 第 ③ 步一致），其它段默认 20。
        target = str(params.get("target") or
                     ("3" if stage in ("ref", "ref_pair") else "20"))
        argv = _actions.capture_chain_frames(
            stage=stage,
            cols=str(board.get("cols", "8")), rows=str(board.get("rows", "5")),
            square=str(board.get("square", "25")),
            target=target,
            # `capture_chain_frames` 的 width/height/fps 是 **int/float**
            # （它在内部判 `> 0` 决定要不要传），不是字符串 —— 传 "" 会 TypeError。
            width=_as_int(params.get("width")),
            height=_as_int(params.get("height")),
            fps=_as_int(params.get("fps")),
            dirs=_chain_dirs_for(stage),
        )
        return argv, f"capture-board · {stage} · {target} 张"

    if action == "check-setup":
        # 检查装置 = 开两路真拍几秒，看两路是否都看到棋盘 / 两路是否同源。
        # argv 来自 `_actions.check_setup_args`（唯一产地），
        # 参数与 Tk 第 ① 步同源。
        board = _board(params)
        argv = _actions.check_setup_args(
            left="left", right="right", board=board,
            stereo_mode=str(params.get("stereo_mode") or ""),
            width=str(params.get("width") or ""),
            height=str(params.get("height") or ""),
            fps=str(params.get("fps") or ""),
        )
        return _without_preview(argv), "check-setup · 装置检查"

    if action == "verify-calibration":
        # 复检 = 再拍一组棋盘图，比对重投影 / 极线误差，判断装置有没有被碰动。
        board = _board(params)
        argv = _actions.verify_stereo(
            left="left", right="right",
            cols=str(board.get("cols", "")), rows=str(board.get("rows", "")),
            square=str(board.get("square", "")),
            samples=str(params.get("samples") or ""),
            tolerance=str(params.get("tolerance") or ""),
            width=str(params.get("width") or ""),
            height=str(params.get("height") or ""),
            fps=str(params.get("fps") or ""),
            no_show=True,
        )
        return argv, "verify-calibration · 标定复检"

    if action == "calibrate-stereo":
        pair = _resolve_session(params.get("pair", ""))
        left, right = pair / "left", pair / "right"
        if not left.is_dir() or not right.is_dir():
            raise FileNotFoundError(f"pair has no left/right images: {pair}")
        pairs = min(sum(1 for p in left.iterdir() if p.is_file()),
                    sum(1 for p in right.iterdir() if p.is_file()))
        argv = [
            sys.executable, str(APPS / "calibrate_stereo.py"),
            "--left-dir", str(left), "--right-dir", str(right),
            *_actions.board_args(_board(params)),
            "--no-show",
            # 只按**实际有的**对数设门槛：默认 20 会让 8 对的试标定必然失败，
            # 而那正是「只想验证通路」的用户最常遇到的假红。
            "--min-pairs", str(max(4, min(20, pairs))),
        ]
        if str(params.get("force") or "").lower() in ("1", "true", "yes"):
            argv += ["--force-save"]
        return argv, f"calibrate-stereo · {pair.name}"

    if action == "reconstruct":
        session = _resolve_session(params.get("session", ""))
        argv = _actions.run_all(session)
        return argv, f"reconstruct · {session.name}"

    raise ValueError(f"unknown action: {action}")


def _running_titles() -> list[str]:
    """注册表里仍活着、且没写 end 的任务标题（用于阻止并发抢设备）。"""
    from apps._task_registry import external_running
    return [str(row.get("title") or "") for row in external_running()]


def _preflight(action: str, params: dict) -> dict:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str, hint: str = "") -> None:
        checks.append({"id": name, "ok": bool(ok),
                       "detail": detail, "hint": hint})

    if action not in ACTIONS:
        raise ValueError(f"unknown action: {action}")

    roles = _roles()
    # 「绑没绑」只有一处判据：`camera_registry.role_binding`。
    # 以前这里写 `info.get("identity")`，于是 **GenTL 角色一律算没绑**
    # （它们的身份是 `backend="gentl" + serial`，identity 为空）——
    # 工业相机接上后 Electron 的三个预检全报 "missing: left, right"，
    # 而配置合法、Tk 那条路能正常开相机（2026-12-02 评审抓出）。
    from sphere_tracker.camera_registry import role_binding  # noqa: PLC0415

    bound_keys = {}
    for role, info in roles.items():
        ok, key = role_binding(info)
        if ok:
            bound_keys[role] = key
    bound = sorted(bound_keys)
    running = _running_titles()

    if action == "record-stereo":
        missing = [r for r in ("left", "right") if r not in bound]
        add("cameras-bound", not missing,
            "left / right bound" if not missing else f"missing: {', '.join(missing)}",
            "bindStereo")
        ids = [str(bound_keys.get(role) or "")
               for role in ("left", "right")]
        if all(ids):
            distinct = ids[0] != ids[1]
            add("cameras-distinct", distinct,
                "two different devices" if distinct
                else "left and right point to the same device",
                "distinctCameras")

    if action in ("record-stereo", "record-mono"):
        duration = params.get("duration") or "10"
        add("duration", _number(duration, low=0, high=3600),
            f"duration={duration}", "positiveNumber")
        for key in ("fps", "width", "height"):
            value = str(params.get(key) or "").strip()
            if value:
                valid = (_int_in(value, 1, 10000) if action == "record-mono" and key != "fps"
                         else _number(value, low=0, high=10000))
                add(key, valid, value, "positiveNumber")

    if action == "check-setup":
        # 与 record-stereo 同一组相机前提：两路都要绑，且不能是同一台。
        missing = [r for r in ("left", "right") if r not in bound]
        add("cameras-bound", not missing,
            "left / right bound" if not missing
            else f"missing: {', '.join(missing)}",
            "bindStereo")
        ids = [str(bound_keys.get(role) or "")
               for role in ("left", "right")]
        if all(ids):
            distinct = ids[0] != ids[1]
            add("cameras-distinct", distinct,
                "two different devices" if distinct
                else "left and right point to the same device",
                "distinctCameras")

    if action == "verify-calibration":
        # 复检**要开相机**（拍棋盘图再比对），所以相机与标定文件都必需。
        missing = [r for r in ("left", "right") if r not in bound]
        add("cameras-bound", not missing,
            "left / right bound" if not missing
            else f"missing: {', '.join(missing)}",
            "bindStereo")
        try:
            # `_common.current_calibration` 是"当前该用哪份标定"的**唯一入口**
            # （它把 ProfileError 翻译成人话）。别直接调 stereo.profiles —— 那里
            # 默认 strict，档案没配路径时会抛，界面只会看到一句类型名。
            from apps._common import current_calibration  # noqa: PLC0415
            base, _why = current_calibration(need_existing=True)
            exists = base is not None and Path(f"{base}.npz").is_file()
            detail = str(base)
        except Exception as exc:                          # noqa: BLE001
            exists = False
            detail = f"还没有可用标定（{exc}）"
        add("calibration-exists", exists, detail, "calibrateFirst")

    if action == "calibrate-stereo":
        # 离线标定读的是图片目录，**不需要**相机此刻在线/已绑定；
        # 绑定只影响「这些图属于哪套装置」的人为判断，故只提示不拦。
        add("cameras-optional", True,
            "offline calibration does not need live cameras",
            "calibOffline")

    if action == "capture-board":
        # 拍标定板图**必须**有相机（与离线标定相反），而且必须是已绑定的角色 ——
        # `capture_board.py` 按角色名开相机，没有绑定就无从下手。
        add("cameras-bound", bool(bound), f"bound roles: {bound or '（无）'}",
            "bindFirst")
        stage = str(params.get("stage") or "left").strip().lower()
        add("stage-valid", stage in ("left", "right", "ref", "dual_b",
                                     "ref_pair"),
            f"stage={stage}", "pickStage")
        # 必须有当前链式会话 —— 没有会话时拍图会退回根目录（2026-11-09 的缺陷）。
        try:
            from apps import _actions as _a
            has_session = _a.current_chain_dirs() is not None
        except Exception:                                 # noqa: BLE001
            has_session = False
        add("calib-session", has_session,
            "current chain session exists" if has_session
            else "还没有标定会话",
            "newCalibSession")

    if action == "record-mono":
        from sphere_tracker import camera_registry as cr

        camera = _mono_camera(params.get("camera"))
        role = roles.get(camera) or {}
        if camera.lower() == cr.AUTO_TOKEN:
            add("camera-role", True, "automatic camera selection at recording start")
        elif isinstance(role, dict) and role.get("backend") == "gentl" and camera in bound_keys:
            add("camera-role", True, f"GenTL role {camera} bound")
        else:
            try:
                with redirect_stdout(sys.stderr):
                    index = cr.resolve_camera_arg(camera, interactive=False)
            except (RuntimeError, ValueError) as exc:
                add("camera-role", False, str(exc), "bindMain")
            else:
                add("camera-role", index is not None,
                    f"camera {camera}: capture index {index}", "bindMain")
        folder = DATA / "mono"
        problem = _mono_output_problem(folder)
        add("record-output", not problem, problem or str(folder))

    if action == "record-stereo":
        add("not-recording", not any(t.startswith("record-") for t in running),
            "no recording is running" if not any(t.startswith("record-") for t in running)
            else "another recording is running",
            "stopRecording")

    if action == "record-mono":
        add("not-recording", not any(t.startswith("record-") for t in running),
            "no recording is running" if not any(t.startswith("record-") for t in running)
            else "another recording is running",
            "stopRecording")

    if action == "calibrate-stereo":
        try:
            pair = _resolve_session(params.get("pair", ""))
            pairs = _calib_pair_count(pair)
        except (ValueError, FileNotFoundError) as exc:
            add("pair", False, str(exc), "pickPair")
            pairs = 0
        else:
            add("pair", pairs >= 4, f"{pairs} pairs",
                "pairMin")
            add("pair-quality", pairs >= 20, f"{pairs} pairs",
                "pairQuality")
        for key, default, low, high in (("cols", "8", 2, 40), ("rows", "5", 2, 40)):
            value = str(params.get(key) or default)
            add(key, _int_in(value, low, high), value, "boardSpec")
        square = str(params.get("square") or "25")
        add("square", _number(square, low=0, high=1000), square, "boardSpec")
        add("not-calibrating", not any(t.startswith("calibrate-") for t in running),
            "no calibration is running" if not any(t.startswith("calibrate-") for t in running)
            else "another calibration is running",
            "calibBusy")

    if action == "reconstruct":
        try:
            session = _resolve_session(params.get("session", ""))
        except (ValueError, FileNotFoundError) as exc:
            add("session", False, str(exc), "pickSession")
        else:
            has_video = any((session / name).is_file()
                            for name in ("left.mkv", "right.mkv",
                                         "left.mp4", "right.mp4",
                                         "left.avi", "right.avi"))
            add("session", (session / "session.json").is_file() and has_video,
                "session ready" if has_video else "session.json or videos missing",
                "sessionVideo")
        add("not-reconstructing", not any(t.startswith("reconstruct") for t in running),
            "no reconstruction is running"
            if not any(t.startswith("reconstruct") for t in running)
            else "another reconstruction is running",
            "rebuildBusy")

    blocking = [c for c in checks if not c["ok"] and c["id"] != "pair-quality"]
    return {"action": action, "ok": not blocking, "checks": checks}


def _calib_pair_count(pair: Path) -> int:
    suffixes = {".png", ".jpg", ".jpeg", ".bmp"}
    counts = []
    for side in ("left", "right"):
        folder = pair / side
        counts.append(sum(1 for p in folder.iterdir()
                          if p.is_file() and p.suffix.lower() in suffixes)
                      if folder.is_dir() else 0)
    return min(counts) if counts else 0


def _start(action: str, params: dict) -> dict:
    report = _preflight(action, params)
    if not report["ok"]:
        return {"ok": False, "error": "preflight failed", "data": report}
    key = f"electron-{int(time.time() * 1000)}-{os.getpid()}"
    from sphere_tracker.paths import log_dir
    log_path = log_dir("tasks") / f"{key}.log"
    spec_path = ROOT / "logs" / "tasks" / "_specs" / f"{key}.json"
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    session = None
    if action == "record-mono":
        from apps._mono_sessions import reserve_mono_session

        folder = DATA / "mono"
        try:
            session = reserve_mono_session(folder)
        except OSError as exc:
            raise OSError(f"cannot create recording session in {folder}: {exc}") from exc
    argv, title = _build(action, params, mono_out=session / "clip.mkv" if session else None)
    started_at = time.time()
    spec_path.write_text(json.dumps({
        "key": key, "title": title, "argv": argv,
        "log": str(log_path), "cwd": str(ROOT),
        "started_at": started_at, "announced": True,
        "mono_session": str(session) if session else "",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # DETACHED_PROCESS 与 CREATE_NO_WINDOW 在 Win32 上互斥，不能按位或 ——
    # 独立进程组用 CREATE_NEW_PROCESS_GROUP，窗口隐藏交给 no_window_kwargs。
    spawn_kw = no_window_kwargs(
        extra_flags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    child = subprocess.Popen(
        [sys.executable, "-B", str(HOST), "--spec", str(spec_path)],
        cwd=str(ROOT), stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        **spawn_kw,
    )
    # 先在账本里落一行 start：界面紧接着就会轮询 tasklog，晚 0.5 秒都算
    # 「任务不存在 / 已结束」。宿主拿到 spec 的 announced=True 后不再重复写。
    try:
        registry = _registry()
        registry.parent.mkdir(parents=True, exist_ok=True)
        with registry.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "key": key, "op": "start", "pid": child.pid, "tid": 1,
                "title": title, "owner": "electron", "started": started_at,
                "ended": None, "exit_code": None, "stop_reason": None,
                "source": "electron",
            }, ensure_ascii=False) + "\n")
            fh.flush()
    except OSError:
        pass                     # 账本写不进去，宿主自己还会补写
    return {
        "key": key, "title": title, "pid": child.pid,
        "log": log_path.relative_to(ROOT).as_posix(),
        "argv": argv,
        "report": report,
        **({"session": session.relative_to(ROOT).as_posix()} if session else {}),
    }


def _latest_rows(key: str) -> list[dict]:
    rows = []
    try:
        for line in _registry().read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("key") == key:
                rows.append(row)
    except OSError:
        pass
    return rows


def _kill_tree(pid: int) -> str:
    """强杀进程树，返回失败原因（成功为空串）。与 `_task_runner` 同口径。"""
    command = (["taskkill", "/PID", str(pid), "/T", "/F"] if os.name == "nt"
               else ["kill", "-9", str(pid)])
    try:
        proc = subprocess.run(command, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=15,
                              **no_window_kwargs())
    except Exception as exc:                            # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    if proc.returncode == 0:
        return ""
    detail = ((proc.stderr or "") + (proc.stdout or "")).strip().splitlines()
    return f"taskkill rc={proc.returncode}" + (f": {detail[0]}" if detail else "")


def _stop(key: str) -> dict:
    from apps._task_registry import pid_alive
    rows = _latest_rows(key)
    if not rows:
        return {"key": key, "stopped": False, "error": "unknown task key"}
    ended = any(row.get("op") == "end" for row in rows)
    pid = int(rows[0].get("pid") or 0)
    if ended and not pid_alive(pid):
        return {"key": key, "stopped": True, "already": True}
    reason = _kill_tree(pid)
    alive = pid_alive(pid)
    if not alive:
        if not ended:
            last = rows[-1]
            with _registry().open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "key": key, "op": "end", "pid": pid, "tid": 1,
                    "title": last.get("title", ""), "owner": "electron",
                    "started": last.get("started") or time.time(),
                    "ended": time.time(), "exit_code": -9,
                    "stop_reason": "stopped from Electron", "source": "electron",
                }, ensure_ascii=False) + "\n")
        return {"key": key, "stopped": True}
    return {"key": key, "stopped": False,
            "error": reason or "process is still alive after kill"}


def _task_log(key: str, tail: int) -> dict:
    if not key or len(key) > 80 or any(c in key for c in "\r\n/\\"):
        raise ValueError("invalid key")
    from apps._task_registry import pid_alive
    matches = sorted((ROOT / "logs" / "tasks").glob(f"*/{key}.log"))
    lines: list[str] = []
    if matches:
        text = matches[-1].read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()[-max(1, min(MAX_TAIL, tail)):]
    rows = _latest_rows(key)
    ended = next((row for row in reversed(rows) if row.get("op") == "end"), None)
    started = next((row for row in rows if row.get("op") == "start"), None)
    pid = int((started or {}).get("pid") or 0)
    running = bool(started) and ended is None and pid_alive(pid)
    return {
        "key": key,
        "lines": lines,
        "running": running,
        "exit_code": ended.get("exit_code") if ended else None,
        "stop_reason": ended.get("stop_reason") if ended else None,
        "title": (started or {}).get("title", ""),
        "log": matches[-1].relative_to(ROOT).as_posix() if matches else "",
    }


COMMANDS = {
    "cameras": lambda a: _cameras(),
    "pin-camera": lambda a: _pin_camera(a.role, a.value),
    "calib-pairs": lambda a: _calib_pairs(),
    "trajectory": lambda a: _trajectory(a.session),
    "preflight": lambda a: _preflight(a.action, _params(a.params)),
    "start": lambda a: _start(a.action, _params(a.params)),
    "stop": lambda a: _stop(a.key),
    "tasklog": lambda a: _task_log(a.key, a.tail),
}


def main(argv: list[str] | None = None) -> int:
    # 本桥由 Electron spawn；先装兜底 hook，再让任何工具/相机 import 跑子进程。
    from sphere_tracker.camera_registry import install_no_window_subprocess_default
    install_no_window_subprocess_default()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("cameras")
    pin = sub.add_parser("pin-camera")
    pin.add_argument("--role", required=True)
    pin.add_argument("--value", required=True)
    sub.add_parser("calib-pairs")

    traj = sub.add_parser("trajectory")
    traj.add_argument("--session", required=True)

    for name in ("preflight", "start"):
        node = sub.add_parser(name)
        node.add_argument("--action", required=True, choices=ACTIONS)
        node.add_argument("--params", default="{}")

    stop = sub.add_parser("stop")
    stop.add_argument("--key", required=True)
    log = sub.add_parser("tasklog")
    log.add_argument("--key", required=True)
    log.add_argument("--tail", type=int, default=200)

    args = parser.parse_args(argv)
    try:
        payload = {"ok": True, "data": COMMANDS[args.command](args)}
        code = 0
    except Exception as exc:                            # noqa: BLE001
        payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        code = 1
    print(json.dumps(payload, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
