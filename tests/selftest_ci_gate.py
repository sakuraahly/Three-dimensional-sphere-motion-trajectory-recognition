"""CI 门的自律：显式跳过机制不能被悄悄放宽。

为什么需要它
------------
2026-11-22 CI 首次真跑：standards 修好后，一批测试在 runner 上红、本地全绿 ——
它们依赖本机真机标定（config/calib/*）、走查报告、真实 GUI 显示器与 UTF-8 终端，
CI 的 config/ 只有 .gitkeep、虚拟屏只有 637px、stdout 是 cp1252，**根本无法运行**。
按项目铁律"不为让绿而放松判据"，拍板方案是：**CI 显式跳过这批测试并逐条写原因**，
本地 pre-push 门每次 push 仍全量跑（不做任何跳过），覆盖不打折。

机制（`apps/run_tests.py`）：
  - `CI_SKIP_ENV` 环境变量置 1 时，从测试清单里移除 `CI_LOCAL_ASSET_SKIP` 的测试；
  - 跳过 ≠ 通过：结果 JSON 有 `ci_skipped` 块（逐条带原因），控制台显式打印。

本文件守四条不变量（任何一条被改坏都让 CI 的"跳过"退化成"静默放松"）：
  ① 跳过名单里的每个测试文件都真实存在，且每条都有非空原因；
  ② 不设环境变量时 `--list` 是**全量**（本地行为不受影响）；
  ③ 设了环境变量时正好少 `len(CI_LOCAL_ASSET_SKIP)` 个，且少的正是名单里的那些；
  ④ GUI 宿主里的自检 / 任务子进程不许弹控制台黑框（2026-11-28 开发者模式报障）。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "apps"))
import run_tests  # noqa: E402

PASS_MARKER = "判定结果：全部通过"
LIST_LINE_PREFIX = ("  [?]", "  [慢]", "  [快]")


def _listed(env_extra: dict[str, str] | None) -> list[str]:
    env = {**os.environ}
    env.pop(run_tests.CI_SKIP_ENV, None)      # 先确保干净基线
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, "apps/run_tests.py", "--list"],
        cwd=str(ROOT), capture_output=True, text=True,
        encoding="utf-8", errors="replace", env=env, timeout=60,
    )
    return [ln.strip() for ln in (proc.stdout or "").splitlines()
            if ln.startswith(LIST_LINE_PREFIX)]


def _skip_list_ok(skip: dict[str, str], discovered: set[str]) -> bool:
    """跳过名单是否只由**磁盘上真实存在的测试**组成（由实际清单驱动）。

    为什么不再写死个数（2026-12-05）：旧判据是 ``len(skip) == 8``，本质是
    "每次增删测试都要同步手数"。启动器封存删掉 ``selftest_launcher_params.py``
    后名单**合法地**变成 7，断言却仍要求 8 —— 正确的删除反而判红，而它想防的
    "往名单里塞无关测试来放松 CI" 其实由下面 ``gone == set(skip)`` 真跑验证着。
    现在改成按实际 ``discover()`` 清单判断：名单必须非空、全部命中磁盘上的测试、
    且都是 ``selftest_`` 命名。删掉测试却忘了清名单（残留项不再存在）会立刻红，
    塞一个不存在的名字也会红。
    """
    names = set(skip)
    return (bool(names)
            and all(n.startswith("selftest_") for n in names)
            and names <= discovered)


def _child_window_checks() -> list[tuple[str, bool]]:
    """开发者自检跑在 Tk 进程里：git / 子 Python 不许闪控制台黑框。"""
    import ast

    checks: list[tuple[str, bool]] = []
    std_src = (ROOT / "apps" / "tools" / "check_standards.py").read_text(
        encoding="utf-8")
    calls = [n for n in ast.walk(ast.parse(std_src))
             if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute)
             and n.func.attr == "run"
             and isinstance(n.func.value, ast.Name)
             and n.func.value.id == "subprocess"]
    checks.append(("standards 每处 subprocess.run 都走 _no_console()",
                   bool(calls) and all(
                       any(isinstance(kw.value, ast.Call)
                           and getattr(kw.value.func, "id", "") == "_no_console"
                           for kw in c.keywords)
                       for c in calls)))

    sys.path.insert(0, str(ROOT))
    from apps.tools.check_standards import _no_console
    flags = _no_console()
    if os.name == "nt":
        checks.append(("Windows 下 _no_console 给出 CREATE_NO_WINDOW",
                       flags.get("creationflags") == subprocess.CREATE_NO_WINDOW))
    else:
        checks.append(("非 Windows 下不传 creationflags", not flags))

    runner_src = (ROOT / "apps" / "_task_runner.py").read_text(encoding="utf-8")
    spawn = next((n for n in ast.walk(ast.parse(runner_src))
                  if isinstance(n, ast.FunctionDef) and n.name == "_spawn"), None)
    body = ast.get_source_segment(runner_src, spawn) if spawn else ""
    checks.append(("任务子进程无黑框且仍可整组中断",
                   "CREATE_NO_WINDOW" in body
                   and "CREATE_NEW_PROCESS_GROUP" in body))
    return checks


def _electron_bridge_checks() -> list[tuple[str, bool]]:
    """Electron 原型的数据桥：白名单子命令 + 合法 JSON + 无黑框 spawn。"""
    import json

    checks: list[tuple[str, bool]] = []
    script = ROOT / "apps" / "tools" / "query_app_state.py"
    checks.append(("Electron 查询桥工具已登记且存在", script.is_file()))
    if script.is_file():
        src = script.read_text(encoding="utf-8")
        commands = ("sessions", "sessions-light", "status", "tasks",
                    "diagnostics")
        checks.append(("桥只实现五个白名单子命令",
                       all(cmd in src for cmd in commands)))
        main_js = (ROOT / "electron" / "src" / "main.js").read_text(
            encoding="utf-8")
        checks.append(("Electron spawn 隐藏控制台（不闪黑框）",
                       "windowsHide: true" in main_js
                       and "python:invoke" in main_js))

        # 三个快命令运行时验证；diagnostics 含 check_standards，本机 ~84s，
        # 不放在 fast 档里（由手工命令单独验证）。
        for command in ("sessions", "sessions-light", "status", "tasks"):
            try:
                proc = subprocess.run(
                    [sys.executable, "-B", str(script), command],
                    cwd=str(ROOT), capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=60)
                payload = json.loads(proc.stdout.strip())
                ok = proc.returncode == 0 and payload.get("ok") is True
            except (OSError, ValueError, subprocess.SubprocessError):
                ok = False
            checks.append((f"桥 {command} 输出合法 JSON 且退出 0", ok))
    return checks


def _app_identity_checks() -> list[tuple[str, bool]]:
    """应用身份（2026-11-28）：任务栏图标、进程名、窗口标题不能再是 Electron 默认。

    用户报了三件事：任务栏图标没改、进程名字没改、新界面打不开。这里把
    "修好之后不能再退回去"钉成判据：图标资源存在、main.js 真的传了 icon、
    run.bat 走 SphereMotion.exe（而不是 npm start / electron.exe）、
    单实例失败必须有可见提示。
    """
    import json

    checks: list[tuple[str, bool]] = []
    ico = ROOT / "assets" / "icons" / "app.ico"
    png = ROOT / "assets" / "icons" / "app.png"
    checks.append(("应用图标资源存在（ico + png）", ico.is_file() and png.is_file()))
    if ico.is_file():
        head = ico.read_bytes()[:6]
        checks.append(("app.ico 是合法 ICO（含多尺寸）",
                       len(head) == 6 and head[:4] == b"\x00\x00\x01\x00"
                       and head[4] > 1))

    main_js = (ROOT / "electron" / "src" / "main.js").read_text(encoding="utf-8")
    checks.append(("Electron 窗口显式设置图标",
                   "icon: APP_ICON" in main_js
                   and "assets" in main_js and "app.ico" in main_js))
    checks.append(("Electron 设置应用名与 AppUserModelID",
                   "app.setName(APP_NAME)" in main_js
                   and "app.setAppUserModelId(APP_ID)" in main_js))
    checks.append(("单实例冲突不再静默退出（有可见提示）",
                   "showMessageBoxSync" in main_js))
    try:
        pkg = json.loads((ROOT / "electron" / "package.json").read_text(
            encoding="utf-8"))
    except (OSError, ValueError):
        pkg = {}
    checks.append(("package.json 有 productName",
                   pkg.get("productName") == "SphereMotion"))

    index_html = (ROOT / "electron" / "src" / "index.html").read_text(
        encoding="utf-8")
    checks.append(("窗口标题是项目名（不是默认 Workspace）",
                   "球形物体三维运动轨迹识别" in index_html))

    bat = (ROOT / "run.bat").read_text(encoding="utf-8", errors="replace")
    checks.append(("run.bat 用 SphereMotion.exe 启动（进程名不再是 electron）",
                   "SphereMotion.exe" in bat and "mklink /H" in bat))
    checks.append(("run.bat 不再经 npm start 启动界面",
                   "npm start" not in bat))

    app_py = (ROOT / "apps" / "_gui_app.py").read_text(encoding="utf-8")
    ident = (ROOT / "apps" / "app_identity.py")
    checks.append(("Tk 主界面也套用同一套图标 / AppUserModelID",
                   ident.is_file()
                   and "app_identity.apply(self)" in app_py
                   and "SetCurrentProcessExplicitAppUserModelID" in
                   ident.read_text(encoding="utf-8")))
    return checks


def _elevation_checks() -> list[tuple[str, bool]]:
    """权限：相机要管理员，而**只有 launcher.exe 那条路**以前有提权。

    2026-11-26 用户问"Electron 窗口是不是管理员模式"。查下来：
    `launcher.exe` 的清单是 `requireAdministrator`，从它进来的一切继承提权令牌；
    但 `electron.exe` / `SphereMotion.exe` 自己是 `asInvoker`，而
    `run.bat electron` 与门厅按钮都**不是**从 launcher 进来 —— 于是走 Electron
    就变成普通权限。这两条判据守住修复，防止有人把提权再摘掉。
    """
    checks: list[tuple[str, bool]] = []
    try:
        manifest = (ROOT / "native" / "launcher" / "launcher.manifest").read_text(
            encoding="utf-8")
        checks.append(("launcher.exe 的清单要求管理员（相机前提）",
                       "requestedExecutionLevel" in manifest
                       and "requireAdministrator" in manifest))
        checks.append(("清单里没有 asInvoker（那是把提权摘掉的样子）",
                       "asInvoker" not in manifest))
        # 光有清单文件不算 —— 必须真的嵌进 exe（icon.rc 的 `1 24` = RT_MANIFEST）
        rc = (ROOT / "native" / "launcher" / "icon.rc").read_text(encoding="utf-8")
        checks.append(("icon.rc 把 manifest 编进 exe（1 24 = RT_MANIFEST）",
                       "launcher.manifest" in rc))
    except OSError:
        checks.append(("launcher.exe 的清单要求管理员（相机前提）", False))

    try:
        bat = (ROOT / "run.bat").read_text(encoding="utf-8")
        # Electron 分支必须自己判完整性级别并申请提权
        checks.append(("run.bat 的 electron 分支会申请提权",
                       "-Verb RunAs" in bat))
        checks.append(("提权判据用完整性级别（S-1-16-12288 = High）",
                       "S-1-16-12288" in bat))
        # 反例锁：net session / fltmc 在本机普通权限下也返回 0，不能用来判断。
        # **必须剥掉注释再查** —— 说明"为什么不用它们"的那段注释里就写着这两个词，
        # 直接全文匹配会把正确的代码判成错的（本轮就是这么发现的）。
        code_lines = [ln for ln in bat.splitlines()
                      if not ln.lstrip().lower().startswith("rem")]
        code = "\n".join(code_lines)
        checks.append(("不拿 net session / fltmc 判断提权（实测会误判）",
                       "net session" not in code and "fltmc" not in code))
        checks.append(("提权是幂等的（提权后带标记，不会反复弹 UAC）",
                       "electron-elevated" in bat))
        # 幂等标记必须比 **%~2**：走到 :do_electron 时 %~1 已经是 "electron"
        # 本身（分流用的），标记是 Start-Process 追加的第二个参数。比 %~1 会
        # 永远不成立 —— 那等于每次启动都再弹一次 UAC（本轮实测抓到过）。
        checks.append(("幂等标记比较的是第二个参数（比 %~1 会无限弹 UAC）",
                       '"%~2"=="electron-elevated"' in bat
                       and '"%~1"=="electron-elevated"' not in bat))
        # 2026-11-29：逃生门必须查 **%~1**。用户按提示敲的是单参数
        # `run.bat electron-skip-uac`，那时 %~2 为空 —— 只判 %~2 的写法
        # 会让逃生门形同虚设（仍然弹 UAC）。下面两条一起把两个位置都钉住。
        checks.append(("逃生门认第一个参数（单参数 electron-skip-uac 才有效）",
                       '"%~1"=="electron-skip-uac"' in bat))
        checks.append(("逃生门也认第二个参数（向后兼容两参数写法）",
                       '"%~2"=="electron-skip-uac"' in bat))
    except OSError:
        checks.append(("run.bat 的 electron 分支会申请提权", False))

    try:
        app = (ROOT / "apps" / "_gui_app.py").read_text(encoding="utf-8")
        # 门厅按钮不许自己 Popen exe 绕过提权：它必须把 "electron" 交给 run.bat。
        # 按实际结构匹配（`str(ROOT / "run.bat"), "electron"`），不是猜字面量。
        via_bat = ('"run.bat"' in app
                   and '"electron"' in app
                   and "subprocess.Popen" in app)
        direct_exe = '["--no-sandbox"]' in app or "[str(exe), \".\"" in app
        checks.append(("门厅的 Electron 按钮走 run.bat（不绕过提权）",
                       via_bat and not direct_exe))
    except OSError:
        checks.append(("门厅的 Electron 按钮走 run.bat（不绕过提权）", False))
    return checks


def _ui_blocking_checks() -> list[tuple[str, bool]]:
    """界面不得在主线程做长 IO；后台线程不许直接碰 Tk（2026-11-28 卡死）。

    用户报"点新增功能按钮卡死"：清理类按钮在主线程同步删文件/搬目录，
    开发者诊断与启动自检又在后台线程里调 ``after``。两类都检查一遍 ——
    静态断言能挡住"又写回去"的回归，真跑一遍由 gui_budget 的动态判据兜。
    """
    checks: list[tuple[str, bool]] = []
    bg = ROOT / "apps" / "_bg.py"
    checks.append(("后台执行薄层存在（apps/_bg.py）", bg.is_file()))
    if not bg.is_file():
        return checks
    bg_src = bg.read_text(encoding="utf-8")
    checks.append(("Background 结果走队列、只在主线程轮询交付",
                   "queue.Queue" in bg_src and "winfo_exists" in bg_src
                   and "self._w.after(self._poll_ms, self._poll)" in bg_src))

    junk = (ROOT / "apps" / "junk_dialog.py").read_text(encoding="utf-8")
    checks.append(("垃圾清理的删除不在主线程（走 _job.start）",
                   "self._job.start(" in junk
                   and "lambda: clean_junk(" in junk
                   and "deleted, freed, failures = clean_junk(" not in junk))

    cleanup = (ROOT / "apps" / "cleanup_dialog.py").read_text(encoding="utf-8")
    checks.append(("回收站的搬/恢复/彻底删除都在后台",
                   "lambda: move_to_trash(" in cleanup
                   and "lambda: restore_batch(" in cleanup
                   and "lambda: purge_batch(" in cleanup))

    policy = (ROOT / "apps" / "run_policy.py").read_text(encoding="utf-8")
    app_src = (ROOT / "apps" / "_gui_app.py").read_text(encoding="utf-8")
    checks.append(("诊断窗不跨线程碰 Tk（无 threading + dlg.after(0)）",
                   "threading.Thread" not in policy
                   and "dlg.after(0" not in policy))
    checks.append(("启动自检不跨线程碰 Tk",
                   "app.after(0, deliver)" not in app_src
                   and "Background(app.hub).start(" in app_src))
    return checks


def _identity_and_preview_discovery_checks() -> list[tuple[str, bool]]:
    """图标能不能跟着分发走 + 相机预览有没有"可发现"的入口。

    两条都是 2026-11-28 用户报障的直接回归：
    * "TK 界面的图标没有改" —— 纯净包白名单漏了 ``assets/icons/``，装完没有 ico；
    * "相机管理怎么没有预览环节" —— 右侧一开始是空白画布，没有开始预览的指引。
    """
    checks: list[tuple[str, bool]] = []
    sys.path.insert(0, str(ROOT))
    try:
        from apps.tools import make_clean_bundle as bundle
        files = {p.relative_to(bundle.ROOT).as_posix()
                 for p in bundle.collect(with_tests=False)}
        checks.append(("纯净包带应用图标（安装后任务栏不是羽毛）",
                       "assets/icons/app.ico" in files
                       and "assets/icons/app.png" in files))
    except Exception:                                     # noqa: BLE001
        checks.append(("纯净包带应用图标（安装后任务栏不是羽毛）", False))

    try:
        from apps import app_identity
        ico, png = app_identity.icon_paths()
        checks.append(("图标资源可解析（缺资源时现场生成）",
                       ico.is_file() and png.is_file()))
        # 真模拟"包被裁掉资源"：指到不存在的路径，必须还能给出可用文件。
        from pathlib import Path as _Path
        keep = (app_identity.ICON_ICO, app_identity.ICON_PNG, app_identity._resolved)
        app_identity.ICON_ICO = _Path("assets/icons/__missing__.ico")
        app_identity.ICON_PNG = _Path("assets/icons/__missing__.png")
        app_identity._resolved = None
        try:
            fb_ico, fb_png = app_identity.icon_paths()
            checks.append(("资源缺失时能现场生成图标（老包也不退化成羽毛）",
                           fb_ico.is_file() and fb_png.is_file()))
        finally:
            app_identity.ICON_ICO, app_identity.ICON_PNG, app_identity._resolved = keep
    except Exception:                                     # noqa: BLE001
        checks.append(("图标资源可解析（缺资源时现场生成）", False))

    try:
        dialog = (ROOT / "apps" / "cameras_dialog.py").read_text(encoding="utf-8")
        checks.append(("相机管理有空状态与一键预览入口",
                       "还没有打开任何预览" in dialog
                       and "self._empty.grid_forget()" in dialog
                       and 'command=self._preview_all' in dialog))
    except Exception:                                     # noqa: BLE001
        checks.append(("相机管理有空状态与一键预览入口", False))

    # ---- 图标**真的设到窗口上**了没有（2026-11-26 第二次报障）----
    # 上面的检查只证明"资源存在、能解析"。用户报的是"图标没改"，而
    # 资源存在但**没调用 / 调用失败被吞**时，资源检查照样全绿 —— 本轮实测
    # 就是这种情况（三个独立 Tk root 从没调过身份函数）。所以这里测
    # 顶层 HWND 的 WM_GETICON：不设时三种句柄全 0，设上后全非 0。
    checks.append(("图标判据有运行时实测（不是只看资源存在）",
                   (ROOT / "tests" / "selftest_app_icon.py").is_file()))
    for rel, needle in (("apps/_gui_run_mode.py", "app_identity.apply_root"),
                        ("apps/view_3d.py", "app_identity.apply_root"),
                        ("apps/data_manager.py", "app_identity.apply_root")):
        try:
            text = (ROOT / rel).read_text(encoding="utf-8")
            checks.append((f"{rel} 给独立 Tk root 设图标", needle in text))
        except OSError:
            checks.append((f"{rel} 给独立 Tk root 设图标", False))
    try:
        app_src = (ROOT / "apps" / "_gui_app.py").read_text(encoding="utf-8")
        checks.append(("门厅（apply 之后才建的主窗）显式补设图标",
                       "apply_tk_icon(self.hub)" in app_src))
    except OSError:
        checks.append(("门厅（apply 之后才建的主窗）显式补设图标", False))
    try:
        ident_src = (ROOT / "apps" / "app_identity.py").read_text(encoding="utf-8")
        checks.append(("图标设置失败不再静默（有失败记录出口）",
                       "_note_failure" in ident_src and "def failures" in ident_src))
    except OSError:
        checks.append(("图标设置失败不再静默（有失败记录出口）", False))
    return checks


def _electron_action_checks() -> list[tuple[str, bool]]:
    """动作桥：白名单、预检、录制 argv 无 Tk 预览、任务宿主真的能收尾。"""
    import json
    import tempfile

    checks: list[tuple[str, bool]] = []
    script = ROOT / "apps" / "tools" / "app_command.py"
    host = ROOT / "apps" / "tools" / "_task_host.py"
    checks.append(("动作桥与任务宿主都存在", script.is_file() and host.is_file()))
    if not (script.is_file() and host.is_file()):
        return checks

    src = script.read_text(encoding="utf-8")
    for action in ("record-stereo", "record-mono", "calibrate-stereo", "reconstruct"):
        checks.append((f"动作桥登记了 {action}", f'"{action}"' in src))
    checks.append(("动作桥 spawn 带 CREATE_NO_WINDOW",
                   "CREATE_NO_WINDOW" in src))
    main_js = (ROOT / "electron" / "src" / "main.js").read_text(encoding="utf-8")
    checks.append(("Electron 动作调用走白名单",
                   "python:call" in main_js and "APP_COMMANDS" in main_js
                   and "APP_ARGS" in main_js))
    checks.append(("Electron 不写任意命令（无 shell 拼接）",
                   "shell: true" not in main_js and "exec(" not in main_js))

    # 相机预览：宿主脚本、IPC 白名单、渲染层入口三件套缺一不可。
    # 2026-11-28 用户原话"electron 完全没有可以执行的功能"：只有枚举和绑定，
    # 看不到画面。这里把"能不能出帧"变成可回归的判据。
    preview_host = ROOT / "apps" / "tools" / "preview_host.py"
    preload_js = (ROOT / "electron" / "src" / "preload.js").read_text(encoding="utf-8")
    app_js = (ROOT / "electron" / "src" / "app.js").read_text(encoding="utf-8")
    checks.append(("预览宿主 preview_host.py 存在", preview_host.is_file()))
    if preview_host.is_file():
        host_src = preview_host.read_text(encoding="utf-8")
        checks.append(("预览宿主只输出 JSON 行协议",
                       'type="frame"' in host_src and 'type="ready"' in host_src
                       and "base64" in host_src and "json.dumps" in host_src))
        checks.append(("预览宿主可整进程停止（stdin 关闭即退出）",
                       "watch_stdin" in host_src and "os._exit" in host_src))
    checks.append(("主进程登记 preview:start/stop/snapshot",
                   "preview:start" in main_js and "preview:stop" in main_js
                   and "preview:snapshot" in main_js))
    checks.append(("preload 只暴露预览白名单方法",
                   "previewStart" in preload_js and "previewSnapshot" in preload_js
                   and "onPreviewEvent" in preload_js))
    checks.append(("渲染层相机页有真实预览入口",
                   'data-preview-slot="cameras"' in app_js
                   and "startPreview" in app_js))
    checks.append(("关窗/退出会收掉预览子进程",
                   "stopAllPreviews" in main_js
                   and "stopAllPreviews" in main_js.split("mainWindow.on('closed'")[-1]))

    # 录制 argv 必须摘掉 Tk 预览开关：否则 Electron 会凭空多一个 Python 窗口，
    # 而且 --wait-key space 会让任务一直等人按键。
    sys.path.insert(0, str(ROOT))
    from apps.tools.app_command import _without_preview
    stripped = _without_preview(["--preview", "--wait-key", "space", "--duration", "5"])
    checks.append(("录制 argv 不含 Tk 预览开关",
                   "--preview" not in stripped and "--wait-key" not in stripped
                   and "space" not in stripped and "--duration" in stripped))

    for command in ("cameras", "calib-pairs"):
        try:
            proc = subprocess.run(
                [sys.executable, "-B", str(script), command],
                cwd=str(ROOT), capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=90)
            payload = json.loads(proc.stdout.strip())
            ok = proc.returncode == 0 and payload.get("ok") is True
        except (OSError, ValueError, subprocess.SubprocessError):
            ok = False
        checks.append((f"动作桥 {command} 输出合法 JSON", ok))

    # 预检：没有绑定相机时 record-stereo 必须明确挡住（不许假装能录）。
    try:
        proc = subprocess.run(
            [sys.executable, "-B", str(script), "preflight",
             "--action", "record-stereo", "--params", "{}"],
            cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=60)
        payload = json.loads(proc.stdout.strip())
        report = payload.get("data") or {}
        roles = {}
        if (ROOT / "config" / "cameras.json").is_file():
            roles = json.loads((ROOT / "config" / "cameras.json").read_text(
                encoding="utf-8")).get("roles") or {}
        bound_all = roles
        # 「绑没绑」必须与产品代码**同一个判据**：`camera_registry.role_binding`。
        # 这里原来写 `roles[role].get("identity")`，GenTL 角色会被判成没绑
        # （它们的身份是 backend=gentl+serial），于是这条判据和 preflight 打架
        # ——2026-12-02 工业相机评审时就是这么红的。
        from sphere_tracker.camera_registry import role_binding  # noqa: PLC0415
        bound = all(role_binding(bound_all.get(role))[0]
                    for role in ("left", "right"))
        check = next((c for c in report.get("checks", [])
                      if c.get("id") == "cameras-bound"), None)
        checks.append(("录制预检与相机绑定状态一致",
                       report.get("ok") is bound
                       and check is not None and check.get("ok") is bound))
    except (OSError, ValueError, subprocess.SubprocessError):
        checks.append(("录制预检与相机绑定状态一致", False))

    # 任务宿主：0.1 秒的任务也要有日志 + start/end 两行 + 真实退出码。
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            registry = tmp_path / "registry.jsonl"
            log = tmp_path / "task.log"
            spec = tmp_path / "spec.json"
            spec.write_text(json.dumps({
                "key": "ci-probe", "title": "ci probe",
                "argv": [sys.executable, "-c", "print('HOST_PROBE_OK')"],
                "log": str(log), "cwd": str(ROOT),
            }), encoding="utf-8")
            env = {**os.environ, "SPHERE_TASK_REGISTRY": str(registry)}
            proc = subprocess.run(
                [sys.executable, "-B", str(host), "--spec", str(spec)],
                cwd=str(ROOT), capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=60, env=env)
            rows = [json.loads(line) for line in registry.read_text(
                encoding="utf-8").splitlines() if line.strip()]
            text = log.read_text(encoding="utf-8") if log.is_file() else ""
            checks.append(("任务宿主写入 start/end 与退出码",
                           proc.returncode == 0
                           and [r.get("op") for r in rows] == ["start", "end"]
                           and rows[-1].get("exit_code") == 0
                           and "HOST_PROBE_OK" in text))
    except (OSError, ValueError, subprocess.SubprocessError):
        checks.append(("任务宿主写入 start/end 与退出码", False))
    return checks


def _electron_execution_checks() -> list[tuple[str, bool]]:
    """Electron 的"真能执行"判据（只增不减，既有判据原样保留）。

    审计事实（2026-11-28）：用户在 Electron 里点「开始预览」100% 失败，日志是
    ``RuntimeError: 无法打开摄像头 2`` —— 根因是渲染层把 **PnP 枚举位次**当
    ``cv2.VideoCapture`` 的编号传下去。项目宪法（``sphere_tracker/camera_registry.py``
    模块 docstring）明写：**唯一能开相机的是 `capture_index`**。

    这里分两半：
    * **静态**：`preview_host.py` 里不能再出现"拿 order 当索引"的写法，
      `main.js` 也不能把 `opts.index` 当采集索引拼进 argv；
    * **动态**：真的把 `preview_host.py` 起起来，断言"解析失败也走 JSON 协议
      且退出码非 0"、"没实测 capture_index 就硬拒"。这比"字符串存在"强 ——
      它证明失败是可读的、有下一步的，不是静默退出。
    """
    import json

    checks: list[tuple[str, bool]] = []
    host = ROOT / "apps" / "tools" / "preview_host.py"
    main_js = (ROOT / "electron" / "src" / "main.js").read_text(encoding="utf-8")
    app_js = (ROOT / "electron" / "src" / "app.js").read_text(encoding="utf-8")
    preload_js = (ROOT / "electron" / "src" / "preload.js").read_text(encoding="utf-8")
    if not host.is_file():
        return checks
    src = host.read_text(encoding="utf-8")

    # ① 静态：预览宿主不许再把 PnP 位次当采集索引。
    checks.append(("预览宿主不再把 PnP 位次当采集索引（无 order 回退）",
                   "return int(entry.order)" not in src
                   and "return fallback" not in src
                   and "capture_index" in src
                   and "CaptureIndexNotVerified" in src))
    # ② 静态：解析走的是全项目唯一那条路，不另写一份语义。
    checks.append(("预览宿主复用 camera_registry.resolve_camera_arg（不另造语义）",
                   "resolve_camera_arg" in src))
    # ③ 静态：主进程不再把 opts.index 当采集索引拼 argv。
    checks.append(("主进程 previewArgv 不再把 PnP 位次当采集索引",
                   "clampInt(opts.index" not in main_js))

    # ④ 动态：假身份必须**以 JSON 协议**报错并带"下一步"，且退出码非 0。
    try:
        proc = subprocess.run(
            [sys.executable, "-B", str(host), "--identity",
             r"USB\VID_DEAD&PID_BEEF\ci-gate", "--index", "2"],
            cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=180)
        line = next((ln for ln in proc.stdout.splitlines() if ln.strip()), "")
        payload = json.loads(line) if line else {}
        message = str(payload.get("error") or "")
        checks.append(("预览宿主解析失败也走 JSON 协议（不静默退出）",
                       payload.get("type") == "error"
                       and payload.get("stage") == "resolve"
                       and proc.returncode != 0))
        checks.append(("预览失败正文含可读原因 + 下一步",
                       "下一步" in message and len(message) > 30))
    except (OSError, ValueError, subprocess.SubprocessError):
        checks.append(("预览宿主解析失败也走 JSON 协议（不静默退出）", False))
        checks.append(("预览失败正文含可读原因 + 下一步", False))

    # ⑤ 动态：未实测 capture_index 时必须硬拒（本机 roles 为空 = 典型未实测）。
    try:
        proc = subprocess.run(
            [sys.executable, "-B", str(host), "--role", "ci-gate-nosuchrole"],
            cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=180)
        line = next((ln for ln in proc.stdout.splitlines() if ln.strip()), "")
        payload = json.loads(line) if line else {}
        checks.append(("未实测/不存在的角色被硬拒（不猜位次、退出码非 0）",
                       payload.get("type") == "error" and proc.returncode != 0))
    except (OSError, ValueError, subprocess.SubprocessError):
        checks.append(("未实测/不存在的角色被硬拒（不猜位次、退出码非 0）", False))

    # ⑥ 渲染层：失败必须是**常驻**错误条，不是 2.8 秒的 toast。
    checks.append(("渲染层有常驻预览错误条（渲染层真的读 errors[]）",
                   "previewErrorHtml" in app_js
                   and 'data-preview-error=' in app_js
                   and "state.preview.errors" in app_js.split("previewError")[-1]))
    checks.append(("预览未 ready 就 exit 也落成错误条（不静默）",
                   "预览进程在打开相机前就退出了" in app_js))

    # ⑦ 单目录制：UI 入口 + 走后端已有的 record-mono（不是新造动作）。
    checks.append(("录制页有单目录制入口且走后端 record-mono",
                   "mono-start" in app_js and "record-mono" in app_js
                   and "monoParams" in app_js))
    from apps.tools.app_command import _preflight as _app_preflight
    report = _app_preflight("record-mono", {"camera": "main", "duration": "5"})
    checks.append(("后端 record-mono 预检可用（单目真的是可执行动作）",
                   isinstance(report, dict) and report.get("action") == "record-mono"
                   and any(c.get("id") == "camera-role" for c in report.get("checks", []))))

    # ⑧ 语言/模式：按钮不是死的，且真的写盘（白名单 + 只动自己那两个键）。
    checks.append(("语言按钮走统一的 data-lang 委托（顶栏与设置页同一个处理器）",
                   "closest('button[data-lang]'" in app_js
                   or "button[data-lang]" in app_js))
    checks.append(("语言/模式有写盘 IPC（ui:saveSetting）",
                   "ui:saveSetting" in main_js and "saveSetting" in preload_js))
    checks.append(("写盘只认 language / mode 两个键（白名单）",
                   "SETTING_FILES" in main_js and "language.txt" in main_js
                   and "run_mode.txt" in main_js))
    checks.append(("写盘是原子写（临时文件 + rename，不留半个文件）",
                   ".tmp" in main_js and "renameSync" in main_js))

    # ⑨ 死通道：preview:stopAll 必须有真实调用点。
    checks.append(("preview:stopAll 有真实调用点（不是死通道）",
                   "previewStopAll()" in app_js and "stopAllPreviews" in app_js))
    return checks


def _code_architecture_checks() -> list[tuple[str, bool]]:
    """2026-12-03 架构阶段 1 守卫：测试代码与业务代码严格分离（AGENTS.md §7.5）。"""
    import ast as _ast

    checks: list[tuple[str, bool]] = []
    inline_self_tests: list[str] = []
    core_imports_tests: list[str] = []
    core_imports_apps_or_tk: list[str] = []

    for pkg in ("src/sphere_tracker", "src/calib", "src/stereo", "apps"):
        for pyf in sorted((ROOT / pkg).rglob("*.py")):
            rel = pyf.relative_to(ROOT).as_posix()
            try:
                tree = _ast.parse(pyf.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                continue
            for node in _ast.walk(tree):
                if isinstance(node, _ast.FunctionDef) and node.name in ("_self_test", "self_test"):
                    inline_self_tests.append(f"{rel}:{node.lineno}")
                if pkg != "apps":
                    if isinstance(node, _ast.Import):
                        for alias in node.names:
                            if alias.name == "tests" or alias.name.startswith("tests."):
                                core_imports_tests.append(f"{rel}:{node.lineno}")
                            if alias.name in ("apps", "scripts", "tkinter") or alias.name.startswith(("apps.", "scripts.", "tkinter.")):
                                core_imports_apps_or_tk.append(f"{rel}:{node.lineno}:{alias.name}")
                    elif isinstance(node, _ast.ImportFrom):
                        mod = node.module or ""
                        if mod == "tests" or mod.startswith("tests."):
                            core_imports_tests.append(f"{rel}:{node.lineno}")
                        if mod in ("apps", "scripts", "tkinter") or mod.startswith(("apps.", "scripts.", "tkinter.")):
                            core_imports_apps_or_tk.append(f"{rel}:{node.lineno}:{mod}")

    checks.append(("src/ 布局与 pyproject.toml 就位（顶层无残留核心库目录）",
                   (ROOT / "pyproject.toml").is_file()
                   and (ROOT / "src" / "sphere_tracker").is_dir()
                   and (ROOT / "src" / "calib").is_dir()
                   and (ROOT / "src" / "stereo").is_dir()
                   and not (ROOT / "sphere_tracker").exists()
                   and not (ROOT / "calib").exists()
                   and not (ROOT / "stereo").exists()))

    checks.append((f"业务目录无内联 _self_test/self_test（违例 {inline_self_tests[:3]}）",
                   not inline_self_tests))
    checks.append((f"核心业务库（sphere_tracker/calib/stereo）零反向 import tests（违例 {core_imports_tests[:3]}）",
                   not core_imports_tests))
    checks.append((f"核心业务库零反向 import apps/scripts/tkinter（违例 {core_imports_apps_or_tk[:3]}）",
                   not core_imports_apps_or_tk))
    checks.append(("大角度几何单测已独立存放于 tests/_angled_unit.py",
                   (ROOT / "tests" / "_angled_unit.py").is_file()))
    runner_src = (ROOT / "apps" / "run_tests.py").read_text(encoding="utf-8")
    checks.append(("测试运行器唯一实现已迁至 tests/runner.py，apps/run_tests.py 仅作薄垫片",
                   (ROOT / "tests" / "runner.py").is_file()
                   and ("from tests.runner import" in runner_src
                        or "from tests import runner" in runner_src)
                   and len(runner_src.splitlines()) <= 30))
    from tests import runner as _tr
    disk_tests = set(_tr.discover())
    missing_tiers = sorted(disk_tests - set(_tr.TEST_TIERS))
    invalid_tiers = sorted(k for k, v in _tr.TEST_TIERS.items() if v not in _tr.TIER_NAMES)
    checks.append((f"全部 {len(disk_tests)} 个测试均归入四层架构 TEST_TIERS（未归类 {missing_tiers[:3]}）",
                   not missing_tiers and not invalid_tiers))
    from apps import cli as _cli_pkg
    missing_cli = [k for k in _cli_pkg.CLI_ENTRYPOINTS if not _cli_pkg.resolve_entrypoint(k).is_file()]
    checks.append((f"apps/gui 与 apps/cli 分层包完整且全部 {len(_cli_pkg.CLI_ENTRYPOINTS)} 个 CLI 入口存在（缺失 {missing_cli[:3]}）",
                   (ROOT / "apps" / "gui" / "__init__.py").is_file()
                   and (ROOT / "scripts" / "dev" / "gate.py").is_file()
                   and not missing_cli))
    return checks


def main() -> int:
    checks: list[tuple[str, bool]] = []

    skip = run_tests.CI_LOCAL_ASSET_SKIP
    discovered = set(run_tests.discover())
    # ① 名单是真的测试文件 + 每条有原因
    checks.append(("CI 跳过名单非空（否则本机制形同虚设）", len(skip) > 0))
    checks.append(("名单里每个测试文件都真实存在",
                   all((ROOT / "tests" / n).is_file() for n in skip)))
    checks.append(("每条跳过都有非空原因（不许静默跳过）",
                   all(isinstance(w, str) and w.strip() for w in skip.values())))
    # 由实际磁盘清单驱动，不写死个数：名单必须只由真实存在的 selftest 组成。
    checks.append(("名单只由磁盘上真实存在的 selftest 组成（由实际清单驱动）",
                   _skip_list_ok(skip, discovered)))
    # 反向自证：删掉某个测试却忘了清名单（残留一个不存在的名字）必须被判红，
    # 否则上面那条只是"永远为真"的空转判据。
    checks.append(("反证：名单残留一个已删除的测试会被判红（判据不空转）",
                   not _skip_list_ok(
                       {**skip, "selftest_zz_missing.py": "probe"},
                       discovered)))

    base = _listed(None)
    ci = _listed({run_tests.CI_SKIP_ENV: "1"})
    # ② 本地全量
    checks.append(("不设环境变量时 --list 至少 29 个（本地全量不受影响）",
                   len(base) >= 29))
    # ③ CI 正好少 len(skip) 个（个数由名单驱动，不写死）
    checks.append((f"CI 模式正好少 {len(skip)} 个",
                   len(base) - len(ci) == len(skip)))
    # --list 行形如 "[快] selftest_x.py   中位 1.3s 历史 [...]"，文件名是第 2 个 token
    base_names = {ln.split()[1] for ln in base}
    ci_names = {ln.split()[1] for ln in ci}
    gone = base_names - ci_names
    checks.append(("少的正是名单里的那些（不是随便砍）", gone == set(skip)))
    checks.append(("CI 没多出任何测试（清单不是被改乱）", not (ci_names - base_names)))

    checks.extend(_child_window_checks())
    checks.extend(_electron_bridge_checks())
    checks.extend(_app_identity_checks())
    checks.extend(_electron_action_checks())
    checks.extend(_electron_execution_checks())
    checks.extend(_identity_and_preview_discovery_checks())
    checks.extend(_elevation_checks())
    checks.extend(_ui_blocking_checks())
    checks.extend(_code_architecture_checks())

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    print(f"  本地 --list {len(base)} 个 / CI --list {len(ci)} 个 / 跳过 {len(gone)} 个")
    ok = all(ok for _, ok in checks)
    print("判定结果：" + ("全部通过" if ok else "有不达标项"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
